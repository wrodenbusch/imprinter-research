"""``ast_stream``: per-token tree depth of the ast_compact rendering, one token at a time.

THE RENDERING (mathesis scripts/rep23_compact_repr.py @ 2c15c42, the serialiser that built
py_ast_423k). Atoms separated by single spaces, in DFS pre-order. There are no close tokens:
a node's head atom ``Tag[_Enum...][_n<c1>_<c2>...]`` declares how many children each of its
variable (``?``/``*``) fields holds; required singular fields hold exactly one; the tag's
scalar fields follow the head as content atoms. A head is ELIDED when the slot determines
the tag (single-constructor slot types, or ``Name``/``Constant`` at an ``expr`` slot told
apart by lexical class). An atom is a bare word, a quoted string literal (spaces allowed
inside) or a bracketed list.

WHY DEPTH IS A PREFIX FUNCTION. A stack of owed slots, each tagged with its depth, is the
whole state. When an atom STARTS, its owner is already decided: the current node if it still
owes content atoms, else the node that will fill the top owed slot -- and that node sits at
the slot's depth whether its head was kept or elided. So the token's depth is known from the
bytes before its first non-space byte; only the node's TAG (needed for the atoms after it)
waits for the atom to end, and an atom always ends before the next one starts (the space that
separates them begins the next token: the tokenizer's pre-tokens are `` ?word``).

DEPTH CONVENTION = the _dompath sidecar's: the root ``Module`` is not a level (depth 0), its
children are depth 1, and depth is clamped at ``levels`` (22) because node_path keeps 22
levels. A whitespace-only token takes the deepest node still open at it; EOT framing is 0.

Standard library only. Token ids map to bytes through the tokenizer.json vocabulary and
GPT-2's byte-level alphabet, as mathesis text_tokenizer.IdentBPETokenizer does.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os

from imprinter_extensions.pyast.py_asdl import ast_content_fields, child_plan, implicit_tag, structural_at


def _bytes_to_unicode() -> dict[int, str]:
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


@functools.lru_cache(maxsize=4)
def load_token_bytes(tokenizer_dir: str) -> list[bytes]:
    """id -> bytes for a byte-level BPE ``tokenizer.json`` (EOT maps to b'')."""
    vocab = json.load(open(os.path.join(tokenizer_dir, "tokenizer.json")))["model"]["vocab"]
    inv = {c: b for b, c in _bytes_to_unicode().items()}
    out = [b""] * len(vocab)
    for s, i in vocab.items():
        out[i] = b"" if s == "<|endoftext|>" else bytes(inv[c] for c in s)
    return out


class AstStream:
    """Feed token ids one at a time; each ``feed`` returns that token's depth."""

    def __init__(self, token_bytes: list[bytes], eot: int, levels: int = 22) -> None:
        self.tb, self.eot, self.levels = token_bytes, eot, levels
        self.reset()

    def reset(self) -> None:
        self.todo: list[tuple[str | None, int, int]] = [(None, 0, -1)]  # (slot type, depth, parent)
        self.cur_depth = 0
        self.cur_node = -1
        self.tags: list[str] = []    # recovered tag per node id, filled when its first atom ends
        self.trace: list[int] = []   # node id per fed token (-1: framing / outside)
        self.content_left = 0        # content atoms the current node still owes
        self.atom: bytearray | None = None
        self.kind = ""               # 'word' | 'str' | 'list'
        self.quote = 0
        self.esc = False
        self.nest = 0
        self.lst_quote = 0
        self.owner: tuple | None = None   # ('content',) or ('slot', type, depth, node id)

    # -- the depth of a position, from state alone --------------------------------------
    def _open(self) -> tuple[int, int]:
        """(depth, node id) of the deepest node still open between atoms."""
        if self.content_left > 0:
            return self.cur_depth, self.cur_node
        if self.todo:
            return self.todo[-1][1] - 1, self.todo[-1][2]
        return 0, -1

    def _start_atom(self, c: int) -> tuple[int, int]:
        if self.content_left > 0:
            self.owner, d, node = ("content",), self.cur_depth, self.cur_node
        else:
            if not self.todo:
                raise ValueError("atom after the root closed")
            ty, d, _parent = self.todo.pop()
            node = len(self.tags)
            self.tags.append("?")
            self.owner = ("slot", ty, d, node)
        self.atom = bytearray([c])
        if c in b"'\"":
            self.kind, self.quote, self.esc = "str", c, False
        elif c == ord("["):
            self.kind, self.nest, self.lst_quote, self.esc = "list", 1, 0, False
        else:
            self.kind = "word"
        return d, node

    def _end_atom(self) -> None:
        a = self.atom.decode("utf-8", errors="replace")
        if self.owner[0] == "content":
            self.content_left -= 1
        else:
            _, ty, d, node = self.owner
            got = structural_at(ty, a)
            if got is not None:
                tag, counts, own = got[0], got[2], 0
            else:
                tag, counts, own = implicit_tag(ty, a), (), 1
            self.cur_depth, self.cur_node = d, node
            self.tags[node] = tag
            self.content_left = 0 if tag == "Hole" else len(ast_content_fields(tag)) - own
            kids, ci = [], 0
            for _name, cty, quant, fold in child_plan(tag):
                if fold:
                    continue
                if quant in ("?", "*"):
                    k = counts[ci] if counts else 0
                    ci += 1
                else:
                    k = 1
                kids += [(cty, d + 1, node)] * k
            self.todo.extend(reversed(kids))
        self.atom, self.owner = None, None

    def _byte(self, c: int) -> None:
        """Advance the scanner by one byte (scripts/rep23_prefix_repr_survey._scan_spans)."""
        if self.atom is None:
            if c != 0x20:
                self._start_atom(c)
            return
        if self.kind == "word":
            if c == 0x20:
                self._end_atom()
            else:
                self.atom.append(c)
        elif self.kind == "str":
            self.atom.append(c)
            if self.esc:
                self.esc = False
            elif c == 0x5C:
                self.esc = True
            elif c == self.quote:
                self._end_atom()
        else:  # list
            self.atom.append(c)
            if self.lst_quote:
                if self.esc:
                    self.esc = False
                elif c == 0x5C:
                    self.esc = True
                elif c == self.lst_quote:
                    self.lst_quote = 0
            elif c in b"'\"":
                self.lst_quote = c
            elif c == ord("["):
                self.nest += 1
            elif c == ord("]"):
                self.nest -= 1
                if self.nest == 0:
                    self._end_atom()

    def feed(self, tok: int) -> int:
        if tok == self.eot:
            if self.atom is not None and self.kind == "word":
                self._end_atom()          # EOT ends a trailing bare word
            self.trace.append(-1)
            return 0
        b = self.tb[tok]
        i = 0
        # Leading spaces end a bare word; inside a string or list atom they are content.
        while i < len(b) and b[i] == 0x20 and (self.atom is None or self.kind == "word"):
            self._byte(b[i])
            i += 1
        if self.atom is not None:         # continuing an atom (or a space inside one)
            d, node = ((self.cur_depth, self.cur_node) if self.owner[0] == "content"
                       else (self.owner[2], self.owner[3]))
        elif i == len(b):                 # whitespace-only token between atoms
            d, node = self._open()
        else:
            d, node = self._start_atom(b[i])
            i += 1
        for c in b[i:]:
            self._byte(c)
        self.trace.append(node)
        return min(d, self.levels)

    def describe(self, i: int) -> str:
        """The recovered node type of the ``i``-th token fed since ``reset``, for the
        disagreement breakdown (``'framing'`` outside the tree, ``'?'`` if its atom never
        ended)."""
        node = self.trace[i]
        return "framing" if node < 0 else self.tags[node]


def for_corpus(corpus) -> AstStream:
    """The stream for an ``astcompact`` corpus: tokenizer from the pack's ``meta.json``
    (hash-checked, as IdentBPETokenizer checks it), levels from the structure manifest."""
    if corpus.render != "astcompact":
        raise ValueError(f"ast_stream reads the astcompact rendering; {corpus.name} is "
                         f"{corpus.render!r}")
    meta = json.load(open(os.path.join(corpus.pack, "meta.json")))
    tdir = meta["tokenizer_spec"]
    sha = hashlib.sha256(open(os.path.join(tdir, "tokenizer.json"), "rb").read()).hexdigest()
    if sha != meta.get("tokenizer_sha256"):
        raise ValueError(f"{tdir}/tokenizer.json hashes to {sha[:12]}, the pack was built with "
                         f"{str(meta.get('tokenizer_sha256'))[:12]}")
    man = os.path.join(corpus.structure, "manifest.json")
    levels = int(json.load(open(man)).get("levels", 22)) if os.path.exists(man) else 22
    return AstStream(load_token_bytes(tdir), corpus.eot, levels)
