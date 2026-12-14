"""ast_stream: per-token depth of the ast_compact rendering, fed one token at a time."""
import subprocess

import numpy as np
import pytest

pytest.importorskip("imprinter_extensions")

from imprinter import contract, resolve  # noqa: E402
from imprinter_extensions.pyast import py_asdl  # noqa: E402
from imprinter_extensions.pyast.ast_stream import AstStream, for_corpus  # noqa: E402
from imprinter.spec import Corpus  # noqa: E402
from imprinter.structure import Structure  # noqa: E402
from imprinter import extract  # noqa: E402
from tests.refs import PY_PACK, PY_STRUCT  # noqa: E402

#: (pre-tokens of the compact text, gold depth per token), generated with the original encoder
#: (mathesis 2c15c42 serialize_compact) and the gold rule "deepest node whose extent contains
#: the token's first non-space char". EOT framing is added around each by the test.
CASES = [
    (["Module_n1_0", " Assign_n1", " x", " 1"], [0, 1, 2, 2]),                     # x = 1
    (["Module_n1_0", " FunctionDef_n1_0_0_0", " f", " arguments_n0_1_0_0_0_0_0", " a",
      " Return_n1", " BinOp_Add", " a", " 1"], [0, 1, 1, 2, 3, 2, 3, 4, 4]),     # def f(a): return a + 1
    (["Module_n1_0", " Assign_n1", " s", " '", "a", " ", " b", "'"],
     [0, 1, 2, 2, 2, 2, 2, 2]),                                                   # s = 'a  b' (spaces in a string)
    (["Module_n1_0", " FunctionDef_n1_0_0_0", " g", " arguments_n0_0_0_0_0_0_0", " Global",
      " ['", "p", "',", " '", "q", "']"], [0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]),      # global p, q (a list atom)
    (["Module_n1_0", " Assign_n1", " d", " Dict_n2_2", " Hole", " '", "k", "'", " e", " 2"],
     [0, 1, 2, 2, 3, 3, 3, 3, 3, 3]),                                             # {**e, 'k': 2} (a Hole)
]


def run(tokens, levels=22):
    tb = [b""] + [t.encode() for t in tokens]
    s = AstStream(tb, eot=0, levels=levels)
    got = [s.feed(0)] + [s.feed(i + 1) for i in range(len(tokens))] + [s.feed(0)]
    return got, s


@pytest.mark.parametrize("tokens,want", CASES)
def test_hand_built_depths(tokens, want):
    got, _ = run(tokens)
    assert got == [0] + want + [0]


def test_split_atoms_keep_their_depth():
    """A BPE split inside an atom must not move the depth: halve every multi-char token."""
    for tokens, want in CASES:
        split, wsplit = [], []
        for t, d in zip(tokens, want):
            if len(t.strip()) > 1 and not t.startswith(" "):
                split += [t[:1], t[1:]]
                wsplit += [d, d]
            else:
                split.append(t)
                wsplit.append(d)
        assert run(split)[0][1:-1] == wsplit


def test_levels_clamp_and_describe():
    got, s = run(CASES[1][0], levels=2)
    assert max(got) == 2
    got, s = run(CASES[4][0])
    assert [s.describe(i) for i in range(len(got))][:5] == ["framing", "Module", "Assign", "Name", "Dict"]


def test_registered():
    assert "identity" in contract._PARSERS and "ast_stream" in resolve.LEGACY_ALIASES
    assert contract.recompute("identity", None, [5, 6, 7]) == [0, 1, 2]


def test_vendored_grammar_is_the_pinned_one():
    try:
        src = subprocess.run(["git", "-C", "/home/will/mathesis", "show",
                              "2c15c42:mathesis/repr2x2/pyscope.py"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("mathesis history not on this machine")
    block = "\n".join(src.splitlines()[294:378])          # lines 295-378
    assert block.split('r"""', 1)[1].rstrip('"\n').strip() == py_asdl._PYTHON_ASDL.strip()
    assert len(py_asdl.ASDL) == 111 and len(py_asdl.HEAD_BASES) == 140


@pytest.mark.topos
def test_agreement_on_2000_real_val_records():
    corpus = Corpus("py", PY_PACK, PY_STRUCT, "astcompact", 1024, 32768, 0)
    st = Structure.open(PY_STRUCT, PY_PACK)
    tokens = np.load(f"{PY_PACK}/tokens.npy", mmap_mode="r")
    stream = for_corpus(corpus)
    lo = 338489                                            # meta n_train: the first val record
    agree = total = 0
    for r in range(lo, lo + 2000):
        a, b = int(st.tok_off[r]), int(st.tok_off[r + 1])
        want = extract.get("depth").fn(st.record(r))
        stream.reset()
        got = np.array([stream.feed(int(t)) for t in tokens[a:b]])
        agree += int((got == want).sum())
        total += b - a
    print(f"ast_stream agreement {agree}/{total} = {agree / total:.6f}")
    assert agree / total >= 0.99                           # the Task 6 gate; measured 1.0 in the prototype
