"""Generate the four standing primers from the tagged claims.

    docs/RULES.md      every binding rule
    docs/MEASURED.md   every measured finding
    docs/GUESSES.md    every open hypothesis
    docs/COMMON.md     the universal subset of all three — what every round must read

**The three kind files are the record; COMMON is a view.** That is what makes regeneration safe:
the generator's sources are the three kind files, which partition every claim exactly once, and
COMMON is rebuilt from them. Were COMMON a source too, every universal claim would be read twice
and a dedupe would silently decide which copy won.

**Why partition by kind rather than by domain.** Chosen by the operator for legibility — binding
versus refutable visible at a glance — with the length cost accepted. Selection by domain cannot
shrink these documents much anyway: 129 of 185 claims are universal, most of them the protocol,
because the protocol is method and method applies to every round.

**Stage order survives.** The protocol is a workflow, stages −1 through 8, and shredding it by
kind would destroy the sequence. Each claim carries an ``<!--origin protocol:NNN § Stage …-->``
marker, so every file groups protocol claims under their stage and in their original order, and
COMMON reads as the stage-ordered walkthrough of universal method.

Run it after editing any claim:  ``.venv/bin/python tools/build_primers.py``
Migrate from the two old documents: ``... tools/build_primers.py --from-originals``
"""
from __future__ import annotations

import re
import sys

from imprinter.claims import KINDS, Claim, all_claims

ORIGINALS = ("docs/AUTORESEARCH-PROTOCOL.md", "docs/ROUTES.md")
KIND_FILES = {"RULE": "docs/RULES.md", "MEASURED": "docs/MEASURED.md",
              "GUESS": "docs/GUESSES.md"}
COMMON = "docs/COMMON.md"

_SKIP = re.compile(r"^\s*(\||```|    )")
#: Route order for grouping, so the files read in the same order as the old route sections.
_SITE_ORDER = ("rotary", "embed", "logit_bias", "qk_sum", "pos_shift", "value_sum",
               "qk_scale", "residual_gate", "none")

_LEGEND = """\
- **RULE** — binding, not open to disagreement. `(enforced: …)` names the code that refuses.
  **A RULE with no such note is honour-system: nothing stops you, and the result is worthless
  anyway.** <!--scope legend-->
- **MEASURED** — observed, with the round and the scope it is good for. Refutable; where a finding
  has been narrowed, the narrowing is stated. <!--scope legend-->
- **GUESS** — hypothesis, heuristic, or a convention someone chose. Refuting one is a result.
  <!--scope legend-->
"""

_RELATIONSHIP = """\
**How the four files relate.** `COMMON.md` is what you must read: the claims that apply to every
round, whatever its corpus, route or task. `RULES.md`, `MEASURED.md` and `GUESSES.md` are the
complete record, each claim appearing in exactly one of them, grouped by scope — read the
*Universal* section if you have not read `COMMON.md`, then the section matching each route, corpus
and backbone your round declares. Nothing is in two files except that COMMON repeats the universal
claims verbatim for convenience. <!--scope legend-->

**These do not shrink by selection, and that is not an oversight.** 129 of 185 claims are
universal — most of them the protocol, which is method, and method applies to every round. Picking
only the claims that bear on one round removes about a third. Getting materially shorter would
mean retiring claims, which is a decision about what the project no longer believes rather than a
filing problem. <!--scope legend-->
"""


def _group_key(c: Claim) -> tuple:
    s = c.scope
    if s.universal:
        return (0, "", "")
    if s.site:
        first = min((_SITE_ORDER.index(x) for x in s.site if x in _SITE_ORDER), default=99)
        return (1, f"{first:02d}", s.describe())
    if s.corpus:
        return (2, "", s.describe())
    return (3, "", s.describe())


def _group_title(c: Claim) -> str:
    return "Universal — applies to every round" if c.scope.universal else c.scope.describe()


def _emit(c: Claim, *, with_origin: bool) -> str:
    """The claim verbatim, with its markers reattached so the file can be reparsed."""
    marks = f" <!--scope {c.scope_raw}-->" if c.scope_raw else ""
    if with_origin:
        marks += f" <!--origin {c.origin}-->"
    if not marks:
        return c.text
    lines = c.text.splitlines()
    target = None
    for i, ln in enumerate(lines):
        if ln.strip() and not _SKIP.match(ln):
            target = i
    if target is None:                       # a claim that is only a table or an example
        return c.text + "\n" + marks.strip()
    lines[target] = lines[target].rstrip() + marks
    return "\n".join(lines)


def _wrap(text: str, width: int = 98) -> str:
    """Wrap generated header prose. Claim text is never touched — only the headers this file
    writes itself, which would otherwise be single very long lines."""
    import textwrap
    return "\n".join(textwrap.wrap(" ".join(text.split()), width=width))


def _sections_in_order(claims: list[Claim]) -> list[str]:
    seen: list[str] = []
    for c in claims:
        if c.section not in seen:
            seen.append(c.section)
    return seen


def _kind_file(kind: str, claims: list[Claim]) -> str:
    mine = [c for c in claims if c.kind == kind]
    noun = {"RULE": ("every binding rule", "rules"),
            "MEASURED": ("every measured finding", "findings"),
            "GUESS": ("every open hypothesis", "hypotheses")}[kind]
    out = [f"# {kind}S — {noun[0]}" if kind != "GUESS" else "# GUESSES — every open hypothesis",
           "",
           _wrap(f"Generated by `tools/build_primers.py` from the claims' own scope markers — "
                 f"do not hand-edit the headings or the grouping; edit a claim and regenerate. "
                 f"{len(mine)} {noun[1]}."),
           "", _LEGEND.strip(), "", _RELATIONSHIP.strip(), "", "---", ""]
    groups: dict[tuple, list[Claim]] = {}
    for c in mine:
        groups.setdefault(_group_key(c), []).append(c)
    for key in sorted(groups):
        g = groups[key]
        out += [f"## {_group_title(g[0])}", ""]
        for section in _sections_in_order(g):
            out += [f"### {section}", ""]
            for c in [x for x in g if x.section == section]:
                out += [_emit(c, with_origin=True), ""]
    return "\n".join(out).rstrip() + "\n"


def _common_file(claims: list[Claim]) -> str:
    uni = [c for c in claims if c.scope.universal]
    out = ["# COMMON — what every round must read", "",
           _wrap(f"Generated by `tools/build_primers.py`. The {len(uni)} claims that apply to "
                 f"every round, whatever its corpus, route or task, in the order the method "
                 f"runs: the protocol's stages −1 through 8, then the route reference's general "
                 f"sections."), "",
           _wrap("Claims keep their labels so binding and refutable stay distinguishable, and "
                 "they keep their original order **within** each stage rather than being sorted "
                 "by label — the protocol states each rule beside the measurement that justifies "
                 "it, and separating the two would leave the rules unjustified.")
           + " <!--scope legend-->", "",
           _LEGEND.strip(), "", _RELATIONSHIP.strip(), "", "---", ""]
    for section in _sections_in_order(uni):
        out += [f"## {section}", ""]
        for c in [x for x in uni if x.section == section]:
            out += [_emit(c, with_origin=True), ""]
    return "\n".join(out).rstrip() + "\n"


def build(sources: tuple[str, ...]) -> dict[str, str]:
    claims = all_claims(sources)
    if not claims:
        raise SystemExit(f"no claims found in {list(sources)}")
    files = {path: _kind_file(kind, claims) for kind, path in KIND_FILES.items()}
    files[COMMON] = _common_file(claims)
    return files


def _tables(text: str) -> list[str]:
    """The markdown table rows in a document. A claim is one paragraph of prose, so the parser
    cannot carry a table: ``_SKIP`` drops every line beginning with ``|``."""
    return [ln.strip() for ln in text.splitlines() if ln.lstrip().startswith("|")]


#: A paragraph the loss check ignores: headings, the legend's bullets, the generated preamble.
_BOILERPLATE = re.compile(r"^(#|-\s|\*\s|>|\s*$|Generated by|Read `COMMON)")


def _paragraphs(text: str) -> list[str]:
    """Substantive paragraphs, normalised to one line, long enough to be worth losing."""
    out = []
    for block in text.split("\n\n"):
        b = " ".join(block.split())
        if len(b) >= 120 and not _BOILERPLATE.match(block.lstrip("\n")):
            out.append(b)
    return out


def main(argv: list[str]) -> int:
    srcs = ORIGINALS if "--from-originals" in argv else tuple(KIND_FILES.values())
    files = build(srcs)

    # REFUSE rather than silently eat a table. The schedule table in RULES.md -- by its own words
    # "the only thing standing between a generator and a 4x waste" -- was hand-written into a
    # GENERATED file, and a plain regeneration deleted it along with its MEASURED finding and its
    # GUESS. Nothing complained; the files simply came back 47 lines shorter. Measured tables go in
    # docs/RESULTS.md, which nothing generates, with a one-line claim here pointing at them.
    # Two loss checks, both COLLECTIVE -- old content is compared against the union of every file
    # about to be written, not file by file, because the generator moves a claim between kind
    # files whenever its label changes and a per-file check would call every such move a loss.
    #
    # The paragraph check exists because the table check was not enough. A retraction was written
    # into GUESSES.md as plain prose with no `**GUESS**` label, the parser did not see it as a
    # claim, and regeneration deleted it -- the same failure as the schedule table, one layer up,
    # within hours of the table guard being added.
    #
    # It only flags paragraphs the PARSER CANNOT SEE, and that restriction is what makes it
    # usable. A first version flagged any vanished paragraph, which refused every legitimate
    # REWORDING of a claim: the old text is gone by intent, and the author knows. A guard that
    # fires on ordinary editing gets --force'd, and a --force'd guard is not a guard. Content the
    # parser recognises is the author's to change; content it does not recognise is stored nowhere
    # and is the only thing at risk.
    kept_rows = {r for body in files.values() for r in _tables(body)}
    kept_paras = {q for body in files.values() for q in _paragraphs(body)}
    lost_rows, lost_paras = {}, {}
    for path in sorted(files):
        try:
            old = open(path).read()
        except FileNotFoundError:
            continue
        gone = [r for r in _tables(old) if r not in kept_rows]
        if gone:
            lost_rows[path] = gone
        if path == COMMON:
            continue  # a generated view; nothing is stored here and nothing can be lost from it
        seen = {" ".join(c.text.split()) for c in all_claims((path,))}
        gonep = [q for q in _paragraphs(old)
                 if q not in kept_paras and not any(q in c or c in q for c in seen)]
        if gonep:
            lost_paras[path] = gonep
    if (lost_rows or lost_paras) and "--force" not in argv:
        print("REFUSING to write: regeneration would delete content it cannot represent.\n")
        for path, gone in lost_rows.items():
            print(f"  {path}: {len(gone)} TABLE row(s) would be lost, the first being")
            print(f"    {gone[0]}")
        for path, gone in lost_paras.items():
            print(f"  {path}: {len(gone)} PARAGRAPH(s) would be lost, the first being")
            print(f"    {gone[0][:160]}...")
        print("\nA table belongs in docs/RESULTS.md, which nothing generates, with a one-line\n"
              "claim here pointing at it. A paragraph belongs to a claim: give it a **RULE**,\n"
              "**MEASURED** or **GUESS** label and an <!--origin--> marker, and it will be\n"
              "carried. --force writes anyway and loses it.")
        return 1

    for path, body in sorted(files.items()):
        old = ""
        try:
            old = open(path).read()
        except FileNotFoundError:
            pass
        open(path, "w").write(body)
        n = len(body.split())
        print(f"  {path:22s} {n:5d} words  {'unchanged' if old == body else 'written'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
