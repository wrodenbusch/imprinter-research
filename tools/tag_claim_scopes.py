"""One-off, ALREADY RUN AND SUPERSEDED: wrote the `<!--scope ...-->` markers into the two
original primers, which have since been partitioned into the four standing files by
`tools/build_primers.py`. Its sources no longer hold claims, so running it now is a no-op.

Kept because the map below is the record of which claims were judged route-specific and which
were judged to apply everywhere — the judgement calls, reviewable in one place. Editing a scope
now means editing the claim's marker in whichever of the four files holds it, then regenerating.

Kept in the tree rather than run and discarded, because the decisions below are judgement calls
worth reviewing and re-running: the map is the record of which claims were judged route-specific
and which were judged to apply everywhere. Re-running it on already-tagged documents is a no-op.

**Scope is applicability, not provenance.** A claim measured on a pretrained protein backbone
whose lesson is "rotating channels the model reads as content costs something before it buys
anything" is tagged `site=rotary backbone=pretrained`, NOT `corpus=proteins` — it bears on any
pretrained rotary round, and where it was measured is already in the claim's own text. Tagging by
provenance would have hidden round 4's entire pretrained-capacity lesson from round 10, which is
the one round that most needs it.

**The protocol is almost entirely universal**, and that is a finding rather than laziness: it is
method, and method applies to every round. Per-round selection therefore cannot shrink it much.
The scoping that pays is in ROUTES.md, which is organised by route.
"""
import re
import sys

#: doc -> {block's first line number: scope body}. Absent means universal.
#: `legend` marks a block whose label markers are definitional or a passing mention, not claims.
TAGS: dict[str, dict[int, str]] = {
    "docs/AUTORESEARCH-PROTOCOL.md": {
        5: "legend", 7: "legend", 9: "legend",
        # "...usually as the **MEASURED** line that follows" — a mention of the label, not a claim.
        17: "legend",
        # Everything else in the protocol is method and applies to every round.
    },
    "docs/ROUTES.md": {
        6: "legend", 7: "legend", 8: "legend",

        # --- Site.ROTARY ------------------------------------------------------------------
        40: "site=rotary",                               # relational by construction
        49: "site=rotary",                               # bad at categorical identity
        51: "site=rotary",                               # bad at wide values
        53: "site=rotary",                               # aliasing
        # Zero-init: the point is that rotary differs from the other three, so a round using any
        # of them needs it to read a contrast correctly.
        60: "site=rotary,embed,qk_sum,pos_shift",
        66: "site=rotary backbone=pretrained",           # fixed phase began behind at step 0
        71: "site=rotary",                               # climbs out of a hole; screen biased
        77: "site=rotary backbone=pretrained",           # planes are not spare
        86: "site=rotary backbone=pretrained",           # explains a run of nulls
        91: "site=rotary",                               # shuffle control is a damaged baseline
        96: "site=rotary backbone=pretrained",           # true-minus-shuffled vs untouched
        99: "site=rotary backbone=pretrained",           # progen placement is an intervention
        103: "site=rotary backbone=pretrained",          # "not spare" is not "unavailable"
        107: "site=rotary backbone=pretrained",          # adding heads the obvious way fails
        112: "site=rotary backbone=pretrained",          # the parallel side path (unbuilt)
        118: "site=rotary backbone=pretrained",          # it adds parameters; capacity control
        123: "site=rotary",                              # cache: re-indexable for free

        # --- Site.EMBED -------------------------------------------------------------------
        140: "site=embed",                               # MLP descriptor, largest effect
        145: "site=embed",                               # generalising across values
        151: "site=embed backbone=pretrained",           # reaching a model not trained to read it
        155: "site=embed",                               # caching: cannot be re-indexed
        158: "site=embed,qk_sum",                        # the NaN trap (fixed in both)
        165: "site=embed,qk_sum",                        # unbinned lookup over a float field
        169: "site=embed",                               # scale of what you feed an injection

        # --- Site.LOGIT_BIAS --------------------------------------------------------------
        188: "site=logit_bias",                          # restating what the model already has
        194: "site=logit_bias",                          # content cannot be expressed
        198: "site=logit_bias",                          # loses the flash-attention kernel
        202: "site=logit_bias",                          # cache: free

        # --- Site.QK_SUM ------------------------------------------------------------------
        226: "site=qk_sum",                              # the four-term decomposition
        236: "site=qk_sum",                              # the query side pays
        243: "site=qk_sum backbone=pretrained",          # null on a fine-tuned backbone
        247: "site=qk_sum",                              # corpus-dependent in the strongest sense
        251: "site=qk_sum",                              # a_i·a_j not required for the gain
        255: "site=qk_sum",                              # why the prediction was wrong
        260: "site=qk_sum,logit_bias",                   # resolves the protocol's boundary
        266: "site=qk_sum,logit_bias",                   # a constrained form, not the whole
        276: "site=qk_sum,logit_bias",                   # neither supersedes the other
        280: "site=qk_sum",                              # keeps the flash kernel
        284: "site=qk_sum,rotary",                       # changes the norms; rotation cannot
        290: "site=qk_sum",                              # loses translation invariance
        296: "site=qk_sum",                              # the sinusoid arm (unbuilt)
        299: "site=qk_sum",                              # cross terms; keep the four separable
        310: "site=qk_sum",                              # no normal init; layer-shared

        # --- the measured grid: a specific campaign on a specific corpus ------------------
        340: "corpus=chorales",                          # the route-by-coordinate grid itself
        # 358 (the route rule held quantitatively) is deliberately UNIVERSAL: it is the only
        # quantitative evidence for the project's central thesis, and the thesis is universal -- a
        # round on another corpus needs it precisely so it can test whether it holds there.
        365: "site=embed",                               # wide-range table is the worst arm
        369: "site=logit_bias",                          # small but real when relation is new
        375: "corpus=proteins",                          # descriptor is the largest effect

        # --- costs -------------------------------------------------------------------------
        423: "site=rotary",                              # presence=True costs for no effect
        430: "site=rotary",                              # want presence=False unless learned
    },
}

_SCOPE = re.compile(r"<!--\s*scope\b")
_SKIP = re.compile(r"^\s*(\||```|    )")      # table row, fence, or indented example


def apply(root: str = ".") -> int:
    changed = 0
    for doc, tags in TAGS.items():
        path = f"{root}/{doc}"
        lines = open(path).read().splitlines()
        from imprinter.claims import parse
        blocks = {b.line: b for b in parse(path)}
        for start, body in sorted(tags.items(), reverse=True):
            if start not in blocks:
                raise SystemExit(f"{doc}:{start}: no block starts on that line; the map is stale")
            block = blocks[start]
            span = block.text.count("\n") + 1
            # The marker goes on a line of ordinary prose — never after a table row or inside a
            # fenced example, where it would render as content. Among those, prefer the LAST line
            # that still fits in 100 columns once the marker is appended, so the claim and its
            # scope stay together without re-wrapping the document. Falling back to the shortest
            # line keeps the overflow as small as possible when nothing fits.
            marker = f" <!--scope {body}-->"
            prose = [i for i in range(start - 1, min(start - 1 + span, len(lines)))
                     if lines[i].strip() and not _SKIP.match(lines[i])]
            if not prose:
                raise SystemExit(f"{doc}:{start}: no prose line to carry a scope marker")
            fits = [i for i in prose if len(lines[i].rstrip()) + len(marker) <= 100]
            target = fits[-1] if fits else min(prose, key=lambda i: len(lines[i].rstrip()))
            if _SCOPE.search(lines[target]):
                continue                                  # already tagged; re-running is a no-op
            lines[target] = lines[target].rstrip() + marker
            changed += 1
        open(path, "w").write("\n".join(lines) + "\n")
    return changed


if __name__ == "__main__":
    n = apply(sys.argv[1] if len(sys.argv) > 1 else ".")
    print(f"tagged {n} blocks")
