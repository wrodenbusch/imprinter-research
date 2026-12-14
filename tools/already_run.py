"""Has this arm already been run? Check before building a round, not after.

Three gate reviews in one day caught a round whose question was already answered by runs sitting
on disk. The third was the sharpest: a proposed campaign turned out to be **byte-for-byte round 6's
campaign**, at the same corpus, geometry, schedule and seeds -- and the brief *quoted the answer in
its own motivation section* as the thing it was about to measure. Writing the answer down as
motivation and then proposing to measure it is a failure no amount of care prevents, because the
author has already convinced themselves the arm is new.

What makes it hard is that equivalence is NOT textual. Round 6's arm extracted `field(phase21)` --
the record-local token index mod 21 -- and the proposal extracted `seq`, the raw index. Different
extractor, different params, different `why`. The same rotation: the rotary site computes the angle
as ``value * 2*pi/period`` and nothing else enters, and 21/3.5 = 6 is an integer, so
``cos(2*pi*(i mod 21)/3.5) == cos(2*pi*i/3.5)``. A string comparison sees two different arms. The
model sees one.

So this tool does not try to PROVE equivalence -- that needs the extracted values, and in general
needs reasoning about the site. It does the thing that catches the real failure: it reports every
arm on disk that shares the candidate's **frame** (corpus content, geometry, schedule) and its
**allocation** (site, period, planes, spectrum, learned, rows), and leaves the extractor
difference on the screen for a human to judge. In this case that one line would have been enough.

Usage:
    python tools/already_run.py campaigns/<round>/specs/<arm>.json [...]
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

RUNS = "/mnt/ai/imprinter/runs"
#: Allocation fields that change what the model computes. `why`, `name` and `provenance` do not.
ALLOC_KEYS = ("_type", "period", "planes", "spectrum", "learned", "rows", "bins", "lo", "hi",
              "base", "base_step", "ladder_ratio", "harmonics", "presence", "decay", "factored")
#: Schedule fields that make two runs different experiments.
SCHED_KEYS = ("max_iters", "lr_decay_iters", "learning_rate", "min_lr", "warmup_iters",
              "records_per_step", "token_budget", "micro_batch", "betas", "weight_decay",
              "grad_clip")


def alloc_sig(c: dict) -> tuple:
    a = c.get("allocation") or {}
    return (c.get("site"), c.get("width"), c.get("kind"),
            tuple((k, json.dumps(a.get(k), sort_keys=True)) for k in ALLOC_KEYS))


def frame_sig(d: dict) -> tuple:
    cor, sch = d.get("corpus") or {}, d.get("schedule") or {}
    return (json.dumps(cor.get("files"), sort_keys=True),
            json.dumps(d.get("geometry"), sort_keys=True),
            tuple((k, json.dumps(sch.get(k), sort_keys=True)) for k in SCHED_KEYS))


def describe(c: dict) -> str:
    e = c.get("extract") or {}
    a = c.get("allocation") or {}
    bits = [f"{c.get('name')}", f"site={c.get('site')}",
            f"extract={e.get('name')}{json.dumps(e.get('params') or {}, sort_keys=True)}"]
    for k in ("period", "planes", "spectrum", "rows", "learned"):
        if a.get(k) is not None:
            bits.append(f"{k}={a[k]}")
    return "  ".join(bits)


def seeds_of(camp: str, tid: str) -> int:
    d = os.path.join(RUNS, camp, "runs", tid)
    return len(os.listdir(d)) if os.path.isdir(d) else 0


def own_round(path: str) -> str:
    """The round a spec belongs to, from `campaigns/<round>/specs/<arm>.json`.

    Used to label a SELF-match. Once a round starts, its own runs are on disk and this tool
    reports its own arms as "already run" -- true, useless, and exactly the kind of noise that
    trains a reader to skip the output. A match against the spec's own round is not a finding.
    """
    parts = pathlib.Path(path).resolve().parts
    return parts[parts.index("campaigns") + 1] if "campaigns" in parts else ""


def check(path: str) -> int:
    cand = json.load(open(path))
    mine = own_round(path)
    cf, calloc = frame_sig(cand), [alloc_sig(c) for c in cand.get("coordinates") or []]
    print(f"\n=== {path}")
    for c in cand.get("coordinates") or []:
        print(f"    {describe(c)}")

    hits = []
    for camp in sorted(os.listdir(RUNS)):
        spec_dir = os.path.join(RUNS, camp, "specs")
        if not os.path.isdir(spec_dir):
            continue
        for f in sorted(os.listdir(spec_dir)):
            if not f.endswith(".json"):
                continue
            try:
                d = json.load(open(os.path.join(spec_dir, f)))
            except Exception:
                continue
            if frame_sig(d) != cf:
                continue
            if [alloc_sig(c) for c in d.get("coordinates") or []] != calloc:
                continue
            n = seeds_of(camp, f[:-5])
            if n:
                hits.append((camp, f[:-5], n, d.get("coordinates") or []))

    # Split the matches: the round's own campaigns are not a finding.
    self_hits = [h for h in hits if mine and (h[0] == mine or h[0].startswith(mine + "-"))]
    hits = [h for h in hits if h not in self_hits]
    if self_hits:
        n = sum(h[2] for h in self_hits)
        print(f"    (self: {len(self_hits)} arm(s) of this round's own campaigns, {n} seed(s) -- "
              f"it is running or has run. Not a finding.)")
    if not hits:
        print("    -> no OTHER arm on disk shares this frame AND allocation. Genuinely new.")
        return 0
    print(f"\n    *** {len(hits)} arm(s) on disk share this frame and allocation ***")
    print("    Same corpus bytes, same geometry, same schedule, same site and allocation.")
    print("    The extractor may differ in NAME and still be the same function of position --")
    print("    read these lines and decide, because the model cannot tell them apart by name.\n")
    for camp, tid, n, coords in hits:
        print(f"    {camp}/{tid}  {n} seed(s)")
        for c in coords:
            print(f"        {describe(c)}")
    return 1


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    return max(check(p) for p in argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
