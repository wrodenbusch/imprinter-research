"""Measure a corpus's resolution floor from runs already on disk. No GPU.

The floor this project gates on is the spread of a *paired* contrast: the same seed, two specs.
Nobody ever ran baseline-against-baseline at matched seeds, so the floor has always been derived
the other way round -- from the spread of one spec across independent seeds:

    paired sd  =  seed sd * sqrt(2)

which is what two independent draws give. That is the DNA number (0.00021 -> 0.00030) and it is a
CONSERVATIVE bound: a real paired contrast shares its seed, so any positive correlation between
the two runs makes the true paired sd smaller, never larger. A floor that is too loose rejects
real effects; it does not manufacture them.

Read at the best validation milestone, per run, which is what the harness scores at.

Usage:
    python tools/measure_floor.py /mnt/ai/imprinter/runs/chorale-r5-routes [...]
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys


def best_val(path: str) -> tuple[float, int, int] | None:
    """(minimum val_nats_tok, the step it fell at, the run's LAST step).

    The last step is returned so callers can drop runs that have not finished. Reading an
    in-flight run is not a harmless approximation: the minimum is taken over fewer milestones,
    so it is biased HIGH, and it enters the spread silently. One such run put a 47.8M-parameter
    baseline 0.0024 nats on the wrong side of a comparison that was reported before anyone
    noticed. A clean exit is not proof a run finished, and neither is a readable log.
    """
    best, last = None, 0
    with open(path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("step") is not None:
                last = max(last, int(r["step"]))
            v = r.get("val_nats_tok")
            if v is None or r.get("step") is None:
                continue
            if best is None or v < best[0]:
                best = (float(v), int(r["step"]))
    return None if best is None else (best[0], best[1], last)


def _finished_only(seeds: dict) -> tuple[dict, int]:
    """Keep only the runs that got as far as the furthest run in their group.

    Layout-agnostic on purpose: a flat measurement directory has no spec to read ``max_iters``
    from, and the furthest peer is the best available evidence of what finishing looks like.
    """
    if not seeds:
        return seeds, 0
    target = max(v[2] for v in seeds.values())
    kept = {k: v for k, v in seeds.items() if v[2] >= target}
    return kept, len(seeds) - len(kept)


def arms(root: str) -> dict[str, dict[str, tuple[float, int, int]]]:
    """{terms_id: {seed_dir: (best val, best step, last step)}} for every FINISHED run."""
    out: dict[str, dict[str, tuple[float, int]]] = {}
    runs = os.path.join(root, "runs")
    base = runs if os.path.isdir(runs) else root

    # Two layouts exist. A campaign nests runs/<terms id>/<seed>/train.jsonl; a hand-driven
    # measurement like dna-floor-6k puts <seed>/train.jsonl straight under the root, with one
    # spec and no terms id. Detect the flat one by finding a log one level down, and name the
    # single arm after the directory -- otherwise every seed reads as a separate one-seed arm
    # and the whole thing reports "nothing to measure" on the very run it was validated against.
    flat = {}
    for s in sorted(os.listdir(base)):
        log = os.path.join(base, s, "train.jsonl")
        if os.path.isfile(log):
            b = best_val(log)
            if b is not None:
                flat[s] = b
    if flat:
        kept, dropped = _finished_only(flat)
        if dropped:
            print(f"  dropped {dropped} unfinished run(s) short of their peers")
        return {os.path.basename(root.rstrip("/")): kept}

    for tid in sorted(os.listdir(base)):
        d = os.path.join(base, tid)
        if not os.path.isdir(d):
            continue
        seeds = {}
        for s in sorted(os.listdir(d)):
            log = os.path.join(d, s, "train.jsonl")
            if os.path.isfile(log):
                b = best_val(log)
                if b is not None:
                    seeds[s] = b
        if seeds:
            kept, dropped = _finished_only(seeds)
            if dropped:
                print(f"  {tid}: dropped {dropped} unfinished run(s) short of their peers")
            if kept:
                out[tid] = kept
    return out


def report(root: str) -> list[float]:
    name = os.path.basename(root.rstrip("/"))
    found = arms(root)
    usable = {t: s for t, s in found.items() if len(s) >= 3}
    print(f"\n{name}: {len(found)} arms on disk, {len(usable)} with >=3 seeds")
    if not usable:
        print("  nothing to measure -- an arm needs three seeds before its spread means anything")
        return []
    floors = []
    print(f"  {'terms id':18s} {'n':>2s} {'mean nats':>11s} {'seed sd':>9s} "
          f"{'floor':>9s}  best step")
    for tid, seeds in sorted(usable.items(), key=lambda kv: -len(kv[1])):
        vals = [v for v, _, _ in seeds.values()]
        steps = sorted(st for _, st, _ in seeds.values())
        sd = statistics.stdev(vals)
        floor = sd * math.sqrt(2)
        floors.append(floor)
        print(f"  {tid:18s} {len(vals):2d} {statistics.mean(vals):11.5f} {sd:9.5f} "
              f"{floor:9.5f}  {steps[len(steps) // 2]}")
    # The headline is the MEDIAN across arms, not the minimum. Picking the tightest arm is the
    # same selection error as reading a plateau's minimum: it reports the luckiest arm's spread
    # as though it were the corpus's.
    med = statistics.median(floors)
    print(f"  -> median floor across arms: {med:.5f}"
          f"   (range {min(floors):.5f} to {max(floors):.5f})")
    return floors


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    for root in argv:
        if not os.path.isdir(root):
            print(f"\n{root}: no such directory")
            continue
        report(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
