#!/usr/bin/env python
"""Per-contrast MDE for the cifar-position family, recomputed from the family's OWN paired spread.

The harness derives one MDE per contrast from the campaign's pinned floor, and that floor is the
ENTRY threshold only: `pooled:cifar32` = 0.00155 rests on five baseline seeds, whose sd has a 95%
interval of [0.6x, 2.9x] -- so the true floor could be as high as 0.0045. What protects an "equal"
reading is the MDE computed from the contrast's own per-seed differences, which is what this prints.

It also prints each run's last step, because a clean exit is not proof a run finished and a
readable log is not proof either: an in-flight run's value is biased, and nothing in the log says
which runs are short.

    python campaigns/cifar-position/components/per_contrast_mde.py
"""
from __future__ import annotations

import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

from imprinter.stats.paired import read_arm, t_critical  # noqa: E402

ROOT = "/mnt/ai/imprinter/runs/cifar-position/runs"
SEEDS = [0, 1, 2, 3, 4]
EXPECTED_FINAL = 4000
ARMS = {
    "none": "2a2562f3a652d311",
    "base": "98641fc2578933b8",
    "abs_grid": "f6331d232af9fade",
    "rot_axial": "1a5b7fcb42dbef81",
    "abs_grid_shuf": "ce013baa16797ae6",      # family 2's capacity control
}
#: (a, b, family) in each family's declared order; the contrast is a - b.
CONTRASTS = [("none", "base", 1), ("rot_axial", "abs_grid", 1), ("abs_grid", "base", 1),
             ("rot_axial", "base", 1),
             ("abs_grid", "abs_grid_shuf", 2), ("abs_grid_shuf", "base", 2)]
PINNED_MDE_5 = 0.00193


def main() -> None:
    arms = {name: read_arm({s: os.path.join(ROOT, aid, f"s{s}") for s in SEEDS})
            for name, aid in ARMS.items()}

    print("=== runs, with last step (EXPECTED %d) ===" % EXPECTED_FINAL)
    short = []
    for name in ARMS:
        for s in SEEDS:
            r = arms[name].get(s)
            if r is None:
                print(f"  {name:10s} s{s}  MISSING")
                short.append((name, s))
                continue
            flag = "" if r.last_step == EXPECTED_FINAL else "  <-- SHORT, dropped"
            if flag:
                short.append((name, s))
            print(f"  {name:10s} s{s}  final={r.final:.5f}  last_step={r.last_step:5d}"
                  f"  milestones={r.n_milestones}{flag}")
    # Good seeds PER ARM, so one arm still training does not blank out the other families'
    # contrasts: a seed is usable in a contrast only when BOTH its arms reached the final step.
    ok = {name: {s for s in SEEDS if (name, s) not in short} for name in ARMS}
    for name in ARMS:
        print(f"  {name:14s} usable seeds {sorted(ok[name])}"
              f"  ({len(SEEDS) - len(ok[name])} dropped)")

    print("\n=== arm means at the FINAL step, over that arm's usable seeds ===")
    for name in ARMS:
        v = [arms[name][s].final for s in sorted(ok[name])]
        if not v:
            print(f"  {name:14s} no usable runs yet")
            continue
        sd = st.stdev(v) if len(v) > 1 else float("nan")
        print(f"  {name:14s} mean={st.mean(v):.5f}  sd={sd:.5f}  n={len(v)}")

    print("\n=== per-contrast, from each contrast's OWN paired spread ===")
    print(f"  (pinned floor 0.00155 -> MDE {PINNED_MDE_5:.5f} at 5 seeds; the entry threshold only)")
    for a, b, fam in CONTRASTS:
        paired = sorted(ok[a] & ok[b])
        if len(paired) < 2:
            print(f"\n  {a} - {b}   (family {fam})  NOT YET READABLE: "
                  f"{len(paired)} paired seed(s)")
            continue
        if len(paired) < len(SEEDS):
            print(f"\n  [dropped {len(SEEDS) - len(paired)} seed(s) from this contrast]")
        d = [arms[a][s].final - arms[b][s].final for s in paired]
        n = len(d)
        mean, sd = st.mean(d), st.stdev(d) if n > 1 else float("nan")
        se = sd / n ** 0.5
        tc = t_critical(n - 1, 0.05)
        mde = tc * sd / n ** 0.5
        t = mean / se if se else float("inf")
        won = sum(1 for x in d if (x < 0) == (mean < 0))
        print(f"\n  {a} - {b}   (family {fam})  n={n}")
        print(f"    mean        {mean:+.5f}")
        print(f"    paired sd   {sd:.5f}   (se {se:.5f})")
        print(f"    t           {t:+.2f}")
        print(f"    OWN MDE     {mde:.5f}   <- what this contrast can resolve")
        print(f"    pinned MDE  {PINNED_MDE_5:.5f}   ratio own/pinned {mde / PINNED_MDE_5:.2f}x")
        print(f"    |mean|/MDE  {abs(mean) / mde:.1f}x    seeds agreeing with the sign: {won}/{n}")
        print(f"    seeds       {paired}")
        print(f"    per-seed    {['%+.5f' % x for x in d]}")


if __name__ == "__main__":
    main()
