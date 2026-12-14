"""The dna-subsample round's PRIMARY reading, which the harness cannot express.

`Contrast` has no `at_step` field, so the harness scores every family at `at="best_val"` -- each
seed's own best validation milestone. For this round that is not enough. The matched-schedule pairs
(`t337` vs `fullat400`, `t3375` vs `fullat1400`) share a learning-rate schedule but NOT the step
they are read at: `t337`'s best milestone falls at step 150-210, where the learning rate is 6.2e-4
to 7.5e-4, and `fullat400`'s at 390-400, where it is 8e-5. This project's own mechanism claim is
that a relative-phase plane accelerates learning more than it improves the converged model, so the
effect is largest mid-schedule at high learning rate -- exactly where the small rung is read and
exactly where its control is not. Read at their best milestones, read phase alone could produce the
round's headline.

So each pair is also read at a FIXED STEP -- 180 for the 400-step pair, 700 for the 1,400-step pair
-- where both legs share the schedule and the read point and neither can differ by either.

What this script does that the harness does not:

  * reads at a fixed step via `read_arm(at_step=S)` plus `at="final"`, the route the brief names;
  * REFUSES unless every run carries a milestone at exactly S, rather than silently comparing a
    run truncated to step 696 against one truncated to 700 (the `t3375` floor runs are on a 58-step
    grid and were measured at 696; the arms are on a 35-step grid and are not);
  * recomputes the MDE from each contrast's OWN paired spread. The harness reports one MDE for a
    whole family because it derives it from the pinned floor, and the floor is the entry threshold
    only -- on this corpus a five-seed floor came in 2.3x too low once 25 runs existed;
  * verifies every run reached its schedule's `max_iters` before using its number, and drops and
    counts any run short of its peers. A clean exit is not proof a run finished and a readable log
    is not either: an in-flight run's best value is a minimum over fewer milestones, so it is
    biased high and nothing in the log says which runs are short.

Usage:
    python campaigns/dna-subsample/read_fixed_step.py <campaign.json> <family_id> [--at-step S]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from imprinter.agent.api import Harness
from imprinter.campaign import Campaign
from imprinter.stats.family import t_critical
from imprinter.stats.paired import paired_compare, read_arm


def mde(sd: float, n: int, alpha: float = 0.05) -> float:
    """The minimum detectable effect from a contrast's own paired spread."""
    return float("inf") if n < 2 else t_critical(n - 1, alpha) * sd / math.sqrt(n)


def arms_of(campaign_path: str, family_id: str):
    c = Campaign.load(campaign_path)
    h = Harness(c)
    family, _ = h._load(family_id)
    max_iters = next(iter(family.arms.values())).schedule.max_iters
    return h, family, max_iters, {name: {s: h._run_dir(spec.arm_id(), s) for s in family.seeds}
                                  for name, spec in family.arms.items()}


def finished(run_dirs: dict[int, str], max_iters: int) -> tuple[dict[int, str], list[int]]:
    """Keep only runs whose last logged step reached max_iters. Returns (kept, dropped seeds)."""
    kept, dropped = {}, []
    for seed, d in sorted(run_dirs.items()):
        log = os.path.join(d, "train.jsonl")
        last = None
        if os.path.exists(log):
            for line in open(log):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue            # a torn last line on a live run
                if r.get("step") is not None and r.get("val_nats_tok") is not None:
                    last = max(last or 0, int(r["step"]))
        if last == max_iters:
            kept[seed] = d
        else:
            dropped.append(seed)
    return kept, dropped


def report(label: str, A, B, at: str) -> dict:
    r = paired_compare(A, B, a="codon_rot", b="base", metric="val_nats_tok", at=at)
    m = mde(r.sd, r.n)
    print("  %-34s n=%-3d mean=%+0.5f  paired_sd=%0.5f  se=%0.5f  t=%+0.2f  p=%0.2g"
          % (label, r.n, r.mean, r.sd, r.se, r.t, r.p))
    print("  %-34s ci95=[%+0.5f, %+0.5f]  won %d/%d  OWN MDE=%0.5f  %s"
          % ("", r.ci95[0], r.ci95[1], r.won, r.n, m,
             "RESOLVED" if abs(r.mean) > m else "BELOW ITS OWN RESOLUTION"))
    if r.flags:
        print("  %-34s flags=%s" % ("", list(r.flags)))
    return dict(label=label, n=r.n, mean=r.mean, sd=r.sd, se=r.se, t=r.t, p=r.p,
                ci95=list(r.ci95), won=r.won, mde=m, resolved=abs(r.mean) > m, at=at)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign")
    ap.add_argument("family_id")
    ap.add_argument("--at-step", type=int, default=0,
                    help="read every run at this exact milestone; 0 reads the best milestone")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    h, family, max_iters, run_dirs = arms_of(a.campaign, a.family_id)
    print("=== %s  family %s  max_iters %d  seeds %d" % (family.campaign, a.family_id,
                                                         max_iters, len(family.seeds)))
    kept, armruns = {}, {}
    for name, dirs in run_dirs.items():
        k, dropped = finished(dirs, max_iters)
        kept[name] = k
        if dropped:
            print("  %-10s DROPPED %d run(s) short of max_iters %d: seeds %s"
                  % (name, len(dropped), max_iters, dropped))
        print("  %-10s %d/%d runs complete at step %d" % (name, len(k), len(dirs), max_iters))
        armruns[name] = read_arm(k, "val_nats_tok", at_step=a.at_step)

    if a.at_step:
        # Refuse a read where the two arms were truncated to different milestones.
        steps = {name: sorted({r.last_step for r in runs.values()}) for name, runs in armruns.items()}
        allsteps = sorted({s for v in steps.values() for s in v})
        print("  read at milestone(s) %s (requested step %d)" % (allsteps, a.at_step))
        if allsteps != [a.at_step]:
            raise SystemExit("REFUSED: runs carry no milestone at exactly step %d; they truncate "
                             "to %s. Comparing them would compare read points, not arms."
                             % (a.at_step, allsteps))

    rows = []
    if a.at_step:
        rows.append(report("fixed step %d" % a.at_step, armruns["codon_rot"], armruns["base"], "final"))
    else:
        rows.append(report("best milestone", armruns["codon_rot"], armruns["base"], "best"))
        for name, runs in armruns.items():
            bs = [r.curve[min(range(len(r.curve)), key=lambda i: r.curve[i][1])][0]
                  for r in runs.values()]
            print("  %-10s best milestone at steps %d-%d (median %d)"
                  % (name, min(bs), max(bs), int(st.median(bs))))
    if a.json_out:
        json.dump(rows, open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
