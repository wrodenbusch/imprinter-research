"""Re-read every arm of a finished campaign against its own baseline, from disk. No GPU.

Why this exists. A campaign's `scored/` directory holds whatever contrasts its researcher chose to
score, which is usually a handful out of dozens -- round 6 scored one of thirty-nine. The runs are
all still there, so the rest of the family can be read at any time, and reading the WHOLE family at
once is what makes a control ladder legible: nine shuffled arms that all sit at zero say something
no single scored contrast does.

Two things it is careful about:

* **It only compares arms that share the baseline's allocation.** Round 6 ran two `seq`-only arms
  at rotary base 40 and base 10000, and its search and confirmation used different ones. Pairing an
  arm against the wrong baseline manufactures a difference out of the base, which is how the same
  period-7 arm came to have two "discordant" measurements.
* **It reads each run at its own best validation milestone**, which is what the harness scores at,
  and reports the paired sd per contrast -- not a single campaign-wide floor. Spread is
  arm-dependent, so the paired sd of THIS contrast is what decides whether it resolved.

Usage:
    python tools/reread_contrasts.py /mnt/ai/imprinter/runs/dna-r6
    python tools/reread_contrasts.py /mnt/ai/imprinter/runs/dna-r6 --base 40
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics


def best_val(path: str) -> tuple[float, int] | None:
    """(minimum val_nats_tok, the run's LAST step).

    The last step is returned so unfinished runs can be dropped. An in-flight run's minimum is
    taken over fewer milestones, so it is biased HIGH, and nothing about the log says so.
    """
    bv, last = None, 0
    with open(path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("step") is not None:
                last = max(last, int(r["step"]))
            v = r.get("val_nats_tok")
            if v is not None and (bv is None or v < bv):
                bv = float(v)
    return None if bv is None else (bv, last)


def seed_losses(root: str, tid: str) -> dict[str, float]:
    """Best validation loss per seed, for the FINISHED runs of one arm.

    A run short of its peers is dropped rather than averaged in: its minimum is over fewer
    milestones and biased high. Peer-relative because a flat measurement directory has no spec
    to read ``max_iters`` from.
    """
    d = os.path.join(root, "runs", tid)
    raw = {}
    if os.path.isdir(d):
        for s in sorted(os.listdir(d)):
            log = os.path.join(d, s, "train.jsonl")
            if os.path.isfile(log):
                v = best_val(log)
                if v is not None:
                    raw[s] = v
    if not raw:
        return {}
    target = max(last for _, last in raw.values())
    return {s: bv for s, (bv, last) in raw.items() if last >= target}


def arm_shape(root: str, tid: str) -> tuple[float | None, list[str], str]:
    """(the first coordinate's rotary base, the coordinate names, the FRAME).

    The frame is everything a contrast must hold fixed -- corpus, geometry, schedule, task,
    backbone -- serialised, so two arms with different frames can never be paired. Without it
    this tool paired two arms of round 12 that differ by corpus and reported a 2.6-nat
    "coordinate effect" with t = -5228. A coordinate does not buy two and a half nats; a
    different corpus does. `check_arm` compares exactly these fields for the same reason.
    """
    d = json.load(open(os.path.join(root, "specs", f"{tid}.json")))
    coords = d.get("coordinates") or []
    base = coords[0]["allocation"].get("base") if coords else None
    frame = json.dumps({k: v for k, v in d.items()
                        if k not in ("coordinates", "name", "notes")},
                       sort_keys=True, default=str)
    return base, [c.get("name") for c in coords], frame


def group(shape: tuple[float | None, list[str], str]) -> tuple:
    """The key an arm can be paired within: its rotary base and its frame together."""
    base, _names, frame = shape
    return (base, frame)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--base", type=float, default=None,
                   help="only report groups whose rotary base is this")
    a = p.parse_args(argv)

    specs = os.path.join(a.root, "specs")
    if not os.path.isdir(specs):
        print(f"{a.root}: no specs/ -- not a campaign run root")
        return 2
    tids = [f[:-5] for f in sorted(os.listdir(specs)) if f.endswith(".json")]
    shapes = {t: arm_shape(a.root, t) for t in tids}

    # One group per (rotary base, frame). A campaign legitimately holds several: round 12's
    # confirmation ran two corpora side by side, each with its own baseline, and reporting only
    # one of them hides half the round. Everything within a group is comparable; nothing across
    # groups is.
    groups: dict[tuple, list[str]] = {}
    for t in tids:
        groups.setdefault(group(shapes[t]), []).append(t)

    print(f"\n{os.path.basename(a.root.rstrip('/'))}: {len(tids)} arms in {len(groups)} "
          f"comparable group(s)")
    any_shown = False
    for gi, (key, members) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1])), 1):
        base = key[0]
        if a.base is not None and base != a.base:
            continue
        bls = [t for t in members if len(shapes[t][1]) == 1]
        treat = [t for t in members if len(shapes[t][1]) > 1]
        print(f"\n  group {gi}: rotary base {base}, {len(treat)} treatment arm(s), "
              f"{len(bls)} baseline-only arm(s)")
        if not bls:
            print("    no baseline-only arm in this group -- nothing to pair against")
            continue
        bt = max(bls, key=lambda t: len(seed_losses(a.root, t)))
        blv = seed_losses(a.root, bt)
        if len(blv) < 3:
            print(f"    baseline {bt} has only {len(blv)} seeds")
            continue
        sd = statistics.stdev(blv.values())
        print(f"    baseline {bt}: {statistics.mean(blv.values()):.5f} nats, {len(blv)} seeds, "
              f"seed sd {sd:.5f}, floor (sd*sqrt2) {sd * math.sqrt(2):.5f}")

        # Two baseline-only arms in ONE group is the direct paired floor this project has never
        # measured: same spec, same seeds, two independent runs. Report it when it exists -- it
        # needs no sqrt(2) assumption at all.
        for other in bls:
            if other == bt:
                continue
            ov = seed_losses(a.root, other)
            shared = [s for s in blv if s in ov]
            if len(shared) >= 3:
                d = [ov[s] - blv[s] for s in shared]
                print(f"    DIRECT paired floor from baseline-vs-baseline ({other}): "
                      f"sd {statistics.stdev(d):.5f} over {len(shared)} seeds, "
                      f"mean {statistics.mean(d):+.5f}")

        rows = []
        for t in treat:
            arm = seed_losses(a.root, t)
            shared = [s for s in blv if s in arm]
            if len(shared) < 3:
                continue
            d = [arm[s] - blv[s] for s in shared]
            m, psd = statistics.mean(d), statistics.stdev(d)
            rows.append((m, "+".join(shapes[t][1][1:]), psd,
                         m / (psd / math.sqrt(len(d))), len(d)))
        if not rows:
            print("    no treatment arm has three shared seeds")
            continue
        any_shown = True
        print(f"\n    {'arm':34s} {'delta':>9s} {'paired sd':>10s} {'t':>7s}  n")
        for m, nm, psd, t, n in sorted(rows):
            print(f"    {nm:34s} {m:+9.5f} {psd:10.5f} {t:+7.2f}  {n}")
    return 0 if any_shown else 1


if __name__ == "__main__":
    raise SystemExit(main())
