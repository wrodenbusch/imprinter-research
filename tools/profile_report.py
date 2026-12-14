"""Where a campaign's time goes, from the files it already writes (read-only).

    IMPRINTER_CACHE=/mnt/ai/imprinter/cache .venv/bin/python tools/profile_report.py \
        CAMPAIGN.json [CAMPAIGN.json ...] [--gpu-samples /mnt/ai/imprinter/profile/gpu_samples.csv]

For each campaign, three tables:
  1. families: when each was proposed, its own runs' first start and last end, how long it took,
     and the gap since the previous family's runs ended (the agent thinking and the CPU build of
     the next family's coordinates);
  2. arms: per arm, mean wall time per run, mean milliseconds per step, the best-validation
     step, and the share of each run trained past that step (time the score never uses);
  3. cards: for each card the campaign used, the hours its jobs occupied it over the window from
     the first job's start to the last job's end, and (with --gpu-samples) its mean utilisation
     while busy.
Nothing here trains, scores or writes; it is a view of the logs."""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import statistics as st
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def hm(t: float | None) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%m-%d %H:%M") if t else "-"


def run_stats(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    val = [r for r in rows if "val_nats_tok" in r]
    steps = [r["dt_ms"] for r in rows if "dt_ms" in r and "loss" in r]
    if not val:
        return None
    best = min(((r["val_nats_tok"], r["step"]) for r in val if r["step"] > 0), default=(None, None))[1]
    last = val[-1]["step"]
    return {"last": last, "best": best, "elapsed": val[-1].get("elapsed_s"),
            "step_ms": st.median(steps) if steps else None,
            "past_best": (1 - best / last) if best and last else None}


def report(cpath: str, samples: dict) -> str:
    from imprinter.agent.api import Harness, _job_name
    from imprinter.campaign import Campaign
    c = Campaign.load(cpath)
    h = Harness(c)
    sp = os.path.join(c.root, "jobs.json.state.json")
    state = json.load(open(sp)) if os.path.exists(sp) else {}
    out = [f"## {c.name}", "", f"root `{c.root}`, budget {c.budget_gpu_hours} GPU-hours", ""]
    first: dict = {}
    for e in h.ledger.entries(c.name):
        first.setdefault((e.family_id, e.status), e.created)
    fams = sorted({(t, f, s) for (f, s), t in first.items() if s in ("accepted", "refused")})
    out += ["### Families", "", "| family | status | proposed | own runs | first start | last end "
            "| wall h | gap before (min) |", "|---|---|---|---|---|---|---|---|"]
    prev_end = None
    jobs_seen = set()
    for t, fid, s in fams:
        if s == "refused":
            out.append(f"| {fid} | refused | {hm(t)} | - | - | - | - | - |")
            continue
        fam, _ = h._load(fid)
        names = [_job_name(spc.arm_id(), sd) for spc in fam.arms.values() for sd in fam.seeds]
        own = [n for n in names if n not in jobs_seen and n in state]
        jobs_seen.update(names)
        starts = [state[n]["started"] for n in own if "started" in state[n]]
        ends = [state[n]["ended"] for n in own if "ended" in state[n]]
        a, b = (min(starts) if starts else None), (max(ends) if ends else None)
        gap = f"{(t - prev_end) / 60:.0f}" if prev_end and t > prev_end else "-"
        wall = f"{(b - a) / 3600:.2f}" if a and b else "-"
        status = h.ledger.latest(c.name)[fid].status
        out.append(f"| {fid} | {status} | {hm(t)} | {len(own)} | {hm(a)} | {hm(b)} | {wall} | {gap} |")
        prev_end = b or prev_end
    out += ["", "### Arms", "", "| arm | runs | wall h per run | ms per step | best-val steps "
            "| share past best |", "|---|---|---|---|---|---|"]
    by_arm = collections.defaultdict(list)
    for d in sorted(os.listdir(os.path.join(c.root, "runs"))) if os.path.isdir(os.path.join(c.root, "runs")) else []:
        for s in sorted(os.listdir(os.path.join(c.root, "runs", d))):
            r = run_stats(os.path.join(c.root, "runs", d, s, "train.jsonl"))
            if r and r["last"] >= c.schedule.max_iters:
                by_arm[d].append(r)
    for arm, rs in by_arm.items():
        el = [r["elapsed"] for r in rs if r["elapsed"]]
        ms = [r["step_ms"] for r in rs if r["step_ms"]]
        pb = [r["past_best"] for r in rs if r["past_best"] is not None]
        out.append(f"| {arm} | {len(rs)} | {st.mean(el) / 3600:.2f} | {st.mean(ms):.0f} | "
                   f"{sorted(r['best'] for r in rs)} | {st.mean(pb):.0%} |" if el and ms and pb else
                   f"| {arm} | {len(rs)} | - | - | - | - |")
    allpb = [r["past_best"] for rs in by_arm.values() for r in rs if r["past_best"] is not None]
    if allpb:
        out += ["", f"Across {len(allpb)} finished runs, **{st.mean(allpb):.0%}** of training "
                "steps come after the step validation selects."]
    iv = collections.defaultdict(list)
    for n, j in state.items():
        if "started" in j and "card" in j:
            iv[str(j["card"])].append((j["started"], j.get("ended") or dt.datetime.now().timestamp()))
    if iv:
        lo = min(a for v in iv.values() for a, _ in v)
        hi = max(b for v in iv.values() for _, b in v)
        out += ["", "### Cards", "", f"Window {hm(lo)} to {hm(hi)} ({(hi - lo) / 3600:.1f} h).", "",
                "| card | job-hours | occupied (any job) | mean util while busy |", "|---|---|---|---|"]
        for card, v in sorted(iv.items()):
            jobh = sum(b - a for a, b in v) / 3600
            # the union of the job intervals: hours with at least one job on the card
            union, cur = 0.0, None
            for a, b in sorted(v):
                if cur is None or a > cur[1]:
                    if cur:
                        union += cur[1] - cur[0]
                    cur = [a, b]
                else:
                    cur[1] = max(cur[1], b)
            union += cur[1] - cur[0]
            u = [x for t_, x, n_ in samples.get(card, []) if lo <= t_ <= hi and n_ > 0]
            out.append(f"| {card} | {jobh:.1f} | {union / (hi - lo):.0%} | "
                       f"{(st.mean(u) if u else float('nan')):.0f}% |")
    return "\n".join(out) + "\n"


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("campaigns", nargs="+")
    ap.add_argument("--gpu-samples", default="/mnt/ai/imprinter/profile/gpu_samples.csv")
    a = ap.parse_args()
    samples = collections.defaultdict(list)
    if os.path.exists(a.gpu_samples):
        for line in list(open(a.gpu_samples))[1:]:
            try:
                t, g, u, _m, n = line.strip().split(",")
                samples[g].append((int(t), float(u), int(n)))
            except ValueError:
                continue
    print(f"# Where the time goes ({hm(dt.datetime.now().timestamp())} UTC)\n")
    for cp in a.campaigns:
        print(report(cp, samples))


if __name__ == "__main__":
    main()
