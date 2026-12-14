"""Is round 6's effect a converged result or a learning-speed effect? The clean test.

`dna-period-curve` family 1 found something that bears on a published result. Reading every
milestone of its 18 runs:

    arm      step 1500      2500      4500      6000
    p3        -0.00224  -0.00244  -0.00157  -0.00172
    p3_5      -0.00140  -0.00116  -0.00024  +0.00060

At step 2,500 it reproduces round 6 almost exactly (p3 -0.00244 against the published -0.00247).
By 6,000, p3 retains about 70% and **p3_5 retains none of it and reverses sign**. So round 6's
headline looks like an overestimate rather than the lower bound its successor's brief claimed, and
round 6's second finding -- period 3.5 -- looks like a transient read as a result.

**But that evidence compares READING POINTS, not SCHEDULES, and the researcher who found it said
so.** Step 2,500 of a 6,000-step cosine decay is not a 2,500-step run: the learning rate there is
still mid-decay, around 4.9e-4, where a true 2,500-step run has annealed to its 8e-5 floor. A
model mid-decay and a model at the end of decay are different models. `check_arm` correctly refuses
to let an arm fake another schedule, so the researcher could not run this itself and did not try.

This round is the clean version: **the same three arms, at 2,500 steps with their own full decay**,
compared against the 6,000-step results the running round is already producing at five seeds.

WHY IT IS CHEAP AND READY. Both floors are already measured, each at its own anneal, which is the
thing that usually costs a day:

    2,500 steps   floor 0.00059   from round 6's own baseline, 5 seeds, 2500/2500
    6,000 steps   floor 0.00030   from dna-floor-6k, 5 seeds, 6000/6000

So only the 2,500 leg is new: 3 arms x 5 seeds = 15 runs, about 1.2 GPU-hours. The 6,000 leg is
`dna-period-curve`'s own family 2, which is adding seeds 3-4 as this is written.

THE ONE THING TO SAY HONESTLY WHEN REPORTING IT. Geometry, corpus AND schedule are fixed per
campaign (`imprinter/campaign.py:254-257`), so the across-schedule comparison is between two
campaigns and carries **no q-value**. Within each schedule the paired contrast is a hypothesis
test; the difference between them is two hypothesis tests and a subtraction. Pre-register the
criterion before looking, because there is no statistic here that will do it afterwards.

AND THE PRECONDITION THAT FAILS ON PURPOSE. Round 6's baseline reaches its best validation loss at
step 2,500 -- its LAST milestone -- which is the condition `COMMON.md` refuses to read an arm
against, and the reason 6,000 was measured in the first place. That failure is not a defect of this
round: reading a non-converged model is precisely what round 6 did, and the question is what that
costs. State it as a known property of the 2,500 leg rather than discovering it later.
"""
import dataclasses
import json
import os

from imprinter.spec import Spec

NAME = "dna-period-schedule"
SRC = "campaigns/dna-period-curve/specs"
ARMS = ("base", "p3", "p3_5")
#: (label, max_iters, floor, provenance of that floor)
LEGS = (("s2500", 2500, 0.00059,
         "round 6's own baseline, 5 seeds at 2500/2500 (tools/measure_floor.py on dna-r6)"),)
TEST_RECORDS = 12500


def main() -> int:
    os.makedirs(f"campaigns/{NAME}/specs", exist_ok=True)
    for label, max_iters, floor, prov in LEGS:
        for arm in ARMS:
            d = json.loads(open(f"{SRC}/{arm}.json").read())
            # The schedule is set HERE and asserted. Two rounds in a row were pinned to a
            # schedule their brief did not claim because a constant was defined and never
            # applied; and a third inherited a decay horizon it never ran. Both fields, always.
            d["schedule"] = dict(d["schedule"], max_iters=max_iters, lr_decay_iters=max_iters,
                                 eval_interval=100, eval_test_records=0)
            assert d["schedule"]["max_iters"] == d["schedule"]["lr_decay_iters"] == max_iters
            d["name"] = f"dna_sched_{label}_{arm}"
            spec = Spec.from_json(json.dumps(d))        # validates
            open(f"campaigns/{NAME}/specs/{label}_{arm}.json", "w").write(spec.to_json())
        print(f"  wrote {len(ARMS)} specs for {label} at {max_iters}/{max_iters}")

        base = Spec.from_json(open(f"campaigns/{NAME}/specs/{label}_base.json").read())
        for confirm in (False, True):
            sched = dataclasses.replace(base.schedule,
                                        eval_test_records=TEST_RECORDS if confirm else 0)
            assert (sched.eval_test_records > 0) == confirm
            name = f"{NAME}-{label}" + ("-confirm" if confirm else "")
            c = {
                "name": name,
                "root": f"/mnt/ai/imprinter/runs/{name}",
                "component_root": f"../{NAME}",
                "corpus": json.loads(json.dumps(dataclasses.asdict(base.corpus), default=str)),
                "geometry": dataclasses.asdict(base.geometry),
                "schedule": dataclasses.asdict(sched),
                "floors": {"pooled:dna_coding": floor},
                "seeds_available": [5, 6, 7, 8, 9] if confirm else [0, 1, 2, 3, 4],
                "budget_gpu_hours": 1.5 if confirm else 3.0,
                "hours_per_run": 0.08,
                "hours_by_site": {},
                "device": "cuda",
                "adopt_schedule": bool(confirm),
                "single_family": bool(confirm),
                "agent_readable": True,
                "ledger_chained": True,
                "data_source": "private",
                "data_licence": {"spdx": "CC-BY-4.0", "redistributable": True,
                                 "attribution": "Genomic Benchmarks v1 (Gresova et al.), "
                                                "Zenodo 16605299, CC BY 4.0"},
                "allowed_backbones": ["imprinter.model:gpt"],
                "allowed_statistics": ["imprinter.stats.paired:paired_t"],
                "leak_canary": {},
                "notes": (
                    f"SCHEDULE LEG {label}: {max_iters} steps with its OWN full decay, which is "
                    f"what makes this a schedule comparison rather than a reading-point one. "
                    f"Floor {floor} measured at THIS anneal -- {prov}. Compare against "
                    f"dna-period-curve's 6,000-step results (floor 0.00030) ACROSS campaigns, "
                    f"which carries no q-value: pre-register the criterion. Known and accepted: "
                    f"the baseline's best milestone at 2,500 steps IS its last, the condition "
                    f"COMMON.md refuses to read an arm against -- reading a non-converged model "
                    f"is exactly what round 6 did and what this round prices. One run per card."),
            }
            d2 = f"campaigns/{name}"
            os.makedirs(d2, exist_ok=True)
            json.dump(c, open(f"{d2}/campaign.json", "w"), indent=1, sort_keys=True)
            print(f"    wrote {d2}/campaign.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
