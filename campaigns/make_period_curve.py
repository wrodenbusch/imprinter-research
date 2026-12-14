"""The period-specificity curve on DNA: is 3 special to the data, or merely short?

Round 6 is the project's one advance prediction of its route rule, and inspecting its confirmed
arm changes what that claim says. `codon_rot`'s extractor is **`seq`** -- the token index -- on one
rotary plane at period 3. There is no biological quantity in it: the arm is a POSITION plane at
period 3, and its own `why` field says "frame-invariant by construction", which is the admission.

So the honest question is not "does codon phase help" but **which short period helps, and is 3
special**. Three outcomes, each a different claim:

* a sharp peak at 3 -- the data's three-base periodicity is real and one plane finds it;
* peaks at 3, 6 and 12 -- harmonics, so the mechanism is a clock at any multiple of the period;
* a smooth decline with k -- any short plane helps, which is round 7's finding generalised, and
  would retire the "codon phase" reading of round 6 altogether.

Round 12 already showed period 7 does nothing on language modelling while 3 helps, so a smooth
decline is the least likely. But the curve across k has never been measured, and these three
readings are not otherwise distinguishable.

Floor and schedule are MEASURED (2026-10-30), from five seeds of the baseline on this corpus:

    baseline, read at each seed's best milestone   1.28538 nats
    seed sd                                        0.00021
    paired sd  (= FLOOR)                           0.00030
    resolution at 5 seeds                          0.00034
    best milestone                                 4,500-5,500 of 6,000

6,000 steps, not round 6's 2,500. At 2,500 the model is still descending -- the best milestone is
the last one in all 299 historical runs -- and the floor there is 0.00062, twice as loose. A longer
schedule buys convergence AND precision, because seeds disagree more while still falling. A
10,000-step probe turns over at ~5,250, so 6,000 brackets the optimum without overfitting into it.
"""
import dataclasses
import json
import os

from imprinter.spec import Spec

NAME = "dna-period-curve"
FLOOR = 0.00030
BASELINE = 1.28538
MAX_ITERS = 6000
TEST_RECORDS = 12500


def campaign(name: str, *, confirm: bool) -> dict:
    base = Spec.from_json(open(f"campaigns/{NAME}/specs/base.json").read())
    # MAX_ITERS and lr_decay_iters are applied HERE as well as in the arm specs. The first version
    # of this file defined MAX_ITERS = 6000 and never used it, so every spec and both campaigns
    # carried base.json's 2,500 while the brief claimed 6,000 -- the identical failure that killed
    # round 10, one round later, on the same day the rule against it was written. The floor
    # (0.00030) was measured at 6,000; at 2,500 it is 0.00062, so a researcher following the brief
    # would have gated against a threshold twice too tight.
    sched = dataclasses.replace(base.schedule, max_iters=MAX_ITERS, lr_decay_iters=MAX_ITERS,
                                eval_test_records=TEST_RECORDS if confirm else 0)
    assert sched.max_iters == MAX_ITERS and sched.lr_decay_iters == MAX_ITERS
    return {
        "name": name,
        "root": f"/mnt/ai/imprinter/runs/{name}",
        "component_root": f"../{NAME}",
        "corpus": json.loads(json.dumps(dataclasses.asdict(base.corpus), default=str)),
        "geometry": dataclasses.asdict(base.geometry),
        "schedule": dataclasses.asdict(sched),
        # Pooled over five baseline seeds on this corpus, not "declared". A typed floor is not a
        # measurement, and the one typed 0.01 in this project was 2x optimistic on robot data.
        "floors": {"pooled:dna_coding": FLOOR},
        "seeds_available": [5, 6, 7, 8, 9] if confirm else [0, 1, 2, 3, 4],
        "budget_gpu_hours": 12.0 if confirm else 24.0,
        "hours_per_run": 0.2,
        "hours_by_site": {},
        "device": "cuda",
        "adopt_schedule": bool(confirm),
        "single_family": bool(confirm),
        "agent_readable": True,
        "ledger_chained": True,
        "data_source": "private",
        "data_licence": {"spdx": "unknown", "redistributable": False,
                         "attribution": "coding DNA excerpts, as used by rounds 6, 7 and 12"},
        "allowed_backbones": ["imprinter.model:gpt"],
        "allowed_statistics": ["imprinter.stats.paired:paired_t"],
        "leak_canary": {},
        "notes": (f"PERIOD CURVE. Baseline {BASELINE:.5f} nats, floor {FLOOR} (paired sd, pooled "
                  f"over five baseline seeds). Read effects at the best validation milestone. "
                  f"Round 6's confirmed arm is period 3 and its extractor is the token index, so "
                  f"this round asks whether 3 is special or merely short. 12 arms exist; propose "
                  f"your own families over them. One run per card -- never two."),
    }


def main() -> int:
    for cname, conf in ((NAME, False), (f"{NAME}-confirm", True)):
        d = f"campaigns/{cname}"
        os.makedirs(d, exist_ok=True)
        json.dump(campaign(cname, confirm=conf), open(f"{d}/campaign.json", "w"),
                  indent=1, sort_keys=True)
        print(f"  wrote {d}/campaign.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
