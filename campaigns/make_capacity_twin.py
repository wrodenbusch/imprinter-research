"""Does a coordinate table buy anything by itself? The chorale leg.

The project has carried a GUESS since round 6: "a small zero-init table or a fixed rotary plane
hands the model cheap capacity in a useful place, which on these corpora is worth something by
itself." It has never been measured on its own, and it matters because it sets the *unit* every
confirmed gain should be expressed in. If a 16-row table is worth 0.004 nats empty, then a 0.040
result from a 16-row beat table is a 10x result, not an infinite one.

**DNA already answered it one way and that answer does not transfer.** Re-reading round 6 off disk
on 2026-10-30 showed all nine of its shuffled controls null -- between -0.00033 and +0.00023
against floors of 0.00056 to 0.00074 -- at both the rotary and the embedding route. So on DNA
language modelling an emptied table or plane buys nothing measurable. But that is the corpus with
the project's SMALLEST effect (0.2%) and its largest training set. Chorales are the opposite: a
tiny corpus, the project's second-largest effect (about 4%), and an effect only about 3x its own
floor. Cheap capacity is exactly the alternative explanation that a data-starved 14M model makes
plausible, and chorales are where it has never been checked.

**The control the design calls for has never been run anywhere.** `shuffled_field` keeps the real
coordinate's alphabet and its marginal distribution and permutes the mapping -- the right control
for "do the VALUES carry information", the wrong one for "does the TABLE buy anything", because a
permutation of a periodic quantity stays correlated with the record's periodicity. `constant` is
one live row, so its capacity is not matched. The new `random_value` extractor is the missing rung:
a draw from `range(rows)` independent of content, same table width, nothing in it.

Measured inputs, all from runs already on disk -- stage -1 needs no new GPU time here:

    baseline (chorale-r5-routes arm ed135944cc71278f, 5 seeds, 1,200 steps)   0.57287 nats
    seed sd                                                                   0.00513
    FLOOR for this arm (sd * sqrt 2)                                          0.00725
    median floor across 88 arms of that campaign                              0.01056
    median across 158 arms in four chorale campaigns                          0.0100
    best validation milestone                                                 step 400 of 1,200

1,200 steps, which is already the re-pinned chorale schedule: the median best milestone across
1,640 chorale runs is 25% of the schedule and 1,638 of them overfit afterwards, so the best
milestone here is step 400 and is NOT the last -- the convergence precondition for a truncated
read holds. See docs/RESULTS.md, "Schedules, measured".
"""
import copy
import dataclasses
import json
import os

from imprinter.spec import Spec

NAME = "capacity-twin-chorale"
#: This arm's own paired spread, not the campaign median. The median (0.01056) is the entry
#: threshold for a NEW arm whose spread is unknown; the baseline's own is what a contrast against
#: the baseline actually sits in. Both are reported in the brief and the looser one gates.
FLOOR = 0.01056
BASELINE = 0.57287
MAX_ITERS = 1200
TEST_RECORDS = 4096
#: Three seeds for the random-content table, because one draw of random content is one sample of
#: a distribution over tables. Different seeds are different tables, and the question is about
#: tables in general -- so the arms differ in seed and the brief says to read them together.
RAND_SEEDS = (1729, 2027, 90125)


def campaign(name: str, *, confirm: bool) -> dict:
    base = Spec.from_json(open(f"campaigns/{NAME}/specs/base.json").read())
    # Applied HERE as well as in the arm specs, and asserted. Two rounds in a row were pinned at
    # a schedule their brief did not claim because a MAX_ITERS constant was defined and never
    # used; the gate caught both, which is not a reason to rely on the gate.
    sched = dataclasses.replace(base.schedule, max_iters=MAX_ITERS, lr_decay_iters=MAX_ITERS,
                                eval_test_records=TEST_RECORDS if confirm else 0)
    assert sched.max_iters == MAX_ITERS and sched.lr_decay_iters == MAX_ITERS
    assert (sched.eval_test_records > 0) == confirm, "a confirmation must read the test split"
    return {
        "name": name,
        "root": f"/mnt/ai/imprinter/runs/{name}",
        "component_root": f"../{NAME}",
        "corpus": json.loads(json.dumps(dataclasses.asdict(base.corpus), default=str)),
        "geometry": dataclasses.asdict(base.geometry),
        "schedule": dataclasses.asdict(sched),
        "floors": {"pooled:jsb16": FLOOR},
        "seeds_available": [5, 6, 7, 8, 9] if confirm else [0, 1, 2, 3, 4],
        "budget_gpu_hours": 6.0 if confirm else 12.0,
        "hours_per_run": 0.1,
        "hours_by_site": {},
        "device": "cuda",
        "adopt_schedule": bool(confirm),
        "single_family": bool(confirm),
        "agent_readable": True,
        "ledger_chained": True,
        "data_source": "public",
        "data_licence": {"spdx": "unknown", "redistributable": False,
                         "attribution": "JSB chorales, as used by chorale rounds 3, 4 and 5"},
        "allowed_backbones": ["imprinter.model:gpt"],
        "allowed_statistics": ["imprinter.stats.paired:paired_t"],
        "leak_canary": {},
        "notes": (f"CAPACITY TWIN. Baseline {BASELINE:.5f} nats; floor {FLOOR} is the median "
                  f"paired spread over 88 arms of chorale-r5-routes at this schedule, and this "
                  f"baseline arm's own is 0.00725 -- the looser one gates. The question is what "
                  f"an EMPTY 16-row table is worth, so beat_rand (random content, three table "
                  f"draws) is the arm that matters and beat_emb is the yardstick. One run per "
                  f"card -- never two."),
    }


def coords(base_spec: dict) -> dict:
    """Every arm's coordinate list, built off the baseline's `seq` and the confirmed `beat_emb`."""
    seq = base_spec["coordinates"][0]
    beat = {
        "acknowledge": [], "inject": None, "width": 1, "range": 15, "kind": "cyclic",
        "site": "embed", "provenance": "declared", "name": "beat_emb",
        "allocation": {"_type": "EmbedAllocation", "bins": 16, "decay": False, "factored": False,
                       "hi": 16.0, "init": "zeros", "lo": 0.0, "rows": 16,
                       "share_table_with": None},
        "at_inference": {"estimator": None, "estimator_accuracy": None, "mode": "from_source",
                         "parser": None, "withhold_frac": 0.0},
        "extract": {"fn": None, "name": "field", "params": {"name": "beat", "shift": 1},
                    "version": 1},
        "why": "absolute sixteenth-note position in the bar -- the confirmed chorale coordinate, "
               "byte-identical in its allocation to chorale-r5-routes' beat_emb arm",
    }

    def rung(name, extract, why, provenance="control"):
        c = copy.deepcopy(beat)
        c.update(name=name, extract=extract, why=why, provenance=provenance)
        return c

    out = {"base": [seq], "beat_emb": [seq, beat]}

    # The new rung: same 16 rows, content independent of the music. Three table draws, because
    # one random table is one sample and the claim is about tables.
    for s in RAND_SEEDS:
        out[f"beat_rand_s{s}"] = [seq, rung(
            f"beat_rand_s{s}",
            {"fn": None, "name": "random_value", "params": {"rows": 16, "seed": s,
                                                            "per": "token"}, "version": 1},
            f"THE ARM THIS ROUND IS FOR: the same 16-row zero-init table keyed to a draw from "
            f"range(16) that does not depend on the music at all (table draw {s}). If this "
            f"matches beat_emb, the confirmed chorale result is capacity. If it is null while "
            f"beat_emb is not, the result is the beat.")]

    # The two existing rungs, re-run at this schedule so all four sit in one paired family.
    out["beat_shuf"] = [seq, rung(
        "beat_shuf",
        {"fn": None, "name": "shuffled_field",
         "params": {"name": "beat", "of": "beat_emb", "seed": 1729, "shift": 1}, "version": 1},
        "the alphabet and the marginal distribution of beat, with the mapping permuted. Answers "
        "'do the values carry information', NOT 'does the table buy anything' -- a permutation of "
        "a periodic quantity stays correlated with the record's periodicity.")]
    out["beat_const"] = [seq, rung(
        "beat_const",
        {"fn": None, "name": "constant", "params": {"value": 0}, "version": 1},
        "the floor of the control ladder: the table's shape with one live row. Bounds from below "
        "what the machinery itself costs or buys, with no capacity match at all.")]
    return out


def main() -> int:
    d = f"campaigns/{NAME}"
    os.makedirs(f"{d}/specs", exist_ok=True)
    if not os.path.exists(f"{d}/specs/base.json"):
        print(f"  MISSING {d}/specs/base.json -- copy chorale-r5-routes' baseline arm "
              f"(ed135944cc71278f) there first, then rerun")
        return 1
    base_spec = json.load(open(f"{d}/specs/base.json"))
    for arm, cs in coords(base_spec).items():
        spec = copy.deepcopy(base_spec)
        spec["coordinates"] = cs
        spec["name"] = f"jsb_ct_{arm}"
        spec["schedule"] = dict(spec["schedule"], max_iters=MAX_ITERS,
                                lr_decay_iters=MAX_ITERS)
        s = Spec.from_json(json.dumps(spec))          # validates, and refuses a bad allocation
        open(f"{d}/specs/{arm}.json", "w").write(s.to_json())
        print(f"  wrote {d}/specs/{arm}.json")
    for cname, conf in ((NAME, False), (f"{NAME}-confirm", True)):
        os.makedirs(f"campaigns/{cname}", exist_ok=True)
        json.dump(campaign(cname, confirm=conf),
                  open(f"campaigns/{cname}/campaign.json", "w"), indent=1, sort_keys=True)
        print(f"  wrote campaigns/{cname}/campaign.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
