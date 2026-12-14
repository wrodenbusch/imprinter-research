"""The data-size round: does the codon-phase effect grow as the training set shrinks?

This is the one test of the project's largest open confound. `RESULTS.md` says effect size across
the five domains tracks how much DATA each model has rather than the route or the domain, which
would make most results a data-starvation finding rather than a fact about coordinates. A gate
review killed the model-size version of this round -- raising capacity at fixed data makes a model
MORE over-parameterised, so "the gain holds" is predicted either way -- and the measurement agreed:
27x the parameters moved the chorale loss 0.015 nats while the coordinate moved it 0.041.

So vary the data. Three sizes of the same corpus, identical evaluation set at every size:

    1/1     33,750 training records   (the existing pack)
    1/10     3,375
    1/100      337

**Everything below is read off the probe logs rather than typed.** Two rounds in a row were pinned
to a schedule their brief did not claim because a constant was defined and never applied; the
schedules and baselines here are derived at generation time from
`/mnt/ai/imprinter/runs/dna-subsample-probe/*/train.jsonl`, and the generator refuses if a probe is
missing or still running.

WHAT THE PROBE SETTLED, and it is the round's biggest design risk rather than its schedule. A model
trained on 337 records might have learned so little that no coordinate could help it, in which case
the small end would measure nothing and the round would report a vanishing effect for a trivial
reason. Measured against DNA's order-0 ceiling of ln 4 = 1.38629 nats:

    337 records     1.32575   0.0605 below the ceiling   60% of what the full model finds
    3,375 records   1.30260   0.0837                     83%
    33,750 records  1.28541   0.1008                    100%

(Those are the five-seed baseline means, which supersede the one-seed probe values an earlier
draft of this docstring quoted.)

The small end still captures three fifths of the structure, and its headroom is about 36x the
codon_rot effect -- not 45x, which is the headroom over the FLOOR and a different quantity. It is viable. The baseline spans 0.045 nats across the 100x data range, which is
20x the effect being chased -- so there is real dynamic range for the effect to move in.

The turnover moves enormously with data size, which is why no schedule could have been inherited:
best validation at **step 200** for 337 records, **800** for 3,375, **6,800** for 33,750.

STILL OWED before this can be pinned: five baseline seeds at each size, for three floors. The DNA
floor of 0.00030 was measured at 33,750 records and 6,000 steps and transfers to neither of the
other two sizes -- a 337-record model at 600 steps is a different experiment.
"""
import dataclasses
import json
import math
import os

from imprinter.share import data_files
from imprinter.spec import Spec

NAME = "dna-subsample"
PROBE = "/mnt/ai/imprinter/runs/dna-subsample-probe"
H0 = math.log(4)
#: (label, pack suffix, training records, MEASURED floor, search seeds, confirm seeds).
#:
#: **Seeds are set PER RUNG from its own measured floor**, so every rung can resolve the same
#: effect size. This is the single thing a scale-style round most often gets wrong: a uniform seed
#: count gives the noisiest rung an MDE larger than the effect, and then its null is uninterpretable
#: and there is no budget left to fix it. The period-curve round is pinned at five seeds per
#: campaign and is now at that ceiling with a contrast at the edge of resolution -- a limitation
#: created by the pin, discovered after pinning, and unfixable.
#:
#: Floors measured 2026-10-30, at each rung's own schedule:
#:
#:     t337     0.00317   5.8x the full-size floor   POOLED over 23 runs across two draws
#:     t3375    0.00061   1.2x                        (5 seeds, 1,400-step schedule)
#:     full     0.00052                               (5 seeds, 8,000-step schedule)
#:
#: **The t337 floor was 0.00135 on five seeds and is 0.00317 on twenty-three. A five-seed floor
#: estimate was 2.2x too LOW.** That is not a surprise in hindsight -- an sd from five seeds has a
#: 95% interval of 0.48x to 2.87x -- but it is the difference between a rung that resolves the
#: round's question at 15 seeds and one that does not. The second draw was added to put
#: subsample-draw variance in an error bar; the draws turn out indistinguishable (floors 1.25x
#: apart at 15 seeds each, intervals overlapping), and what it actually bought was an honest
#: floor. The draw DOES move the baseline, by 0.00307 nats -- nearly twice the effect being
#: chased -- but that cancels in a within-draw paired contrast and is therefore harmless.
#:
#: Pooling across the two draws is legitimate precisely because they are indistinguishable: the
#: floor is a property of "337 records at 400 steps", not of which 337.
#:
#: The full rung's floor is 0.00055 and NOT the 0.00030 on record for this corpus -- that one was
#: measured at 6,000 steps and this rung runs at 8,000. A floor does not transfer across
#: schedules, which is a RULE here precisely because two rounds were sunk by assuming it does.
#: Measuring it cost five runs and moved the number by 73%.
#:
#: Target MDE 0.0008, half the 0.00167 effect the full size shows if the effect does NOT grow with
#: scarcity -- the unfavourable case, which is the one that has to be resolvable for a null to mean
#: anything. With the corrected floor the small rungs need **60 seeds**, not 15: at 15 the MDE is
#: 0.00167, exactly the effect, and at 60 it is 0.00078. The saving grace is that a 337-record run
#: takes about a minute, so 60 seeds x 2 arms is 2 GPU-hours per draw -- affordable, and the only
#: reason the rung survives the correction at all.
#: B1, the control the round cannot do without. The data ladder and the READ-POINT ladder are
#: confounded by construction: varying data forces different schedules, which forces different
#: best-milestone locations, which independently changes the effect. Measured at full data,
#: p3 - base is -0.00136 at step 500, -0.00244 at 2,500 and -0.00172 at 6,000 -- a 1.8x swing from
#: the read point alone. The rungs are read at steps 150-200, 580-754 and 4,995-6,327, so the small
#: rungs sit where the effect is naturally LARGEST and the full rung where it is smallest.
#: **Growth would appear with zero data effect.** So run the FULL pack at the SHORT schedules too:
#: if growth shows in the best-milestone ladder but not in these matched-schedule pairs, it is a
#: read-regime effect and not a data effect. Found by gate review; about 1.2 GPU-hours.
#: (label, pack suffix, n_train, floor, search seeds, confirm seeds, max_iters override)
#: Floors measured 2026-10-30, five baseline seeds each at the control's own schedule.
#: Both are TIGHTER than the data rung they match (0.00048 and 0.00047 against t337's
#: 0.00135 and t3375's 0.00061) -- more data gives less seed-to-seed spread at a fixed
#: schedule -- so the matched comparison is limited by the small rung, not the control.
CONTROLS = (("fullat400", "coding", 33750, 0.00048, 60, 60, 400),
            ("fullat1400", "coding", 33750, 0.00047, 8, 8, 1400))

#: A SECOND, DISJOINT 337-record draw (parent records 337-674), same schedule as t337. The t337
#: training set is one draw: seeds vary initialisation and batch order but never WHICH 337 records,
#: so subsample-draw variance appears in no error bar. A "the effect grew tenfold at small data"
#: conclusion would otherwise rest on a single draw of 337 sequences out of 33,750. Raised by gate
#: review as an improvement; taken, because it is the reading that would carry the retraction.
DRAWS = (("t337b", "coding_t337b", 337, 0.00317, 60, 60, 400),)

SIZES = (("full", "coding", 33750, 0.00052, 5, 5),
         ("t3375", "coding_t3375", 3375, 0.00061, 8, 8),
         ("t337", "coding_t337", 337, 0.00317, 60, 60))
TEST_RECORDS = 12500


def probe(label: str) -> tuple[float, int, int]:
    """(best validation loss, the step it fell at, the probe's last step) for one size."""
    p = f"{PROBE}/{label}/train.jsonl"
    if not os.path.isfile(p):
        raise SystemExit(f"no probe for {label}: {p} is missing. Run the probe first -- the "
                         f"schedule cannot be guessed, it moves 34x across these data sizes.")
    pts, last = [], 0
    for line in open(p):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("step") is not None:
            last = max(last, int(r["step"]))
        if r.get("val_nats_tok") is not None and r.get("step") is not None:
            pts.append((int(r["step"]), float(r["val_nats_tok"])))
    if not pts:
        raise SystemExit(f"probe for {label} has no evaluations")
    bs, bv = min(pts, key=lambda x: x[1])
    if last < 8000:
        raise SystemExit(f"the probe for {label} stopped at step {last} of 8000 -- it is still "
                         f"running or it died. A partial probe's minimum is over fewer "
                         f"milestones and biased high; refusing to size a schedule from it.")
    if bs == max(s for s, _ in pts):
        raise SystemExit(f"{label}'s best milestone is its LAST ({bs}), so 8,000 steps is still "
                         f"too short to find its turnover and no schedule here is defensible.")
    return bv, bs, last


#: Where the turnover should sit as a fraction of the schedule. Far enough from the end that the
#: best milestone is not the last -- the condition COMMON.md refuses to read an arm against -- and
#: not so far that the run trains thousands of steps nobody reads.
TURNOVER_AT = 0.65


def schedule_for(best_step: int) -> int:
    """A schedule that puts the measured turnover at ``TURNOVER_AT`` of its length.

    A first version used 3x the turnover, which is wrong in the expensive direction: the
    full-size probe turns over at step 5,200 inside an 8,000-step run -- already comfortable at
    65% -- and tripling it would have trained 10,400 steps past the best model to no purpose.
    This project has measured that 85% of its compute goes on models nobody reads; a generator
    is where that gets decided.

    **The turnover estimate is one seed and it is noisy.** Two probes of the identical full-size
    configuration put it at 5,200 and 6,800 -- a 30% spread. Placing it at 65% leaves the real
    turnover inside the schedule across that whole range, which is the reason for a fraction
    rather than a tight fit.
    """
    return int(math.ceil(best_step / TURNOVER_AT / 200.0) * 200)


def arm_specs(label: str, pack_suffix: str, max_iters: int) -> dict:
    """The two arms of one rung, assembled as raw JSON.

    Raw dicts throughout, deliberately. A first version mixed ``Spec.coordinates`` dataclasses
    with hand-built dicts and serialised them with ``default=lambda o: o.__dict__``, which does
    not produce the ``_type``-tagged allocation form the parser needs -- so every spec failed to
    round-trip. The coordinate definitions already exist as JSON on disk in the period-curve
    round; copying them verbatim is both simpler and the thing that makes ``codon_rot`` here
    byte-identical to round 6's confirmed arm.
    """
    base = json.loads(open("campaigns/dna-period-curve/specs/base.json").read())
    p3 = json.loads(open("campaigns/dna-period-curve/specs/p3.json").read())
    seq_coord = base["coordinates"][0]
    codon = dict(p3["coordinates"][1], name="codon_rot")
    codon["why"] = ("one fixed rotary plane at period 3 -- round 6's confirmed arm, byte-identical "
                    "in allocation, carried unchanged at every data size. It is the only thing "
                    "held constant while the training set moves 100x.")

    pack = f"/mnt/ai/imprinter/packs/dna/{pack_suffix}"
    spec_corpus = Spec.from_json(json.dumps(base)).corpus
    # Name by PACK, never by rung label: the two controls reuse the full pack, so they are
    # dna_coding. A per-label name would give identical bytes a different cache key -- rebuilding
    # the same coordinates -- and would imply the data differs when it does not.
    pack_name = {"coding": "dna_coding", "coding_t3375": "dna_coding_t3375",
                 "coding_t337": "dna_coding_t337",
                 "coding_t337b": "dna_coding_t337b"}[pack_suffix]
    corpus = dataclasses.replace(spec_corpus, pack=pack, structure=pack, name=pack_name)
    corpus = dataclasses.replace(corpus, files=data_files(corpus))
    corpus_json = json.loads(json.dumps(dataclasses.asdict(corpus), default=str))

    out = {}
    for arm, coords in (("base", [seq_coord]), ("codon_rot", [seq_coord, codon])):
        d = dict(base)
        d["coordinates"] = coords
        d["corpus"] = corpus_json
        d["name"] = f"dna_sub_{label}_{arm}"
        # B2: the evaluation grid has to be finer than the valley it is locating. At 400 steps
        # the validation curve moves 0.007 nats between milestones 150 and 200 and 0.035 between
        # 200 and 250 -- a 50-step grid is four times the effect being measured, and the best
        # milestone already lands on 150 in three seeds and 200 in two. A learning-speed
        # coordinate SHIFTS the valley, and a coarse grid converts that shift into a loss
        # difference. 40 milestones per run at every rung. (Found by gate review.)
        d["schedule"] = dict(base["schedule"], max_iters=max_iters, lr_decay_iters=max_iters,
                             eval_interval=max(10, max_iters // 40), eval_test_records=0)
        assert d["schedule"]["max_iters"] == d["schedule"]["lr_decay_iters"] == max_iters
        out[arm] = Spec.from_json(json.dumps(d))     # validates, and refuses a bad allocation
    return out


def campaign(label: str, n_train: int, max_iters: int, baseline: float, floor: float,
             n_search: int, n_conf: int, *, confirm: bool,
             is_control: bool = False) -> dict:
    spec = arm_specs(label, dict([(l, p) for l, p, *_ in SIZES] + [(l, p) for l, p, *_ in CONTROLS]
                              + [(l, p) for l, p, *_ in DRAWS])[label], max_iters)["base"]
    sched = dataclasses.replace(spec.schedule,
                                eval_test_records=TEST_RECORDS if confirm else 0)
    name = f"{NAME}-{label}" + ("-confirm" if confirm else "")
    return {
        "name": name,
        "root": f"/mnt/ai/imprinter/runs/{name}",
        "component_root": f"../{NAME}",
        "corpus": json.loads(json.dumps(dataclasses.asdict(spec.corpus), default=str)),
        "geometry": dataclasses.asdict(spec.geometry),
        "schedule": dataclasses.asdict(sched),
        # NOT measured yet, and said so in the notes rather than quietly inherited.
        "floors": {f"pooled:{spec.corpus.name}": floor},
        "seeds_available": (list(range(100, 100 + n_conf)) if confirm
                            else list(range(n_search))),
        "budget_gpu_hours": 0.0,
        "hours_per_run": 0.0,
        "hours_by_site": {},
        "device": "cuda",
        "adopt_schedule": bool(confirm),
        "single_family": bool(confirm),
        "agent_readable": True,
        "ledger_chained": True,
        "data_source": "private",
        "data_licence": {"spdx": "CC-BY-4.0", "redistributable": True,
                         "attribution": "Genomic Benchmarks v1 (Gresova et al.), Zenodo 16605299, "
                                        "CC BY 4.0, subsampled; evaluation split unchanged"},
        "allowed_backbones": ["imprinter.model:gpt"],
        "allowed_statistics": ["imprinter.stats.paired:paired_t"],
        "leak_canary": {},
        "notes": (
            f"DATA-SIZE ROUND, rung {label}: {n_train} training records. "
            + (f"SECOND DISJOINT DRAW of {n_train} records (parent records 337-674), same "
               f"schedule as t337. Seeds vary initialisation and batch order but never WHICH "
               f"records; this rung is the only thing that puts subsample-draw variance in an "
               f"error bar, and the strong-form reading would otherwise rest on one draw. "
               if label == "t337b" else
               f"MATCHED-SCHEDULE CONTROL: full data run at a SMALL rung's schedule, so the "
               f"read regime matches and only the data differs. Growth that appears in the "
               f"best-milestone ladder but not against this control is a read-regime effect, not "
               f"a data effect -- p3-base at full data swings 1.8x with the read point alone "
               f"(-0.00136 at step 500, -0.00244 at 2,500, -0.00172 at 6,000). This rung's own "
               f"turnover is step 5,200, far beyond its {max_iters}-step schedule, so its best "
               f"milestone WILL be near its last and that is expected. "
               if is_control else
               f"probe baseline {baseline:.5f} nats, schedule {max_iters} steps with the measured "
               f"turnover at about 65% of it. ")
            + f"The evaluation split is "
            f"the SAME 3,750 validation and 12,500 test records at every size, verified "
            f"byte-identical, which is the only reason losses compare across sizes. "
            + (f"FLOOR {floor} MEASURED at this rung's own schedule from five baseline seeds. "
               if floor else
               "FLOOR NOT YET MEASURED -- five baseline seeds at this schedule are owed before "
               "pin-campaign. ")
            + f"eval_interval {sched.eval_interval} gives 40 milestones, fine enough that a "
              f"shift in the valley is not read as a loss difference. One run per card."),
    }


def main() -> int:
    os.makedirs(f"campaigns/{NAME}/specs", exist_ok=True)
    print(f"  order-0 ceiling ln 4 = {H0:.5f} nats\n")
    print(f"  {'rung':10s} {'recs':>7s} {'probe base':>10s} {'schedule':>9s} "
          f"{'below ln4':>10s}")
    rows = {}
    todo = ([(l, p_, n, fl, ns, nc, None) for l, p_, n, fl, ns, nc in SIZES]
            + list(CONTROLS) + list(DRAWS))
    for label, pack_suffix, n_train, floor, n_search, n_conf, mi_override in todo:
        if mi_override is None:
            bv, bs, _ = probe(label)
            mi = schedule_for(bs)
        else:
            # A control reuses the full pack's probe baseline for reporting, but its schedule is
            # SET to match a data rung's rather than derived from a turnover of its own -- the
            # whole point is that the schedule matches and only the data differs.
            bv, bs = probe("t337" if label.startswith("t337") else "full")[0], mi_override
            mi = mi_override
        rows[label] = (n_train, bv, bs, mi, floor, n_search, n_conf)
        tag = ("  (SECOND DRAW, records 337-674)" if label == "t337b"
               else "  (CONTROL, full data at a rung's schedule)" if mi_override else "")
        print(f"  {label:10s} {n_train:7d} {bv:10.5f} {mi:9d} {H0 - bv:10.5f}{tag}")
        for arm, spec in arm_specs(label, pack_suffix, mi).items():
            open(f"campaigns/{NAME}/specs/{label}_{arm}.json", "w").write(spec.to_json())
    print()
    for label, (n_train, bv, bs, mi, floor, n_search, n_conf) in rows.items():
        for conf in (False, True):
            c = campaign(label, n_train, mi, bv, floor, n_search, n_conf, confirm=conf,
                         is_control=label.startswith('fullat'))
            d = f"campaigns/{c['name']}"
            os.makedirs(d, exist_ok=True)
            json.dump(c, open(f"{d}/campaign.json", "w"), indent=1, sort_keys=True)
            print(f"  wrote {d}/campaign.json")
    print("\n  floors MEASURED per rung; seeds set per rung so each resolves the same effect:")
    for label, (n_train, bv, bs, mi, floor, n_search, n_conf) in rows.items():
        import math as _m
        t = {5: 2.776, 8: 2.365, 15: 2.145}.get(n_search, 2.1)
        if floor is None:
            print(f"    {label:10s} floor NOT MEASURED  {n_search:2d} search seeds  "
                  f"-- five baseline seeds at {mi} steps are owed before pinning")
        else:
            print(f"    {label:10s} floor {floor:.5f}  {n_search:2d} search seeds  "
                  f"MDE {t * floor / _m.sqrt(n_search):.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
