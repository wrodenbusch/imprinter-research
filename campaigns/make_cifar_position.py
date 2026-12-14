"""Does rotary position transfer across resolution because it ROTATES, or because it is DEFINED?

The claim under challenge. RoPE-ViT (Heo et al., ECCV 2024, arXiv 2403.13298, Tables A.3-A.5)
reports that 2-D rotary position survives a change of test resolution where absolute position
collapses: ViT-S trained at 224 scores 80.4 at 224 and **35.4** at 96 with absolute position,
against 80.9 and **55.9** with rotary. Twenty points, and the paper attributes it to the rotation.

**Rotary and absolute differ in two ways at once, and the paper separates neither.** Rotary is
*relative*; and rotary's angle is a *continuous function* of the coordinate, defined at any value.
A learned absolute table has one row per grid cell and is simply undefined off-grid. At a new
resolution the second difference alone could explain the collapse -- and the standard remedy in
practice is to *interpolate* position embeddings, which the paper's baseline may not do.

So hold the information constant -- row and column -- and vary only the delivery, including a
delivery that is absolute but continuous:

    none        no position coordinate at all        ViT's own Table 8 control
    abs_grid    learned 32-row tables on row, col    the paper's APE
    abs_norm    row, col normalised to 0..255        NOTHING IN THE PAPER: the challenge arm
    rot_axial   row and col on separate planes       the paper's RoPE-Axial

**The prediction that makes it a test.** If the advantage is *rotation*, `rot_axial` beats
`abs_norm` at a shifted resolution. If it is *off-grid definedness*, `abs_norm` recovers most of
`rot_axial`'s advantage and the paper's attribution is wrong. At native resolution all four should
be close except `none`, which is the reproduction check.

LITERATURE CHECKED FIRST (local arXiv, 3.2M abstracts). The mechanistic comparison of APE and RoPE
in ViTs exists -- 2610.13992, a month old -- and works at FIXED resolution, so it does not touch
this; it does confirm that row and column are separately encoded and independently removable in
RoPE, which is why the arms here treat them as two coordinates. LookHere (2405.13985) and ResFormer
(2212.00776) address resolution by changing the architecture rather than isolating the cause. The
closest work on *why* extrapolation fails is in the language-model literature (2212.10356).

MEASURED, this corpus, before any arm was written:

    baseline (seq only, 4,000 steps, 5 seeds, read at the final step)   1.00177 nats
    seed sd                                                            0.00110
    FLOOR                                                              0.00155
    MDE at 5 seeds                                                     0.00193
    order-0 ceiling (ln of the 16-level marginal)                       2.69236
    headroom captured                                                   1.6906 nats

**Headroom-to-floor is 1088 here against DNA's 194** -- 5.6x the best regime this project has
worked in -- and a run is 4.7 minutes. That is the whole reason this round is affordable.

4,000 STEPS IS A BUDGET CHOICE AND EVERY NUMBER FROM IT IS A SCHEDULE-CONDITIONAL LOWER BOUND.
Two probes put the best milestone one grid step from the last at 4,000 and at 12,000, which looked
like "no turnover exists". A gate checked the slopes: over the last 1,000 of 12,000 steps the loss
drops 0.00065 -- noise -- so 12,000 has essentially CONVERGED; over the last 1,000 of 4,000 it
drops 0.0084, about 7.6 seed-sd, so 4,000 is genuinely still descending. So the earlier claim that
convergence is "unachievable at any affordable schedule" was wrong on this project's own data.
Read at the final step per the trajectory-shape rule, and quote every number as a lower bound at
4,000 steps rather than as a property of a converged model.

THE RESOLUTION ARM IS NOT BUILT YET, deliberately. It needs a second pack whose evaluation records
are 16x16, which means two record lengths in one pack, and whether the harness micro-batches that
cleanly is unverified. Four designs today rested on unverified harness assumptions and all four
were wrong. This file builds the native-resolution round, which is the reproduction check and the
`none`-versus-position result; the transfer arm follows once mixed lengths are proven.
"""
import copy
import dataclasses
import json
import os

from imprinter.share import data_files
from imprinter.spec import Spec

NAME = "cifar-position"
PACK = "/mnt/ai/imprinter/packs/cifar32"
MAX_ITERS = 4000
FLOOR = 0.00155
BASELINE = 1.00177
TEST_RECORDS = 2048


def coord(name, site, extract_field, alloc, why, rng=31, kind="ordinal"):
    return {
        "acknowledge": [], "inject": None, "width": 1, "range": rng, "kind": kind,
        "site": site, "provenance": "declared", "name": name, "allocation": alloc,
        "at_inference": {"estimator": None, "estimator_accuracy": None, "mode": "from_source",
                         "parser": None, "withhold_frac": 0.0},
        "extract": {"fn": None, "name": "field",
                    "params": {"name": extract_field, "shift": 0}, "version": 1},
        "why": why,
    }


def embed_table(rows, lo, hi):
    return {"_type": "EmbedAllocation", "bins": rows, "decay": False, "factored": False,
            "hi": float(hi), "init": "zeros", "lo": float(lo), "rows": rows,
            "share_table_with": None}


def rotary_plane(period):
    return {"_type": "RotaryAllocation", "base": 10000.0, "base_step": 0.31622776601683805,
            "decay": False, "harmonics": [], "heads": None, "ladder_ratio": 16.0, "layers": None,
            "learned": False, "offset_on": None, "period": float(period), "planes": 1,
            "presence": False, "spectrum": "period"}


def arms(seq_coord: dict) -> dict:
    """The ladder. Every arm but `none` carries the baseline's own `seq` plane unchanged."""
    out = {}

    # ViT Table 8's control: no position information anywhere. The ONLY arm that removes the
    # baseline's coordinate rather than adding to it, so it sits BELOW the baseline in the ladder.
    out["none"] = []

    out["base"] = [seq_coord]

    # The paper's APE: one learned row per grid cell, undefined off-grid by construction.
    out["abs_grid"] = [seq_coord,
        coord("row_grid", "embed", "row", embed_table(32, 0, 32),
              "the pixel's row as a learned 32-row table -- the paper's APE, and undefined at any "
              "grid size it did not see"),
        coord("col_grid", "embed", "col", embed_table(32, 0, 32),
              "the pixel's column as a learned 32-row table")]

    # THE CHALLENGE ARM: absolute, but continuous. row 8 of 16 and row 16 of 32 both give 128, so
    # this delivery is defined and ALIGNED at any grid size while remaining absolute, not relative.
    out["abs_norm"] = [seq_coord,
        coord("row_norm", "embed", "rown", embed_table(32, 0, 256),
              "the pixel's row normalised to 0..255 and binned to 32 rows. ABSOLUTE like the "
              "paper's APE but DEFINED at any grid size -- row 8 of 16 and row 16 of 32 both give "
              "128. If this recovers the rotary advantage under a resolution change, the paper's "
              "attribution to rotation is wrong and the effect is off-grid definedness",
              rng=255),
        coord("col_norm", "embed", "coln", embed_table(32, 0, 256),
              "the pixel's column, normalised the same way", rng=255)]

    # The paper's RoPE-Axial: row and column on separate rotary planes. Two coordinates rather than
    # one because 2610.13992 shows row and column are separately encoded and independently
    # removable in RoPE -- so this is the paper's mechanism, not a convenience.
    out["rot_axial"] = [seq_coord,
        coord("row_rot", "rotary", "row", rotary_plane(32.0), kind="cyclic",
              why="the pixel's row on one rotary plane turning a full circle every 32 rows -- the "
              "paper's RoPE-Axial. Relative AND continuous, which is the pair of properties this "
              "round separates. kind=cyclic because spectrum='period' REQUIRES it: with "
              "kind='ordinal' the spec raises ERROR PERIOD_NEEDS_CYCLIC and the arm never "
              "builds -- which check_arm cannot see, because it compares only corpus, geometry "
              "and schedule"),
        coord("col_rot", "rotary", "col", rotary_plane(32.0), kind="cyclic",
              why="the pixel's column on its own rotary plane")]
    return out


def main() -> int:
    os.makedirs(f"campaigns/{NAME}/specs", exist_ok=True)
    os.makedirs(f"campaigns/{NAME}/components", exist_ok=True)
    base = json.loads(open("campaigns/dna-period-curve/specs/base.json").read())
    seq_coord = base["coordinates"][0]

    spec_corpus = Spec.from_json(json.dumps(base)).corpus
    corpus = dataclasses.replace(
        spec_corpus, name="cifar32", pack=PACK, structure=PACK, block_size=1024, vocab_size=17,
        eot=16, render="raster-pixels-grayscale",
        format="imprinter.formats.fields:fields_pack", files={})
    corpus = dataclasses.replace(corpus, files=data_files(corpus))
    corpus_json = json.loads(json.dumps(dataclasses.asdict(corpus), default=str))

    for arm, coords in arms(seq_coord).items():
        d = copy.deepcopy(base)
        d["corpus"] = corpus_json
        d["coordinates"] = coords
        d["name"] = f"cifar_{arm}"
        d["schedule"] = dict(base["schedule"], max_iters=MAX_ITERS, lr_decay_iters=MAX_ITERS,
                             eval_interval=100, eval_records=512, eval_test_records=0,
                             records_per_step=8, micro_batch=4, token_budget=8192)
        assert d["schedule"]["max_iters"] == d["schedule"]["lr_decay_iters"] == MAX_ITERS
        s = Spec.from_json(json.dumps(d))
        open(f"campaigns/{NAME}/specs/{arm}.json", "w").write(s.to_json())
        print(f"  wrote specs/{arm}.json  ({len(coords)} coordinate(s))")

    for confirm in (False, True):
        base_spec = Spec.from_json(open(f"campaigns/{NAME}/specs/base.json").read())
        sched = dataclasses.replace(base_spec.schedule,
                                    eval_test_records=TEST_RECORDS if confirm else 0)
        assert (sched.eval_test_records > 0) == confirm
        name = NAME + ("-confirm" if confirm else "")
        c = {
            "name": name, "root": f"/mnt/ai/imprinter/runs/{name}",
            "component_root": f"../{NAME}",
            "corpus": corpus_json, "geometry": dataclasses.asdict(base_spec.geometry),
            "schedule": dataclasses.asdict(sched),
            "floors": {"pooled:cifar32": FLOOR},
            "seeds_available": [5, 6, 7, 8, 9] if confirm else [0, 1, 2, 3, 4],
            "budget_gpu_hours": 2.0 if confirm else 4.0,
            "hours_per_run": 0.08,
            "hours_by_site": {}, "device": "cuda",
            "adopt_schedule": bool(confirm), "single_family": bool(confirm),
            "agent_readable": True, "ledger_chained": True,
            "data_source": "public",
            "data_licence": {"spdx": "unknown", "redistributable": False,
                             "attribution": "CIFAR-10 (Krizhevsky 2009), "
                                            "https://www.cs.toronto.edu/~kriz/cifar.html. No "
                                            "explicit licence; research use. NOT redistributed."},
            "allowed_backbones": ["imprinter.model:gpt"],
            "allowed_statistics": ["imprinter.stats.paired:paired_t"],
            "leak_canary": {},
            "notes": (
                f"CIFAR POSITION. Baseline {BASELINE:.5f} nats, floor {FLOOR} measured from five "
                f"baseline seeds at THIS schedule and read at the FINAL step. **This is a "
                f"DESCENDING corpus**: two probes put the best milestone one grid step from the "
                f"last at 4,000 and at 12,000 steps, so RULES.md's trajectory-shape rule applies "
                f"-- read the final step, and do NOT demand that the best milestone differ from "
                f"the last. 4,000 steps is a BUDGET choice -- the loss still drops 0.0084 over "
                f"its last 1,000 steps, about 7.6 seed-sd, where 12,000 drops 0.00065 and has "
                f"essentially converged -- so every number here is a schedule-conditional LOWER "
                f"BOUND. Headroom 1.69 nats against a 0.00155 "
                f"floor, a ratio of 1088 against DNA's 194. One run per card -- never two."),
        }
        d2 = f"campaigns/{name}"
        os.makedirs(d2, exist_ok=True)
        json.dump(c, open(f"{d2}/campaign.json", "w"), indent=1, sort_keys=True)
        print(f"  wrote {d2}/campaign.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
