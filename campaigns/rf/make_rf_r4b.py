"""RF round 4b: the controls round 4 lacked for its `both` arm (user-approved 2026-12-10).

Round 4's `both` (axial rotary + row/column tables) beat either half by ~43 millinats on 10/10
seeds, but had no capacity twin and carries twice either half's machinery. Arms here, same pack,
schedule and seeds 10-19:
  both            axial rotary on t and f + tables on t and f (round 4's arm, re-run here)
  both_shuf       all four coordinates within-record shuffled: the capacity twin
  axial_gshuf     real axial rotary + shuffled tables: does the rotary half carry the joint gain?
  gshuf_axial     shuffled rotary + real tables: does the table half?

Original round 4 docstring follows.


The image round's question without its flaw: cifar's rot_axial gave each axis ONE plane against
the published axial-RoPE allocation of about half the head per axis. Here each axis gets 16
geometric planes (seq keeps its 16, so the 48 planes per head are all in use).

Pack rf/ofdm8x32 (make_ofdm_pack.py): the received OFDM resource grid, 8 symbols x 32
subcarriers, raster order. Across subcarriers the channel is a sum of rotations (multipath
delays); across symbols each tap rotates at its Doppler. Pilots and guard nulls sit at fixed
absolute grid positions. So both halves have a physical reason to exist: the relative half
(axial rotary on t and f) and the absolute half (a row table and a column table).

Arms: seq; axial (rotary on ofdm_t and ofdm_f); grid_emb (tables on t and f); both; and the two
capacity twins, each axis's values permuted within the record.
Writes specs, campaigns rf-r4b (seeds 10-19, validation) and rf-r4b-confirm (20-29, test split).
"""
import copy, dataclasses, json, os, sys
from imprinter.spec import (Coordinate, Corpus, EmbedAllocation, ExtractorRef, Geometry,
                            InferenceMode, InferenceRule, Kind, Provenance, RotaryAllocation,
                            Schedule, Site, Spec, _to_jsonable)
from imprinter.share import data_files

PACK = "/mnt/ai/imprinter/packs/rf/ofdm8x32"
meta = json.load(open(f"{PACK}/meta.json"))
T, F = meta["signal"]["T"], meta["signal"]["F"]
CORPUS = Corpus("rf_ofdm8x32", PACK, PACK, meta["render"], meta["block_size"], meta["vocab_size"],
                meta["eot"], format="imprinter.formats.fields:fields_pack")
CORPUS = dataclasses.replace(CORPUS, files=data_files(CORPUS))
GEOM = Geometry(8, 4, 384)
SRC = InferenceRule(InferenceMode.FROM_SOURCE)
SCHED = Schedule(records_per_step=48, token_budget=16384, max_iters=2500, learning_rate=8e-4,
                 min_lr=8e-5, warmup_iters=100, lr_decay_iters=2500, eval_interval=100,
                 eval_records=5000, weight_decay=0.1, grad_clip=1.0, betas=(0.9, 0.95),
                 lr_smoked=True, compile=False, micro_batch=48, eval_test_records=0,
                 keep_checkpoints="best")                          # rounds 1-3's, unchanged
AXIS = {"t": ("ofdm_t", T), "f": ("ofdm_f", F)}


def seq():
    return Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes=16, spectrum="geometric", base=10000.0,
                                       presence=False, learned=False),
                      Provenance.DECLARED, SRC, width=1,
                      why="the position encoding a standard transformer has")


def src(fld, of):
    return (ExtractorRef("shuffled_field", params={"name": fld, "of": of, "seed": 0, "shift": 1})
            if of else ExtractorRef("field", params={"name": fld, "shift": 1}))


def rot(ax, shuffled=False):
    fld, n = AXIS[ax]
    name = f"rot_{ax}" + ("_shuf" if shuffled else "")
    return Coordinate(name, src(fld, f"rot_{ax}" if shuffled else None), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes=16, spectrum="geometric", base=100.0,
                                       presence=False, learned=False),
                      Provenance.CONTROL if shuffled else Provenance.DECLARED, SRC, width=1,
                      range=n - 1,
                      why=(f"rot_{ax}'s values permuted within the record: the capacity twin"
                           if shuffled else
                           f"axial rotary on the grid's {'symbol' if ax == 't' else 'subcarrier'} "
                           f"axis, 16 geometric planes: attention rotated by the {ax}-offset"))


def emb(ax, shuffled=False):
    fld, n = AXIS[ax]
    name = f"emb_{ax}" + ("_shuf" if shuffled else "")
    return Coordinate(name, src(fld, f"emb_{ax}" if shuffled else None), Kind.METRIC, Site.EMBED,
                      EmbedAllocation(rows=n, bins=n, lo=0.0, hi=float(n), init="zeros"),
                      Provenance.CONTROL if shuffled else Provenance.DECLARED, SRC, width=1,
                      range=n - 1,
                      why=(f"emb_{ax}'s values permuted within the record: the capacity twin"
                           if shuffled else
                           f"absolute {'row' if ax == 't' else 'column'} as a {n}-row table "
                           "(pilot and guard positions are absolute)"))


ARMS = {
    "both": (seq(), rot("t"), rot("f"), emb("t"), emb("f")),
    "both_shuf": (seq(), rot("t", True), rot("f", True), emb("t", True), emb("f", True)),
    "axial_gshuf": (seq(), rot("t"), rot("f"), emb("t", True), emb("f", True)),
    "gshuf_axial": (seq(), rot("t", True), rot("f", True), emb("t"), emb("f")),
}
out = "campaigns/rf-r4b/specs"
os.makedirs(out, exist_ok=True)
specs = {}
for name, coords in ARMS.items():
    s = Spec(CORPUS, GEOM, SCHED, coords, task="read", name=f"rf_r4b_{name}")
    fs = s.validate()
    bad = [f.code for f in fs if f.level == "error"]
    warn = [f.code for f in fs if f.level == "warn"]
    open(f"{out}/{name}.json", "w").write(s.to_json() + "\n")
    specs[name] = s
    print(f"  {name:14s} {s.arm_id()}  " + ("ERRORS " + str(bad) if bad else "ok")
          + (f"  warn {warn}" if warn else ""))

template = json.load(open("campaigns/rf-r1/campaign.json"))
for camp, seeds in (("rf-r4b", list(range(10, 20))), ("rf-r4b-confirm", list(range(20, 30)))):
    d = copy.deepcopy(template)
    d.update(name=camp, root=f"/mnt/ai/imprinter/runs/{camp}", seeds_available=seeds,
             corpus=json.loads(json.dumps(_to_jsonable(CORPUS))), budget_gpu_hours=40.0,
             hours_per_run=0.3,
             notes=("RF ROUND 4b, validation only. Controls for round 4's both arm: its all-shuffled "
                    "twin and the two half-shuffled mixes. Floor 0.0013 is round 1's measured paired sd (a different corpus)."
                    if camp == "rf-r4b" else
                    "RF ROUND 4b CONFIRMATION: fresh seeds 20-29, test split."))
    if camp == "rf-r4b-confirm":
        d["schedule"]["eval_test_records"] = 10000
    os.makedirs(f"campaigns/{camp}", exist_ok=True)
    json.dump(d, open(f"campaigns/{camp}/campaign.json", "w"), indent=1, sort_keys=True)
    open(f"campaigns/{camp}/campaign.json", "a").write("\n")

from imprinter.campaign import Campaign
c = Campaign.load("campaigns/rf-r4b/campaign.json")
print(f"  rf-r4b: problems {c.problems() or '[]'}")
for name, s in specs.items():
    bad = c.check_arm(s)
    print(f"     {name:14s} {'OK' if not bad else bad}")
