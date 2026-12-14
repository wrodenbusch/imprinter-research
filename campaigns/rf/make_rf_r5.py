"""RF round 5: across an antenna array, is the steering phase better delivered as a rotation or
added in, as the UWB paper did (arXiv:2507.03523 added antenna position and time difference)?

Pack rf/ula8 (make_array_pack.py): 8-element half-wavelength array, one plane wave per record from
theta in [-60, 60] degrees, tokens time-major with the element fastest, SNR 0-20 dB.

Arms (round 3's design moved from time to space):
  steer_rot        one rotary plane (period 64) over `array_turn`, the accumulated steering
                   phase: attention between elements m and m' rotated by (m - m') pi sin(theta)
  steer_rot_wrong  the same ramp at another record's angle (twin)
  steer_add        the additive route: an element-position table plus an angle table -- the
                   same information as steer_rot, added rather than rotated
  steer_add_wrong  element table plus ANOTHER record's angle (twin of the angle half)
  elem_emb         the element table alone (antenna position, no angle)
Writes specs, campaigns rf-r5 (seeds 10-19, validation) and rf-r5-confirm (20-29, test split).
"""
import copy, dataclasses, hashlib, json, os, sys
from imprinter.spec import (Coordinate, Corpus, EmbedAllocation, ExtractorRef, Geometry,
                            InferenceMode, InferenceRule, Kind, Provenance, RotaryAllocation,
                            Schedule, Site, Spec, _to_jsonable)
from imprinter.share import data_files

PACK = "/mnt/ai/imprinter/packs/rf/ula8"
meta = json.load(open(f"{PACK}/meta.json"))
M, P = meta["signal"]["M"], meta["signal"]["steer_period"]
CORPUS = Corpus("rf_ula8", PACK, PACK, meta["render"], meta["block_size"], meta["vocab_size"],
                meta["eot"], format="imprinter.formats.fields:fields_pack")
CORPUS = dataclasses.replace(CORPUS, files=data_files(CORPUS))
GEOM = Geometry(8, 4, 384)
SRC = InferenceRule(InferenceMode.FROM_SOURCE)
SCHED = Schedule(records_per_step=48, token_budget=16384, max_iters=2500, learning_rate=8e-4,
                 min_lr=8e-5, warmup_iters=100, lr_decay_iters=2500, eval_interval=100,
                 eval_records=5000, weight_decay=0.1, grad_clip=1.0, betas=(0.9, 0.95),
                 lr_smoked=True, compile=False, micro_batch=48, eval_test_records=0,
                 keep_checkpoints="best")                          # rounds 1-4's, unchanged
_TW = "campaigns/rf-r3/components/twins.py"                        # round 3's twin reader
TWIN_FN = ("file:components/twins.py:other_record_field#sha256="
           + hashlib.sha256(open(_TW, "rb").read()).hexdigest())


def src(fld, of=None):
    if of is None:
        return ExtractorRef("field", params={"name": fld, "shift": 1})
    return ExtractorRef("other_record_field", params={"name": fld, "of": of, "shift": 1}, fn=TWIN_FN)


def seq():
    return Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes=16, spectrum="geometric", base=10000.0,
                                       presence=False, learned=False),
                      Provenance.DECLARED, SRC, width=1,
                      why="the position encoding a standard transformer has")


def steer_rot(name, fld, control):
    return Coordinate(name, src(fld, "steer_rot" if control else None), Kind.CYCLIC, Site.ROTARY,
                      RotaryAllocation(planes=1, spectrum="period", period=P, presence=False,
                                       learned=False),
                      Provenance.CONTROL if control else Provenance.DECLARED, SRC, width=1,
                      range=int(P),
                      why=("the steering ramp at ANOTHER record's angle: same geometry, wrong "
                           "physics" if control else
                           "accumulated steering phase on one plane: attention between elements "
                           "m and m' rotated by exactly the plane wave's phase difference"))


def elem_emb():
    return Coordinate("elem_emb", src("elem"), Kind.CYCLIC, Site.EMBED,
                      EmbedAllocation(rows=M, bins=M, lo=0.0, hi=float(M), init="zeros"),
                      Provenance.DECLARED, SRC, width=1, range=M - 1,
                      why="antenna position as a table (the UWB paper's additive coordinate)")


def angle_emb(name, fld, control):
    return Coordinate(name, src(fld, "angle_emb" if control else None), Kind.METRIC, Site.EMBED,
                      EmbedAllocation(rows=25, bins=25, lo=-60.0, hi=65.0, init="zeros"),
                      Provenance.CONTROL if control else Provenance.DECLARED, SRC, width=1,
                      range=120,
                      why=("angle_emb with another record's angle: the capacity twin" if control
                           else "arrival angle as a per-record table, 5-degree rows: with "
                                "elem_emb, the steering information delivered additively"))


ARMS = {
    "seq": (seq(),),
    "steer_rot": (seq(), steer_rot("steer_rot", "array_turn", False)),
    "steer_rot_wrong": (seq(), steer_rot("steer_rot_wrong", "array_turn_wrong", True)),
    "steer_add": (seq(), elem_emb(), angle_emb("angle_emb", "angle_q", False)),
    "steer_add_wrong": (seq(), elem_emb(), angle_emb("angle_emb_wrong", "angle_q_wrong", True)),
    "elem_emb": (seq(), elem_emb()),
}
out = "campaigns/rf-r5/specs"
os.makedirs(out, exist_ok=True)
specs = {}
for name, coords in ARMS.items():
    s = Spec(CORPUS, GEOM, SCHED, coords, task="read", name=f"rf_r5_{name}")
    fs = s.validate()
    bad = [f.code for f in fs if f.level == "error"]
    warn = [f.code for f in fs if f.level == "warn"]
    open(f"{out}/{name}.json", "w").write(s.to_json() + "\n")
    specs[name] = s
    print(f"  {name:16s} {s.arm_id()}  " + ("ERRORS " + str(bad) if bad else "ok")
          + (f"  warn {warn}" if warn else ""))

template = json.load(open("campaigns/rf-r1/campaign.json"))
for camp, seeds in (("rf-r5", list(range(10, 20))), ("rf-r5-confirm", list(range(20, 30)))):
    d = copy.deepcopy(template)
    d.update(name=camp, root=f"/mnt/ai/imprinter/runs/{camp}", seeds_available=seeds,
             component_root="../rf-r3", corpus=json.loads(json.dumps(_to_jsonable(CORPUS))),
             budget_gpu_hours=40.0, hours_per_run=0.3,
             notes=("RF ROUND 5 SEARCH, validation only. Antenna array: steering phase as a "
                    "rotation (steer_rot) vs added as element + angle tables (steer_add, the UWB "
                    "paper's route), each against an other-record twin. Floor 0.0013 is round 1's."
                    if camp == "rf-r5" else
                    "RF ROUND 5 CONFIRMATION: fresh seeds 20-29, test split."))
    if camp == "rf-r5-confirm":
        d["schedule"]["eval_test_records"] = 10000
    os.makedirs(f"campaigns/{camp}", exist_ok=True)
    json.dump(d, open(f"campaigns/{camp}/campaign.json", "w"), indent=1, sort_keys=True)
    open(f"campaigns/{camp}/campaign.json", "a").write("\n")

from imprinter.campaign import Campaign
c = Campaign.load("campaigns/rf-r5/campaign.json")
print(f"  rf-r5: problems {c.problems() or '[]'}")
for name, s in specs.items():
    bad = c.check_arm(s)
    print(f"     {name:16s} {'OK' if not bad else bad}")
