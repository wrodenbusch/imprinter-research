"""RF round 3: a coordinate that is literally a rotation (campaigns/rf/ROUNDS.md).

A carrier frequency offset rotates the received constellation by 2*pi*cfo per sample. The pack's
`cfo_turn` field is that accumulated phase (period 64), so ONE rotary plane over it rotates every
query/key pair by exactly the physical rotation between the two samples. Its twin is the same
ramp at another record's offset. Against it: the offset as an absolute per-record table, and SNR
(an address with no relational form) as a table, each with an other-record twin.
"""
import copy, dataclasses, json, os, sys
from imprinter.spec import (Coordinate, Corpus, EmbedAllocation, ExtractorRef, Geometry,
                            InferenceMode, InferenceRule, Kind, Provenance, RotaryAllocation,
                            Schedule, Site, Spec, _to_jsonable)
from imprinter.share import data_files

PACK = "/mnt/ai/imprinter/packs/rf/cfo8"
meta = json.load(open(f"{PACK}/meta.json"))
P = meta["signal"]["cfo_period"]
CMAX = int(round(meta["generator"]["args"]["cfo_max"] * 1e4))         # cfo_q in [-CMAX, CMAX]
SLO, SHI = meta["generator"]["args"]["snr"]
CORPUS = Corpus("rf_cfo8", PACK, PACK, meta["render"], meta["block_size"], meta["vocab_size"],
                meta["eot"], format="imprinter.formats.fields:fields_pack")
CORPUS = dataclasses.replace(CORPUS, files=data_files(CORPUS))
GEOM = Geometry(8, 4, 384)
SCHED = Schedule(records_per_step=48, token_budget=16384, max_iters=2500, learning_rate=8e-4,
                 min_lr=8e-5, warmup_iters=100, lr_decay_iters=2500, eval_interval=100,
                 eval_records=5000, weight_decay=0.1, grad_clip=1.0, betas=(0.9, 0.95),
                 lr_smoked=True, compile=False, micro_batch=48, eval_test_records=0,
                 keep_checkpoints="best")
SRC = InferenceRule(InferenceMode.FROM_SOURCE)
import hashlib
_TW = "campaigns/rf-r3/components/twins.py"
TWIN_FN = ("file:components/twins.py:other_record_field#sha256="
           + hashlib.sha256(open(_TW, "rb").read()).hexdigest())


def src(field, of=None):
    """The core `field` reader, or -- for a twin -- the campaign component that declares `of`."""
    if of is None:
        return ExtractorRef("field", params={"name": field, "shift": 1})
    return ExtractorRef("other_record_field", params={"name": field, "of": of, "shift": 1},
                        fn=TWIN_FN)


def seq():
    return Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes=16, spectrum="geometric", base=10000.0,
                                       presence=False, learned=False),
                      Provenance.DECLARED, SRC, width=1,
                      why="the position encoding a standard transformer has")


def cfo_rot(name, field, control):
    return Coordinate(name, src(field, "cfo_rot" if control else None),
                      Kind.CYCLIC, Site.ROTARY,
                      RotaryAllocation(planes=1, spectrum="period", period=P, presence=False,
                                       learned=False),
                      Provenance.CONTROL if control else Provenance.DECLARED, SRC, width=1,
                      range=int(P),
                      why=("the same ramp at ANOTHER record's offset: identical geometry and "
                           "marginals, wrong physics" if control else
                           "the carrier offset's accumulated phase on one plane: attention between "
                           "samples m and n is rotated by exactly 2*pi*cfo*(m-n), the physical "
                           "rotation of the constellation between them"))


def table(name, field, lo, hi, rows, control, why):
    return Coordinate(name, src(field, name.replace("_wrong", "") if control else None),
                      Kind.METRIC, Site.EMBED,
                      EmbedAllocation(rows=rows, bins=rows, lo=float(lo), hi=float(hi),
                                      init="zeros"),
                      Provenance.CONTROL if control else Provenance.DECLARED, SRC, width=1,
                      range=int(hi - lo), why=why)


CROWS = 2 * CMAX // 10 + 1                                   # 10e-4 cycles/sample per row
SROWS = SHI - SLO + 1                                        # one row per dB
ARMS = {
    "seq": (seq(),),
    "cfo_rot": (seq(), cfo_rot("cfo_rot", "cfo_turn", False)),
    "cfo_rot_wrong": (seq(), cfo_rot("cfo_rot_wrong", "cfo_turn_wrong", True)),
    "cfo_emb": (seq(), table("cfo_emb", "cfo_q", -CMAX, CMAX + 1, CROWS, False,
                             "the offset as an ABSOLUTE per-record value in a table: same "
                             "information as cfo_rot, delivered as an address")),
    "cfo_emb_wrong": (seq(), table("cfo_emb_wrong", "cfo_q_wrong", -CMAX, CMAX + 1, CROWS, True,
                                   "cfo_emb with another record's offset: the capacity twin")),
    "snr_emb": (seq(), table("snr_emb", "snr_q", SLO, SHI + 1, SROWS, False,
                             "SNR as a table: an absolute address with no relational form")),
    "snr_emb_wrong": (seq(), table("snr_emb_wrong", "snr_q_wrong", SLO, SHI + 1, SROWS, True,
                                   "snr_emb with another record's SNR: the capacity twin")),
}
out = "campaigns/rf-r3/specs"
os.makedirs(out, exist_ok=True)
specs = {}
for name, coords in ARMS.items():
    s = Spec(CORPUS, GEOM, SCHED, coords, task="read", name=f"rf_r3_{name}")
    bad = [f.code for f in s.validate() if f.level == "error"]
    open(f"{out}/{name}.json", "w").write(s.to_json() + "\n")
    specs[name] = s
    print(f"  {name:14s} {s.arm_id()}  " + ("ERRORS " + str(bad) if bad else "ok"))

template = json.load(open("campaigns/rf-r1/campaign.json"))
for camp, seeds in (("rf-r3", list(range(10, 20))), ("rf-r3-confirm", list(range(20, 30)))):
    d = copy.deepcopy(template)
    d.update(name=camp, root=f"/mnt/ai/imprinter/runs/{camp}", seeds_available=seeds,
             component_root="../rf-r3",
             corpus=json.loads(json.dumps(_to_jsonable(CORPUS))),
             notes=("RF ROUND 3 SEARCH, validation only. Design: campaigns/rf/ROUNDS.md. Carrier "
                    "offset as a physical rotation (cfo_rot) vs as an absolute table (cfo_emb), "
                    "each against an other-record twin; SNR as a table, with its twin."
                    if camp == "rf-r3" else
                    "RF ROUND 3 CONFIRMATION: fresh seeds 20-29, test split."))
    if camp == "rf-r3-confirm":
        d["schedule"]["eval_test_records"] = 10000
    os.makedirs(f"campaigns/{camp}", exist_ok=True)
    json.dump(d, open(f"campaigns/{camp}/campaign.json", "w"), indent=1, sort_keys=True)
    open(f"campaigns/{camp}/campaign.json", "a").write("\n")

from imprinter.campaign import Campaign
c = Campaign.load("campaigns/rf-r3/campaign.json")
print(f"  rf-r3: problems {c.problems() or '[]'}")
for name, s in specs.items():
    bad = c.check_arm(s)
    print(f"     {name:14s} {'OK' if not bad else bad}")
