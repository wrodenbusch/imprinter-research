"""RF round 1: does one coordinate -- symbol timing -- split into a relative half and an absolute half?

See campaigns/rf/ROUNDS.md. Writes specs, the two campaign.json files (calibration and search) and
their proposals. Run from the repo root with the repo's venv.
"""
import copy, dataclasses, json, os, sys
from imprinter.spec import (Coordinate, Corpus, EmbedAllocation, ExtractorRef, Geometry,
                            InferenceMode, InferenceRule, Kind, Provenance, RotaryAllocation,
                            Schedule, Site, Spec, _to_jsonable)
from imprinter.share import data_files

PACK = "/mnt/ai/imprinter/packs/rf/sym8"
meta = json.load(open(f"{PACK}/meta.json"))
SPS = meta["signal"]["sps"]
CORPUS = Corpus("rf_sym8", PACK, PACK, meta["render"], meta["block_size"], meta["vocab_size"],
                meta["eot"], format="imprinter.formats.fields:fields_pack")
CORPUS = dataclasses.replace(CORPUS, files=data_files(CORPUS))
GEOM = Geometry(8, 4, 384)
SCHED = Schedule(records_per_step=48, token_budget=16384, max_iters=2500, learning_rate=8e-4,
                 min_lr=8e-5, warmup_iters=100, lr_decay_iters=2500, eval_interval=100,
                 eval_records=5000, weight_decay=0.1, grad_clip=1.0, betas=(0.9, 0.95),
                 lr_smoked=True, compile=False, micro_batch=48, eval_test_records=0,
                 keep_checkpoints="best")
SRC = InferenceRule(InferenceMode.FROM_SOURCE)


def seq():
    return Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes=16, spectrum="geometric", base=10000.0,
                                       presence=False, learned=False),
                      Provenance.DECLARED, SRC, width=1,
                      why="the position encoding a standard transformer has")


def rot(name, period, why):
    return Coordinate(name, ExtractorRef("seq"), Kind.CYCLIC, Site.ROTARY,
                      RotaryAllocation(planes=1, spectrum="period", period=float(period),
                                       presence=False, learned=False),
                      Provenance.DECLARED, SRC, width=1, range=int(period), why=why)


def phase_emb(name, shuffled=False):
    ex = (ExtractorRef("shuffled_field", params={"name": "sym_phase", "of": "phase_emb",
                                                  "seed": 0, "shift": 1})
          if shuffled else ExtractorRef("field", params={"name": "sym_phase", "shift": 1}))
    return Coordinate(name, ex, Kind.CYCLIC, Site.EMBED,
                      EmbedAllocation(rows=SPS, bins=SPS, lo=0.0, hi=float(SPS), init="zeros"),
                      Provenance.CONTROL if shuffled else Provenance.DECLARED, SRC, width=1,
                      range=SPS - 1,
                      why=("phase_emb's values permuted within each record: same table, same "
                           "marginals, alignment destroyed -- the capacity twin" if shuffled else
                           f"absolute symbol timing phase, (n - tau) mod {SPS}, as a {SPS}-row "
                           "table: where in its symbol the next sample falls (centre vs "
                           "transition). tau is random per record, so the index cannot supply it"))


ARMS = {
    "seq": (seq(),),
    "p8_rot": (seq(), rot("p8_rot", SPS, f"one plane at the symbol period ({SPS}) on the token "
                          "index: RELATIVE symbol phase only (tau cancels in angle differences)")),
    "p7_rot": (seq(), rot("p7_rot", 7, "matched-cost meaningless period, coprime with 8")),
    "phase_emb": (seq(), phase_emb("phase_emb")),
    "phase_emb_shuf": (seq(), phase_emb("phase_emb_shuf", shuffled=True)),
    "both": (seq(), rot("p8_rot", SPS, "relative half"), phase_emb("phase_emb")),
}
out = "campaigns/rf-r1/specs"
os.makedirs(out, exist_ok=True)
specs = {}
for name, coords in ARMS.items():
    s = Spec(CORPUS, GEOM, SCHED, coords, task="read", name=f"rf_r1_{name}")
    bad = [f.code for f in s.validate() if f.level == "error"]
    open(f"{out}/{name}.json", "w").write(s.to_json() + "\n")
    specs[name] = s
    print(f"  {name:15s} {s.arm_id()}  " + ("ERRORS " + str(bad) if bad else "ok"))

template = json.load(open("campaigns/dna-r6-calib/campaign.json"))
NOTES = {
    "rf-r1-calib": "RF ROUND 1 CALIBRATION. Job: the FLOOR. Five seeds of seq and of p7_rot (a "
                   "meaningless matched-cost period, expected null), so the paired spread is "
                   "measured on this corpus before the search family is registered.",
    "rf-r1": "RF ROUND 1 SEARCH, validation split only. Design: campaigns/rf/ROUNDS.md. One "
             "coordinate, symbol timing, split into its relative half (p8_rot, index-based, tau "
             "cancels) and its absolute half (phase_emb, the true (n - tau) mod 8). Each read "
             "against its own control: p8_rot vs p7_rot, phase_emb vs phase_emb_shuf.",
}
for camp, seeds in (("rf-r1-calib", list(range(5))), ("rf-r1", list(range(10, 20))),
                    ("rf-r1-confirm", list(range(20, 30)))):
    d = copy.deepcopy(template)
    d.update(name=camp, root=f"/mnt/ai/imprinter/runs/{camp}", seeds_available=seeds,
             corpus=json.loads(json.dumps(_to_jsonable(CORPUS))),
             schedule=json.loads(json.dumps(_to_jsonable(SCHED))),
             data_licence=meta["licence"], budget_gpu_hours=40.0 if camp != "rf-r1-calib" else 6.0,
             hours_per_run=0.15,
             notes=NOTES.get(camp, "RF ROUND 1 CONFIRMATION: fresh seeds 20-29, test split."))
    if camp == "rf-r1-confirm":
        d["schedule"]["eval_test_records"] = 10000
    os.makedirs(f"campaigns/{camp}", exist_ok=True)
    json.dump(d, open(f"campaigns/{camp}/campaign.json", "w"), indent=1, sort_keys=True)
    open(f"campaigns/{camp}/campaign.json", "a").write("\n")

from imprinter.campaign import Campaign
for camp in ("rf-r1-calib", "rf-r1"):
    c = Campaign.load(f"campaigns/{camp}/campaign.json")
    print(f"  {camp}: problems {c.problems() or '[]'}")
    for name, s in specs.items():
        bad = c.check_arm(s)
        print(f"     {name:15s} {'OK' if not bad else bad}")
