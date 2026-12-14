"""RF round 2: does round 1's absolute-timing gain survive an ESTIMATED coordinate?

See campaigns/rf/ROUNDS.md. Round 1 gave the model the TRUE symbol phase (n - tau) mod 8 and
gained 43 millinats. A receiver never has tau; it estimates it. The pack `rf/sym8est` (SNR 0-20 dB,
wider than round 1's 5-20) carries both the true phase and `sym_phase_est`, a causal Oerder-Meyr
estimate from past samples only (make_rf_pack.estimate_phase_causal): exact on 42% of held-out
samples overall, ~78% late in clean records, ~26% at 0-4 dB, and off by one when wrong.

Arms: seq; the true phase (round 1's arm, re-run on this pack); the estimated phase, trained and
evaluated on the estimate; its within-record shuffle; and the relative plane p8_rot, which needs
no estimation at all -- the free alternative an estimated coordinate has to beat.

Writes specs, campaigns rf-r2 (seeds 10-19, validation) and rf-r2-confirm (20-29, test split).
"""
import copy, dataclasses, json, os, sys
import numpy as np
from imprinter.spec import (Coordinate, Corpus, EmbedAllocation, ExtractorRef, Geometry,
                            InferenceMode, InferenceRule, Kind, Provenance, RotaryAllocation,
                            Schedule, Site, Spec, _to_jsonable)
from imprinter.share import data_files

PACK = "/mnt/ai/imprinter/packs/rf/sym8est"
meta = json.load(open(f"{PACK}/meta.json"))
SPS = meta["signal"]["sps"]
CORPUS = Corpus("rf_sym8est", PACK, PACK, meta["render"], meta["block_size"], meta["vocab_size"],
                meta["eot"], format="imprinter.formats.fields:fields_pack")
CORPUS = dataclasses.replace(CORPUS, files=data_files(CORPUS))
GEOM = Geometry(8, 4, 384)
SRC = InferenceRule(InferenceMode.FROM_SOURCE)

# The estimator's held-out accuracy, measured here rather than typed in: exact agreement with the
# true phase on the validation and test records, where the estimate exists (not at sample 0).
_held = slice(meta["n_train"] * meta["block_size"], None)
_t = np.load(f"{PACK}/sym_phase.npy", mmap_mode="r")[_held]
_e = np.load(f"{PACK}/sym_phase_est.npy", mmap_mode="r")[_held]
ACC = round(float((_e[_e >= 0] == _t[_e >= 0]).mean()), 4)
EST = InferenceRule(InferenceMode.ESTIMATED, estimator="oerder_meyr_causal", estimator_accuracy=ACC)

SCHED = Schedule(records_per_step=48, token_budget=16384, max_iters=2500, learning_rate=8e-4,
                 min_lr=8e-5, warmup_iters=100, lr_decay_iters=2500, eval_interval=100,
                 eval_records=5000, weight_decay=0.1, grad_clip=1.0, betas=(0.9, 0.95),
                 lr_smoked=True, compile=False, micro_batch=48, eval_test_records=0,
                 keep_checkpoints="best")                          # round 1's, unchanged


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


def table(name, fld, prov, rule, of=None, why=""):
    ex = (ExtractorRef("shuffled_field", params={"name": fld, "of": of, "seed": 0, "shift": 1})
          if of else ExtractorRef("field", params={"name": fld, "shift": 1}))
    return Coordinate(name, ex, Kind.CYCLIC, Site.EMBED,
                      EmbedAllocation(rows=SPS, bins=SPS, lo=0.0, hi=float(SPS), init="zeros"),
                      prov, rule, width=1, range=SPS - 1, why=why)


ARMS = {
    "seq": (seq(),),
    "phase_true": (seq(), table("phase_true", "sym_phase", Provenance.DECLARED, SRC,
                                why="round 1's phase_emb: the TRUE (n - tau) mod 8")),
    "phase_est": (seq(), table("phase_est", "sym_phase_est", Provenance.ESTIMATED, EST,
                               why="the symbol phase a receiver would estimate from the past "
                                   "samples (causal Oerder-Meyr), in training and evaluation")),
    "phase_est_shuf": (seq(), table("phase_est_shuf", "sym_phase_est", Provenance.CONTROL, SRC,
                                    of="phase_est",
                                    why="phase_est permuted within each record: the capacity twin")),
    "p8_rot": (seq(), rot("p8_rot", SPS, "relative symbol phase on the index: free, no estimate")),
}
out = "campaigns/rf-r2/specs"
os.makedirs(out, exist_ok=True)
specs = {}
for name, coords in ARMS.items():
    s = Spec(CORPUS, GEOM, SCHED, coords, task="read", name=f"rf_r2_{name}")
    fs = s.validate()
    bad = [f.code for f in fs if f.level == "error"]
    warn = [f.code for f in fs if f.level == "warn"]
    open(f"{out}/{name}.json", "w").write(s.to_json() + "\n")
    specs[name] = s
    print(f"  {name:15s} {s.arm_id()}  " + ("ERRORS " + str(bad) if bad else "ok")
          + (f"  warn {warn}" if warn else ""))
print(f"  estimator held-out accuracy {ACC}")

template = json.load(open("campaigns/rf-r1/campaign.json"))
for camp, seeds in (("rf-r2", list(range(10, 20))), ("rf-r2-confirm", list(range(20, 30)))):
    d = copy.deepcopy(template)
    d.update(name=camp, root=f"/mnt/ai/imprinter/runs/{camp}", seeds_available=seeds,
             corpus=json.loads(json.dumps(_to_jsonable(CORPUS))),
             notes=("RF ROUND 2 SEARCH, validation only. Design: campaigns/rf/ROUNDS.md. Round 1's "
                    "true symbol phase vs a causal Oerder-Meyr ESTIMATE of it (held-out accuracy "
                    f"{ACC}), the estimate's within-record shuffle, and the free relative plane. "
                    "SNR 0-20 dB. Floor 0.0013 is round 1's measured paired sd on the 5-20 dB pack."
                    if camp == "rf-r2" else
                    "RF ROUND 2 CONFIRMATION: fresh seeds 20-29, test split."))
    if camp == "rf-r2-confirm":
        d["schedule"]["eval_test_records"] = 10000
    os.makedirs(f"campaigns/{camp}", exist_ok=True)
    json.dump(d, open(f"campaigns/{camp}/campaign.json", "w"), indent=1, sort_keys=True)
    open(f"campaigns/{camp}/campaign.json", "a").write("\n")

from imprinter.campaign import Campaign
c = Campaign.load("campaigns/rf-r2/campaign.json")
print(f"  rf-r2: problems {c.problems() or '[]'}")
for name, s in specs.items():
    bad = c.check_arm(s)
    print(f"     {name:15s} {'OK' if not bad else bad}")
