"""RF phase-route test: the SAME per-sample phase, rotated vs added; and a derotated reference.

The full-resolution rounds compared a rotary plane over the accumulated phase with a table of the
per-record RATE. Here the additive arm gets the identical per-token quantity the rotary arm reads
(`cfo_turn` / `array_turn`, float in [0, 64)) as a 256-bin embedding table (1.4 degrees per row),
which can represent sin/cos of the phase and anything finer. Each against an other-record twin.

  rf-phase-cfo   (cfo8):      seq, cfo_rot, phase_emb, phase_emb_wrong
  rf-phase-array (ula8):      seq, steer_rot, phase_emb, phase_emb_wrong
  rf-derot       (cfo8derot): seq, cfo_rot -- cfo8 with the KNOWN offset removed before
                 quantising (make_rf_pack.py --derotate, same draws), a reference for "correct the
                 signal first"; its losses are a different token stream, compared by seed only.
Confirmation standard: fresh seeds 50-59 (same seeds as rf-fullres-*), test split.
"""
import copy, dataclasses, json, os, sys
from imprinter.spec import (Coordinate, EmbedAllocation, Kind, Provenance, Site, Spec,
                            _to_jsonable)
from imprinter.share import data_files

def header(path, pack=None):
    src = open(path).read().split("CROWS =" if "r3" in path else "ARMS = {")[0]
    if pack:
        src = src.replace('PACK = "/mnt/ai/imprinter/packs/rf/cfo8"', f'PACK = "{pack}"')
        src = src.replace('Corpus("rf_cfo8"', 'Corpus("rf_' + os.path.basename(pack) + '"')
    g = {}
    exec(src, g)
    return g

r3 = header("campaigns/rf/make_rf_r3.py")
r5 = header("campaigns/rf/make_rf_r5.py")
rd = header("campaigns/rf/make_rf_r3.py", "/mnt/ai/imprinter/packs/rf/cfo8derot")
assert rd["CORPUS"].name == "rf_cfo8derot", rd["CORPUS"]

def phase_emb(mod, name, field, control):
    return Coordinate(name, mod["src"](field, "phase_emb" if control else None), Kind.METRIC,
                      Site.EMBED, EmbedAllocation(rows=256, bins=256, lo=0.0, hi=64.0,
                                                  init="zeros"),
                      Provenance.CONTROL if control else Provenance.DECLARED, mod["SRC"],
                      width=1, range=64,
                      why=("phase_emb with another record's phase ramp: the capacity twin"
                           if control else
                           "the same per-sample accumulated phase the rotary arm reads, ADDED as "
                           "a 256-bin table: same information, additive route"))

CAMPS = {
    "rf-phase-cfo": (r3, {
        "seq": (r3["seq"](),),
        "cfo_rot": (r3["seq"](), r3["cfo_rot"]("cfo_rot", "cfo_turn", False)),
        "phase_emb": (r3["seq"](), phase_emb(r3, "phase_emb", "cfo_turn", False)),
        "phase_emb_wrong": (r3["seq"](), phase_emb(r3, "phase_emb_wrong", "cfo_turn_wrong", True)),
    }),
    "rf-phase-array": (r5, {
        "seq": (r5["seq"](),),
        "steer_rot": (r5["seq"](), r5["steer_rot"]("steer_rot", "array_turn", False)),
        "phase_emb": (r5["seq"](), phase_emb(r5, "phase_emb", "array_turn", False)),
        "phase_emb_wrong": (r5["seq"](), phase_emb(r5, "phase_emb_wrong", "array_turn_wrong", True)),
    }),
    "rf-derot": (rd, {
        "seq": (rd["seq"](),),
        "cfo_rot": (rd["seq"](), rd["cfo_rot"]("cfo_rot", "cfo_turn", False)),
    }),
}
template = json.load(open("campaigns/rf-r1/campaign.json"))
for camp, (mod, arms) in CAMPS.items():
    out = f"campaigns/{camp}/specs"
    os.makedirs(out, exist_ok=True)
    sched = dataclasses.replace(mod["SCHED"], eval_test_records=10000)
    specs = {}
    for name, coords in arms.items():
        s = Spec(mod["CORPUS"], mod["GEOM"], sched, coords, task="read",
                 name=f"{camp.replace('-', '_')}_{name}")
        bad = [f.code for f in s.validate() if f.level == "error"]
        open(f"{out}/{name}.json", "w").write(s.to_json() + "\n")
        specs[name] = s
        print(f"  {camp} {name:16s} {s.arm_id()}  " + ("ERRORS " + str(bad) if bad else "ok"))
    d = copy.deepcopy(template)
    d.update(name=camp, root=f"/mnt/ai/imprinter/runs/{camp}", seeds_available=list(range(50, 60)),
             component_root="../rf-r3", corpus=json.loads(json.dumps(_to_jsonable(mod["CORPUS"]))),
             budget_gpu_hours=40.0, hours_per_run=0.3,
             notes="RF PHASE-ROUTE TEST at the confirmation standard: seeds 50-59, test split. "
                   "Design: campaigns/rf/make_rf_phase.py.")
    d["schedule"]["eval_test_records"] = 10000
    json.dump(d, open(f"campaigns/{camp}/campaign.json", "w"), indent=1, sort_keys=True)
    open(f"campaigns/{camp}/campaign.json", "a").write("\n")
    from imprinter.campaign import Campaign
    c = Campaign.load(f"campaigns/{camp}/campaign.json")
    print(f"  {camp}: problems {c.problems() or '[]'}")
    for name, s in specs.items():
        bad = c.check_arm(s)
        print(f"     {name:16s} {'OK' if not bad else bad}")
