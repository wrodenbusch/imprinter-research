"""RF full-resolution route test: rounds 3 and 5 again, with the tables at the SAME resolution as
the rotary input.

Round 3's offset table binned cfo_q (201 integer values, 1e-4 cycles/sample) into 21 rows; round 5's
angle table binned angle_q (121 whole degrees) into 25 five-degree rows. The rotary arms read the
exact value. So "rotation beats the same number as a table" was confounded with resolution. Here
the tables get one row per value the pack can hold, so the two routes carry identical information.

Run directly at the confirmation standard: fresh seeds 50-59, test split, pre-registered predicate.
Arms reuse rounds 3/5's spec builders unchanged; only the table resolution differs.
  rf-fullres-cfo:   cfo_rot, cfo_emb201, cfo_emb201_wrong, cfo_emb (round 3's 21 rows)
  rf-fullres-array: steer_rot, steer_add121, steer_add121_wrong, steer_add (round 5's 25 rows)
"""
import copy, dataclasses, json, os, sys
from imprinter.spec import EmbedAllocation, Spec, _to_jsonable

# Rebuild the coordinates directly (same builders as make_rf_r3.py / make_rf_r5.py).
r3 = {}
exec(open("campaigns/rf/make_rf_r3.py").read().split("CROWS =")[0], r3)
r5 = {}
exec(open("campaigns/rf/make_rf_r5.py").read().split("ARMS = {")[0], r5)

CMAX = r3["CMAX"]
def cfo_table(name, field, rows, control):
    return r3["table"](name, field, -CMAX, CMAX + 1, rows, control,
                       f"the offset as a per-record table, {rows} rows" +
                       (": other-record twin" if control else ""))

def angle_table(name, fld, control):
    """Round 5's angle table at one row per whole degree (angle_q holds -60..60)."""
    c = r5["angle_emb"](name, fld, control)
    return dataclasses.replace(c, allocation=EmbedAllocation(rows=121, bins=121, lo=-60.0,
                                                             hi=61.0, init="zeros"))

CFO = {
    "cfo_rot": (r3["seq"](), r3["cfo_rot"]("cfo_rot", "cfo_turn", False)),
    "cfo_emb201": (r3["seq"](), cfo_table("cfo_emb", "cfo_q", 2 * CMAX + 1, False)),
    "cfo_emb201_wrong": (r3["seq"](), cfo_table("cfo_emb_wrong", "cfo_q_wrong", 2 * CMAX + 1, True)),
    "cfo_emb": (r3["seq"](), cfo_table("cfo_emb", "cfo_q", 2 * CMAX // 10 + 1, False)),
}
ARR = {
    "steer_rot": (r5["seq"](), r5["steer_rot"]("steer_rot", "array_turn", False)),
    "steer_add121": (r5["seq"](), r5["elem_emb"](), angle_table("angle_emb", "angle_q", False)),
    "steer_add121_wrong": (r5["seq"](), r5["elem_emb"](),
                           angle_table("angle_emb_wrong", "angle_q_wrong", True)),
    "steer_add": (r5["seq"](), r5["elem_emb"](), r5["angle_emb"]("angle_emb", "angle_q", False)),
}
template = json.load(open("campaigns/rf-r1/campaign.json"))
for camp, arms, mod, comp in (("rf-fullres-cfo", CFO, r3, "../rf-r3"),
                              ("rf-fullres-array", ARR, r5, "../rf-r3")):
    out = f"campaigns/{camp}/specs"
    os.makedirs(out, exist_ok=True)
    specs = {}
    for name, coords in arms.items():
        s = Spec(mod["CORPUS"], mod["GEOM"], dataclasses.replace(mod["SCHED"], eval_test_records=10000), coords, task="read",
                 name=f"{camp.replace('-', '_')}_{name}")
        bad = [f.code for f in s.validate() if f.level == "error"]
        open(f"{out}/{name}.json", "w").write(s.to_json() + "\n")
        specs[name] = s
        print(f"  {camp} {name:20s} {s.arm_id()}  " + ("ERRORS " + str(bad) if bad else "ok"))
    d = copy.deepcopy(template)
    d.update(name=camp, root=f"/mnt/ai/imprinter/runs/{camp}", seeds_available=list(range(50, 60)),
             component_root=comp, corpus=json.loads(json.dumps(_to_jsonable(mod["CORPUS"]))),
             budget_gpu_hours=40.0, hours_per_run=0.3,
             notes=("RF FULL-RESOLUTION ROUTE TEST at the confirmation standard: fresh seeds "
                    "50-59, test split. Tables carry one row per value the pack holds, so rotary "
                    "and table arms carry identical information. Design: make_rf_fullres.py."))
    d["schedule"]["eval_test_records"] = 10000
    json.dump(d, open(f"campaigns/{camp}/campaign.json", "w"), indent=1, sort_keys=True)
    open(f"campaigns/{camp}/campaign.json", "a").write("\n")
    from imprinter.campaign import Campaign
    c = Campaign.load(f"campaigns/{camp}/campaign.json")
    print(f"  {camp}: problems {c.problems() or '[]'}")
    for name, s in specs.items():
        bad = c.check_arm(s)
        print(f"     {name:20s} {'OK' if not bad else bad}")
