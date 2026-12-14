"""RF round 4c: round 4b's arms at 10,000 steps (user-approved 2026-12-11).

Round 4b's search said both (axial rotary + row/column tables) beats its all-shuffled twin; its
confirmation did not (q 0.08), because on this grid any arm's training sometimes stalls and the
stalls decide most of the variance at 2,500 steps. Same four specs, max_iters and lr_decay_iters
2,500 -> 10,000, ten fresh seeds (30-39), validation. If True, confirm on 40-49, test split.
"""
import copy, json, os, sys
from imprinter.spec import Spec

ITERS = 10000
ARMS = ["both", "both_shuf", "axial_gshuf", "gshuf_axial"]
CONTRASTS = [("both", "both_shuf"), ("axial_gshuf", "both_shuf"), ("gshuf_axial", "both_shuf"),
             ("both", "axial_gshuf"), ("both", "gshuf_axial")]
for camp, seeds in (("rf-r4c", list(range(30, 40))), ("rf-r4c-confirm", list(range(40, 50)))):
    c = copy.deepcopy(json.load(open("campaigns/rf-r4b/campaign.json")))
    c["schedule"].update(max_iters=ITERS, lr_decay_iters=ITERS)
    if camp.endswith("confirm"):
        c["schedule"]["eval_test_records"] = 10000
    c.update(name=camp, root=f"/mnt/ai/imprinter/runs/{camp}", seeds_available=seeds,
             hours_per_run=0.4, budget_gpu_hours=30.0,
             notes=("RF ROUND 4c: round 4b's arms at 10,000 steps, seeds 30-39, validation."
                    if camp == "rf-r4c" else "RF ROUND 4c CONFIRMATION: seeds 40-49, test split."))
    os.makedirs(f"campaigns/{camp}", exist_ok=True)
    json.dump(c, open(f"campaigns/{camp}/campaign.json", "w"), indent=1, sort_keys=True)
    open(f"campaigns/{camp}/campaign.json", "a").write("\n")
    if camp.endswith("confirm"):
        continue
    os.makedirs(f"campaigns/{camp}/specs", exist_ok=True)
    os.makedirs(f"campaigns/{camp}/proposals", exist_ok=True)
    for a in ARMS:
        d = json.load(open(f"campaigns/rf-r4b/specs/{a}.json"))
        d["schedule"] = c["schedule"]
        s = Spec.from_json(json.dumps(d))
        bad = [f.code for f in s.validate() if f.level == "error"]
        open(f"campaigns/{camp}/specs/{a}.json", "w").write(s.to_json() + "\n")
        print(f"  {camp} {a:12s} {s.arm_id()} {bad or 'ok'}")
    prop = {"hypothesis": {
                "text": ("At 10,000 steps, past round 4's training stalls, relative and absolute grid "
                         "position together (axial rotary on t and f plus row/column tables) beat the "
                         "same machinery with every value shuffled within the record. Secondary: "
                         "which half carries the gain, from the two half-shuffled mixes."),
                "predicate": "mean('both vs both_shuf') < 0 and q('both vs both_shuf') < 0.05"},
            "arms": {a: f"../specs/{a}.json" for a in ARMS},
            "contrasts": [{"a": a, "b": b, "metric": "val_nats_tok", "split": "val", "at": "best_val",
                           "label": f"{a} vs {b}"} for a, b in CONTRASTS],
            "seeds": seeds, "floor": "declared", "parent": None,
            "notes": "Follows rf-r4b (search True, confirmation 56a2d878bab8 False at q 0.08)."}
    json.dump(prop, open(f"campaigns/{camp}/proposals/search.json", "w"), indent=1)
    open(f"campaigns/{camp}/proposals/search.json", "a").write("\n")
