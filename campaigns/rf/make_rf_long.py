"""RF longer-training check: do the two confirmed RF results survive 4x the training?

Every row of rounds 1 and 3 (search and confirmation) was still improving at step 2,500. The likely
way either result shrinks is that a longer-trained model learns to recover the coordinate itself.
Same specs, max_iters and lr_decay_iters 2,500 -> 10,000, five fresh seeds (30-34), validation only.
Only the arms each predicate reads:
  rf-long-r1: phase_emb vs phase_emb_shuf, p8_rot vs p7_rot
  rf-long-r3: cfo_rot vs cfo_rot_wrong, cfo_rot vs cfo_emb
"""
import copy, json, os, sys
from imprinter.spec import Spec

ITERS = 10000
PLAN = {
    "rf-long-r1": ("rf-r1", ["phase_emb", "phase_emb_shuf", "p8_rot", "p7_rot"],
                   [("phase_emb", "phase_emb_shuf"), ("p8_rot", "p7_rot")]),
    "rf-long-r3": ("rf-r3", ["cfo_rot", "cfo_rot_wrong", "cfo_emb"],
                   [("cfo_rot", "cfo_rot_wrong"), ("cfo_rot", "cfo_emb")]),
}
SEEDS = list(range(30, 35))
for camp, (src, arms, contrasts) in PLAN.items():
    c = json.load(open(f"campaigns/{src}/campaign.json"))
    c = copy.deepcopy(c)
    c["schedule"].update(max_iters=ITERS, lr_decay_iters=ITERS)
    c.update(name=camp, root=f"/mnt/ai/imprinter/runs/{camp}", seeds_available=SEEDS,
             hours_per_run=0.6 if camp == "rf-long-r1" else 1.2, budget_gpu_hours=30.0,
             notes=(f"RF LONGER-TRAINING CHECK of {src} (confirmed at 2,500 steps, every row still "
                    f"moving): same specs at {ITERS} steps, seeds 30-34, validation only."))
    if src == "rf-r3":
        c["component_root"] = "../rf-r3"
    os.makedirs(f"campaigns/{camp}/specs", exist_ok=True)
    os.makedirs(f"campaigns/{camp}/proposals", exist_ok=True)
    json.dump(c, open(f"campaigns/{camp}/campaign.json", "w"), indent=1, sort_keys=True)
    open(f"campaigns/{camp}/campaign.json", "a").write("\n")
    for a in arms:
        d = json.load(open(f"campaigns/{src}/specs/{a}.json"))
        d["schedule"] = c["schedule"]
        s = Spec.from_json(json.dumps(d))
        bad = [f.code for f in s.validate() if f.level == "error"]
        open(f"campaigns/{camp}/specs/{a}.json", "w").write(s.to_json() + "\n")
        print(f"  {camp} {a:15s} {s.arm_id()} {bad or 'ok'}")
    labels = [f"{a} vs {b}" for a, b in contrasts]
    prop = {
        "hypothesis": {
            "text": (f"{src}'s confirmed result survives 4x the training ({ITERS} steps): "
                     + " and ".join(labels) + " both stay negative."),
            "predicate": " and ".join(f"mean('{l}') < 0 and q('{l}') < 0.05" for l in labels)},
        "arms": {a: f"../specs/{a}.json" for a in arms},
        "contrasts": [{"a": a, "b": b, "metric": "val_nats_tok", "split": "val", "at": "best_val",
                       "label": f"{a} vs {b}"} for a, b in contrasts],
        "seeds": SEEDS, "floor": "declared", "parent": None,
        "notes": "The size matters as much as the sign: compare each mean with the 2,500-step "
                 "confirmation (r1: -45.4 and -5.2; r3: -23.3 and -8.2 millinats).",
    }
    json.dump(prop, open(f"campaigns/{camp}/proposals/long.json", "w"), indent=1)
    open(f"campaigns/{camp}/proposals/long.json", "a").write("\n")
