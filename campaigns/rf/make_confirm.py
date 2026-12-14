"""Write a confirmation family for an RF round whose search predicate came out True.

    python campaigns/rf/make_confirm.py rf-r2b

Copies campaigns/<round>/specs into campaigns/<round>-confirm/specs with the confirmation
campaign's schedule (eval_test_records 10000; propose refuses a schedule mismatch), and turns
the search proposal into campaigns/<round>-confirm/proposals/confirm.json: same arms, same
contrasts and predicate, read on the TEST split at best validation, seeds 20-29.
"""
import json, os, sys

rnd = sys.argv[1]
src, dst = f"campaigns/{rnd}", f"campaigns/{rnd}-confirm"
sched = json.load(open(f"{dst}/campaign.json"))["schedule"]
os.makedirs(f"{dst}/specs", exist_ok=True)
os.makedirs(f"{dst}/proposals", exist_ok=True)
for f in sorted(os.listdir(f"{src}/specs")):
    s = json.load(open(f"{src}/specs/{f}"))
    s["schedule"] = sched
    open(f"{dst}/specs/{f}", "w").write(json.dumps(s, indent=1, sort_keys=True) + "\n")
p = json.load(open(f"{src}/proposals/search.json"))
for c in p["contrasts"]:
    c.update(metric="test_nats_tok", split="test")
p["hypothesis"]["text"] = ("CONFIRMATION of the search family's predicate on fresh seeds 20-29, read on "
                           "the TEST split (selected at best validation). " + p["hypothesis"]["text"])
p["seeds"] = list(range(20, 30))
p["parent"] = None
p["notes"] = (f"Confirms campaign {rnd}'s search family (predicate True on validation, seeds "
              "10-19). Same specs, same predicate, test split.")
json.dump(p, open(f"{dst}/proposals/confirm.json", "w"), indent=1)
open(f"{dst}/proposals/confirm.json", "a").write("\n")
print(f"{dst}: {len(os.listdir(dst + '/specs'))} specs, proposal with {len(p['contrasts'])} contrasts")
