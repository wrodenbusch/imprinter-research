"""Round two on the chorales. Round one answered its question and spent its budget; this is a
sibling campaign, fresh ledger and budget, for the follow-ups round one named but could not
reach. Imports everything that defines an experiment from round one so an arm id means the same
thing in both.
"""
import os
import sys
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))
from imprinter.campaign import Campaign  # noqa: E402

_s = importlib.util.spec_from_file_location("r1", os.path.join(ROOT, "chorale-jsb", "make_specs.py"))
assert _s and _s.loader
r1 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(r1)

COMMON = dict(r1.COMMON)
NOTE = r1.NOTE + " Sibling of chorale-jsb (round one): same corpus, geometry, schedule and floor."
CAMPAIGNS = {
    "chorale-jsb-b": Campaign(
        name="chorale-jsb-b", root="/mnt/ai/imprinter/runs/chorale-jsb-b",
        schedule=r1.SEARCH_SCHED, budget_gpu_hours=150.0, seeds_available=(0, 1, 2, 3, 4),
        notes="SEARCH: test split never evaluated (eval_test_records=0). " + NOTE, **COMMON),
    "chorale-jsb-b-confirm": Campaign(
        name="chorale-jsb-b-confirm", root="/mnt/ai/imprinter/runs/chorale-jsb-b-confirm",
        schedule=r1.TEST_SCHED, budget_gpu_hours=25.0, seeds_available=(5, 6, 7, 8, 9),
        component_root="../chorale-jsb-b", adopt_schedule=True, single_family=True,
        notes="CONFIRM: one family, fresh seeds 5-9, test evaluated. " + NOTE, **COMMON),
}
#: Round one's six calibration arms, so this agent can rebuild any of them as a baseline.
SPECS = {"chorale-jsb-b": dict(r1.SPECS["chorale-jsb-calib"])}

if __name__ == "__main__":
    for name, camp in CAMPAIGNS.items():
        d = os.path.join(ROOT, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "campaign.json"), "w") as f:
            f.write(camp.to_json())
        for arm, spec in SPECS.get(name, {}).items():
            os.makedirs(os.path.join(d, "specs"), exist_ok=True)
            with open(os.path.join(d, "specs", f"{arm}.json"), "w") as f:
                f.write(spec.to_json() + "\n")
            print(name, arm, spec.arm_id())
