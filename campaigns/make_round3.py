"""Round three: both datasets, both agent harnesses, one card each, the new protocol.

Four researchers on four cards. The same two questions as round two, but with
``docs/AUTORESEARCH-PROTOCOL.md`` as the stated method -- read outward before proposing, a wide
family of candidates, cheap screening where "unclear" earns more seeds -- and Claude against
Codex on each dataset. Round two's comparison was confounded: the two briefs differed by nine
lines, which plausibly explains 16 families against 6. With the method written down and
identical, the comparison isolates the agent.

**The run-cost rates are corrected here, and they were wrong in both directions.** A budget is
meant to be card-hours, and it was not:

* protein, declared 0.75 h/run, measured **1.47 h** (2.64 s/step x 2000). The campaign spent
  twice the real time its budget claimed, which is why round two reported 97.5 of 100 hours
  with cards still busy.
* chorale, declared 0.55 h for a logit-bias run and 0.08 otherwise, measured **0.49 h** and
  **0.042 h**. Close, but the bias figure over-charges a truncated screening run by double.

Screening truncation is not a guess either: best validation lands at step 500-800 of 2200-2500
on the chorales, so a screen at ~1200 steps costs half and loses nothing.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from imprinter.campaign import Campaign  # noqa: E402


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


chorale = _load("chorale-jsb/make_specs.py", "r1_chorale")
protein = _load("protein-cath42-ft/make_specs.py", "r1_protein")

#: Measured, not declared. With these, a budget number IS wall-clock card time.
CHORALE_COMMON = dict(chorale.COMMON, hours_per_run=0.045,
                      hours_by_site={"logit_bias": 0.5})
PROTEIN_COMMON = dict(protein.COMMON, hours_per_run=1.5)
#: 20 hours of one card each, which the arithmetic says is about ten two-seed screens plus a
#: five-seed confirmation on the chorales, and four or five screens plus the confirmation on the
#: proteins -- the protein confirmation alone is 15 of its 20 hours.
BUDGET = 20.0
CONFIRM_BUDGET = {"chorale": 10.0, "protein": 16.0}

PROTOCOL = ("Method: docs/AUTORESEARCH-PROTOCOL.md -- read outward (this problem, then the same "
            "mechanism in other fields, then first principles), propose 10-20 candidates, screen "
            "at 2-3 seeds with runs truncated, treat UNCLEAR as its own outcome meaning add "
            "seeds, and confirm once on fresh seeds. ")

PLAN = {
    "chorale": dict(common=CHORALE_COMMON, sched=chorale.SEARCH_SCHED,
                    test_sched=chorale.TEST_SCHED, specs=chorale.SPECS["chorale-jsb-calib"],
                    note=chorale.NOTE, seeds=(0, 1, 2, 3, 4)),
    "protein": dict(common=PROTEIN_COMMON, sched=protein.SEARCH_SCHED,
                    test_sched=protein.TEST_SCHED, specs=protein.SPECS["protein-cath42-ft"],
                    note=protein.NOTE, seeds=(0, 1, 2, 3, 4)),
}
#: One card per researcher: an agent that finishes proposing no longer sits on two.
CARDS = {("chorale", "claude"): 3, ("chorale", "codex"): 4,
         ("protein", "claude"): 5, ("protein", "codex"): 6}
#: Protein fine-tuning peaks at 7 GB, so two fit a 16 GB card and three do not.
JOBS = {"chorale": 3, "protein": 2}

CAMPAIGNS: dict = {}
SPECS: dict = {}
for dataset, p in PLAN.items():
    for agent in ("claude", "codex"):
        name = f"{dataset}-r3-{agent}"
        CAMPAIGNS[name] = Campaign(
            name=name, root=f"/mnt/ai/imprinter/runs/{name}",
            schedule=p["sched"], budget_gpu_hours=BUDGET, seeds_available=p["seeds"],
            notes=f"ROUND 3 ({agent}, one card). SEARCH: test split never evaluated. "
                  + PROTOCOL + p["note"], **p["common"])
        CAMPAIGNS[name + "-confirm"] = Campaign(
            name=name + "-confirm", root=f"/mnt/ai/imprinter/runs/{name}-confirm",
            schedule=p["test_sched"], budget_gpu_hours=CONFIRM_BUDGET[dataset],
            seeds_available=(5, 6, 7, 8, 9), component_root=f"../{name}",
            adopt_schedule=True, single_family=True,
            notes=f"ROUND 3 ({agent}). CONFIRM: one family, fresh seeds 5-9, test evaluated. "
                  + p["note"], **p["common"])
        SPECS[name] = dict(p["specs"])

if __name__ == "__main__":
    for name, camp in CAMPAIGNS.items():
        d = os.path.join(HERE, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "campaign.json"), "w") as f:
            f.write(camp.to_json())
        for arm, spec in SPECS.get(name, {}).items():
            os.makedirs(os.path.join(d, "specs"), exist_ok=True)
            with open(os.path.join(d, "specs", f"{arm}.json"), "w") as f:
                f.write(spec.to_json() + "\n")
        print(f"{name}: budget {camp.budget_gpu_hours:.0f} h, "
              f"{len(SPECS.get(name, {}))} reference arms")
