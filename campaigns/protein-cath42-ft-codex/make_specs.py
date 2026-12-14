"""The second fine-tune campaign: the same question as ``protein-cath42-ft``, asked by a
different agent, on its own cards and its own ledger. Run to regenerate campaign.json and specs/.

Everything imprinter measured on proteins before these two campaigns trained a 4.7M model from
scratch, so "the coordinate helps" could always have meant "a small model learning sequences
from nothing needs the help". Here the backbone is ProGen2-small, a pretrained causal protein
language model (151M, hugohrban/progen2-small, BSD-3-Clause), fine-tuned end to end with the
coordinate.

Already measured, and what this campaign starts from (one card, one seed, 300 steps, and the
first full family of the sibling campaign; see ``campaigns/protein-cath42-ft/notes.md``):

* zero-shot ProGen2, no structure, no training: **2.551** nats/residue on validation -- already
  better than the from-scratch model trained with backbone angles (2.522);
* fine-tuned, no structure: 2.550 at lr 3e-5; **diverges** at 1e-4;
* fine-tuned + backbone torsions through a binned embedding: 2.446 at 300 steps;
* the whole-structure environment descriptor, which bought **0.2256 nats** on the from-scratch
  model, buys **0.0564** here against torsions alone (validation, five seeds, q = 6.75e-06).

So the effect survives a pretrained model at roughly a quarter its from-scratch size. **The
open question is why, and what that implies.** Candidates, all testable here: the pretrained
sequence prior already encodes much of what the descriptor says about local environment; the
embed route is a weak way to reach a model whose weights were not trained to read one; 2,000
steps is too few for the descriptor's MLP to be learned; or the from-scratch number was
inflated by the small model's weakness rather than the coordinate's strength.

This campaign is a **sibling, not a duplicate**: separate ledger, separate budget, separate
branch, fresh seeds for its own confirmation. Its agent may read the sibling campaign's
finished notes and results -- that is the point of finishing first -- and must not touch them.

The learning rate is measured, not assumed (``lr_smoked=True``): 3e-5 of three values, chosen
because 1e-4 destabilises the no-structure baseline, which would flatter every comparison
against it, and 1e-5 is slower with no advantage.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, os.path.join(ROOT, "protein-cath42-ft"))
from imprinter.campaign import Campaign  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "ft_make_specs", os.path.join(ROOT, "protein-cath42-ft", "make_specs.py"))
assert _spec and _spec.loader
ft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft)

#: Identical to the sibling campaign's in every respect that defines an experiment -- corpus,
#: geometry, backbone, schedule, leak canary, floor -- so that a family proposed here and a
#: family proposed there are comparable, and an arm id means the same thing in both.
COMMON = dict(ft.COMMON)
SEARCH_SCHED, TEST_SCHED = ft.SEARCH_SCHED, ft.TEST_SCHED
NOTE = ft.NOTE + (" Sibling of protein-cath42-ft: same corpus, geometry, backbone, schedule, "
                  "canary and floor; its own ledger, budget, branch and seeds.")
CAMPAIGNS = {
    "protein-cath42-ft-codex": Campaign(
        name="protein-cath42-ft-codex", root="/mnt/ai/imprinter/runs/protein-cath42-ft-codex",
        schedule=SEARCH_SCHED, budget_gpu_hours=100.0, seeds_available=(0, 1, 2, 3, 4),
        notes="SEARCH: test split never evaluated (eval_test_records=0). " + NOTE, **COMMON),
    "protein-cath42-ft-codex-confirm": Campaign(
        name="protein-cath42-ft-codex-confirm",
        root="/mnt/ai/imprinter/runs/protein-cath42-ft-codex-confirm",
        schedule=TEST_SCHED, budget_gpu_hours=20.0, seeds_available=(5, 6, 7, 8, 9),
        component_root="../protein-cath42-ft-codex", adopt_schedule=True, single_family=True,
        notes="CONFIRM: one family, fresh seeds 5-9, the search arms retrained with the test "
              "split evaluated. " + NOTE, **COMMON),
}
#: The same two reference arms the sibling campaign starts from: fine-tuning alone (so that a
#: gain cannot be "fine-tuning on this corpus helps") and the structure reference.
SPECS = {"protein-cath42-ft-codex": dict(ft.SPECS["protein-cath42-ft"])}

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
