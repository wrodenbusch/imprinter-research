"""The fine-tune campaigns: does a coordinate still buy anything once the sequence prior is
strong? Run to regenerate every campaign.json and specs/.

Everything imprinter has measured until now trains a 4.7M model from scratch, so "the
coordinate helps" could always have meant "a small model learning sequences from nothing needs
the help". Here the backbone is ProGen2-small, a pretrained causal protein language model
(151M, hugohrban/progen2-small, BSD-3-Clause), fine-tuned end to end with the coordinate.

Measured before this campaign existed (one card, one seed, 300 steps; see notes.md):

* zero-shot ProGen2, no structure, no training: **2.551** nats/residue on val -- already better
  than the from-scratch model trained with backbone angles (2.522), and far better than the
  from-scratch sequence baseline (2.841);
* fine-tuned, no structure: 2.550 at lr 3e-5; **diverges** at 1e-4 (2.639);
* fine-tuned + backbone angles through a binned embedding: 2.446 at lr 3e-5, so the coordinate
  buys about **0.10 nats** at 300 of 2000 steps, against 0.319 for the same angles on the
  from-scratch model. The question has a preliminary answer: yes, by less.

Why the base is fine-tuned, not frozen. A frozen stack barely uses an input-embedding
perturbation: the same coordinate on a frozen ProGen2 moved validation by at most 0.005 nats at
any learning rate (3e-3 made it worse). That is not a null about coordinates, it is a limit of
the route -- a frozen transformer was never trained to read an extra vector at its input.
LM-Design (arXiv:2302.01649), the published adapter-on-a-frozen-protein-LM design, puts its
trained module *after* the last layer and cross-attends there. imprinter has no such route
(embed, rotary and attention-logit bias are the three it has), so a faithful frozen arm is not
available yet and ``allowed_backbones`` is the fine-tuned backbone only. An agent-written
injection with real capacity is the closest thing available, and it is worth trying.

The learning rate is measured, not assumed (``lr_smoked=True``): 3e-5 of three values, chosen
because 1e-4 destabilises the no-structure baseline, which would flatter every comparison
against it, and 1e-5 is slower with no advantage.

The floor is **declared**, not pooled: 0.01 nats, a deliberately conservative figure, because
no multi-seed spread exists yet for this model and schedule. A pooled floor can replace it once
a few families have run.
"""
import dataclasses
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))
from imprinter.campaign import Campaign  # noqa: E402
from imprinter.spec import (Coordinate, EmbedAllocation, ExtractorRef, Geometry,  # noqa: E402
                            InferenceMode, InferenceRule, Kind, Provenance, RotaryAllocation,
                            Schedule, Site, Spec, _to_jsonable)

from imprinter_extensions.cath import LICENCE, hub_corpus  # noqa: E402
from imprinter_extensions.progen import N_EMBD, N_HEAD, N_LAYER  # noqa: E402

os.environ.setdefault("IMPRINTER_CACHE", "/mnt/ai/imprinter/cache")
CORPUS = hub_corpus()
#: Must match the checkpoint: a pretrained backbone cannot be reshaped.
GEOM = Geometry(N_LAYER, N_HEAD, N_EMBD)
BACKBONE = "imprinter_extensions.progen:progen2_tuned"
#: 2000 steps: at 300 the coordinate arm was still improving, and a run costs 0.71 h at 2000.
SEARCH_SCHED = Schedule(records_per_step=128, token_budget=8192, max_iters=2000,
                        learning_rate=3e-5, min_lr=3e-6, warmup_iters=100, lr_decay_iters=2000,
                        eval_interval=50, eval_records=608, weight_decay=0.1, grad_clip=1.0,
                        betas=(0.9, 0.95), lr_smoked=True, compile=False, micro_batch=32,
                        eval_test_records=0, keep_checkpoints="best")
TEST_SCHED = dataclasses.replace(SEARCH_SCHED, eval_test_records=1120)
#: Backbone torsions through a binned embedding: the arm measured above, and the structure
#: reference every proposal is compared against. ProGen2 already carries sequence position, so
#: there is no residue-index coordinate here -- that is what the pretrained model brings.
DIHEDRAL_EMB = Coordinate("dihedral", ExtractorRef("field", params={"name": "dihedral", "shift": 1}),
                          Kind.CYCLIC, Site.EMBED,
                          EmbedAllocation(bins=24, lo=-math.pi, hi=math.pi, init="zeros"),
                          Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2,
                          why="phi, psi of the residue being predicted, binned 24x24 (measured: "
                              "-0.104 nats at 300 steps against the no-structure baseline)")
#: Measured per-run cost: 1270 ms/step, so 0.71 h for 2000 steps; 7.0 GB peak, hence two jobs
#: per card in this campaign's machine file.
HOURS_PER_RUN = 0.75
#: The same canary as the from-scratch campaign: it compares an agent coordinate's held-out
#: lookup gain against the built-in dihedral reference, which is a property of the data.
CANARY = {"reference": _to_jsonable(
              Coordinate("dihedral", ExtractorRef("field", params={"name": "dihedral", "shift": 1}),
                         Kind.CYCLIC, Site.ROTARY,
                         RotaryAllocation(2, spectrum="harmonic", harmonics=(1, 2), presence=False,
                                          learned=True),
                         Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2)),
          "bins": 24, "lo": -math.pi, "hi": math.pi,
          "gain_ratio": 1.5, "gain_margin": 0.01, "max_acc": 0.90}
COMMON = dict(corpus=CORPUS, geometry=GEOM, hours_per_run=HOURS_PER_RUN,
              data_source=CORPUS.source, device="cuda", data_licence=LICENCE,
              allowed_backbones=(BACKBONE,), leak_canary=CANARY,
              floors={"declared": 0.01})
NOTE = ("Backbone: ProGen2-small fine-tuned end to end (BSD-3-Clause weights, pinned by "
        "revision). lr 3e-5 measured. Floor declared 0.01 (no pooled spread yet for this "
        "model and schedule).")
CAMPAIGNS = {
    "protein-cath42-ft": Campaign(
        name="protein-cath42-ft", root="/mnt/ai/imprinter/runs/protein-cath42-ft",
        schedule=SEARCH_SCHED, budget_gpu_hours=48.0, seeds_available=(0, 1, 2, 3, 4),
        notes="SEARCH: test split never evaluated (eval_test_records=0). " + NOTE, **COMMON),
    "protein-cath42-ft-confirm": Campaign(
        name="protein-cath42-ft-confirm", root="/mnt/ai/imprinter/runs/protein-cath42-ft-confirm",
        schedule=TEST_SCHED, budget_gpu_hours=15.0, seeds_available=(5, 6, 7, 8, 9),
        component_root="../protein-cath42-ft", adopt_schedule=True, single_family=True,
        notes="CONFIRM: one family, fresh seeds 5-9, the search arms retrained with the test "
              "split evaluated. " + NOTE, **COMMON),
}
#: ``nostruct`` carries no coordinates at all: fine-tuning alone, the honest baseline, so a gain
#: cannot be "fine-tuning on this corpus helps". ``dihedral`` is the structure reference.
SPECS = {"protein-cath42-ft": {
    "nostruct": Spec(CORPUS, GEOM, SEARCH_SCHED, (), task="read", name="pg_nostruct",
                     backbone=BACKBONE,
                     notes="ProGen2-small fine-tuned on CATH with nothing injected."),
    "dihedral": Spec(CORPUS, GEOM, SEARCH_SCHED, (DIHEDRAL_EMB,), task="read", name="pg_dihedral",
                     backbone=BACKBONE,
                     notes="+ backbone torsions of the residue being predicted, binned 24x24."),
}}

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
