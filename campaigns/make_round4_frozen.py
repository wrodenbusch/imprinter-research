"""Round four, frozen: does a coordinate pay with NO fine-tuning, if it speaks the model's language?

**The question this campaign exists to settle.** Everything imprinter has measured says a
coordinate is worth roughly what the model is allowed to reorganise around it:

    frozen pretrained, torsions through the embedding    -0.008   (i.e. slightly WORSE)
    fine-tuned pretrained                                 0.071   confirmed, test split
    trained from scratch                                  0.226   confirmed, test split

And round three's CPU measurement sharpened it: the pretrained model's predictions leave about
as much structural information unused as a from-scratch model's do (RI_ft ~= RI_scratch for
every group), but the pretrained model *realises* about half of what a fixed scorer can find
where a from-scratch model realises about twice. The binding constraint on a pretrained backbone
is **absorption, not information**.

So the honest default conclusion is "coordinates need fine-tuning". This campaign exists because
there is one mechanism that could escape it, and it had never been tried.

**Why the frozen case failed, and why that reasoning does not cover every route.** EMBED,
LOGIT_BIAS and QK_SUM all hand the model a quantity it was never trained to read. `W_q(x + e)`
lands wherever it lands; the model has to *learn a reading* of `e`, and learning needs weight
updates. That is a complete explanation of -0.008, and it is route-specific.

A rotation is different in kind. ProGen2's attention heads were pretrained to use
position-induced angle differences in `q.k` -- "closer in angle, attend more" is machinery the
frozen weights already implement. **So do not add a new input; move the token along the position
line the model already reads.** `Site.POS_SHIFT` makes the angle

    angle_p(t)  =  (t + lambda * c_t) * inv_freq_p

so the relative angle between two residues becomes `(t_i - t_j) + lambda * (c_i - c_j)` and the
model perceives the pair as **nearer or further than their sequence separation**, in its own
units. Nothing new has to be read. At `lambda = 0` the arm is the unmodified model, bit for bit.

**The arm trains one scalar, or none.** That is what makes a frozen result here interpretable
rather than an adapter in disguise: with `learned=True` the only parameter is lambda, and with
`learned=False` the arm trains *nothing at all*, so any gain is a pretrained model using
information it was never given. One number cannot overfit 18,000 structures. Compare the
published frozen-backbone designs, which train 5-22M adapter parameters (LM-Design,
arXiv:2302.01649) -- those answer a different question.

**Which coordinate.** A per-token shift carries one dimension of structure, not arbitrary
pairwise closeness, so the coordinate has to be a per-residue scalar whose differences mean
something spatial. The supplied arms use **burial** (how many Cα atoms sit within a radius),
because round three measured it as the single most informative cheap channel on this pack
(residual information 0.048 standalone, and still 0.021 after the pretrained prior) and because
its differences have a reading: two residues at similar burial are at similar depth in the fold,
and the shift makes the model treat them as sequence-adjacent.

**What either outcome buys.** A gain with nothing trained would mean structure conditioning
needs no fine-tuning, which is the only regime where the chunk-cache work (docs/SPLICE-DESIGN.md)
has a customer. A null closes the no-fine-tuning path with a real number on the one route whose
mechanism predicted it should work, instead of on the route that provably could not.
"""
import dataclasses
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from imprinter.campaign import Campaign                                            # noqa: E402
from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule,  # noqa: E402
                            Kind, PosShiftAllocation, Provenance, Site, Spec)


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ft = _load("protein-cath42-ft/make_specs.py", "r1_protein_ft")
FROZEN = "imprinter_extensions.progen:progen2_frozen"

#: A frozen base trains only the imprint, so a step is cheaper than a fine-tune's and the run is
#: shorter. Declared conservatively at half the fine-tune rate and MEASURED BY THE AGENT in its
#: first family -- the campaign note says to correct it, because round three's protein campaign
#: declared 0.75 against a measured 1.47 and overran its budget silently.
HOURS_PER_RUN = 0.75
#: Truncated like the fine-tuning campaign: best validation landed at step 350-450 of 2000 in
#: every round-three run. lr_decay_iters stays at 2000, so a screen is a prefix of a full run.
SEARCH_SCHED = dataclasses.replace(ft.SEARCH_SCHED, max_iters=700)
TEST_SCHED = ft.TEST_SCHED
BUDGET = 20.0
CONFIRM_BUDGET = 12.0


def _shift(name, field, *, scale, learned, clamp):
    """A per-residue scalar as a shift of ProGen2's own position index."""
    return Coordinate(
        name, ExtractorRef("field", params={"name": field, "shift": 1}), Kind.METRIC,
        Site.POS_SHIFT,
        PosShiftAllocation(scale=scale, learned=learned, absent=0.0, clamp=clamp),
        Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=1,
        why=f"{field} as a shift of the residue's effective position: two residues at similar "
            f"{field} are read as sequence-adjacent. The one route a FROZEN pretrained model "
            "could use, because it changes an input its attention heads already read rather "
            "than adding one they were never trained to interpret")


#: **MEASURED BEFORE THIS CAMPAIGN SHIPPED, and it changed the design.** A frozen ProGen2 is
#: far more fragile to position jitter than I assumed. At step 0, with nothing trained:
#:
#:     frozen, untouched                       2.486 val nats, accuracy 0.228
#:     frozen + burial shift at scale 0.5      2.909 val nats, accuracy 0.093
#:
#: Accuracy near chance for a 20-way choice. Burial on this pack runs 0-40 with sd 5.7, so a
#: scale of 0.5 injects about +/- 3 positions of per-residue jitter -- and +/- 3 positions is
#: enough to destroy the model. A pretrained model's position angles are load-bearing in a way
#: nothing in this project had tested.
#:
#: Two consequences, both baked in below.
#:
#: **The learned arm starts at zero.** ``scale=0.0`` makes it bit-identical to `nostruct` at
#: step 0, which is the zero-init principle every other route here follows and which I had
#: violated: an arm that starts 0.42 nats behind its baseline is not a contrast, it is a
#: different model, and one scalar climbing out of that hole measures the climb rather than the
#: coordinate. Starting at zero, lambda can only move if moving helps.
#:
#: **The fixed arms are swept small.** 0.01 and 0.05 imply jitter of about 0.06 and 0.3
#: positions. These train NOTHING AT ALL, which is the strongest form of the claim: a frozen
#: model, a fixed scale, zero parameters, and any gain is pretrained weights using a fact they
#: were never given. ``clamp=4`` keeps the worst case inside a few residues.
SHIFT_LEARNED = _shift("burial_shift", "burial", scale=0.0, learned=True, clamp=4.0)
SHIFT_FIXED_SMALL = _shift("burial_shift", "burial", scale=0.01, learned=False, clamp=4.0)
SHIFT_FIXED_MED = _shift("burial_shift", "burial", scale=0.05, learned=False, clamp=4.0)

NAME = "protein-r4-frozen"
NOTE = ("Backbone: ProGen2-small with every pretrained weight FROZEN (progen2_frozen); only the "
        "imprint trains, and for the pos_shift arms that is one scalar or none. Baseline is "
        "`nostruct` on the same frozen base -- measured at 2.551 val nats, and torsions through "
        "the embedding made it 2.559, i.e. worse than nothing. WARNING, measured: this frozen "
        "model is very fragile to position jitter -- a burial shift at scale 0.5 (about +/- 3 "
        "residues of jitter) moved step-0 validation from 2.486 to 2.909 with accuracy at "
        "chance. Keep shifts sub-residue and start learned scales at 0. Screens truncated to "
        "700 of 2000 "
        "steps with the lr schedule unchanged. MEASURE AND CORRECT hours_per_run in your first "
        "family; 0.75 is a conservative guess, not a measurement. Read docs/ROUTES.md and "
        "IDEAS.md before proposing.")
PROTOCOL = ("Method: docs/AUTORESEARCH-PROTOCOL.md, stages 0 to 8. Stage 0 is IDEAS.md -- every "
            "idea needs a verdict line in notes.md. Stage 8 is lessons for the primer, and this "
            "campaign is the first to measure Site.POS_SHIFT at all. ")

COMMON = dict(ft.COMMON, hours_per_run=HOURS_PER_RUN, allowed_backbones=(FROZEN,))
CAMPAIGNS = {
    NAME: Campaign(
        name=NAME, root=f"/mnt/ai/imprinter/runs/{NAME}",
        schedule=SEARCH_SCHED, budget_gpu_hours=BUDGET, seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 4 (frozen, one card). SEARCH: test split never evaluated. "
              f"{PROTOCOL}{NOTE}", **COMMON),
    NAME + "-confirm": Campaign(
        name=NAME + "-confirm", root=f"/mnt/ai/imprinter/runs/{NAME}-confirm",
        schedule=TEST_SCHED, budget_gpu_hours=CONFIRM_BUDGET, seeds_available=(5, 6, 7, 8, 9),
        component_root=f"../{NAME}", adopt_schedule=True, single_family=True,
        notes=f"ROUND 4 (frozen). CONFIRM: one family, fresh seeds 5-9, full length, test "
              f"evaluated. {NOTE}", **dict(COMMON, hours_per_run=2.0)),
}


def _arm(name, coords):
    return Spec(ft.CORPUS, ft.GEOM, SEARCH_SCHED, coords, task="read", name=f"pgf_{name}",
                backbone=FROZEN)


#: ``nostruct`` is the frozen model untouched -- and note it trains nothing either, so it is a
#: genuine zero-parameter reference rather than a baseline that got its own fitting.
#: ``dihedral`` is the route that already failed here, kept so the comparison is visible in the
#: same table rather than quoted from a note.
SPECS = {NAME: {
    "nostruct": _arm("nostruct", ()),
    "dihedral": _arm("dihedral", (ft.DIHEDRAL_EMB,)),
    "burial_shift": _arm("burial_shift", (SHIFT_LEARNED,)),
    "burial_shift_001": _arm("burial_shift_001", (SHIFT_FIXED_SMALL,)),
    "burial_shift_005": _arm("burial_shift_005", (SHIFT_FIXED_MED,)),
}}

if __name__ == "__main__":
    for name, camp in CAMPAIGNS.items():
        d = os.path.join(HERE, name)
        os.makedirs(os.path.join(d, "specs"), exist_ok=True)
        with open(os.path.join(d, "campaign.json"), "w") as f:
            f.write(camp.to_json())
        for arm, spec in SPECS.get(name, {}).items():
            with open(os.path.join(d, "specs", f"{arm}.json"), "w") as f:
                f.write(spec.to_json() + "\n")
        print(f"{name}: budget {camp.budget_gpu_hours:.0f} h at {camp.hours_per_run:.2f} h/run "
              f"= {camp.budget_gpu_hours / camp.hours_per_run:.0f} runs, "
              f"{len(SPECS.get(name, {}))} reference arms")
