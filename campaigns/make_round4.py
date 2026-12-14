"""Round four: one researcher, the rotary route on a pretrained protein model, truncated screens.

Three things change from round three, each from something measured in it.

**1. The question is the cell the grid is missing.** Round three's chorale campaign audited all
three routes against all four available coordinates and found the pattern now written up in
``docs/ROUTES.md``: the coordinate decides the sign, the route decides the magnitude, and the
useful part of a coordinate splits into an absolute piece only ``embed`` can carry and a
periodic piece ``rotary`` gets for free. On the protein corpus that audit has never been run.
Every protein arm in four campaigns went through the embedding, and the structure reference is
``dihedral`` -- a pair of **angles** -- put through a 24x24 learned bin table, which is the one
representation the rotary route exists to replace. ProGen2-small rotates the first 32 of each
64-channel head on sequence position and leaves 16 planes free (``PLANES_AVAILABLE``), so the
comparison needs no architectural change: same information, same backbone, one thing different.

**2. Screening runs are truncated to 700 steps, and this is the campaign's biggest lever.**
Measured across round three's five ProGen2 fine-tunes, best validation lands at step **350-450
of 2000**, every single run, and the remaining 1,550 steps cost 1.1 of each run's 1.43 hours.
Stopping at 700 -- about 1.5x the latest bottom -- costs 0.50 h and loses nothing that decides a
screen. That is 40 screening runs in a 20-hour budget where round three's protein researcher
managed 13, and it is why that researcher finished only three experiments.

``lr_decay_iters`` deliberately stays at 2000 while ``max_iters`` drops to 700, so a screening
run is a **bit-identical prefix** of the confirmation's full run rather than a differently-
scheduled model that happens to be shorter. The confirmation campaign runs the full 2000.

**3. The reference arms include a rotary arm.** Round three's post-mortem found the supplied
reference arms anchoring every proposal: 0 of 66 experiments used the rotary route across three
campaigns, and the arms handed over were embed and bias. Handing over ``dihedral_rot`` makes the
route visible by default. The rest of the direction is in ``IDEAS.md``, which the operator fills
in before the campaign starts -- see ``imprinter/ideas.py`` for why that channel exists.
"""
import dataclasses
import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from imprinter.campaign import Campaign                                        # noqa: E402
from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule,  # noqa: E402
                            Kind, Provenance, RotaryAllocation, Site, Spec)


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ft = _load("protein-cath42-ft/make_specs.py", "r1_protein_ft")

#: 700 steps, with the learning-rate schedule left alone (see the module docstring).
SEARCH_SCHED = dataclasses.replace(ft.SEARCH_SCHED, max_iters=700)
TEST_SCHED = ft.TEST_SCHED                      # the confirmation runs full length
#: Measured: 1.43 h for 2000 steps, so 2.57 s/step; 700 steps is 0.50 h. The confirmation runs
#: the full 2000, so it declares the full rate -- a budget is card-hours or it is nothing, and
#: round three's protein campaign declared 0.75 against a measured 1.47 and overran silently.
HOURS_PER_RUN = 0.50
CONFIRM_HOURS_PER_RUN = 1.45
BUDGET = 20.0
CONFIRM_BUDGET = 16.0

#: **The campaign's lead question** (operator's choice, IDEAS.md I3): the structural analogue of
#: the one coordinate that worked on the chorales.
#:
#: There, the thing that helped was not absolute position (a 2,560-row index table was the worst
#: arm in the campaign, +0.089) and not relative distance (the model already had it). It was
#: METRICAL PHASE -- where in the bar you are, a value every bar shares -- and the reason a
#: rotary plane at exactly the bar's period helps is that it turns "same position in the bar"
#: into a fixed angle of zero.
#:
#: A protein has an exact structural analogue. An alpha-helix turns once every **3.6 residues**,
#: so residues i and i + 3.6k face the same side of the helix; that periodicity is what makes a
#: helix amphipathic, and it is chemically load-bearing rather than a numerical coincidence. A
#: beta-strand alternates with period 2.
#:
#: And the model cannot read it off its own position planes. ProGen2's sequence rotary is
#: geometric with base 10000 over 16 planes, so its FASTEST plane has period 2*pi ~ 6.28
#: residues: a 3.6-residue cycle is not merely absent from its spectrum, it is shorter than
#: anything in it. Declaring ``seq`` CYCLIC with period 3.6 is the hypothesis stated as a spec.
#:
#: ``learned=False`` on purpose. A learned step would let the optimiser slide the period off 3.6
#: and the arm would stop testing the structural claim.
HELIX_PHASE = Coordinate(
    "helix_phase", ExtractorRef("seq"), Kind.CYCLIC, Site.ROTARY,
    RotaryAllocation(1, spectrum="period", period=3.6, presence=False, learned=False),
    Provenance.DERIVED, InferenceRule(InferenceMode.FROM_PREFIX, parser="identity"),
    width=1, range=3.6,
    why="the residue index as a phase on one rotary plane at exactly the alpha-helix period of "
        "3.6 residues, so 'same face of the helix' is an angle difference of zero. The chorale "
        "analogue (metrical phase, period 16 steps) was worth -0.032 at 5/5 seeds where "
        "absolute position was worth +0.089. ProGen2's fastest position plane has period 6.28, "
        "so this cycle is outside its spectrum entirely")
#: The same idea at a beta-strand's period: residues alternate sides every 2. Two planes, both
#: fixed, so the arm asks whether the second periodicity adds anything over the helix alone.
STRAND_PHASE = Coordinate(
    "strand_phase", ExtractorRef("seq"), Kind.CYCLIC, Site.ROTARY,
    RotaryAllocation(1, spectrum="period", period=2.0, presence=False, learned=False),
    Provenance.DERIVED, InferenceRule(InferenceMode.FROM_PREFIX, parser="identity"),
    width=1, range=2.0,
    why="the residue index as a phase at a beta-strand's alternation period of 2 residues; the "
        "second structural periodicity, to ask whether helix phase alone is the whole effect")

#: The missing arm. phi and psi are angles, so a rotation by the angle is the representation
#: the quantity already has; the harmonic spectrum at harmonics (1, 2) puts a plane at the
#: torsion's own period and its first overtone, which is how a *periodic* relation becomes a
#: fixed angle rather than a learned row. Two planes of the 16 ProGen2 leaves free.
DIHEDRAL_ROT = Coordinate(
    "dihedral", ExtractorRef("field", params={"name": "dihedral", "shift": 1}),
    Kind.CYCLIC, Site.ROTARY,
    RotaryAllocation(2, spectrum="harmonic", harmonics=(1, 2), presence=False, learned=True),
    Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2,
    why="phi, psi of the residue being predicted, as rotations of two of the 16 rotary planes "
        "ProGen2 leaves free. The same information as the dihedral embedding arm, through the "
        "route no protein campaign has used; a cyclic quantity is the textbook rotary case")

COMMON = dict(ft.COMMON, hours_per_run=HOURS_PER_RUN)
NOTE = ("Backbone: ProGen2-small fine-tuned end to end (BSD-3-Clause weights, pinned by "
        "revision). SCREENS ARE TRUNCATED to 700 steps: best validation landed at step 350-450 "
        "of 2000 in all five of round three's runs, and lr_decay_iters stays at 2000 so a "
        "screen is a bit-identical prefix of a full run. Floor declared 0.01. "
        "Read docs/ROUTES.md and IDEAS.md before proposing.")
PROTOCOL = ("Method: docs/AUTORESEARCH-PROTOCOL.md. Stage 0 is IDEAS.md -- every idea needs a "
            "written verdict in notes.md (tested / rejected with a reason / deferred with a "
            "cost); `imprint space` reports which are still open. Then read outward, audit all "
            "three routes AND name the ones the harness lacks, propose 10-20 candidates, screen "
            "at 2-3 seeds, treat UNCLEAR as 'add seeds', confirm once on fresh seeds. ")

NAME = "protein-r4"
CAMPAIGNS = {
    NAME: Campaign(
        name=NAME, root=f"/mnt/ai/imprinter/runs/{NAME}",
        schedule=SEARCH_SCHED, budget_gpu_hours=BUDGET, seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 4 (one card). SEARCH: test split never evaluated. {PROTOCOL}{NOTE}",
        **COMMON),
    NAME + "-confirm": Campaign(
        name=NAME + "-confirm", root=f"/mnt/ai/imprinter/runs/{NAME}-confirm",
        schedule=TEST_SCHED, budget_gpu_hours=CONFIRM_BUDGET, seeds_available=(5, 6, 7, 8, 9),
        component_root=f"../{NAME}", adopt_schedule=True, single_family=True,
        notes=f"ROUND 4. CONFIRM: one family, fresh seeds 5-9, full 2000 steps, test "
              f"evaluated. {NOTE}",
        **dict(COMMON, hours_per_run=CONFIRM_HOURS_PER_RUN)),
}
#: ``nostruct`` is fine-tuning with no coordinates -- the honest baseline, so a gain cannot be
#: "fine-tuning on this corpus helps". ``dihedral`` and ``dihedral_rot`` are the same
#: information through two different routes, which is the campaign's spine.
_base = ft.SPECS["protein-cath42-ft"]
def _arm(name, coords):
    return Spec(ft.CORPUS, ft.GEOM, SEARCH_SCHED, coords, task="read", name=f"pg_{name}",
                backbone=ft.BACKBONE)


SPECS = {NAME: {
    "nostruct": dataclasses.replace(_base["nostruct"], schedule=SEARCH_SCHED),
    "dihedral": dataclasses.replace(_base["dihedral"], schedule=SEARCH_SCHED),
    "dihedral_rot": _arm("dihedral_rot", (DIHEDRAL_ROT,)),
    # the lead question, as a family: baseline, helix phase, both periodicities, and helix
    # phase on top of the structure reference (does it add, or is it the same information?)
    "helix": _arm("helix", (HELIX_PHASE,)),
    "helix_strand": _arm("helix_strand", (HELIX_PHASE, STRAND_PHASE)),
    "dihedral_helix": _arm("dihedral_helix", (_base["dihedral"].coordinates[0], HELIX_PHASE)),
}}

if __name__ == "__main__":
    assert math.pi  # math is imported for the allocation bounds above; keep the lint quiet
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
