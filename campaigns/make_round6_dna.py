"""Round six: is codon phase to genomes what metrical phase is to music?

The one coordinate this project has confirmed through more than one route is **metrical phase** --
where in the bar a note sits, worth 4.3% perplexity on the chorales through the embedding and
3.1% as a rotation. What generalised was not "beat matters" but the condition: a **periodic phase
the model cannot recover from the position encoding it already has**. Absolute position was the
worst arm ever run here (+0.089 nats); relative distance the model already had was worth nothing.

Coding DNA has that structure and sharper. Protein-coding sequence is read in codons, so base
statistics repeat with **period 3**, and on 16 geometric planes the fastest plane has a period of
6.3 tokens -- so a period-3 signal is above the baseline's Nyquist limit and aliases. And the
**specificity control is the data**: two packs from one source split by label, coding against
intergenomic, where only the first has a codon rhythm. On the chorales that control had to be
invented; on the proteins an invented control (a structurally meaningless period-5 phase) harmed
*identically* to the real helix phase, which is how we learned those rotary planes were occupied.

**Three measurements made before this campaign, each of which constrains it more than the design
did.**

1. **The headroom is small, and it is the binding constraint.** Independently measured on the
   built packs over 4M bases:

       order-0 entropy      1.3825 nats/base
       order-1 (dinucleotide) 1.3566
       order-5 (6-mer)      1.3367

   So every short-range structure a 6-mer model can find in the coding half is worth **46
   millinats** in total. Chorale effects were 32 to 44 millinats. An effect here anywhere near
   chorale size would be most of the entire predictable structure of the corpus, which is not
   credible. **The realistic target is single-digit millinats, so the MDE decides whether this
   round can conclude anything and must be established before any arm is interpreted.** That is
   why this file ships a calibration family and no gate.

2. **The period-3 comb is real and label-specific.** Mutual information between bases k apart,
   millinats, measured on the packs themselves:

       lag        1     2     3     4     5     6     9    10    12    21
       coding    25.9   3.5   6.1   0.7   0.6   5.4   4.9   0.6   4.6   3.4
       intergen. 30.5   5.5   1.4   2.3   1.2   2.3   1.6   1.6   1.5   0.5

   In coding, every multiple of 3 carries 3.4 to 6.1 millinats against 0.6 to 0.7 at
   non-multiples -- an eightfold comb. In intergenomic there is no comb at all. **Note the second
   row's first column:** intergenomic has *more* total headroom (53 millinats) and stronger
   nearest-neighbour structure. "More structure" and "frame structure" are different things, so
   the control is a control for *periodicity*, not for difficulty.

3. **The standard baseline is wrong for this corpus, so the round runs two.** With base 10000 and
   16 planes the periods run from 6.3 out to ~35,000 tokens. **These sequences are 200 bases.**
   Only 7 of the 16 planes complete a rotation inside a sequence and 6 turn less than one radian
   across the whole of it, so more than a third of the position encoding addresses distances the
   data does not contain. `seq` keeps base 10000 because every earlier result in this project
   used it and comparability is worth something; `seq40` is the corpus-matched baseline where all
   16 planes turn at least once in 200 bases. **Which is the better baseline is a result of this
   round, not an assumption of it.**

## The central prediction, which INVERTS the music result

These are 200-base *excerpts* and they are **not reading-frame aligned**: GC content by
position-mod-3 in the coding half is 53.85 / 53.89 / 54.01, a spread of 0.16 percentage points,
which is noise. Frame-aligned coding sequence shows a pronounced third-position bias. So each
excerpt begins at an arbitrary offset into the codon frame, and:

* **a rotation at period 3 is frame-invariant** -- rotation exposes *differences*, so two
  positions three apart sit at the same angle whatever the unknown offset is;
* **an absolute embedding of `index % 3` labels the three classes in an order that is randomly
  permuted per sequence**, so it cannot encode "this is a codon start".

The prediction is therefore **rotation beats embedding here** -- the reverse of the chorales,
where embedding won because the absolute part of metrical phase was what mattered. Same kind of
coordinate, opposite route, from a property of the data. This is the first test of whether
`docs/ROUTES.md`'s rule *predicts* rather than describing two results after the fact.

**And the prediction is probably too strong.** A transformer can *bind* to a tag that is
arbitrary across sequences but stable within one: after ten or twenty bases the codon statistics
identify the frame, and from there the embedding's three rows are a usable within-sequence
coordinate. The premise survives measurement -- adding absolute `index % 3` to a Markov model
buys 0.00 to 0.43 millinats -- but a Markov model cannot bind and a transformer can. **So the
embedding arm is not a formality and the round has two live hypotheses, not one.**

## The leakage line

GC content is 54% in coding against 40% in intergenomic.

* **`phase3` and `phase21` are safe**: computable from the token index alone, carrying no label
  information, exactly as the chorale pack's voice/step/beat are.
* **A GC-window coordinate is not**: it substantially encodes the label, and on a classification
  task it would produce a spectacular and meaningless result.

Any coordinate derived from sequence *content* rather than position needs this checked before it
is proposed.
"""
import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from imprinter.campaign import Campaign                                          # noqa: E402
from imprinter.spec import (Coordinate, EmbedAllocation, ExtractorRef, Geometry,  # noqa: E402
                            InferenceMode, InferenceRule, Kind, Provenance,
                            RotaryAllocation, Schedule, Site, Spec)

from imprinter_extensions.dna import (CODON, HELIX_TWO_TURNS, LICENCE,            # noqa: E402
                                      SEQ_LEN, dna_corpus)

os.environ.setdefault("IMPRINTER_CACHE", "/mnt/ai/imprinter/cache")
PACKS = "/mnt/ai/imprinter/packs/dna"
CODING = dna_corpus("coding", pack=f"{PACKS}/coding")
INTERGENOMIC = dna_corpus("intergenomic", pack=f"{PACKS}/intergenomic")

#: Chosen by the geometry probe (see PROBE below); one seed, baseline only, best validation.
GEOM = Geometry(8, 4, 384)

#: 33,750 train records of exactly 200 bases: 6.75M train tokens, eighteen times the chorales'
#: and with a fraction of the structure. ``records_per_step=48`` is 9,600 tokens a step, so one
#: epoch is 703 steps. **``eval_records`` is the entire validation split** -- 3,750 records,
#: 750,000 tokens -- because with 46 millinats of total headroom the variance of the validation
#: estimate is a first-order design parameter rather than a cost to economise on.
SEARCH_SCHED = Schedule(records_per_step=48, token_budget=16384, max_iters=2500,
                        learning_rate=8e-4, min_lr=8e-5, warmup_iters=100, lr_decay_iters=2500,
                        eval_interval=100, eval_records=3750, weight_decay=0.1, grad_clip=1.0,
                        betas=(0.9, 0.95), lr_smoked=True, compile=False, micro_batch=48,
                        eval_test_records=0, keep_checkpoints="best")
TEST_SCHED = dataclasses.replace(SEARCH_SCHED, eval_test_records=12500)
CALIB_SCHED = dataclasses.replace(SEARCH_SCHED, eval_test_records=0)


def _field(name: str, shift: int = 1) -> ExtractorRef:
    """``shift=1``: position t predicts token t+1, so the coordinate describes the token being
    predicted -- the same convention every chorale and protein coordinate here uses."""
    return ExtractorRef("field", params={"name": name, "shift": shift})


def _shuffled(of: str, name: str, shift: int = 1) -> ExtractorRef:
    """The values twin: the same field permuted among the record's tokens. Keeps the alphabet,
    the width and the absence pattern; destroys the periodicity."""
    return ExtractorRef("shuffled_field", params={"of": of, "name": name, "shift": shift,
                                                  "seed": 0})


#: The baseline's own coordinate: 16 fixed geometric rotary planes on the token index. An arm
#: with no coordinates is POSITION-FREE and is not a baseline.
def _seq(base: float) -> Coordinate:
    return Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes=16, spectrum="geometric", base=base,
                                       presence=False, learned=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE),
                      width=1, range=SEQ_LEN - 1,
                      why=f"token index on 16 fixed geometric planes, base {base:g}: the "
                          f"position encoding a standard transformer has")


SEQ = _seq(10000.0)
#: Base 40 puts the slowest plane's period at 40 bases, so all 16 planes complete at least one
#: rotation inside a 200-base sequence. The audit that motivates it is in this module's
#: docstring, point 3.
SEQ40 = _seq(40.0)


def _rot(name: str, period: float, why: str) -> Coordinate:
    """A rotation at a fixed period, computed from the index: no field is materialised because
    the allocation expresses it. ``period`` takes a float, so the helix's 10.5 is exact."""
    return Coordinate(name, ExtractorRef("seq"), Kind.CYCLIC, Site.ROTARY,
                      RotaryAllocation(planes=1, spectrum="period", period=period,
                                       presence=False, learned=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE),
                      width=1, range=SEQ_LEN - 1, why=why)


CODON_ROT = _rot("codon_rot", float(CODON),
                 "one plane turning a full circle every 3 bases: the codon rhythm as a relation "
                 "between positions, frame-invariant by construction and above the baseline "
                 "spectrum's Nyquist limit")
HELIX_ROT = _rot("helix_rot", 10.5,
                 "one plane turning a full circle every 10.5 bases: the double helix's twist, "
                 "which no integer-indexed table can represent exactly")


def _emb(name: str, field: str, rows: int, why: str, ref: ExtractorRef | None = None,
         kind: Kind = Kind.CYCLIC) -> Coordinate:
    """``bins`` equals ``rows`` on ``[0, rows)``: the fields are materialised as floats, and the
    binning is therefore exact rather than approximate -- value k lands in cell k and nowhere
    else. ``init="zeros"`` makes the arm bit-identical to its baseline at step 0."""
    return Coordinate(name, ref or _field(field), kind, Site.EMBED,
                      EmbedAllocation(rows=rows, init="zeros", bins=rows, lo=0.0, hi=float(rows)),
                      Provenance.DECLARED,
                      InferenceRule(InferenceMode.FROM_SOURCE), width=1, range=rows - 1, why=why)


CODON_EMB = _emb("codon_emb", "phase3", CODON,
                 "index mod 3 as a learned three-row table: the absolute form of codon phase, "
                 "which the frame measurement says labels the classes in a per-sequence random "
                 "order -- unless the model binds to the tag from codon statistics")
HELIX_EMB = _emb("helix_emb", "phase21", HELIX_TWO_TURNS,
                 "index mod 21 as a learned table: two full turns of the helix is exactly 21 "
                 "bases, where mod 10 would drift half a base per turn")
#: The values twin for whichever embed arm reads as an effect. Same table, same absence pattern,
#: periodicity destroyed.
CODON_EMB_SHUF = dataclasses.replace(
    CODON_EMB, name="codon_emb_shuf", extract=_shuffled("codon_emb", "phase3"),
    provenance=Provenance.CONTROL,
    why="codon_emb's values permuted within each sequence: the control that says whether the "
        "effect is the periodicity or merely the extra parameters")

#: MEASURED, not declared: five seeds of the baseline on the validation split gave a seed
#: standard deviation of 0.40 millinats, and the paired differences against it had standard
#: deviations of 0.29 to 0.62 millinats. 0.0006 nats is the upper end of that, so the floor is
#: the one number in this file that was established before any arm was interpreted -- which, on a
#: corpus whose effects turn out to be a couple of millinats, is the difference between a result
#: and a coin flip.
COMMON = dict(geometry=GEOM, hours_per_run=0.12, device="cuda", data_licence=LICENCE,
              floors={"declared": 0.0006})
HEADROOM = ("RESOLUTION, MEASURED: five seeds of `seq` converge to 1.28988 nats/base with a seed "
            "sd of 0.40 millinats, and paired differences have sd 0.29-0.62 millinats. So the "
            "floor is ~0.0006 nats and a 2-millinat effect is comfortably resolvable -- this "
            "corpus is unusually quiet, not unusually hard. HEADROOM: the model finds 93 "
            "millinats below the order-0 entropy of 1.3825, twice what a 6-mer model finds (46), "
            "so the 6-mer figure is a floor on model capability and NOT the ceiling it first "
            "looked like. Judge an effect against the 93 the model found unaided. ")
BASELINES = ("TWO BASELINES, AND THE QUESTION IS ANSWERED. `seq` is 16 geometric planes base "
             "10000 (only 7 complete a rotation in 200 bases); `seq40` is base 40 (all 16 do). "
             "Measured at five seeds: seq40 is +0.12 millinats against seq, t=+0.92 -- "
             "INDISTINGUISHABLE. The mis-sizing does not cost anything on this corpus, so use "
             "`seq` and treat the audit as answered rather than open. If an arm's effect depends "
             "on which baseline it is read against, that is a finding and belongs in notes.md. ")
PROTOCOL = ("Method: docs/AUTORESEARCH-PROTOCOL.md stages 0 to 8. Stage 0 is IDEAS.md: every "
            "idea needs a verdict line in notes.md. Stage 6b is the combination stage -- stack "
            "what works and compare against the best SINGLE arm. Stage 8 is lessons for the "
            "primer, and this is the first round where the primer's route rule makes a "
            "falsifiable prediction BEFORE the runs. ")
SPECIFICITY = ("THE SPECIFICITY CONTROL IS THE DATA: run the same arm on the coding pack and on "
               "the intergenomic pack. Codon phase should pay on the first and do nothing on the "
               "second. Intergenomic is NOT the easier corpus -- it has more total headroom (53 "
               "millinats) and stronger nearest-neighbour structure; it simply has no comb. ")
LEAK = ("LEAKAGE: phase3 and phase21 are functions of the token index and carry no label "
        "information. A GC-content coordinate WOULD encode the label (54% coding vs 40% "
        "intergenomic). Say in notes.md which side of that line each coordinate you propose "
        "falls on. ")

NAME = "dna-r6"


def _spec(corpus, name, coords, sched, notes=""):
    return Spec(corpus, GEOM, sched, coords, task="read", name=name, notes=notes)


#: The calibration family exists to measure the floor, not to answer the question: both
#: baselines at five seeds, and the two routes for codon phase so the first read of each is
#: available at the same time as the spread that says whether it means anything.
CALIB = {
    "seq": _spec(CODING, "dna_seq", (SEQ,), CALIB_SCHED,
                 "Baseline, base 10000: comparable with every earlier campaign here."),
    "seq40": _spec(CODING, "dna_seq40", (SEQ40,), CALIB_SCHED,
                   "Baseline, base 40: all 16 planes turn at least once inside 200 bases."),
    "codon_rot": _spec(CODING, "dna_codon_rot", (SEQ, CODON_ROT), CALIB_SCHED,
                       "THE PREDICTION: period-3 rotation, frame-invariant."),
    "codon_emb": _spec(CODING, "dna_codon_emb", (SEQ, CODON_EMB), CALIB_SCHED,
                       "The arm the frame measurement says should be useless and the binding "
                       "argument says might not be. Two live hypotheses."),
}
#: The same four on the intergenomic pack: the specificity control, which is a comparison between
#: corpora and so needs its own family.
CALIB_CTRL = {k: dataclasses.replace(v, corpus=INTERGENOMIC,
                                     name=v.name.replace("dna_", "dna_ig_"))
              for k, v in CALIB.items()}

SEARCH = dict(CALIB, **{
    "codon_emb_shuf": _spec(CODING, "dna_codon_emb_shuf", (SEQ, CODON_EMB_SHUF), SEARCH_SCHED,
                            "codon_emb's values twin."),
    "helix_rot": _spec(CODING, "dna_helix_rot", (SEQ, HELIX_ROT), SEARCH_SCHED,
                       "The helical twist as a rotation at 10.5 bases, exactly."),
    "helix_emb": _spec(CODING, "dna_helix_emb", (SEQ, HELIX_EMB), SEARCH_SCHED,
                       "The helical twist as a 21-row table (two full turns)."),
    "codon_both": _spec(CODING, "dna_codon_both", (SEQ, CODON_ROT, CODON_EMB), SEARCH_SCHED,
                        "Stage 6b in advance: both routes for the same coordinate, to be read "
                        "against the better SINGLE route and not against the baseline."),
})
SEARCH = {k: dataclasses.replace(v, schedule=SEARCH_SCHED) for k, v in SEARCH.items()}

CAMPAIGNS = {
    f"{NAME}-calib": Campaign(
        name=f"{NAME}-calib", root=f"/mnt/ai/imprinter/runs/{NAME}-calib", corpus=CODING,
        schedule=CALIB_SCHED, budget_gpu_hours=8.0, seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 6 (DNA) CALIBRATION. Its job is the FLOOR: five seeds on both baselines, "
              f"so the pooled spread is known before any arm is interpreted. Gated on nothing. "
              f"{HEADROOM}{BASELINES}", **COMMON),
    f"{NAME}-ig-calib": Campaign(
        name=f"{NAME}-ig-calib", root=f"/mnt/ai/imprinter/runs/{NAME}-ig-calib",
        corpus=INTERGENOMIC, schedule=CALIB_SCHED, budget_gpu_hours=8.0,
        seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 6 (DNA) CALIBRATION, INTERGENOMIC. The specificity control's own floor. "
              f"{HEADROOM}{SPECIFICITY}", **COMMON),
    NAME: Campaign(
        name=NAME, root=f"/mnt/ai/imprinter/runs/{NAME}", corpus=CODING,
        schedule=SEARCH_SCHED, budget_gpu_hours=60.0, seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 6 (DNA) SEARCH: test split never evaluated. "
              f"{PROTOCOL}{HEADROOM}{BASELINES}{SPECIFICITY}{LEAK}", **COMMON),
    f"{NAME}-ig": Campaign(
        name=f"{NAME}-ig", root=f"/mnt/ai/imprinter/runs/{NAME}-ig", corpus=INTERGENOMIC,
        schedule=SEARCH_SCHED, budget_gpu_hours=30.0, seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 6 (DNA) SEARCH, INTERGENOMIC: the specificity control. Mirror here only "
              f"the arms that showed something on coding -- a full sweep of a corpus with no "
              f"comb in it buys nothing. {PROTOCOL}{HEADROOM}{SPECIFICITY}{LEAK}", **COMMON),
    f"{NAME}-confirm": Campaign(
        name=f"{NAME}-confirm", root=f"/mnt/ai/imprinter/runs/{NAME}-confirm", corpus=CODING,
        schedule=TEST_SCHED, budget_gpu_hours=20.0, seeds_available=(5, 6, 7, 8, 9),
        component_root=f"../{NAME}", adopt_schedule=True, single_family=True,
        notes=f"ROUND 6 (DNA) CONFIRM: one family, fresh seeds 5-9, test split evaluated. "
              f"{HEADROOM}{BASELINES}", **COMMON),
}
SPECS = {f"{NAME}-calib": CALIB, f"{NAME}-ig-calib": CALIB_CTRL, NAME: SEARCH}

if __name__ == "__main__":
    for name, camp in CAMPAIGNS.items():
        d = os.path.join(HERE, name)
        os.makedirs(os.path.join(d, "specs"), exist_ok=True)
        with open(os.path.join(d, "campaign.json"), "w") as f:
            f.write(camp.to_json())
        for arm, sp in SPECS.get(name, {}).items():
            with open(os.path.join(d, "specs", f"{arm}.json"), "w") as f:
                f.write(sp.to_json() + "\n")
        print(f"{name}: {camp.budget_gpu_hours:.0f} h at {camp.hours_per_run:.3f} h/run "
              f"= {camp.budget_gpu_hours / camp.hours_per_run:.0f} runs, "
              f"{len(SPECS.get(name, {}))} arms")
