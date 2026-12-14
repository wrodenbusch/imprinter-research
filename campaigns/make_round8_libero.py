"""Round eight: a coordinate with two dimensions.

Every coordinate this project has confirmed is **one-dimensional and temporal**: where in the bar
a note sits (4.3% perplexity on the chorales), where in the codon a base sits (0.22% on DNA). A
robot observation is two-dimensional. A patch has a *row* and a *column* in an image, and a
transformer handed a flattened sequence of patches has no idea of that layout unless something
tells it -- exactly the condition the chorales were in, with a geometry this project has never
tested.

**And there are two of them.** Each timestep carries an over-the-shoulder view and a wrist view.
Nothing in a flat sequence of 128 patches says where one image ends and the other begins; two
views of one scene are not one image.

## The record, and what is actually being predicted

    [64 over-the-shoulder patches] [64 wrist patches] [15 proprioception] [7 action] = 150

A patch position's identity is its **raw 16x16x3 pixels** as a vector -- no pretrained vision
tower, so the experiment is about the coordinate rather than about somebody else's features. Only
the **seven action positions are scored**, so ``val_nats_tok`` means *nats per predicted action
token* and is comparable with an action-accuracy figure. Unmasked, 143 of 150 positions would be
asking the model to predict "a patch comes next", which is free.

## The prediction, and why it is genuinely uncertain this time

`docs/ROUTES.md` says rotation for relations, embedding for absolutes. Here **both readings have a
case**, which is what makes the round worth running:

* *Relative*: what a policy needs from 2D layout is mostly "this patch is above/left of that one"
  -- a difference between positions, which is what a rotation exposes and what the DNA round
  confirmed the rotation route is for.
* *Absolute*: "this patch is at the edge of the image" or "this patch is the gripper's view
  centre" is a property of the position itself, which is what an embedding carries.

Round six is the first time the rule predicted correctly in advance. This is the first time it
does not obviously predict at all, and a coordinate that needs BOTH routes together would be a
new kind of result -- the Stage 6b combination arm exists for that and is not an afterthought.

## What this round can conclude

It is a **from-scratch** measurement, which is where this project's own three-regime result says
coordinates pay: ~20% perplexity from scratch, ~7% fine-tuned, 0.04% frozen. A frozen 7B VLA is
the regime where imprinting was worth almost nothing, so the question is asked where it can be
answered. A pretrained MiniVLA fine-tune against the same pack is a separate, later question.

It is also **offline**. Action-token loss is a proxy for what matters, which is whether the robot
completes the task. The simulator is installed and verified to reset and step under GPU
rendering, so closed-loop success rate is measurable -- and the plan is deliberately offline first
and rollouts only for the arms that showed something, because rollouts are slow and cannot resolve
small differences without many of them.

## Two honest limits

**One frame, no history.** Velocity is not observable from a single timestep, so some of the
action is unpredictable in principle and the floor is above zero for reasons that have nothing to
do with imprinting. That is fine for a paired contrast -- every arm faces it -- but it caps the
absolute number and must not be read as a modelling failure.

**Action dimension 6 is the gripper and takes exactly two values** over all 62,250 timesteps. It
gets two bins rather than 256, because a uniform tokeniser would spend eight bits on a one-bit
signal and silently inflate any accuracy averaged over dimensions. The other six dimensions have
337 to 701 distinct values and are genuinely continuous.
"""
import dataclasses
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from imprinter.campaign import Campaign                                            # noqa: E402
from imprinter.spec import (Coordinate, EmbedAllocation, ExtractorRef, Geometry,     # noqa: E402
                            InferenceMode, InferenceRule, Kind, Provenance,
                            RotaryAllocation, Schedule, Site, Spec)

import imprinter_extensions.libero as L                                             # noqa: E402

os.environ.setdefault("IMPRINTER_CACHE", "/mnt/ai/imprinter/cache")
PACK = "/mnt/ai/imprinter/packs/libero_spatial"
CORPUS = L.libero_corpus(PACK)
_META = json.load(open(os.path.join(PACK, "meta.json"))) if os.path.isdir(PACK) else {}

#: The same geometry as the chorale and DNA rounds, so a nats figure here sits in a series rather
#: than alone. The patch projection is 768 -> n_embd and is the one module the zero-init
#: discipline deliberately does not apply to: a patch's vector IS its identity.
GEOM = Geometry(8, 4, 384)

#: 150 positions a record and every record the same length, so nothing pads. ``records_per_step``
#: x 150 must fit ``token_budget``.
SEARCH_SCHED = Schedule(records_per_step=32, token_budget=8192, max_iters=6000,
                        learning_rate=6e-4, min_lr=6e-5, warmup_iters=200, lr_decay_iters=6000,
                        eval_interval=200, eval_records=2048, weight_decay=0.1, grad_clip=1.0,
                        betas=(0.9, 0.95), lr_smoked=True, compile=False, micro_batch=32,
                        eval_test_records=0, keep_checkpoints="best")
TEST_SCHED = dataclasses.replace(SEARCH_SCHED, eval_test_records=4096)


def _field(name: str, shift: int = 0) -> ExtractorRef:
    """``shift=0``, unlike every earlier corpus here, and the reason matters.

    Elsewhere a coordinate is read at ``shift=1`` so it describes the token being *predicted*.
    Here the coordinates describe the record's LAYOUT -- which image a patch came from, where in
    that image, which action dimension a slot holds. A layout is a property of the position
    itself, and shifting it by one would tell each position about its neighbour's role instead of
    its own, which is not a weaker version of the coordinate but a different and wrong one.
    """
    return ExtractorRef("field", params={"name": name, "shift": shift})


SEQ = Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                 RotaryAllocation(planes=16, spectrum="geometric", base=10000.0,
                                  presence=False, learned=False),
                 Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE),
                 width=1, range=L.RECORD_LEN - 1,
                 why="position in the record on 16 fixed geometric planes: the encoding a "
                     "standard transformer has, and the baseline every arm is read against")


def _emb(name: str, field: str, rows: int, why: str, kind=Kind.CATEGORICAL) -> Coordinate:
    """A learned table over a small integer field. ``bins=rows`` on ``[0, rows)`` is exact: the
    fields are materialised as floats, so value k lands in cell k and nowhere else. ABSENT (-1 in
    the field, NaN after the extractor) contributes a zero vector, which is what makes a
    coordinate that only exists at patch positions legal at all."""
    return Coordinate(name, _field(field), kind, Site.EMBED,
                      EmbedAllocation(rows=rows, init="zeros", bins=rows, lo=0.0,
                                      hi=float(rows)),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE),
                      width=1, range=rows - 1, why=why)


def _rot(name: str, field: str, period: float, why: str) -> Coordinate:
    """One rotary plane turning a full circle every ``period`` units of the field. For patch row
    and column the period is the grid side, so two patches in the same column sit at the same
    angle whatever row they are in -- the 2D analogue of what made period-3 work on DNA.

    **``presence=False``, and it was measured rather than assumed.** With ``presence=True`` the
    same arm costs **596 ms a step against 98** -- six times -- and produces an *identical* loss:
    5.8492 at step 0 and 4.1617 at step 200, to four decimal places, under both settings. The
    presence term adds a learned angle where the value is not ABSENT, and with ``learned=False``
    there is nothing to learn, so it buys nothing while still paying for a mask-dependent
    per-token angle on every position of every layer. A ``harmonic`` spectrum with one harmonic
    is equivalent again (103 ms, same loss), as the allocation's documentation implies.

    That is a property of the harness rather than of this corpus, and it applies to any rotary
    coordinate over a field that is absent somewhere. It belongs in the Stage 8 lessons.
    """
    return Coordinate(name, _field(field), Kind.CYCLIC, Site.ROTARY,
                      RotaryAllocation(planes=1, spectrum="period", period=period,
                                       presence=False, learned=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE),
                      width=1, range=int(period) - 1, why=why)


SIDE = L.IMG // L.PATCH
ROW_EMB = _emb("row_emb", "patch_row", SIDE,
               "which of the 8 patch rows, as a learned table: the absolute form of vertical "
               "position in the image")
COL_EMB = _emb("col_emb", "patch_col", SIDE,
               "which of the 8 patch columns, as a learned table")
ROW_ROT = _rot("row_rot", "patch_row", float(SIDE),
               "patch row as a rotation: exposes the vertical OFFSET between two patches rather "
               "than either patch's own row")
COL_ROT = _rot("col_rot", "patch_col", float(SIDE),
               "patch column as a rotation: the horizontal offset between two patches")
CAM_EMB = _emb("cam_emb", "camera", len(L.VIEWS),
               "over-the-shoulder or eye-in-hand. Nothing in a flat sequence of 128 patches says "
               "where one image ends and the other begins, and two views of one scene are not "
               "one image")
MOD_EMB = _emb("mod_emb", "modality", 3,
               "patch, proprioception or action: the coarsest structure in the record, and the "
               "control for the others -- if this alone explains the gain then the model was "
               "only missing where the blocks are, not where the patches are")
ACT_EMB = _emb("act_emb", "act_dim", L.N_ACTION,
               "which of the seven action dimensions a slot holds. They share one 256-bin "
               "vocabulary and are wildly different quantities -- three position deltas, three "
               "rotation deltas an order of magnitude smaller, and a binary gripper -- so only "
               "position distinguishes them")


def _arm(name, coords, sched, notes=""):
    return Spec(CORPUS, GEOM, sched, coords, task="read", name=f"libero_{name}", notes=notes)


def _arms(sched):
    return {
        "seq": _arm("seq", (SEQ,), sched,
                    "Baseline: position in the record, nothing else. An arm with no coordinates "
                    "is position-free and is NOT a baseline."),
        "rc_emb": _arm("rc_emb", (SEQ, ROW_EMB, COL_EMB), sched,
                       "2D patch position as two learned tables: the absolute reading."),
        "rc_rot": _arm("rc_rot", (SEQ, ROW_ROT, COL_ROT), sched,
                       "2D patch position as two rotations: the relative reading. Which of these "
                       "two wins is the round's question."),
        "cam_emb": _arm("cam_emb", (SEQ, CAM_EMB), sched,
                        "Which camera, alone. Cheap, and if it is most of the effect then the "
                        "round is about view separation rather than 2D layout."),
        "mod_emb": _arm("mod_emb", (SEQ, MOD_EMB), sched,
                        "Block structure alone: the control for every other arm."),
        "act_emb": _arm("act_emb", (SEQ, ACT_EMB), sched,
                        "Which action dimension, alone. The one arm that touches the scored "
                        "positions directly rather than the context."),
        "rc_emb_cam": _arm("rc_emb_cam", (SEQ, ROW_EMB, COL_EMB, CAM_EMB), sched,
                           "Stage 6b: full 2D identity of a patch -- row, column and view. Read "
                           "against the best SINGLE arm, never against the baseline."),
        "rc_both": _arm("rc_both", (SEQ, ROW_EMB, COL_EMB, ROW_ROT, COL_ROT), sched,
                        "Both routes for one coordinate. A coordinate that needs the absolute "
                        "AND the relative form together would be a new kind of result here, and "
                        "this is the arm that would show it."),
    }


ARMS = _arms(SEARCH_SCHED)
NAME = "libero-r8"

LAYOUT = (f"RECORD: {L.N_PATCH} patch positions (two {L.IMG}x{L.IMG} views at {L.PATCH}x"
          f"{L.PATCH}), {L.N_PROPRIO} proprioception tokens, {L.N_ACTION} action tokens = "
          f"{L.RECORD_LEN}. A patch's vector is its RAW PIXELS, not a pretrained encoder's "
          f"features. ONLY THE ACTION POSITIONS ARE SCORED (scored_ids={L.SCORED_IDS}), so "
          f"val_nats_tok is nats per predicted ACTION TOKEN. ")
SHIFT = ("COORDINATES ARE READ AT shift=0, unlike every earlier corpus here. They describe the "
         "record's LAYOUT -- which view a patch came from, where in that view, which action "
         "dimension a slot holds -- and a layout is a property of the position itself. Shifting "
         "by one would tell each position about its neighbour's role instead of its own. ")
LIMITS = ("LIMITS: one frame and no history, so velocity is unobservable and part of the action "
          "is unpredictable in principle -- the floor is above zero for reasons unrelated to "
          "imprinting. Action dim 6 (gripper) takes exactly two values over all 62,250 "
          "timesteps and gets 2 bins, not 256; the other six have 337-701 distinct values. "
          "Splits are by EPISODE (40/5/5 per task), never by timestep: consecutive frames of one "
          "demonstration are nearly identical and a timestep split would report memorisation as "
          "generalisation. ")
COST = ("COST NOTE, measured before the campaign: a rotary coordinate over a field that is "
        "ABSENT somewhere must set presence=False when learned=False. presence=True costs 596 ms "
        "a step against 98 -- SIX TIMES -- and changes the loss by nothing (5.8492 at step 0 and "
        "4.1617 at step 200 under both, to four decimal places). It pays for a mask-dependent "
        "per-token angle with nothing to learn. A property of the harness, not of this corpus. ")
PROTOCOL = ("Method: docs/AUTORESEARCH-PROTOCOL.md stages 0 to 8. Stage 6b (combination) is not "
            "an afterthought here: 2D position has a case for BOTH routes, so a coordinate that "
            "needs them together is a live hypothesis. Stage 8 is the lessons -- this is the "
            "first two-dimensional coordinate this project has tested. ")
LOOP = ("OFFLINE FIRST. Action-token loss is a proxy; task success in the simulator is the real "
        "metric and is available (LIBERO + robosuite + mujoco installed, reset and step verified "
        "under MUJOCO_GL=egl). Run rollouts only for arms that showed an offline effect: they "
        "are slow and cannot resolve small differences without many of them. ")

#: Measured, not guessed: 73 ms a step for the baseline, 81 for an embed arm, 98 for a rotation
#: arm, so 6,000 steps is eight to ten minutes. 0.2 h a run is honest with room to spare, and the
#: whole eight-arm five-seed search is about seven GPU-hours.
COMMON = dict(geometry=GEOM, hours_per_run=0.2, device="cuda", data_licence=L.LICENCE,
              floors={"declared": 0.01})
CAMPAIGNS = {
    NAME: Campaign(
        name=NAME, root=f"/mnt/ai/imprinter/runs/{NAME}", corpus=CORPUS,
        schedule=SEARCH_SCHED, budget_gpu_hours=60.0, seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 8 (LIBERO, from scratch) SEARCH: test split never evaluated. The first "
              f"TWO-DIMENSIONAL coordinate this project has tested. "
              f"{LAYOUT}{SHIFT}{LIMITS}{COST}{PROTOCOL}{LOOP}", **COMMON),
    NAME + "-confirm": Campaign(
        name=NAME + "-confirm", root=f"/mnt/ai/imprinter/runs/{NAME}-confirm", corpus=CORPUS,
        schedule=TEST_SCHED, budget_gpu_hours=30.0, seeds_available=(5, 6, 7, 8, 9),
        component_root=f"../{NAME}", adopt_schedule=True, single_family=True,
        notes=f"ROUND 8 (LIBERO) CONFIRM: one family, fresh seeds 5-9, held-out EPISODES. "
              f"{LAYOUT}{LIMITS}", **COMMON),
}
SPECS = {NAME: ARMS}

if __name__ == "__main__":
    if _META:
        print(f"pack: {_META['n_records']:,} records "
              f"({_META['n_train']:,}/{_META['n_val']:,}/{_META['n_test']:,}), "
              f"{_META['n_episodes']} episodes over {_META['n_tasks']} tasks, "
              f"{_META['n_continuous']:,} patch vectors")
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
