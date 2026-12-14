"""LIBERO robot demonstrations as a pack: image patches as vectors, actions as tokens.

**Why this corpus exists.** Every coordinate this project has confirmed has been one-dimensional
and temporal -- where in the bar a note sits, where in the codon a base sits. A robot observation
is **two-dimensional**: a patch has a row and a column in an image, and a transformer handed a
flattened patch sequence has no idea of that layout unless something tells it. That is the same
condition the chorales were in (position present, metrical phase invisible) with a geometry this
project has never tested.

**Trained from scratch, deliberately.** This project's own three-regime result is that a
coordinate is worth about 20% perplexity to a model trained from scratch, 7% to a fine-tuned one
and 0.04% to a frozen one. A frozen 7B VLA is the regime where imprinting was worth almost
nothing, so the question "do these coordinates carry anything" is asked where it can be answered,
and a pretrained fine-tune is a separate, later question against the same pack.

## One record is one timestep

    [64 agentview patches] [64 wrist patches] [15 proprioception tokens] [7 action tokens]
    = 150 positions

The patch positions carry the reserved continuous id and their vector is the **raw 16x16x3 patch**
scaled to [0, 1] -- not a pretrained encoder's features. The learned projection in front of the
backbone is then literally a vision transformer's patch embedding, which keeps the experiment
about the coordinate rather than about somebody else's vision tower, and keeps the pack honest:
the bytes are the pixels.

**Only the seven action positions are scored** (``scored_ids``). Unmasked, 143 of 150 positions
would be asking the model to predict "an image patch comes next", which is free, and the headline
nats/token would mostly measure how fast it learned the record's layout.

## The vocabulary, and the one place the standard recipe is wrong for this data

      0..255   action bins       SCORED. Dims 0-5 binned per-dimension between the 1st and 99th
                                percentile of the TRAIN split, 256 bins, sharing one id block so
                                position says which dimension -- OpenVLA's scheme.
    256..319   proprioception    15 channels, 64 bins each, same per-channel scheme.
          320  CONTINUOUS        the reserved id at a patch position.
          321   EOT / pad
    vocab_size 322

**Action dimension 6 is the gripper and takes exactly two values, -1 and +1** (checked over all
62,250 timesteps, not sampled). A uniform 256-bin tokeniser spends eight bits on a one-bit signal
and leaves 254 bins that can never occur, which also silently inflates any per-token accuracy
figure that averages over dimensions. So dim 6 gets two bins, and its ids are the first two of
the block. The other six dimensions genuinely are continuous: 337 to 701 distinct values each.

## Splits are by EPISODE, never by timestep

Consecutive frames of one demonstration are nearly identical, so a timestep-level split would put
a frame's own neighbours in train and report memorisation as generalisation. Whole episodes are
assigned, stratified by task so every split sees all ten tasks: 40 / 5 / 5 episodes per task,
400 / 50 / 50 overall.

## Provenance

LIBERO (Liu et al., 2023), the ``libero_spatial`` suite: 10 tasks x 50 human teleoperation
demonstrations = 500 episodes, 62,250 timesteps, two 128x128 RGB cameras (over-the-shoulder and
eye-in-hand) and a 7-DoF end-effector action per step. MIT licence. The simulator that produced
it is installed and verified to reset and step under GPU rendering, so a closed-loop success rate
is measurable for whatever the offline numbers single out.
"""
from __future__ import annotations

from imprinter import api

#: Image geometry. 128x128 at 16x16 gives 64 patches a view; the vector width is 16*16*3.
IMG = 128
PATCH = 16
PATCHES_PER_VIEW = (IMG // PATCH) ** 2
VIEWS = ("agentview_rgb", "eye_in_hand_rgb")
N_PATCH = PATCHES_PER_VIEW * len(VIEWS)
CONTINUOUS_DIM = PATCH * PATCH * 3

#: Proprioception channels, in record order. Names are the hdf5 keys they come from.
PROPRIO = (("ee_pos", 3), ("ee_ori", 3), ("gripper_states", 2), ("joint_states", 7))
N_PROPRIO = sum(n for _, n in PROPRIO)
N_ACTION = 7
#: The gripper dimension. Two values over the whole suite, so two bins rather than 256.
GRIPPER_DIM = 6
GRIPPER_BINS = 2
ACTION_BINS = 256
PROPRIO_BINS = 64

RECORD_LEN = N_PATCH + N_PROPRIO + N_ACTION

#: Id layout. Actions first so ``scored_ids`` is a prefix range and the scored block is obvious.
ACTION_LO, ACTION_HI = 0, ACTION_BINS
PROPRIO_LO, PROPRIO_HI = ACTION_HI, ACTION_HI + PROPRIO_BINS
CONTINUOUS_ID = PROPRIO_HI
EOT = CONTINUOUS_ID + 1
VOCAB_SIZE = EOT + 1
SCORED_IDS = (ACTION_LO, ACTION_HI)

RENDER = "libero_patches"
SUITE = "libero_spatial"
#: Episodes per task in each split. Stratified so every split sees all ten tasks.
SPLIT_EPISODES = {"train": 40, "val": 5, "test": 5}

#: Per-token fields, every one a function of the position WITHIN the record, so none can leak the
#: future -- the same discipline the chorale and DNA packs hold to.
#:
#: ``patch_row`` / ``patch_col``: where the patch sits in its image, 0..7, and ABSENT (-1) at a
#: non-patch position. THE coordinate this round exists to test: a flattened patch sequence
#: carries no 2D layout.
#: ``camera``: 0 over-the-shoulder, 1 eye-in-hand, ABSENT elsewhere. Two views of one scene are
#: not one image, and nothing in a flat sequence says where one ends.
#: ``modality``: 0 patch, 1 proprioception, 2 action. The coarsest possible structure.
#: ``act_dim``: which of the seven action dimensions, ABSENT elsewhere. The action block is seven
#: unlike quantities sharing one bin vocabulary, and only position distinguishes them.
FIELDS = {"patch_row": 1, "patch_col": 1, "camera": 1, "modality": 1, "act_dim": 1}

LICENCE = {"spdx": "MIT", "redistributable": False,
           "tags": ["robotics", "manipulation", "vla", "libero"],
           "attribution": "LIBERO (Liu et al., 2023), suite libero_spatial, MIT licence. "
                          "Demonstrations as distributed with the libero package."}


def _open(corpus):
    from imprinter.formats.fields import FieldStructure
    return FieldStructure.open(corpus.structure, corpus.pack, FIELDS)


@api.format(api=1, version=1, render=RENDER, layout="fields")
def libero_pack(corpus):
    """One timestep per record: two camera views as patch vectors, proprioception and action as
    tokens, and only the action positions scored."""
    return _open(corpus)


from imprinter_extensions.libero.build import build_suite                        # noqa: E402

libero_pack.build = build_suite


def libero_corpus(pack: str, *, files: dict | None = None):
    """The corpus for a built pack. ``files`` makes it content-addressed."""
    from imprinter.spec import Corpus
    return Corpus("libero_spatial", pack, pack, RENDER, RECORD_LEN, VOCAB_SIZE, EOT,
                  format="imprinter_extensions.libero:libero_pack", files=files or {},
                  continuous_dim=CONTINUOUS_DIM, continuous_id=CONTINUOUS_ID,
                  scored_ids=SCORED_IDS)
