"""MiniVLA: the published VLA's own inputs, as an imprinter corpus.

Items 2 and 3 of `docs/design/minivla-round10.md` — the vision
features and the action tokenisation. The corpus this builds is what the Qwen2 backbone
(item 1, `imprinter_extensions/qwen2/`) trains on for round 10.

**Everything here was read off the checkpoint and the published code, not the design doc**, which
turned out to be wrong or silent in four places; each is noted at the constant it concerns. The
checkpoint is `Stanford-ILIAD/minivla-libero90-prismatic` and the code is `/mnt/ai/vla/openvla-mini`.

A record is one timestep:

    [256 patch positions] [prompt tokens, variable] [7 action tokens]

**Only the action tokens are scored** (`SCORED_IDS`), so the prompt and the patches are context.
That is why the record may vary in length without any positional masking: the mask is by token
id, and a patch position's reserved id lies outside the scored range by construction.
"""
from __future__ import annotations

#: The checkpoint. The non-VQ variant deliberately: the VQ ones need `vq_bet_official` AND a
#: quantiser the published checkpoints do not ship, so their action tokeniser would have to be
#: trained by us and would not be the authors' (round-10 design, item 3).
CHECKPOINT = "Stanford-ILIAD/minivla-libero90-prismatic"
#: Its base VLM, whose LLM half is `Qwen/Qwen2.5-0.5B` -- the PURE model, not `-Instruct`.
#: `prismatic/models/backbones/llm/qwen25.py` maps `qwen25-0_5b-extra` to `Qwen/Qwen2.5-0.5B`.
#: Item 1 verified its implementation against `-Instruct` because that is what is in the local
#: cache; the architecture is identical, but a round-10 run must take its weights from the
#: checkpoint rather than from either HF snapshot.
BASE_LLM = "Qwen/Qwen2.5-0.5B"

# -- vision ---------------------------------------------------------------------------------
#: timm identifiers, from `DINOSigLIP_VISION_BACKBONES["dinosiglip-vit-so-224px"]`.
DINO = "vit_large_patch14_reg4_dinov2.lvd142m"
SIGLIP = "vit_so400m_patch14_siglip_224"
IMG = 224                      #: the tower's input size; LIBERO's frames are 128 and are resized UP
PATCH = 14                     #: 14x14 patches -> (224/14)^2 = 256 positions
GRID = IMG // PATCH            #: 16
N_PATCH = GRID * GRID          #: 256
DINO_DIM, SIGLIP_DIM = 1024, 1152
#: **Fused BEFORE the projector**, which is the deliberate part. The design freezes the vision
#: tower (730.9M of 1.39B parameters) and says nothing about the projector (27.6M), so storing
#: post-projector features would freeze the projector too -- an assumption the design does not
#: make and which a fine-tuned arm needs not to have. Cost: 2176 floats a patch rather than 896.
CONTINUOUS_DIM = DINO_DIM + SIGLIP_DIM        #: 2176
#: The features are the **second-to-last** block's patch tokens, not the final block's:
#: `dinosiglip_vit.py` monkey-patches `forward` to `get_intermediate_layers(n={len(blocks) - 2})`.
#: Taking the last block instead is a silent error -- the shapes are identical.
INTERMEDIATE_FROM_END = 2
#: Per-tower normalisation, from `timm.data.resolve_model_data_config` as the repo does.
DINO_MEAN, DINO_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIGLIP_MEAN, SIGLIP_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
#: `image_resize_strategy = "resize-naive"` for `prism-qwen25-dinosiglip-224px+0_5b`: a straight
#: resize to (224, 224) with each tower's own interpolation, then its own normalisation. NOT a
#: letterbox and NOT a crop, both of which the repo also implements for other models.
RESIZE = "resize-naive"
INTERPOLATION = "bicubic"
#: One view. This checkpoint is the non-wrist variant; `minivla-wrist-vq-...` is a different
#: checkpoint and would be a different pack. The existing `libero` pack uses two views, which is
#: the deliberate difference: that pack feeds a model trained from scratch, this one reproduces
#: a published model's inputs.
VIEWS = ("agentview_rgb",)

# -- the language model's vocabulary and the action tokens ------------------------------------
#: `len(tokenizer)` for the VLA: Qwen2.5's 151,665 plus the 256 `<|extra_i|>` tokens that
#: `materialize.py` adds (`num_extra_tokens: 256`). The ActionTokenizer uses THIS, not
#: `vocab_size`, when `use_extra=True`.
TOKENIZER_LEN = 151_921
#: Embedding rows in the checkpoint: `resize_token_embeddings(len(tokenizer), pad_to_multiple_of=64)`
#: rounds 151,921 up to 151,936. Verified against `llm.model.embed_tokens.weight`.
VOCAB_SIZE = 151_936
N_BINS = 256                   #: uniform action bins, `np.linspace(-1, 1, 256)`
#: The action token ids: `tokenizer_len - digitize(action)` for digitize in [1, 256].
#: These are exactly the 256 added `<|extra_i|>` tokens, which is why this checkpoint overwrites
#: no real vocabulary -- unlike OpenVLA, which takes Llama's least-used tokens.
ACTION_LO = TOKENIZER_LEN - N_BINS          #: 151,665
ACTION_HI = TOKENIZER_LEN                   #: 151,921, exclusive
#: Only these ids are scored. Everything else in a record -- patches, prompt -- is context.
SCORED_IDS = (ACTION_LO, ACTION_HI)
N_ACTION = 7                   #: 6 end-effector deltas plus the gripper
GRIPPER_DIM = 6

#: **The normaliser, and the design doc is wrong about it.** The doc says "per-dimension mean and
#: standard deviation"; that is `NormalizationType.NORMAL`, which this pipeline does not use.
#: `datasets.py:139` passes `BOUNDS_Q99`, so the published transform is
#:
#:     clip(2 * (x - q01) / (q99 - q01 + 1e-8) - 1, -1, 1)   where mask is True, else x unchanged
#:
#: applied with `libero_90`'s mask `[True]*6 + [False]` -- so the GRIPPER IS NOT NORMALISED, it
#: passes through raw and is binned as-is. Using mean/std would silently change what the
#: published model means, and the gripper would be wrong either way.
NORMALIZATION = "bounds_q99"
EPS = 1e-8

#: The prompt, from `QwenPromptBuilder` (prismatic, family "openvla") -- the Qwen chat template
#: the model was trained on. The system line is Qwen's own, NOT a generic "You are a helpful
#: assistant.": measured worth 0.185 nats, and it was wrong here until 2026-10-28.
SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
def prompt_text(instruction: str) -> str:
    """The prompt as the published model saw it at training time.

    The instruction is passed RAW. Training uses the raw `lang` field (`datasets.py:75`); only
    inference lowercases. For LIBERO it makes no difference -- task names are already lowercase
    once underscores become spaces -- but matching training is the rule, not matching inference.
    """
    return ("<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n"
            "<|im_start|>user\nWhat action should the robot take to "
            + instruction + "?<|im_end|>\n<|im_start|>assistant\n")

#: A reserved id for a position carrying a vision vector. It must be a real embedding row (the
#: discrete embedding is computed for the whole batch and overwritten at continuous positions),
#: and it must lie OUTSIDE `SCORED_IDS` so a patch is never a target. Row 151,921 is the first
#: of the 15 rows `pad_to_multiple_of=64` left unused by any token, so it collides with nothing.
CONTINUOUS_ID = TOKENIZER_LEN               #: 151,921
#: Likewise unused. Qwen's own `<|endoftext|>` is 151,643 and is inside no scored range, but a
#: padding id must never be a real token the model might predict.
EOT = TOKENIZER_LEN + 1                     #: 151,922

#: Episode-level splits, reused from the `libero` extension deliberately: consecutive frames of
#: one demonstration are nearly identical, so a timestep split reports memorisation as
#: generalisation. Round-robin by demo index, a pure function of the index.
SPLIT_EPISODES = {"train": 40, "val": 5, "test": 5}
FIELDS = {"patch_row": 1, "patch_col": 1, "modality": 1, "act_dim": 1}
RENDER = "minivla_dinosiglip"
SUITE = "libero_90"
#: apache-2.0, VERIFIED from the Hub repo's own card (`yifengzhu-hf/LIBERO-datasets`), not the
#: MIT that LIBERO's code carries -- the code and the demonstrations are licensed separately.
LICENCE = {"spdx": "apache-2.0", "redistributable": False,
           "attribution": "MiniVLA (Belkhale & Sadigh, 2024), checkpoint "
                          "Stanford-ILIAD/minivla-libero90-prismatic; LIBERO (Liu et al., 2023), "
                          "suite libero_90, demonstrations from "
                          "yifengzhu-hf/LIBERO-datasets (apache-2.0).",
           "tags": ["vla", "robot", "vision-language-action"]}
