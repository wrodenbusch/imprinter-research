"""Qwen2.5 as an imprinter backbone: the language half of a published VLA, with the imprint's
hooks routed into it.

Why this exists. Rounds 8 and 9 put coordinates into a 4.7M model trained from scratch on robot
demonstrations. Round 10 asks the same question of a real VLA, whose vision tower already carries
a 2D position embedding while the language model that predicts the actions sees 256 patches as a
flat run of positions. The design is `docs/design/minivla-round10.md`;
this module is item 1 of its three.

**No upstream dependency, and not `trust_remote_code`.** openvla-mini pins
`transformers==4.40.1` and `tokenizers==0.19.1`, which conflict with this environment, and
reaching inside attention requires our own forward pass regardless. The architecture below was
written from the published reference and the local config; the weights are loaded from
safetensors by name. `transformers` is **not** a dependency of this project and is not imported
here or in the tests -- the equivalence check compares against logits dumped by a separate
process (`tools/qwen2_reference.py`), so the trusted reference costs this environment nothing.

The hooks. All of them are routed, but two deserve a note:

* ``rotate`` **shares position's planes rather than taking spare ones.** Qwen2.5 spends all 64
  channels of every head on position, where ProGen2 leaves 32 free, so there is no unused
  capacity to rotate. Because Qwen2's rotate-half convention is the same ``(i, i + hd/2)``
  pairing imprinter uses, sharing a plane means adding an angle to it, exactly. See
  ``model.ROTARY_SHARES_POSITION_PLANES``. This makes the backbone the project's first instance
  of a rotary coordinate that must share -- which the primers record as an open question, so
  round 10 is where it gets answered rather than assumed.
* ``embed_sum`` adds to the token embedding as everywhere else, and is the design's chosen route
  for the patch-position arm.

Per-position vectors (the vision features) are projected by ``model.FusedProjector`` -- MiniVLA's
own projector, shape for shape, with the published weights loaded from the checkpoint the corpus
records as having produced its features. A randomly initialised projector in front of a frozen
language model is not the pretrained model, so a corpus whose checkpoint cannot be resolved is
refused rather than degraded.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any

from imprinter import api
from imprinter.api import ComponentError

#: The published base model, as a local snapshot. Round 10 will point `IMPRINTER_QWEN2_DIR` at a
#: VLA checkpoint's language half instead; the implementation is the same and the config is read
#: from whichever directory is named, so nothing here is specific to the base model.
DEFAULT_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
#: Architecture read from the config rather than hardcoded -- a VLA checkpoint's language half
#: has a larger vocabulary (extra action tokens) and must not need a code change.
CONFIG_KEYS = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
               "intermediate_size", "vocab_size", "rope_theta", "rms_norm_eps",
               "tie_word_embeddings")
LICENCE = {"spdx": "Apache-2.0", "redistributable": False,
           "attribution": "Qwen2.5 (Qwen team, Alibaba); weights Qwen/Qwen2.5-0.5B-Instruct.",
           "tags": ["language-model", "vla-backbone"]}


def pinned_checkpoint(spec: Any = None) -> str:
    """The checkpoint the CORPUS names, resolved to a local directory, or "" when it names none.

    The weights travel with the arm, not with the shell. A corpus whose pack recorded
    ``vision_checkpoint`` was built from that checkpoint's vision tower and projector, so its
    language half is the only one that makes the arm mean what the arm says.
    """
    if spec is None:
        return ""
    try:
        meta = json.load(open(os.path.join(spec.corpus.pack, "meta.json")))
        repo = str(meta.get("vision_checkpoint") or "")
    except Exception:
        return ""
    if not repo:
        return ""
    hits = sorted(glob.glob(os.path.join("/home/will/.cache/huggingface/hub",
                                         "models--" + repo.replace("/", "--"), "snapshots", "*")))
    if not hits:
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"the corpus names checkpoint {repo!r}, which is not in the local "
                             f"HuggingFace cache")
    return hits[-1]


def model_dir(spec: Any = None) -> str:
    """The directory holding the language weights.

    **The corpus wins over the environment.** This used to consult ``IMPRINTER_QWEN2_DIR`` alone,
    so a run that forgot to set it silently loaded base Qwen2.5 with a VLA's vision features and
    projector -- a mixed model that answers a different question while looking entirely normal.
    Measured when exactly that happened: 13.71 nats, against 9.38 for the right weights. So a
    corpus that records its checkpoint PINS it, and an environment variable that disagrees is an
    error rather than an override: one of the two is a mistake and the harness cannot tell which.
    """
    pin = pinned_checkpoint(spec)
    d = os.environ.get("IMPRINTER_QWEN2_DIR")
    if pin and d and os.path.realpath(d) != os.path.realpath(pin):
        raise ComponentError("COMPONENT_ARGS",
                             f"IMPRINTER_QWEN2_DIR={d} disagrees with the checkpoint this corpus "
                             f"was built against ({pin}). Unset the variable, or use a corpus "
                             f"built against those weights.")
    if pin:
        return pin
    if d:
        if not os.path.isdir(d):
            raise ComponentError("COMPONENT_ARGS", f"IMPRINTER_QWEN2_DIR={d} is not a directory")
        return d
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(DEFAULT_REPO, local_files_only=True,
                                 allow_patterns=["config.json", "model.safetensors"])
    except Exception as e:                        # not downloaded: say what to do, do not fetch
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"{DEFAULT_REPO} is not in the local HuggingFace cache ({e}). Set "
                             f"IMPRINTER_QWEN2_DIR to a checkpoint directory, or fetch the model "
                             f"once outside the harness.") from e


def config(d: str | None = None) -> dict:
    """The architecture: from the checkpoint's own ``config.json``, or inferred from the tensors
    when the directory is a prismatic VLA run that ships no architecture at all.

    Round 10 points ``IMPRINTER_QWEN2_DIR`` at a MiniVLA checkpoint, whose ``config.json`` is a
    *training* config -- run id, data root, resume step -- with no ``hidden_size`` in it. See
    ``prismatic.py``: everything that a tensor's shape determines is read off the tensors, and the
    three values that nothing determines are assumed and corroborated.
    """
    d = d or model_dir()
    from imprinter_extensions.qwen2 import prismatic
    if prismatic.is_prismatic(d):
        return prismatic.read(d)[0]
    p = os.path.join(d, "config.json")
    if not os.path.exists(p):
        raise ComponentError("COMPONENT_UNRESOLVED", f"{p}: no config.json beside the weights")
    raw = json.load(open(p))
    missing = [k for k in CONFIG_KEYS if k not in raw]
    if missing:
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"{p}: config lacks {missing}; not a Qwen2 checkpoint")
    cfg = {k: raw[k] for k in CONFIG_KEYS}
    if raw.get("model_type") not in (None, "qwen2"):
        raise ComponentError("COMPONENT_ARGS",
                             f"{p}: model_type is {raw['model_type']!r}, expected 'qwen2'")
    e, h = cfg["hidden_size"], cfg["num_attention_heads"]
    if e % h or h % cfg["num_key_value_heads"]:
        raise ComponentError("COMPONENT_ARGS",
                             f"{p}: hidden_size {e} and heads {h}/{cfg['num_key_value_heads']} "
                             f"do not divide evenly")
    return cfg


def weights_path(d: str | None = None) -> str:
    d = d or model_dir()
    p = os.path.join(d, "model.safetensors")
    if not os.path.exists(p):
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"{p}: no model.safetensors (sharded checkpoints are not supported "
                             f"by this loader yet)")
    return p


def weights(d: str | None = None):
    """What :class:`model.Qwen2` should load: a ``model.safetensors`` path for an ordinary Qwen
    directory, or an in-memory state dict for a prismatic VLA checkpoint.

    Two shapes rather than one because a prismatic checkpoint has no safetensors file to point at
    -- its language half lives inside a nested ``.pt`` alongside two vision towers -- and writing
    a converted copy out is not an option: the HF cache is read-only here.
    """
    d = d or model_dir()
    from imprinter_extensions.qwen2 import prismatic
    if prismatic.is_prismatic(d):
        return prismatic.read(d)[1]
    return weights_path(d)


def planes_available(cfg: dict | None = None) -> int:
    """Rotary planes a coordinate may use: ``head_dim / 2``, **shared with position**.

    Not the ProGen2 reading. There, position used half of each head and the free half was the
    budget. Here position uses all of it, so every plane a coordinate takes is a plane position
    is already in, and the coordinate's angle adds to position's. The budget is therefore the
    full ``head_dim / 2`` and the cost is a changed position signal rather than exhausted
    capacity -- which is the thing round 10 is for.
    """
    cfg = cfg or config()
    return (cfg["hidden_size"] // cfg["num_attention_heads"]) // 2


def _check_geometry(spec: Any, cfg: dict) -> None:
    g, got = spec.geometry, None
    want = (cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["hidden_size"])
    got = (g.n_layer, g.n_head, g.n_embd)
    if got != want:
        raise ComponentError("COMPONENT_ARGS",
                             f"this checkpoint is {want[0]} layers, {want[1]} heads, {want[2]} "
                             f"wide; this spec's geometry is {got}. A pretrained backbone cannot "
                             f"be reshaped: set the campaign's geometry to match.")
    planes = sum(c.allocation.planes * c.width for c in spec.coordinates
                 if c.site.value == "rotary")
    avail = planes_available(cfg)
    if planes > avail:
        raise ComponentError("COMPONENT_ARGS",
                             f"{planes} rotary planes requested; each head has {avail}. Note "
                             f"they are SHARED with position on this backbone (every channel is "
                             f"used by position), so a rotary coordinate adds its angle to "
                             f"position's rather than occupying spare capacity.")


def _module():
    from imprinter_extensions.qwen2 import model as m
    return m


def _build(spec: Any, imprint: Any, *, freeze_base: bool, lora: bool = False) -> Any:
    d = model_dir(spec)          # the spec's corpus pins the weights; see model_dir
    cfg = config(d)
    _check_geometry(spec, cfg)
    return _module().Qwen2(spec, imprint, weights(d), cfg, freeze_base=freeze_base, lora=lora)


@api.backbone(api=1, version=1, mode="causal", heads=("next_token",))
def qwen2_frozen(spec: Any, imprint: Any, **_: Any) -> Any:
    """Qwen2.5 with every pretrained weight frozen: only the imprint trains. The frozen regime,
    where this project measured a coordinate to be worth about 0.04% -- and a fine-tuned number
    means little without it beside it (round-10 design, Arms)."""
    return _build(spec, imprint, freeze_base=True)


@api.backbone(api=1, version=1, mode="causal", heads=("next_token",))
def qwen2_tuned(spec: Any, imprint: Any, **_: Any) -> Any:
    """Qwen2.5 fine-tuned end to end: the pretrained weights train with the imprint. The
    fine-tuned regime, which rounds 8 and 9 do not reach.

    **This does not fit on a 16 GB card.** 521,584,768 parameters need about 8 GB of optimiser
    state; it fails at micro_batch 1 and 2 alike with ~13.6 GB allocated, so the wall is the
    optimiser state and no batch size reaches past it. Use ``qwen2_lora`` there, and say which
    was used -- they are not the same regime."""
    return _build(spec, imprint, freeze_base=False)


@api.backbone(api=1, version=1, mode="causal", heads=("next_token",))
def qwen2_lora(spec: Any, imprint: Any, **_: Any) -> Any:
    """Qwen2.5 with the pretrained weights frozen and trainable low-rank adapters on the
    attention projections, plus the imprint. The fine-tuned regime as it fits on this hardware.

    ``spec.backbone_args`` carries ``rank`` (default 8), ``alpha`` (default 2*rank) and
    ``targets`` (default query and value, LoRA's own choice), so what was trained is part of the
    arm id rather than hidden in code. At step 0 the adapters contribute exactly zero and the arm
    is bit-identical to ``qwen2_frozen``; see ``LoRALinear``.

    **Not interchangeable with ``qwen2_tuned``.** A LoRA result does not license a claim about
    full fine-tuning, and this project's three-regime figure (about 7% fine-tuned) was not
    measured this way. A round using this must state the difference."""
    return _build(spec, imprint, freeze_base=False, lora=True)
