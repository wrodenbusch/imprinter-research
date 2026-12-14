"""Load a prismatic VLA checkpoint's language half, with the architecture inferred from tensors.

Round 10 needs the *pretrained VLA's* language weights, not base Qwen2.5's. Without this, an arm
would train base Qwen2.5 under MiniVLA's vision features -- a different model answering a
different question, and one whose loss looks entirely ordinary. So this is a blocker rather than
a convenience.

**There is no architecture config to read.** The checkpoint ships a prismatic *training* config
(``data_root_dir``, ``run_id``, ``pretrained_checkpoint``, ...) and one ``.pt`` whose language
tensors are keyed ``model.llm_backbone.llm.*``. Everything below is therefore read off the
tensors, and the three values that cannot be are named, assumed, and corroborated.

What the tensors give, with no assumption at all:

    vocab_size, hidden_size    embed_tokens.weight                     (rows, cols)
    num_hidden_layers          the distinct layers.<N>. indices, asserted contiguous from 0
    intermediate_size          mlp.gate_proj.weight                    (rows)
    the GQA ratio              q_proj.weight rows / k_proj.weight rows

What they cannot give, because no weight's shape depends on it:

    head_dim (so the head counts)  q_proj is (hidden, hidden) for ANY factorisation of hidden
                                   into n_head * head_dim, so the split is invisible in shapes
    rope_theta                     used only to form angles at run time
    rms_norm_eps                   a scalar added inside the norm

Those three are taken from the Qwen2.5 family values and then **corroborated against the local
base Qwen2.5 config** (:func:`_corroborate`): every value that *is* inferable from the tensors
must equal that config's, and only then are the three non-inferable ones adopted from it. If the
shapes disagree the checkpoint is a different architecture and this refuses rather than guessing.
The rotary base matters most -- Qwen2.5 uses 1,000,000 and at the conventional 10,000 every angle
past the first few positions is wrong while the model still produces plausible output.

**The tie detection is a value check, not a presence check, and that is the trap here.** Base
Qwen2.5-0.5B ties its embeddings and ships no ``lm_head``. This checkpoint ships an ``lm_head``
whose weight is *byte-identical* to ``embed_tokens`` -- prismatic materialises the tied weight
when it saves. So "an lm_head exists, therefore untied" is the natural test and it is **wrong
here**: it would create a second independent parameter, and a fine-tuned arm would train the two
copies separately and diverge from the published model, which ties them. Hence
:func:`_tied`: an ``lm_head`` that equals the embedding means tied-and-materialised; one that
differs means genuinely untied.
"""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Any

from imprinter.api import ComponentError

#: Values no tensor's shape depends on. Adopted from the local base Qwen2.5 config when the
#: inferable values corroborate it; these literals are the fallback and the documented assumption.
ASSUMED = {"rope_theta": 1_000_000.0, "rms_norm_eps": 1e-6, "head_dim": 64}
#: The published base model whose config corroborates the assumptions above.
BASE_REPO = "Qwen/Qwen2.5-0.5B"
BASE_FALLBACK = "Qwen/Qwen2.5-0.5B-Instruct"
#: Where the language tensors live inside the blob, and the prefix to strip from their names.
COMPONENT, PREFIX = "llm_backbone", "llm."


def checkpoint_path(d: str) -> str | None:
    """The single ``.pt`` under ``d/checkpoints/``, or None when this is not that shape."""
    hits = sorted(glob.glob(os.path.join(d, "checkpoints", "*.pt")))
    return hits[0] if len(hits) == 1 else None


def is_prismatic(d: str) -> bool:
    """A prismatic run directory: a ``.pt`` under ``checkpoints/`` and a config with no
    architecture in it. Both halves matter -- the absent architecture is what distinguishes this
    from an ordinary checkpoint directory that happens to have a ``.pt`` beside it."""
    if checkpoint_path(d) is None:
        return False
    p = os.path.join(d, "config.json")
    if not os.path.exists(p):
        return True
    try:
        raw = json.load(open(p))
    except (OSError, ValueError):
        return False
    return "hidden_size" not in raw and "num_hidden_layers" not in raw


def _tied(state: dict, emb_key: str, head_key: str) -> bool:
    """Whether the output projection is the embedding. See the module docstring: this is a VALUE
    comparison because prismatic materialises the tied weight as a separate tensor, so presence
    alone says nothing."""
    import torch
    if head_key not in state:
        return True                       # no lm_head at all: tied, as base Qwen2.5 is
    a, b = state[emb_key], state[head_key]
    if tuple(a.shape) != tuple(b.shape):
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"lm_head is {tuple(b.shape)} but embed_tokens is {tuple(a.shape)}; "
                             f"the checkpoint is neither tied nor cleanly untied")
    return bool(torch.equal(a, b))


def _base_config() -> dict | None:
    """The local base Qwen2.5 config, for corroboration. None when it is not cached -- the
    assumptions then stand on their literals and :func:`infer` says so in its report."""
    from huggingface_hub import snapshot_download
    for repo in (BASE_REPO, BASE_FALLBACK):
        try:
            d = snapshot_download(repo, local_files_only=True, allow_patterns=["config.json"])
        except Exception:
            continue
        p = os.path.join(d, "config.json")
        if os.path.exists(p):
            return json.load(open(p))
    return None


def _corroborate(cfg: dict, inferred_keys: tuple[str, ...]) -> dict:
    """Check the inferred values against the local base config, then adopt its non-inferable ones.

    The logic is deliberately one-directional: the base config may only *supply* values that no
    tensor determines, and only after everything the tensors do determine has been shown to agree
    with it. A disagreement means this is not the architecture the assumptions came from, so it
    refuses -- the alternative is a loader that quietly applies Qwen2.5-0.5B's head split to some
    other model's weights.
    """
    base = _base_config()
    cfg["assumptions_corroborated"] = False
    if base is None:
        return cfg
    disagree = {k: (cfg[k], base[k]) for k in inferred_keys
                if k in base and cfg[k] != base[k]}
    if disagree:
        raise ComponentError(
            "COMPONENT_UNRESOLVED",
            f"this checkpoint's tensors disagree with {BASE_REPO}'s architecture "
            f"({disagree}); head split, rope_theta and rms_norm_eps cannot be assumed from it")
    for k in ("rope_theta", "rms_norm_eps"):
        if k in base:
            cfg[k] = base[k]
    if "num_attention_heads" in base and "num_key_value_heads" in base:
        hd = cfg["hidden_size"] // base["num_attention_heads"]
        if cfg["_q_out"] % hd == 0 and cfg["_kv_out"] % hd == 0:
            cfg["num_attention_heads"] = base["num_attention_heads"]
            cfg["num_key_value_heads"] = base["num_key_value_heads"]
            cfg["assumptions_corroborated"] = True
    return cfg


def infer(state: dict) -> dict:
    """The architecture, read off the language tensors. ``state`` is keyed by OUR module names."""
    emb = state.get("embed_tokens.weight")
    if emb is None:
        raise ComponentError("COMPONENT_UNRESOLVED",
                             "no embed_tokens.weight among the language tensors")
    vocab, hidden = int(emb.shape[0]), int(emb.shape[1])

    idx = {int(m.group(1)) for k in state if (m := re.match(r"layers\.(\d+)\.", k))}
    if not idx or idx != set(range(len(idx))):
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"layer indices are {sorted(idx)[:8]}...; expected 0..n-1 contiguous")
    n_layer = len(idx)

    def need(name: str):
        if name not in state:
            raise ComponentError("COMPONENT_UNRESOLVED", f"missing {name} in the checkpoint")
        return state[name]

    inner = int(need("layers.0.mlp.gate_proj.weight").shape[0])
    q_out = int(need("layers.0.self_attn.q_proj.weight").shape[0])
    kv_out = int(need("layers.0.self_attn.k_proj.weight").shape[0])
    if q_out % kv_out:
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"q_proj is {q_out} wide and k_proj {kv_out}; not a whole GQA ratio")

    hd = ASSUMED["head_dim"]
    if q_out % hd or kv_out % hd or q_out != hidden:
        raise ComponentError(
            "COMPONENT_UNRESOLVED",
            f"q_proj {q_out} / k_proj {kv_out} are not a head_dim={hd} split of hidden {hidden}; "
            f"head_dim is not inferable from tensor shapes, so this refuses rather than guess")
    cfg = {"hidden_size": hidden, "num_hidden_layers": n_layer, "intermediate_size": inner,
           "vocab_size": vocab, "num_attention_heads": q_out // hd,
           "num_key_value_heads": kv_out // hd,
           "tie_word_embeddings": _tied(state, "embed_tokens.weight", "lm_head.weight"),
           "rope_theta": ASSUMED["rope_theta"], "rms_norm_eps": ASSUMED["rms_norm_eps"],
           "_q_out": q_out, "_kv_out": kv_out}
    cfg = _corroborate(cfg, ("hidden_size", "num_hidden_layers", "intermediate_size",
                             "vocab_size"))
    for k in ("_q_out", "_kv_out"):
        cfg.pop(k, None)
    return cfg


def language_state(d: str) -> dict:
    """The language half, keyed by this implementation's own parameter names.

    Every source tensor is accounted for: the ``llm.`` prefix and the ``model.`` inside it are
    stripped, and anything left unmapped is a refusal rather than a silent skip. A half-loaded
    pretrained model trains and merely looks poor, which is the most expensive failure available
    here.
    """
    import torch
    p = checkpoint_path(d)
    if p is None:
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"{d}: expected exactly one checkpoints/*.pt")
    blob = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    model = blob.get("model") if isinstance(blob, dict) else None
    if not isinstance(model, dict) or COMPONENT not in model:
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"{p}: no model[{COMPONENT!r}]; not a prismatic VLA checkpoint")
    src, out, unmapped = model[COMPONENT], {}, []
    for k, v in src.items():
        if not k.startswith(PREFIX):
            unmapped.append(k)
            continue
        name = k[len(PREFIX):]
        name = name[len("model."):] if name.startswith("model.") else name
        out[name] = v
    if unmapped:
        raise ComponentError("COMPONENT_UNRESOLVED",
                             f"{p}: {len(unmapped)} language tensors outside {PREFIX!r} "
                             f"({unmapped[:4]}); the checkpoint layout is not the expected one")
    return out


def read(d: str) -> tuple[dict, dict]:
    """``(cfg, state)`` for a prismatic directory: the inferred architecture and the weights."""
    state = language_state(d)
    cfg = infer(state)
    if cfg["tie_word_embeddings"]:
        # The materialised duplicate is not ours to load: the output projection IS the embedding.
        state.pop("lm_head.weight", None)
    return cfg, state


def describe(d: str) -> dict:
    """What was inferred and what was assumed, for a report or a test to assert on."""
    cfg, state = read(d)
    return {"checkpoint": checkpoint_path(d), "config": cfg, "n_tensors": len(state),
            "inferred": ["hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size",
                         "tie_word_embeddings", "gqa_ratio"],
            "assumed": ["head_dim (so the head counts)", "rope_theta", "rms_norm_eps"],
            "assumptions_corroborated": cfg.get("assumptions_corroborated", False)}
