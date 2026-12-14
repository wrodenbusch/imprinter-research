"""ProGen2 as an imprinter backbone: a pretrained causal protein language model, with the
imprint's three hooks routed into it.

Why this exists. Everything imprinter has measured so far trains a 4.7M model from scratch, so
"a coordinate helps" could always mean "a small model learning sequences from nothing needs the
help". A pretrained protein language model already knows protein sequences. Putting the same
coordinates into one asks the sharper question: does the structure still buy anything once the
sequence prior is strong? (docs/prior-art/candidate-domains.md, the fine-tuning regime.)

The model. ``hugohrban/progen2-small`` at the revision pinned below: 12 layers, 16 heads, 1024
wide, 151M parameters, vocabulary of 32 single-character tokens, BSD-3-Clause. Its architecture
is GPT-J's: one LayerNorm per block with attention and MLP in parallel, a fused qkv projection,
and rotary position on part of each head.

**No remote code.** The repository ships ``modeling_progen.py``; loading it the usual way
(``trust_remote_code=True``) would execute the model author's Python inside the harness, which
is exactly what the component lint refuses elsewhere. The forward pass below is written here
from the published architecture (that file was read, never imported) and the weights are loaded
from ``model.safetensors`` by content. Two details are easy to get wrong and are called out at
the code: the fused projection splits as **query, value, key** over an 8-way interleave, and the
position rotary is the **interleaved ("every two") convention** on the first ``rotary_dim``
channels of each head.

The three hooks.

* ``embed_sum`` adds to the token embedding, exactly as in the bundled model.
* ``attn_bias`` adds to the attention logits, exactly as in the bundled model.
* ``rotate`` rotates the part of each head that position does **not** use. ProGen2 spends the
  first 32 of each head's 64 channels on sequence position; the remaining 32 carry no position
  signal, so coordinates rotate those, with imprinter's own rotate-half convention and its own
  learned steps. That leaves **16 planes** for coordinates (32 channels / 2), fewer than the
  generic ``head_dim / 2`` check allows, so ``PLANES_AVAILABLE`` is enforced here.
  Sequence position itself needs no coordinate here: the pretrained model already has it.

Comparability. The pack's 21-symbol vocabulary (20 residues + pad) is mapped onto ProGen2's
token ids, and the logits are restricted to those 20 residue columns, so the loss is a 20-way
choice per residue and nats/token are directly comparable with the from-scratch baselines.
Residues are fed without ProGen2's BOS and direction tokens, because prepending them would
shift every per-residue coordinate by one position; every arm shares that convention.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from imprinter import api
from imprinter.api import ComponentError

#: The pinned model: repository, revision, and the sha256 of the weights file.
REPO = "hugohrban/progen2-small"
REVISION = "43237a0b733c6629226a079266d2985c9fdce9b7"
WEIGHTS = "model.safetensors"
#: Architecture, from the pinned config.json (checked against the spec's geometry).
N_LAYER, N_HEAD, N_EMBD, ROTARY_DIM, N_POSITIONS = 12, 16, 1024, 32, 1024
LN_EPS = 1e-5
#: Rotary planes a coordinate may use: the channels of each head that position leaves free.
PLANES_AVAILABLE = (N_EMBD // N_HEAD - ROTARY_DIM) // 2
#: The pack's residue ids (meta.json ``stoi``: A..Y, then pad) as ProGen2 token ids.
PACK_LETTERS = "ACDEFGHIKLMNPQRSTVWY"
PROGEN_VOCAB = {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2, "1": 3, "2": 4, "A": 5, "B": 6, "C": 7,
                "D": 8, "E": 9, "F": 10, "G": 11, "H": 12, "I": 13, "K": 14, "L": 15, "M": 16,
                "N": 17, "O": 18, "P": 19, "Q": 20, "R": 21, "S": 22, "T": 23, "U": 24, "V": 25,
                "W": 26, "X": 27, "Y": 28, "Z": 29}
PACK_TO_PROGEN = [PROGEN_VOCAB[c] for c in PACK_LETTERS]
LICENCE = {"spdx": "BSD-3-Clause", "redistributable": False,
           "attribution": "ProGen2 (Nijkamp et al.); weights hugohrban/progen2-small.",
           "tags": ["protein", "protein-language-model"]}


def weights_path() -> str:
    """The pinned weights on this machine, fetched once and verified by sha256."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(REPO, WEIGHTS, revision=REVISION)
    want = os.environ.get("IMPRINTER_PROGEN_SHA256")
    if want:                                  # pinned by the campaign; else the revision pins it
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            raise ComponentError("DATA_MISMATCH", f"{REPO}@{REVISION}/{WEIGHTS}: sha256 "
                                 f"{h.hexdigest()[:12]} != pinned {want[:12]}")
    return p


def _check_geometry(spec: Any) -> None:
    g = spec.geometry
    got = (g.n_layer, g.n_head, g.n_embd)
    if got != (N_LAYER, N_HEAD, N_EMBD):
        raise ComponentError("COMPONENT_ARGS", f"{REPO} is {N_LAYER} layers, {N_HEAD} heads, "
                             f"{N_EMBD} wide; this spec's geometry is {got}. A pretrained "
                             "backbone cannot be reshaped: set the campaign's geometry to match.")
    planes = sum(c.allocation.planes * c.width for c in spec.coordinates
                 if c.site.value == "rotary")
    if planes > PLANES_AVAILABLE:
        raise ComponentError("COMPONENT_ARGS", f"{planes} rotary planes requested; {REPO} leaves "
                             f"{PLANES_AVAILABLE} free (position uses the first {ROTARY_DIM} of "
                             f"each {N_EMBD // N_HEAD}-channel head). Use fewer planes, or put "
                             "the coordinate on embed or logit_bias.")


def _module():
    from imprinter_extensions.progen import model as m
    return m


@api.backbone(api=1, version=1, mode="causal", heads=("next_token",))
def progen2_frozen(spec: Any, imprint: Any, **_: Any) -> Any:
    """ProGen2-small with every pretrained weight frozen: only the imprint trains. The
    LM-Design shape (a small trained module on a frozen protein language model), and the arm
    that isolates what the coordinate adds to an untouched sequence prior."""
    _check_geometry(spec)
    return _module().ProGen2(spec, imprint, weights_path(), freeze_base=True)


@api.backbone(api=1, version=1, mode="causal", heads=("next_token",))
def progen2_tuned(spec: Any, imprint: Any, **_: Any) -> Any:
    """ProGen2-small fine-tuned end to end: the pretrained weights train with the imprint."""
    _check_geometry(spec)
    return _module().ProGen2(spec, imprint, weights_path(), freeze_base=False)
