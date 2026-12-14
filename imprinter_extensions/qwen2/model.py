"""Qwen2.5's forward pass, written from the published architecture, with the imprint's hooks.

The reference is `transformers`' ``Qwen2ForCausalLM``; this is a reimplementation rather than a
dependency, for the reasons in the package docstring. The details that silently corrupt a
from-scratch loader are spelled out, because each one was checked against the real checkpoint:

* **q, k and v all have biases.** Llama and most of its descendants do not, so code adapted from
  a Llama implementation loads 96 bias tensors' worth of nothing and is wrong by a constant per
  channel. ``o_proj`` has NO bias, and neither does any MLP projection.
* **grouped-query attention, 14 query heads over 2 key/value heads.** The 7:1 repeat is on the
  head axis; getting it wrong by using `expand` on the wrong axis produces a model that runs,
  trains, and is subtly incorrect.
* **the rotary base is 1,000,000**, not 10,000. Qwen2.5 raised it for long context, and the
  design note for this round said only "its rotary base" -- at 10,000 every angle past the first
  few positions is wrong and the loss is merely bad rather than broken.
* **rotary covers every channel of every head** (``partial_rotary_factor`` is 1.0): 64 of 64.
  See ``ROTARY_SHARES_POSITION_PLANES`` below -- this is the one place the architecture forces a
  decision rather than a transcription.
* **the embeddings are tied.** There is no ``lm_head`` tensor in the checkpoint; the output
  projection is ``embed_tokens.weight``. An untied copy would double the trainable parameters
  and quietly diverge from the published model as soon as anything fine-tunes.
* **RMSNorm, not LayerNorm**, eps 1e-6, and the block is sequential (not GPT-J's parallel form):
  ``x = x + attn(ln1(x)); x = x + mlp(ln2(x))``.
* **SwiGLU**: ``down(silu(gate(x)) * up(x))``, intermediate 4864.

Precision, stated rather than inherited, because this is where the project has been burned:

* **position angles are always formed in float32**, with autocast explicitly disabled. On the
  other pretrained backbone here, computing them under bf16 autocast moved a *frozen* model's
  validation loss by more than most coordinate effects this project has ever measured, and the
  only reason it was caught is that a zero-scale arm is supposed to be exactly zero. Qwen2.5's
  base of 1,000,000 makes this worse, not better: the angle for position 1,000 spans a far wider
  dynamic range than a base-10,000 model's, so the absolute error of a bf16 round is larger.
* everything else runs in whatever dtype the caller sets. ``RMSNorm`` accumulates in float32 and
  casts back, which is what the reference does, so a bf16 run matches the published behaviour
  rather than being gratuitously more accurate.
"""
from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional as F

#: Qwen2.5 spends every channel of every head on position (unlike ProGen2, which leaves half
#: free). So a ROTARY coordinate here cannot occupy channels position is not using -- there are
#: none. It **shares** position's planes, and because Qwen2's rotate-half convention pairs
#: ``(i, i + head_dim/2)`` exactly as ``imprinter.sites.rotary.apply_rotary`` does, sharing a
#: plane means *adding an angle* to it: rotations in a plane commute and compose additively, so
#: the coordinate's contribution is exactly ``theta_pos + theta_coord`` per plane.
#:
#: That is a real intervention in a pretrained model's position signal, not a free addition, and
#: it is the honest reading of "a rotary coordinate on Qwen2.5". It also makes this backbone the
#: first place in the project where a rotary coordinate *must* share rather than take spare
#: capacity -- which is an open question the primers record as unmeasured.
ROTARY_SHARES_POSITION_PLANES = True


class RMSNorm(nn.Module):
    """Qwen2's norm: no bias, no mean subtraction, and the reciprocal square root is taken in
    float32 before casting back -- which is what the reference does, so a reduced-precision run
    reproduces the published model rather than being accidentally better than it."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.to(torch.float32) * x).to(dt)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def position_angles(t: int, head_dim: int, base: float, device, dtype, shift=None):
    """Qwen2's position angles as (cos, sin), each (B or 1, T, head_dim) with the half duplicated.

    ``shift`` is ``(B, T)`` added to the token index before the angles are formed -- imprinter's
    POS_SHIFT route, which moves a token along the position line in the units the pretrained
    attention heads were trained on. ``None`` is the untouched model, bit for bit.

    **The autocast guard is load-bearing.** See the module docstring: formed under bf16 these
    angles are wrong by enough to change a frozen model's loss by more than a typical coordinate
    effect, and a base of 1,000,000 widens the dynamic range that has to survive the round.
    """
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device,
                                           dtype=torch.float32) / head_dim))
        idx = torch.arange(t, device=device, dtype=torch.float32)
        if shift is None:
            ang = idx[:, None] * inv[None, :]                              # (T, hd/2) float32
            ang = ang[None]                                                # (1, T, hd/2)
        else:
            ang = (idx[None, :] + shift.to(torch.float32))[..., None] * inv  # (B, T, hd/2)
        cos, sin = ang.cos(), ang.sin()
        return (torch.cat((cos, cos), -1).to(dtype), torch.cat((sin, sin), -1).to(dtype))


class Attention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int, base: float) -> None:
        super().__init__()
        self.n_head, self.n_kv_head = n_head, n_kv_head
        self.head_dim = n_embd // n_head
        self.base, self.reps = base, n_head // n_kv_head
        kv = n_kv_head * self.head_dim
        # q, k and v carry biases; o_proj does not. This asymmetry is Qwen2's, not a mistake.
        self.q_proj = nn.Linear(n_embd, n_head * self.head_dim, bias=True)
        self.k_proj = nn.Linear(n_embd, kv, bias=True)
        self.v_proj = nn.Linear(n_embd, kv, bias=True)
        self.o_proj = nn.Linear(n_head * self.head_dim, n_embd, bias=False)

    def forward(self, x: torch.Tensor, rot=None, bias=None, qk=None,
                pos_shift=None, vs=None, qks=None) -> torch.Tensor:
        from imprinter.sites.rotary import apply_rotary
        B, T, E = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        cos, sin = position_angles(T, self.head_dim, self.base, x.device, x.dtype, pos_shift)
        c, s = cos[:, None], sin[:, None]                          # (B|1, 1, T, hd)
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s

        if rot is not None:
            # The coordinate's rotation, composed onto position's own planes -- see
            # ROTARY_SHARES_POSITION_PLANES. `apply_rotary` uses the same (i, i + hd/2) pairing
            # Qwen2 does, so this adds the coordinate's angle to position's in each plane. At
            # zero-init cos is 1 and sin is 0, so the expression is exactly the identity and a
            # zero arm is bit-identical to no arm at all (asserted in the tests).
            cc, ss = rot
            q = apply_rotary(q, cc, ss)
            k = apply_rotary(k, cc, ss)

        # Grouped-query attention: each key/value head serves `reps` query heads. Repeat on the
        # head axis AFTER the rotation, so the rotation is computed once per kv head.
        if self.reps > 1:
            k = k.repeat_interleave(self.reps, dim=1)
            v = v.repeat_interleave(self.reps, dim=1)

        if qk is not None:
            aq, ak = qk
            if aq is not None:
                q = q + aq.to(q.dtype)
            if ak is not None:
                k = k + ak.to(k.dtype)
        # QK_SCALE after the additive routes, so the two compose predictably (as in the other
        # backbones here).
        if qks is not None:
            fq, fk = qks
            if fq is not None:
                q = q * fq.to(q.dtype)
            if fk is not None:
                k = k * fk.to(k.dtype)
        if vs is not None:
            v = v + vs.to(v.dtype)

        if bias is None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        else:   # sdpa takes a float mask or is_causal, not both
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            mask = bias.to(q.dtype).masked_fill(~causal, float("-inf"))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, E))


class MLP(nn.Module):
    """SwiGLU, no biases: ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, n_embd: int, inner: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(n_embd, inner, bias=False)
        self.up_proj = nn.Linear(n_embd, inner, bias=False)
        self.down_proj = nn.Linear(inner, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int, inner: int,
                 base: float, eps: float) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(n_embd, eps)
        self.self_attn = Attention(n_embd, n_head, n_kv_head, base)
        self.post_attention_layernorm = RMSNorm(n_embd, eps)
        self.mlp = MLP(n_embd, inner)

    def forward(self, x: torch.Tensor, rot=None, bias=None, qk=None,
                pos_shift=None, vs=None, qks=None, gate=None) -> torch.Tensor:
        a = self.self_attn(self.input_layernorm(x), rot, bias, qk, pos_shift, vs, qks)
        if gate is not None:                      # RESIDUAL_GATE: how much this block wrote
            a = a * gate.to(a.dtype)
        x = x + a
        m = self.mlp(self.post_attention_layernorm(x))
        if gate is not None:
            m = m * gate.to(m.dtype)
        return x + m


class FusedProjector(nn.Module):
    """MiniVLA's vision projector, shape for shape: ``prismatic/util/nn_utils.py``'s
    ``FusedMLPProjector`` with ``mlp_type="fused-gelu-mlp"``.

        Linear(fused, fused * 4) -> GELU -> Linear(fused * 4, llm) -> GELU -> Linear(llm, llm)

    Named ``projector.{0,2,4}`` so the published weights load by name with no mapping, which is
    the whole reason to match the architecture rather than invent a smaller head: a randomly
    initialised projector in front of a frozen language model is not the pretrained model, and
    the frozen arm is where this round's smallest effects live.
    """

    def __init__(self, fused: int, llm: int) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(fused, fused * 4, bias=True), nn.GELU(),
            nn.Linear(fused * 4, llm, bias=True), nn.GELU(),
            nn.Linear(llm, llm, bias=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(x)


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a trainable low-rank update: ``base(x) + (alpha/r) B(A(x))``.

    **Why this exists.** Fully fine-tuning this model needs about 8 GB of optimiser state for its
    521,584,768 parameters, and the cards here are 16 GB -- it fails even at micro_batch 1, with
    ~13.6 GB allocated at both 1 and 2, so the wall is the optimiser state and no batch size
    reaches past it. LoRA trains a few million parameters instead. It is NOT full fine-tuning,
    and a round using it must say so rather than claim this project's 7% fine-tuned figure.

    ``B`` is zero-initialised, so ``B(A(x))`` is exactly zero before training and the arm is
    **bit-identical** to the frozen model at step 0 -- adding an exact float zero is exact. That
    is asserted with ``torch.equal`` in the tests, not ``allclose``: an arm whose contribution
    should be zero once scored 0.062 nats BETTER than its baseline here because bf16 was
    corrupting position angles, and the only reason anyone noticed is that zero is supposed to be
    zero.

    ``A`` consumes RNG draws, so every adapter is created AFTER the base model is built and
    loaded. The frozen and fully-tuned arms create no adapters at all, so their initialisation is
    untouched either way; the tests check empirically that no arm id and no initial loss moves.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        import math
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False)
        self.b = nn.Linear(rank, base.out_features, bias=False)
        self.scale = float(alpha) / float(rank)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.b(self.a(x))


class Qwen2(nn.Module):
    """Qwen2.5 with the imprint. Weights are loaded from a safetensors file by name, so the same
    implementation serves the published base model and a VLA checkpoint's language half."""

    #: LoRA's own paper adapts the QUERY and VALUE projections and finds that sufficient, so that
    #: is the default here; a spec may name any subset of the four attention projections. The MLP
    #: is deliberately not in the default: it is the bulk of the parameters, and the point of this
    #: mode is fitting in 16 GB.
    LORA_TARGETS = ("q_proj", "v_proj")

    def __init__(self, spec: Any, imprint: Any, weights: str, cfg: dict, *,
                 freeze_base: bool, scored_ids: tuple[int, int] | None = None,
                 lora: bool = False) -> None:
        super().__init__()
        self.imprint = imprint                    # build() requires this exact attribute
        self.spec, self.freeze_base, self.cfg = spec, freeze_base, cfg
        self.scored_ids = scored_ids
        E, L = cfg["hidden_size"], cfg["num_hidden_layers"]
        H, KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.vocab = cfg["vocab_size"]
        self.tie = bool(cfg.get("tie_word_embeddings", True))

        # Per-position vectors (the vision features) are projected into the token embedding by
        # the VLA's own projector, loaded from the same checkpoint that produced the features.
        # Ignoring them would train on one reserved id's embedding at every patch position and
        # read as an ordinary null, which is why this refuses rather than degrades.
        self.cont_dim = int(getattr(spec.corpus, "continuous_dim", 0) or 0)
        self.vis_proj = None
        if self.cont_dim:
            self.vis_proj = FusedProjector(self.cont_dim, E)
            self._load_projector(spec.corpus)

        self.embed_tokens = nn.Embedding(self.vocab, E)
        self.layers = nn.ModuleList(
            Block(E, H, KV, cfg["intermediate_size"], float(cfg["rope_theta"]),
                  float(cfg["rms_norm_eps"])) for _ in range(L))
        self.norm = RMSNorm(E, float(cfg["rms_norm_eps"]))
        if not self.tie:
            self.lm_head = nn.Linear(E, self.vocab, bias=False)
        self._load(weights)
        if freeze_base:
            for n, p in self.named_parameters():
                if not n.startswith("imprint."):
                    p.requires_grad_(False)
        # LAST, and only when asked: the adapters' own initialisation draws from the RNG, so
        # anything built here must come after every base parameter exists and is loaded, or an
        # arm's id and initial loss would move for a reason unrelated to its imprint.
        self.lora = bool(lora)
        if self.lora:
            self._apply_lora(spec)

    def _apply_lora(self, spec: Any) -> None:
        """Freeze the pretrained weights and wrap the named projections in trainable adapters.

        The spec carries ``backbone_args`` -- ``rank``, ``alpha`` and ``targets`` -- so what was
        trained is recorded in the arm id rather than living in code or an environment variable.
        Two arms differing only in rank are two arms, which is the point.
        """
        from imprinter.api import ComponentError
        args = dict(getattr(spec, "backbone_args", {}) or {})
        rank = int(args.get("rank", 8))
        alpha = float(args.get("alpha", 2 * rank))
        targets = tuple(args.get("targets", self.LORA_TARGETS))
        allowed = ("q_proj", "k_proj", "v_proj", "o_proj")
        bad = [t for t in targets if t not in allowed]
        if bad or rank < 1 or not targets:
            raise ComponentError("COMPONENT_ARGS",
                                 f"qwen2_lora: rank={rank} targets={list(targets)}; rank must be "
                                 f">= 1 and targets a non-empty subset of {list(allowed)} (the "
                                 f"MLP is excluded on purpose -- it is most of the parameters and "
                                 f"this mode exists to fit in 16 GB)")
        # A LoRA arm trains the adapters and the imprint, nothing else. Freeze first, so a
        # target's own weight and bias stay frozen while its adapter does not.
        for n, p in self.named_parameters():
            if not n.startswith("imprint."):
                p.requires_grad_(False)
        self.lora_rank, self.lora_alpha, self.lora_targets = rank, alpha, targets
        for block in self.layers:
            for name in targets:
                base = getattr(block.self_attn, name)
                setattr(block.self_attn, name, LoRALinear(base, rank, alpha))

    # -- weights ---------------------------------------------------------------------------
    def _load(self, src: str | dict) -> None:
        """Load by name, refusing rather than partially filling.

        Two accepted shapes. A **path** to safetensors, whose names are `transformers`'
        (``model.layers.0.self_attn.q_proj.weight``) and map onto this module's tree by stripping
        the ``model.`` prefix. Or a **state dict already keyed by this module's own names**, which
        is how a prismatic VLA checkpoint arrives: its language half is nested inside a ``.pt``
        beside two vision towers, there is no safetensors file to point at, and the HF cache is
        read-only so no converted copy can be written. ``prismatic.language_state`` does that
        mapping and refuses on any tensor it cannot place.

        Either way, a tensor this implementation needs and the source lacks is a refusal: a
        silently half-loaded pretrained model is the single most expensive failure available here,
        because it trains and its loss merely looks poor.
        """
        from imprinter.api import ComponentError
        mine = dict(self.named_parameters())
        if isinstance(src, dict):
            w, path = src, "<state dict>"
            got = {k: v for k, v in w.items() if k in mine}
        else:
            from safetensors.torch import load_file
            w, path = load_file(src), src
            got = {}
            for k, v in w.items():
                name = k[len("model."):] if k.startswith("model.") else k
                if name in mine:
                    got[name] = v
        extra = sorted(set(w) - set(got)) if isinstance(src, dict) else []
        if extra:
            raise ComponentError("COMPONENT_UNRESOLVED",
                                 f"{path}: {len(extra)} tensors have nowhere to go ({extra[:6]}); "
                                 f"this implementation would ignore pretrained weights")
        # The imprint is not pretrained, and `vis_proj` is loaded separately from the VLA
        # checkpoint by `_load_projector` -- it is already populated by the time this runs, so
        # demanding it here would refuse every corpus that carries vision features, which is
        # exactly round 10's corpus.
        need = {n for n in mine
                if not n.startswith("imprint.") and not n.startswith("vis_proj.")}
        missing = sorted(need - set(got))
        if missing:
            raise ComponentError("COMPONENT_UNRESOLVED",
                                 f"{path}: no weights for {missing[:6]} ({len(missing)} tensors); "
                                 f"the checkpoint does not match this implementation")
        with torch.no_grad():
            for n, v in got.items():
                if tuple(mine[n].shape) != tuple(v.shape):
                    raise ComponentError("COMPONENT_UNRESOLVED",
                                         f"{path}: {n} is {tuple(v.shape)}, expected "
                                         f"{tuple(mine[n].shape)}")
                mine[n].copy_(v)

    def _load_projector(self, corpus: Any) -> None:
        """Load the projector from the checkpoint the corpus says produced its features.

        The pack records ``vision_checkpoint`` precisely so this is not a guess: the features and
        the projector that consumes them must come from the same model, and a mismatch is
        undetectable in the loss. Refused rather than randomly initialised -- see FusedProjector.
        """
        import glob
        import json
        from imprinter.api import ComponentError
        meta_path = os.path.join(corpus.pack, "meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        repo = meta.get("vision_checkpoint")
        if not repo:
            raise ComponentError("COMPONENT_UNRESOLVED",
                                 f"{corpus.name} carries per-position vectors but its pack does "
                                 f"not record vision_checkpoint, so the projector that consumes "
                                 f"them cannot be identified")
        pat = ("/home/will/.cache/huggingface/hub/models--" + repo.replace("/", "--")
               + "/snapshots/*/checkpoints/*.pt")
        hits = sorted(glob.glob(os.environ.get("IMPRINTER_MINIVLA_CKPT", "") or pat))
        if not hits:
            raise ComponentError("COMPONENT_UNRESOLVED",
                                 f"{repo} is not in the local cache, so the published projector "
                                 f"cannot be loaded; set IMPRINTER_MINIVLA_CKPT to the .pt")
        blob = torch.load(hits[0], map_location="cpu", weights_only=True, mmap=True)
        src = blob["model"]["projector"]
        mine = dict(self.vis_proj.named_parameters())
        got = {k[len("projector."):] if k.startswith("projector.") else k: v
               for k, v in src.items()}
        got = {("projector." + k): v for k, v in got.items()}
        missing = sorted(set(mine) - set(got))
        if missing:
            raise ComponentError("COMPONENT_UNRESOLVED",
                                 f"{hits[0]}: projector lacks {missing}; the checkpoint's "
                                 f"projector does not match this implementation")
        with torch.no_grad():
            for n, v in got.items():
                if n not in mine:
                    continue
                if tuple(mine[n].shape) != tuple(v.shape):
                    raise ComponentError("COMPONENT_UNRESOLVED",
                                         f"{hits[0]}: projector {n} is {tuple(v.shape)}, "
                                         f"expected {tuple(mine[n].shape)}")
                mine[n].copy_(v)

    def _continuous(self, idx: torch.Tensor, x: torch.Tensor,
                    cont: torch.Tensor | None) -> torch.Tensor:
        """REPLACE the token embedding at continuous positions, never add to it.

        The same rule as the bundled model: a position is either a symbol or a vector, so at a
        patch position the projected vision feature *is* the embedding and there is no discrete
        identity to perturb. For a corpus with no vectors this returns ``x`` itself after one
        truthy test, so the discrete path stays bit-identical rather than merely close.
        """
        if self.vis_proj is None or cont is None:
            return x
        where = idx == int(self.spec.corpus.continuous_id)
        if not bool(where.any()):
            return x
        v = self.vis_proj(cont.to(x.dtype))
        return torch.where(where.unsqueeze(-1), v, x)

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        """Tied embeddings: the output projection IS ``embed_tokens.weight``. The checkpoint
        ships no ``lm_head``, so an untied copy would both double the trainable parameters and
        diverge from the published model the moment anything fine-tunes."""
        return (F.linear(x, self.embed_tokens.weight) if self.tie else self.lm_head(x))

    # -- forward ---------------------------------------------------------------------------
    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                pos: dict[str, torch.Tensor] | None = None,
                cont: torch.Tensor | None = None,
                lengths: torch.Tensor | None = None):
        b, t = idx.shape
        x = self._continuous(idx, self.embed_tokens(idx), cont)
        e = self.imprint.embed_sum(pos, t)
        if e is not None:
            x = x + e.to(x.dtype)
        rot = self.imprint.rotate(t, pos, idx.device)
        bias = self.imprint.attn_bias(pos, t)
        qk = self.imprint.qk_sum(pos, t)
        shift = self.imprint.pos_shift(pos, t)
        vs = self.imprint.v_sum(pos, t)
        qks = self.imprint.qk_scale(pos, t)
        gate = self.imprint.residual_gate(pos, t)
        for block in self.layers:
            x = block(x, rot, bias, qk, shift, vs, qks, gate)
        x = self.norm(x)
        if targets is not None:
            logits = self._logits(x)
            if self.scored_ids is not None:          # score a contiguous id range only
                lo, hi = self.scored_ids
                logits = logits[..., lo:hi]
                targets = torch.where(targets < 0, targets, targets - lo)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=-1)
            return logits, loss
        logits = self._logits(x[:, [-1], :])
        if self.scored_ids is not None:
            lo, hi = self.scored_ids
            logits = logits[..., lo:hi]
        return logits, None

    # -- training --------------------------------------------------------------------------
    def configure_optimizers(self, weight_decay: float, learning_rate: float,
                             betas: tuple[float, float], device_type: str):
        """The bundled rule over the parameters that actually train: 2-D weights decay, the
        imprint does not unless its allocation says so. With a frozen base only the imprint is
        here, which is the point of the frozen arm."""
        import inspect
        params = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        imp = {id(p) for p in self.imprint.imprinter_parameters()}
        imp -= {id(p) for p in self.imprint.decayed_parameters()}
        decay = [p for _, p in params if p.dim() >= 2 and id(p) not in imp]
        nodecay = [p for _, p in params if p.dim() < 2 or id(p) in imp]
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": nodecay, "weight_decay": 0.0}]
        fused = "fused" in inspect.signature(torch.optim.AdamW).parameters and device_type == "cuda"
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas,
                                 **(dict(fused=True) if fused else {}))

    def trainable(self) -> tuple[int, int]:
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return tr, sum(p.numel() for p in self.parameters())
