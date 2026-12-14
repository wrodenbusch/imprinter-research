"""The ProGen2 forward pass, written from the published architecture (GPT-J's), with the
imprint's three hooks. See the package docstring for why this is not ``trust_remote_code``.

Reference details that silently corrupt a from-scratch loader, and are therefore spelled out:

* ``qkv_proj`` is one (3E, E) matrix. Its output is reshaped to (B, T, 8, 3E/8) and split into
  **query, value, key** -- that order, not q, k, v -- each (B, T, 8, E/8), then flattened back
  to (B, T, E) and viewed as (B, T, n_head, head_dim). The 8 is ``mp_num``, inherited from the
  mesh-transformer-jax port.
* position rotary is the interleaved convention: ``inv_freq`` over ``arange(0, rotary_dim, 2)``,
  sin/cos ``repeat_interleave(2)``, and ``rotate_every_two``. It applies to the first
  ``rotary_dim`` channels of each head; the rest pass through untouched.
* the block is parallel: ``h = ln_1(x); x = x + attn(h) + mlp(h)``, one LayerNorm per block.
* ``lm_head`` has a bias.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional as F


def _rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _pos_sincos(t: int, dim: int, device, dtype, shift=None):
    """ProGen2's own position angles, optionally with each token moved along the position line.

    ``shift`` is ``(B, t)`` added to the token index before the angles are formed, which is
    imprinter's POS_SHIFT route: the angle becomes ``(t + shift) * inv_freq`` and the relative
    angle between two tokens becomes ``(t_i - t_j) + (shift_i - shift_j)``, so the model reads
    the pair as nearer or further than their sequence separation -- in the units its attention
    heads were pretrained on. ``None`` is the unmodified model, bit for bit: the batch axis is
    only introduced when a shift is present.
    """
    inv = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    idx = torch.arange(t, device=device, dtype=torch.float32)
    # **The angles are formed with autocast OFF, and that is not a style preference.** This line
    # used to be ``torch.einsum("i,j->ij", idx, inv)``, and ``einsum`` is on autocast's
    # reduced-precision list -- so under the bf16 training context the position angles were
    # computed in bfloat16, where an index of 500 has an absolute precision of about 2. Measured
    # error against float32: **up to 1.64 radians**, a quarter turn, on a pretrained model whose
    # attention was trained on exact angles. Computing them in float32 instead moved a FROZEN
    # ProGen2 from 2.486 to 2.424 val nats and accuracy from 0.229 to 0.248, with nothing
    # trained -- larger than most coordinate effects this project has measured, and it silently
    # degraded the baseline of every ProGen2 run before this fix.
    #
    # ``mul`` happens to keep float32 where ``einsum`` does not, so the fix is also the simpler
    # expression; the explicit autocast guard is here so a future refactor cannot reintroduce it.
    with torch.autocast(device_type=idx.device.type, enabled=False):
        if shift is None:
            ang = idx[:, None] * inv[None, :]                             # (t, dim/2), float32
            sin, cos = ang.sin().repeat_interleave(2, -1), ang.cos().repeat_interleave(2, -1)
            return sin[None, :, None, :].to(dtype), cos[None, :, None, :].to(dtype)
        ang = (idx[None, :] + shift.to(torch.float32))[..., None] * inv   # (B, t, dim/2)
        sin, cos = ang.sin().repeat_interleave(2, -1), ang.cos().repeat_interleave(2, -1)
        return sin[:, :, None, :].to(dtype), cos[:, :, None, :].to(dtype)


def _apply_pos_rotary(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """``x`` (B, T, nh, hd): rotate the first ``sin.shape[-1]`` channels, pass the rest."""
    n = sin.shape[-1]
    rot, keep = x[..., :n], x[..., n:]
    rot = rot * cos + _rotate_every_two(rot) * sin
    return torch.cat((rot, keep), dim=-1)


class Attention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, rotary_dim: int) -> None:
        super().__init__()
        self.n_head, self.head_dim, self.rotary_dim = n_head, n_embd // n_head, rotary_dim
        self.qkv_proj = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: torch.Tensor, rot=None, bias=None, qk=None,
                pos_shift=None, vs=None, qks=None) -> torch.Tensor:
        from imprinter.nanogpt import apply_rotary
        B, T, E = x.shape
        mp = 8
        qkv = self.qkv_proj(x).reshape(B, T, mp, 3 * E // mp)
        q, v, k = torch.split(qkv, E // mp, dim=-1)          # query, VALUE, key: the reference order
        shape = (B, T, self.n_head, self.head_dim)
        q = q.reshape(B, T, E).view(shape)
        k = k.reshape(B, T, E).view(shape)
        v = v.reshape(B, T, E).view(shape)
        sin, cos = _pos_sincos(T, self.rotary_dim, x.device, x.dtype, pos_shift)
        q, k = _apply_pos_rotary(q, sin, cos), _apply_pos_rotary(k, sin, cos)
        q, k, v = (z.permute(0, 2, 1, 3) for z in (q, k, v))  # (B, nh, T, hd)
        if rot is not None:
            # The coordinate's planes: the channels position leaves free, with imprinter's own
            # rotate-half convention (nanogpt.apply_rotary), so the mechanism is identical to
            # the bundled backbone's.
            # The imprint's table spans head_dim/2 planes (unused planes sit at angle 0);
            # only the first (head_dim - rotary_dim)/2 of them fit the channels position leaves
            # free, which is what the plane budget check enforces.
            n, free = self.rotary_dim, (self.head_dim - self.rotary_dim) // 2
            c, s = (z[..., :free] for z in rot)
            q = torch.cat((q[..., :n], apply_rotary(q[..., n:], c, s)), dim=-1)
            k = torch.cat((k[..., :n], apply_rotary(k[..., n:], c, s)), dim=-1)
        if qk is not None:
            aq, ak = qk
            if aq is not None:
                q = q + aq.to(q.dtype)
            if ak is not None:
                k = k + ak.to(k.dtype)
        # QK_SCALE after the additive routes, so the two compose predictably. See
        # imprinter/sites/qk_scale.py: query-side alone is a per-token temperature, both sides
        # are an exact rank-1 multiplicative gate on the logits.
        if qks is not None:
            fq, fk = qks
            if fq is not None:
                q = q * fq.to(q.dtype)
            if fk is not None:
                k = k * fk.to(k.dtype)
        # VALUE_SUM: changes what is retrieved, not who attends. Applied after any spliced
        # external values above, so a cached chunk's values are coloured the same way a freshly
        # computed one is.
        if vs is not None:
            v = v + vs.to(v.dtype)
        if bias is None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        else:   # sdpa takes a float mask or is_causal, not both (as the bundled backbone does)
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            mask = bias.to(q.dtype).masked_fill(~causal, float("-inf"))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, T, E))


class MLP(nn.Module):
    def __init__(self, n_embd: int, inner: int) -> None:
        super().__init__()
        self.fc_in, self.fc_out = nn.Linear(n_embd, inner), nn.Linear(inner, n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_out(F.gelu(self.fc_in(x), approximate="tanh"))   # gelu_new


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, rotary_dim: int, eps: float) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, eps=eps)
        self.attn = Attention(n_embd, n_head, rotary_dim)
        self.mlp = MLP(n_embd, 4 * n_embd)

    def forward(self, x: torch.Tensor, rot=None, bias=None, qk=None,
                pos_shift=None, vs=None, qks=None, gate=None) -> torch.Tensor:
        h = self.ln_1(x)
        # GPT-J's parallel form: attention and MLP both read the SAME normalisation and their
        # outputs are summed. RESIDUAL_GATE scales each contribution by the same per-token
        # factor, exactly as it does in the bundled model's sequential form, so "the block wrote
        # less for this token" means the same thing in both. `gate` None is the untouched path.
        a, m = self.attn(h, rot, bias, qk, pos_shift, vs, qks), self.mlp(h)
        if gate is not None:
            a, m = a * gate.to(a.dtype), m * gate.to(m.dtype)
        return x + a + m


class ProGen2(nn.Module):
    """ProGen2-small with the imprint. Scores the 20 residue columns only, so nats/token are
    comparable with the from-scratch baselines."""

    def __init__(self, spec: Any, imprint: Any, weights: str, *, freeze_base: bool) -> None:
        super().__init__()
        from imprinter_extensions.progen import (LN_EPS, N_EMBD, N_HEAD, N_LAYER, PACK_TO_PROGEN,
                                                 ROTARY_DIM)
        self.imprint = imprint                      # build() requires this exact attribute
        self.spec, self.freeze_base = spec, freeze_base
        # A backbone with no projection for per-position vectors must REFUSE such a corpus rather
        # than silently ignore them: ignoring would train on the reserved id's embedding at every
        # continuous position and read as an ordinary null. This backbone cannot project, and the
        # reason is not an omission -- its embedding is pretrained over 32 protein tokens, and a
        # projector bolted on would change what those weights mean.
        if getattr(spec.corpus, "continuous_dim", 0):
            raise ValueError(
                f"{spec.corpus.name} carries per-position vectors (continuous_dim "
                f"{spec.corpus.continuous_dim}) and ProGen2 has no projection for them: its "
                f"embedding is pretrained over 32 protein tokens. Use a backbone that implements "
                f"the continuous projection.")
        self.wte = nn.Embedding(32, N_EMBD)
        self.h = nn.ModuleList(Block(N_EMBD, N_HEAD, ROTARY_DIM, LN_EPS) for _ in range(N_LAYER))
        self.ln_f = nn.LayerNorm(N_EMBD, eps=LN_EPS)
        self.lm_head = nn.Linear(N_EMBD, 32)
        self._load(weights)
        self.register_buffer("pack_to_progen", torch.tensor(PACK_TO_PROGEN, dtype=torch.long),
                             persistent=False)
        if freeze_base:
            for n, p in self.named_parameters():
                if not n.startswith("imprint."):
                    p.requires_grad_(False)

    def _load(self, path: str) -> None:
        from imprinter.api import ComponentError
        from safetensors.torch import load_file
        w = load_file(path)
        mine = dict(self.named_parameters())
        got = {}
        for k, v in w.items():
            name = k[len("transformer."):] if k.startswith("transformer.") else k
            if name in mine:
                got[name] = v
        missing = sorted(set(n for n in mine if not n.startswith("imprint.")) - set(got))
        if missing:
            raise ComponentError("COMPONENT_UNRESOLVED", f"{path}: no weights for {missing[:6]} "
                                 f"({len(missing)} tensors); the checkpoint does not match this "
                                 "implementation")
        with torch.no_grad():
            for n, v in got.items():
                if tuple(mine[n].shape) != tuple(v.shape):
                    raise ComponentError("COMPONENT_UNRESOLVED",
                                         f"{path}: {n} is {tuple(v.shape)}, expected "
                                         f"{tuple(mine[n].shape)}")
                mine[n].copy_(v)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                pos: dict[str, torch.Tensor] | None = None):
        b, t = idx.shape
        ids = self.pack_to_progen[idx.clamp(max=len(self.pack_to_progen) - 1)]
        x = self.wte(ids)
        e = self.imprint.embed_sum(pos, t)
        if e is not None:
            x = x + e.to(x.dtype)
        rot = self.imprint.rotate(t, pos, idx.device)
        bias = self.imprint.attn_bias(pos, t)
        qk = self.imprint.qk_sum(pos, t)
        # POS_SHIFT: move each token along ProGen2's own position line. The one route aimed at a
        # FROZEN model -- it changes an input the pretrained attention heads already use rather
        # than adding one they were never trained to read. None leaves the angles untouched.
        shift = self.imprint.pos_shift(pos, t)
        vs = self.imprint.v_sum(pos, t)
        qks = self.imprint.qk_scale(pos, t)
        gate = self.imprint.residual_gate(pos, t)
        for block in self.h:
            x = block(x, rot, bias, qk, shift, vs, qks, gate)
        x = self.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)[..., self.pack_to_progen]      # the 20 residue columns
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=-1)
        else:
            logits, loss = self.lm_head(x[:, [-1], :])[..., self.pack_to_progen], None
        return logits, loss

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
