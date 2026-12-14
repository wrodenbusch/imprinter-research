"""An embed injection that trains the model not to count on the geometry descriptor.

Identical to components/mlp_embed.py -- the same concatenation of channels and presence flags,
the same two-layer MLP with a zero-initialised output, the same decayed parameters -- with one
addition: during training the whole descriptor contribution is zeroed at a random fraction
``p_drop`` of positions, and what survives is rescaled by ``1 / (1 - p_drop)`` so the expected
contribution is unchanged. At evaluation the descriptor is always present.

This is ModDrop (Neverova et al.) applied to a side channel inside one model rather than across
modalities of a fusion model, and applied per position rather than per record: the main path
(residue index, rotary torsions, attention over the prefix) is never dropped.

Why: every arm of this campaign reaches its best validation loss near step 2,000 of 7,000, and
families 005, 009 and 010 show that adding channels to the descriptor no longer pays. The
binding constraint is overfitting, not what the descriptor is shown.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from imprinter import api


@api.injection(api=1, version=1, hook="embed", kinds=[api.Kind.METRIC, api.Kind.CYCLIC])
class AvailDropEmbed(nn.Module):
    def __init__(self, geometry, coords):
        super().__init__()
        self.coords = list(coords)
        self.names = [c.name for c in self.coords]
        self.widths = [int(c.width) for c in self.coords]
        args = dict(self.coords[0].allocation.args)
        hidden = int(args.get("hidden", 256))
        self.p_drop = float(args.get("p_drop", 0.2))
        w_in = 2 * sum(self.widths)
        g = torch.Generator().manual_seed(int(args.get("seed", 1234)))
        self.w1 = nn.Parameter(torch.randn(hidden, w_in, generator=g) * (1.0 / w_in ** 0.5))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.zeros(geometry.n_embd, hidden))

    def embed(self, pos, t):
        xs, ms = [], []
        for name in self.names:
            v = pos[name][:, :t].float()
            if v.dim() == 2:
                v = v[..., None]
            m = torch.isfinite(v)
            xs.append(torch.where(m, v, torch.zeros_like(v)))
            ms.append(m.float())
        x = torch.cat(xs + ms, dim=-1)
        any_present = torch.cat(ms, dim=-1).amax(-1, keepdim=True)
        h = F.gelu(F.linear(x, self.w1, self.b1))
        out = F.linear(h, self.w2) * any_present
        if self.training and self.p_drop > 0.0:
            keep = torch.rand(out.shape[:-1], device=out.device) >= self.p_drop
            out = out * keep[..., None].to(out.dtype) / (1.0 - self.p_drop)
        return out

    def decayed_parameters(self):
        return [self.w1, self.w2]
