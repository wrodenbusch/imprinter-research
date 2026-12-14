"""An embed injection: every coordinate routed to it is concatenated (NaN -> 0, plus a presence
flag per channel) and passed through a two-layer MLP to the residual stream. The output layer
starts at zero, so an arm is identical to its baseline at step 0; the output is zero where every
channel is absent. Weights are decayed (the model overfits early)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from imprinter import api


@api.injection(api=1, version=1, hook="embed", kinds=[api.Kind.METRIC, api.Kind.CYCLIC])
class MLPEmbed(nn.Module):
    def __init__(self, geometry, coords):
        super().__init__()
        self.coords = list(coords)
        self.names = [c.name for c in self.coords]
        self.widths = [int(c.width) for c in self.coords]
        args = dict(self.coords[0].allocation.args)
        hidden = int(args.get("hidden", 256))
        w_in = 2 * sum(self.widths)
        g = torch.Generator().manual_seed(int(args.get("seed", 1234)))
        self.w1 = nn.Parameter(torch.randn(hidden, w_in, generator=g) * (1.0 / w_in ** 0.5))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.zeros(geometry.n_embd, hidden))

    def embed(self, pos, t):
        xs, ms = [], []
        for name, w in zip(self.names, self.widths):
            v = pos[name][:, :t].float()
            if v.dim() == 2:
                v = v[..., None]
            m = torch.isfinite(v)
            xs.append(torch.where(m, v, torch.zeros_like(v)))
            ms.append(m.float())
        x = torch.cat(xs + ms, dim=-1)
        any_present = torch.cat(ms, dim=-1).amax(-1, keepdim=True)
        h = F.gelu(F.linear(x, self.w1, self.b1))
        return F.linear(h, self.w2) * any_present

    def decayed_parameters(self):
        return [self.w1, self.w2]
