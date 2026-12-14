"""Per-residue environment descriptors computed from the whole C-alpha trace.

Each is the predicted residue's value (``shift=1``: position t carries residue t+1), NaN where
the residue or a neighbour it needs is unresolved.
"""
import numpy as np
from imprinter import api


def _shift(v, shift):
    out = np.full_like(v, np.nan)
    if shift:
        out[: len(v) - shift] = v[shift:]
    else:
        out[:] = v
    return out


def _sidechain_dir(x):
    """Approximate C-alpha -> C-beta direction from the trace: (CA_i - CA_i-1) + (CA_i - CA_i+1),
    normalised. NaN at the chain ends and next to unresolved residues."""
    n = len(x)
    u = np.full((n, 3), np.nan, np.float32)
    if n >= 3:
        u[1:-1] = (x[1:-1] - x[:-2]) + (x[1:-1] - x[2:])
    norm = np.linalg.norm(u, axis=1, keepdims=True)
    return u / np.where(norm > 1e-6, norm, np.nan)


def _hse(x, radius):
    ok = ~np.isnan(x).any(1)
    u = _sidechain_dir(x)
    xx = np.where(ok[:, None], x, 0.0)
    d = xx[None, :, :] - xx[:, None, :]                      # d[i, j] = x_j - x_i
    dist = np.linalg.norm(d, axis=-1)
    near = (dist < radius) & ok[None, :] & ok[:, None]
    np.fill_diagonal(near, False)
    side = np.einsum("ijk,ik->ij", d, np.nan_to_num(u))
    up = (near & (side > 0)).sum(1).astype(np.float32)
    down = (near & (side <= 0)).sum(1).astype(np.float32)
    bad = ~ok | np.isnan(u).any(1)
    up[bad] = np.nan
    down[bad] = np.nan
    return up, down


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=2)
def hse(rec, *, radius=13.0, shift=1):
    """Half-sphere exposure (Hamelryck 2005, C-alpha form): neighbours within ``radius`` on the
    side-chain side (up) and the opposite side (down)."""
    x = np.asarray(rec.fields["coords"], np.float32)
    up, down = _hse(x, radius)
    return np.stack([_shift(up, shift), _shift(down, shift)], 1)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=2)
def hse_shuf(rec, *, radius=13.0, shift=1, seed=0, of="hse"):
    """Control: ``hse`` with its rows permuted within the record (fixed seed)."""
    x = np.asarray(rec.fields["coords"], np.float32)
    up, down = _hse(x, radius)
    v = np.stack([up, down], 1)
    perm = np.random.default_rng(seed + 7919 * len(v)).permutation(len(v))
    v = v[perm]
    return np.stack([_shift(v[:, 0], shift), _shift(v[:, 1], shift)], 1)
