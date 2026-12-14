"""Richer per-residue environment descriptors from the whole C-alpha trace, in a local frame.

The frame at residue i: e1 is the approximate side-chain direction
(CA_i - CA_i-1) + (CA_i - CA_i+1), e2 is CA_i+1 - CA_i-1 made orthogonal to e1, e3 = e1 x e2.
Every function returns the predicted residue's value (``shift=1``), NaN where the residue, its
frame, or a value it needs is missing. Values are pre-scaled to roughly unit range.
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


def _frame(x):
    """(ok, frame (n, 3, 3) with rows e1, e2, e3; NaN where undefined)."""
    n = len(x)
    ok = ~np.isnan(x).any(1)
    f = np.full((n, 3, 3), np.nan, np.float64)
    if n < 3:
        return ok, f
    prev, nxt, mid = x[:-2].astype(np.float64), x[2:].astype(np.float64), x[1:-1].astype(np.float64)
    b = (mid - prev) + (mid - nxt)
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
    c = nxt - prev
    c = c - (c * b).sum(1, keepdims=True) * b
    c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
    f[1:-1, 0], f[1:-1, 1], f[1:-1, 2] = b, c, np.cross(b, c)
    return ok, f


def _local(x):
    """(valid (n,), dist (n, n), local (n, n, 3): neighbour j in residue i's frame, mask (n, n))."""
    ok, f = _frame(x)
    valid = ok & ~np.isnan(f).any((1, 2))
    xx = np.where(ok[:, None], x, 0.0).astype(np.float64)
    d = xx[None, :, :] - xx[:, None, :]
    dist = np.linalg.norm(d, axis=-1)
    loc = np.einsum("ijk,imk->ijm", d, np.nan_to_num(f))
    mask = ok[None, :] & valid[:, None]
    np.fill_diagonal(mask, False)
    return valid, dist, loc, mask


def _out(v, valid, shift):
    v = np.asarray(v, np.float32)
    v[~valid] = np.nan
    return _shift(v, shift)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=8)
def octants(rec, *, r_in=0.0, r_out=10.0, scale=0.25, shift=1):
    """Neighbour counts in the 8 octants of the local frame, within the shell [r_in, r_out)."""
    x = np.asarray(rec.fields["coords"], np.float32)
    valid, dist, loc, mask = _local(x)
    sel = mask & (dist >= r_in) & (dist < r_out)
    o = (loc[..., 0] > 0) * 4 + (loc[..., 1] > 0) * 2 + (loc[..., 2] > 0)
    v = np.stack([(sel & (o == k)).sum(1) for k in range(8)], 1) * scale
    return _out(v, valid, shift)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=6)
def radial(rec, *, radii=(6.0, 8.0, 10.0, 12.0, 14.0, 18.0), scale=0.1, shift=1):
    """Neighbour counts within each radius."""
    x = np.asarray(rec.fields["coords"], np.float32)
    valid, dist, loc, mask = _local(x)
    v = np.stack([(mask & (dist < r)).sum(1) for r in radii], 1) * scale
    return _out(v, valid, shift)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=12)
def nearest(rec, *, first=0, k=3, min_sep=3, scale=0.1, shift=1):
    """The (first+1)-th to (first+k)-th nearest neighbours at least ``min_sep`` apart in
    sequence: each one's unit direction in the local frame (3) and distance x scale (1)."""
    x = np.asarray(rec.fields["coords"], np.float32)
    valid, dist, loc, mask = _local(x)
    n = len(x)
    idx = np.arange(n)
    m = mask & (np.abs(idx[:, None] - idx[None, :]) >= min_sep)
    dd = np.where(m, dist, np.inf)
    order = np.argsort(dd, axis=1)[:, first:first + k]
    v = np.full((n, k, 4), np.nan)
    if order.shape[1] == k:
        rows = idx[:, None]
        dk = dd[rows, order]
        u = loc[rows, order] / np.maximum(dk, 1e-6)[..., None]
        v[..., :3], v[..., 3] = u, dk * scale
        v[~np.isfinite(dk)] = np.nan
    return _out(v.reshape(n, 4 * k), valid, shift)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=3)
def ca_virtual(rec, *, shift=1):
    """C-alpha virtual bond angle at i (cos) and virtual torsion i-1, i, i+1, i+2 (sin, cos)."""
    x = np.asarray(rec.fields["coords"], np.float64)
    n = len(x)
    v = np.full((n, 3), np.nan)
    if n >= 4:
        a, b, c, d = x[:-3], x[1:-2], x[2:-1], x[3:]
        u1, u2 = a - b, c - b
        cosang = (u1 * u2).sum(1) / (np.linalg.norm(u1, axis=1) * np.linalg.norm(u2, axis=1) + 1e-9)
        b1, b2, b3 = b - a, c - b, d - c
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        m1 = np.cross(n1, b2 / (np.linalg.norm(b2, axis=1, keepdims=True) + 1e-9))
        tor = np.arctan2((m1 * n2).sum(1), (n1 * n2).sum(1))
        v[1:-2, 0], v[1:-2, 1], v[1:-2, 2] = cosang, np.sin(tor), np.cos(tor)
    v = v.astype(np.float32)
    return _shift(v, shift)
