"""Shuffled controls for the environment descriptor of dih_env_win_mlp (families 004, 006).

Each ``*_shuf`` coordinate computes exactly the values of its twin (copied verbatim from env.py,
envx.py and window.py, which are pinned and cannot be imported), permutes the per-residue rows
within the record with one permutation per record (seeded by ``seed`` and the record length, so
every control coordinate of a record moves rows the same way, keeping each residue's descriptor
whole), and then applies the shift. ``of`` names the coordinate each one controls for.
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


def _base_hse(rec, *, radius=13.0, shift=1):
    """Half-sphere exposure (Hamelryck 2005, C-alpha form): neighbours within ``radius`` on the
    side-chain side (up) and the opposite side (down)."""
    x = np.asarray(rec.fields["coords"], np.float32)
    up, down = _hse(x, radius)
    return np.stack([_shift(up, shift), _shift(down, shift)], 1)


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


def _base_octants(rec, *, r_in=0.0, r_out=10.0, scale=0.25, shift=1):
    """Neighbour counts in the 8 octants of the local frame, within the shell [r_in, r_out)."""
    x = np.asarray(rec.fields["coords"], np.float32)
    valid, dist, loc, mask = _local(x)
    sel = mask & (dist >= r_in) & (dist < r_out)
    o = (loc[..., 0] > 0) * 4 + (loc[..., 1] > 0) * 2 + (loc[..., 2] > 0)
    v = np.stack([(sel & (o == k)).sum(1) for k in range(8)], 1) * scale
    return _out(v, valid, shift)


def _base_radial(rec, *, radii=(6.0, 8.0, 10.0, 12.0, 14.0, 18.0), scale=0.1, shift=1):
    """Neighbour counts within each radius."""
    x = np.asarray(rec.fields["coords"], np.float32)
    valid, dist, loc, mask = _local(x)
    v = np.stack([(mask & (dist < r)).sum(1) for r in radii], 1) * scale
    return _out(v, valid, shift)


def _base_nearest(rec, *, first=0, k=3, min_sep=3, scale=0.1, shift=1):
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


def _base_ca_virtual(rec, *, shift=1):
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


def _base_dih_window(rec, *, offsets=(-2, -1), shift=1):
    """sin, cos of phi and psi of residue p + o for each offset o, where p = t + shift is the
    predicted residue (width 4 per offset). NaN outside the chain or where unresolved."""
    dih = np.asarray(rec.fields["dihedral"], np.float64)
    n = len(dih)
    out = np.full((n, 4 * len(offsets)), np.nan)
    p = np.arange(n) + shift
    for k, o in enumerate(offsets):
        q = p + int(o)
        ok = (q >= 0) & (q < n)
        a = np.full((n, 2), np.nan)
        a[ok] = dih[q[ok]]
        out[:, 4 * k:4 * k + 4] = np.stack([np.sin(a[:, 0]), np.cos(a[:, 0]),
                                            np.sin(a[:, 1]), np.cos(a[:, 1])], 1)
    return out.astype(np.float32)


def _perm(n, seed):
    return np.random.default_rng(seed + 7919 * n).permutation(n)


def _shuffled(v0, shift, seed):
    v = v0[_perm(len(v0), seed)]
    return _shift(v, shift)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=2)
def hse_shuf(rec, *, radius=13.0, shift=1, seed=0, of="hse"):
    return _shuffled(_base_hse(rec, radius=radius, shift=0), shift, seed)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=8)
def octants_shuf(rec, *, r_in=0.0, r_out=10.0, scale=0.25, shift=1, seed=0, of=""):
    return _shuffled(_base_octants(rec, r_in=r_in, r_out=r_out, scale=scale, shift=0), shift, seed)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=6)
def radial_shuf(rec, *, radii=(6.0, 8.0, 10.0, 12.0, 14.0, 18.0), scale=0.1, shift=1, seed=0, of=""):
    return _shuffled(_base_radial(rec, radii=radii, scale=scale, shift=0), shift, seed)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=12)
def nearest_shuf(rec, *, first=0, k=3, min_sep=3, scale=0.1, shift=1, seed=0, of=""):
    return _shuffled(_base_nearest(rec, first=first, k=k, min_sep=min_sep, scale=scale, shift=0),
                     shift, seed)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=3)
def ca_virtual_shuf(rec, *, shift=1, seed=0, of=""):
    return _shuffled(_base_ca_virtual(rec, shift=0), shift, seed)


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=8)
def dih_window_shuf(rec, *, offsets=(-2, -1), shift=1, seed=0, of=""):
    return _shuffled(_base_dih_window(rec, offsets=offsets, shift=0), shift, seed)
