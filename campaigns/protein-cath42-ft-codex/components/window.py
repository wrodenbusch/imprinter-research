"""The backbone torsions of the predicted residue's sequence neighbours."""
import numpy as np
from imprinter import api


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float", width=8)
def dih_window(rec, *, offsets=(-2, -1), shift=1):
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
