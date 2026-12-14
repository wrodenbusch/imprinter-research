"""Round 3's capacity twins: a pack field read exactly as the core ``field`` extractor reads it,
but declared as a CONTROL that names the coordinate it controls for.

Why a component and not the core ``field``: the family validator refuses a CONTROL coordinate
unless ``extract.params["of"]`` names a coordinate another arm holds, and ``field`` has no ``of``
parameter. The twins here are not shuffles -- a within-record shuffle of a per-record constant is
the identity -- but fields the pack generator already wrote from ANOTHER record (a fixed
derangement), so the only thing this reader adds is the declaration. ``of`` is not used in the
computation.
"""
import numpy as np

from imprinter.api import Kind, Lookahead, Provenance, coordinate


@coordinate(api=1, version=1, kind=Kind.METRIC, lookahead=Lookahead.BOUNDED,
            provenance=Provenance.CONTROL, dtype="float")
def other_record_field(rec, name="", of="", shift=1):
    """Field ``name``, shifted so position t carries token t+shift's value (as ``field``)."""
    v = np.asarray(rec.fields[name]).astype(np.float32)
    out = np.full(v.shape, np.nan, dtype=np.float32)
    if shift < len(v):
        out[: len(v) - shift] = v[shift:]
    return out
