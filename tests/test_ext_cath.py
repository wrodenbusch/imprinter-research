"""The bundled cath extension (imprinter_extensions.cath): the CATH 4.2 pack read as a "fields"
structure, in parity with morphe's own loader (protein_data.ProteinPack, coord_shift=1)."""
import json
import os
import sys

import numpy as np
import pytest

pytest.importorskip("imprinter_extensions")

import torch  # noqa: E402

from imprinter import cache  # noqa: E402
from imprinter.formats import open_structure  # noqa: E402
from imprinter.pack import ImprintedPack  # noqa: E402
from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,  # noqa: E402
                            Provenance, RotaryAllocation, Site, Spec)
from tests.refs import CATH_PACK, GEOM, SCHED, cath_corpus, seq_coord  # noqa: E402

MORPHE = "/home/will/morphe-linear"


def coord(name, field_name, width, **params):
    return Coordinate(name, ExtractorRef("field", params={"name": field_name, **params}),
                      Kind.METRIC, Site.ROTARY, RotaryAllocation(1, presence=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=width)


#: morphe's coordinate name -> our field name (protein_data.COORD_ARRAYS).
MORPHE_FIELDS = {"burial": "burial", "sse": "sse_elem", "sse_off": "sse_off",
                 "sse_class": "sse_class", "dihedral": "dihedral", "xyz": "coords"}
CATH_SPLITS = {"train": (0, 18024), "val": (18024, 18632), "test": (18632, 19752)}


#: Where the Hub-built pack (imprinter_extensions/cath/source.json) is materialised on this machine.
LIVE_DATA = "/mnt/ai/imprinter/cache/data"


def hub_built():
    """The Hub-built corpus, read where it already is; skipped (never fetched or built) when
    source.json's pack is not materialised here."""
    from imprinter import data
    from imprinter.spec import Corpus
    from imprinter_extensions import cath
    with open(os.path.join(os.path.dirname(cath.__file__), "source.json")) as f:
        s = json.load(f)
    out = os.path.join(LIVE_DATA, data.data_id(s["files"])[:16])
    probe = Corpus("cath42", out, out, "residues", s["block_size"], s["vocab_size"], s["eot"],
                   format="imprinter_extensions.cath:cath_pack", source=s["source"],
                   source_files=s["source_files"], files=s["files"])
    if not data.matches(probe):
        pytest.skip(f"the Hub-built CATH pack is not materialised at {out}")
    corpus = cath.hub_corpus(root=LIVE_DATA)            # found in place and verified; writes nothing
    assert corpus == probe
    return corpus


@pytest.mark.skipif(not (os.path.isdir(CATH_PACK) and os.path.isdir(MORPHE)),
                    reason="the CATH pack or morphe-linear is absent")
@pytest.mark.filterwarnings("ignore:The given NumPy array is not writable:UserWarning")
@pytest.mark.parametrize("which", ["local", "hub"])
def test_cath_matches_morphe_loader(cache_dir, which):
    if MORPHE not in sys.path:
        sys.path.insert(0, MORPHE)
    import protein_data
    corpus = cath_corpus() if which == "local" else hub_built()
    assert open_structure(corpus).check() == []
    widths = {"burial": 1, "sse": 1, "sse_off": 1, "sse_class": 1, "dihedral": 2, "xyz": 3}
    cs = [coord(n, MORPHE_FIELDS[n], w) for n, w in widths.items()]
    grid = Coordinate("grid", ExtractorRef("fields", params={"names": ["sse_elem", "sse_off"]}),
                      Kind.METRIC, Site.ROTARY, RotaryAllocation(1, presence=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2)
    spec = Spec(corpus, GEOM, SCHED, (seq_coord(), *cs, grid), name="cath")
    for c in (*cs, grid):
        cache.build(corpus, c)
    cache.build(corpus, spec.coordinate("seq"))
    ours = ImprintedPack.for_spec(spec)
    theirs = protein_data.ProteinPack(CATH_PACK, coords=tuple(widths))
    assert ours.splits == theirs.splits == CATH_SPLITS
    rng = np.random.default_rng(0)
    for split, (lo, hi) in CATH_SPLITS.items():
        for _ in range(4):
            ix = sorted(rng.choice(np.arange(lo, hi), 5, replace=False).tolist())
            x1, y1, p1, _, _ = ours.get_batch_records(ix, torch.device("cpu"))
            x2, y2, p2 = theirs.get_batch_records(ix, torch.device("cpu"), coord_shift=1)
            assert torch.equal(x1, x2) and torch.equal(y1, y2), (split, ix)
            for n in widths:
                a = p1[n] if p1[n].dim() == 3 else p1[n][..., None]
                assert torch.allclose(a, p2[n], equal_nan=True, atol=0, rtol=0), (split, n, ix)
            ref = torch.cat([p2["sse"], p2["sse_off"]], -1)
            assert torch.allclose(p1["grid"], ref, equal_nan=True, atol=0, rtol=0), (split, ix)
