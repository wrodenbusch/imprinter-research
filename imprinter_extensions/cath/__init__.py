"""The CATH 4.2 pack morphe built, as a "fields" structure. A bundled extension, referenced as
``imprinter_extensions.cath:cath_pack``; the pack is read-only and its meta.json names no fields,
so the field set is declared here.

CATH 4.2 (the Ingraham et al. 2019 topology split, 18,024 / 608 / 1,120 chains) as morphe's
build_protein_pack.py wrote it to /mnt/ai/packs/cath42_v2: residues as tokens, per-residue
fields beside them. Floats (coords in angstrom, dihedral phi/psi in radians, burial) use NaN
for an unresolved residue; the integer secondary-structure arrays use -1."""
from __future__ import annotations

from imprinter import api

FIELDS = {"coords": 3, "dihedral": 2, "burial": 1, "sse_class": 1, "sse_elem": 1, "sse_off": 1,
          "resolved": 1}


@api.format(api=1, version=1, render="residues", layout="fields")
def cath_pack(corpus):
    from imprinter.formats.fields import FieldStructure
    return FieldStructure.open(corpus.structure, corpus.pack, FIELDS)


from imprinter_extensions.cath.build import build_pack  # noqa: E402

#: The public rows the pack is built from (research 2026-10-14 §1.1: equal on value to Ingraham's
#: chain_set.jsonl for all 19,752 in-split records).
SOURCE = "hf://datasets/cctien/protein_backbone_cath_4.2@97b8595ae231b564d24d6c33180116f31d351628"
LICENCE = {"spdx": "CC-BY-4.0", "redistributable": True, "tags": ["protein", "inverse-folding", "cath"],
           "attribution": "CATH 4.2 (CATH team, UCL; CC BY 4.0, https://www.cathdb.info). Split of "
                          "Ingraham et al. 2019, 'Generative models for graph-based protein design' "
                          "(MIT; notice in LICENSE-chain_set_splits.txt). Hub copy: cctien/protein_backbone_cath_4.2."}
cath_pack.build = build_pack


def hub_corpus(root: str | None = None):
    """The content-addressed CATH corpus (source.json): fetched from SOURCE and built by
    build_pack on first use, verified against its fingerprints every time."""
    import json, os
    from imprinter import data
    from imprinter.spec import Corpus
    with open(os.path.join(os.path.dirname(__file__), "source.json")) as f:
        s = json.load(f)
    c = Corpus("cath42", "", "", "residues", s["block_size"], s["vocab_size"], s["eot"],
               format="imprinter_extensions.cath:cath_pack", source=s["source"],
               source_files=s["source_files"], files=s["files"])
    return data.materialise(c, root=root)
