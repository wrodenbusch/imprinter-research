"""The CATH 4.2 pack, built from the public Hub Parquet: a faithful port of morphe's
``build_protein_pack.py`` (/home/will/morphe-linear, ``build()`` at lines 190-311; the helpers and
constants at lines 42-188 are copied verbatim below). Only the input changes: Parquet rows instead
of JSON lines. The built pack is byte-identical to the one morphe wrote to /mnt/ai/packs/cath42_v2.

THREE PROPERTIES OF THE DATA THAT THE FORMAT HAS TO RESPECT.

*Unresolved residues are everywhere.* 6.4% of residues have no CA coordinate at all --
NaN in the source -- spread across 77% of chains. They are real residues with a known
identity and an unknown position, so they stay in the token stream and their coordinate is
marked ABSENT. Dropping them would silently rewrite the sequences the perplexity is measured
on; substituting a position would inject a fabricated location into every pairwise difference
that residue takes part in.

*The file is bigger than the split.* `chain_set.jsonl` holds 21,668 chains; the splits select
19,752 of them. A builder that walked the file would quietly train on 1,916 chains belonging
to no split, including whatever fold overlap that implies. Records are selected BY the splits
file, never by iteration order.

*The vocabulary is 21 symbols (20 standard residues + pad; B/O/U/X occur only in the 1,916 out-of-split records), not 20.* B, O, U and X appear (6, 1, 4 and 664 residues
respectively). They are kept rather than mapped to anything: collapsing them into X would be
a curation decision, and mapping X to a real residue would put fabricated labels into the
targets.

Here the rows arrive as Parquet, in any order and across any number of files (every
``*.parquet`` under the source root). They are selected and ordered by the split file exactly
as morphe orders them: train, then val, then test, each in the split file's own order. A name
that appears twice in the source is refused rather than resolved by whichever file came last.
A Parquet null inside a coordinate is read as NaN, as the JSON's NaN is.

Attribution: CATH 4.2 (CATH team, UCL; CC BY 4.0, https://www.cathdb.info); the split of
Ingraham et al. 2019, "Generative models for graph-based protein design" (MIT), bundled here as
``chain_set_splits.json``; the Hub copy by Chih-chan Tien, ``cctien/protein_backbone_cath_4.2``.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np

#: The published split (Ingraham et al. 2019), byte-identical to the file morphe built from.
SPLITS = os.path.join(os.path.dirname(__file__), "chain_set_splits.json")

# --- Copied verbatim from /home/will/morphe-linear/build_protein_pack.py, lines 42-188. ---
#: Neighbour radius for the burial count, and the core threshold, both from ESM-IF's
#: definition: a residue is "core" with >= 24 CA neighbours inside 10 A. CA-only, so it needs
#: nothing this dataset lacks, and it makes a burial-stratified breakdown comparable to a
#: published one rather than to a convention invented here.
BURIAL_RADIUS_A = 10.0
CORE_NEIGHBOURS = 24

#: Secondary-structure classes from P-SEA, which returns 'a'/'b'/'c' per residue and '' for
#: anything it cannot call. Stored as small ints; -1 means the residue has no call, which is
#: a different thing from coil and must not be folded into it.
SSE_CLASSES = {"c": 0, "a": 1, "b": 2}
SSE_ABSENT = -1


def residue_vocab(seqs) -> dict[str, int]:
    """Letter -> id over exactly the letters present, plus a pad token on the end.

    Built from the data rather than from the textbook 20, because the corpus has 24 and a
    fixed table would either crash on B/O/U/X or silently map them onto something else.
    """
    letters = sorted({c for s in seqs for c in s})
    stoi = {c: i for i, c in enumerate(letters)}
    stoi["<pad>"] = len(letters)
    return stoi


def backbone_sse(ca: np.ndarray, resolved: np.ndarray) -> np.ndarray:
    """P-SEA secondary structure per residue, from CA alone. `SSE_ABSENT` where unresolved.

    P-SEA is run on the resolved residues only and the calls are scattered back, because an
    AtomArray carrying NaN coordinates produces NaN distances and the annotation silently
    degrades rather than failing.
    """
    import biotite.structure as bs

    out = np.full(len(ca), SSE_ABSENT, dtype=np.int8)
    n = int(resolved.sum())
    if n < 4:  # P-SEA needs a few residues to see a pattern
        return out
    arr = bs.AtomArray(n)
    arr.coord = ca[resolved].astype(np.float32)
    arr.atom_name = np.full(n, "CA")
    arr.element = np.full(n, "C")
    arr.res_name = np.full(n, "ALA")
    arr.chain_id = np.full(n, "A")
    # Consecutive ids: P-SEA splits chains on a res_id discontinuity, and the real residue
    # numbers have gaps exactly where the unresolved residues were -- which would make it
    # treat one chain as several and call the join points coil.
    arr.res_id = np.arange(1, n + 1)
    try:
        sse = bs.annotate_sse(arr)
    except Exception:
        return out
    if len(sse) != n:  # P-SEA returns one call per residue; anything else we do not trust
        return out
    out[resolved] = np.array([SSE_CLASSES.get(s, SSE_ABSENT) for s in sse], dtype=np.int8)
    return out


def sse_runs(sse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(element_index, offset_within_element)` -- the grid analogue, per residue.

    An element is a maximal run of one class. Unresolved residues break a run rather than
    joining it: they have no class, so pretending they continue the previous helix would
    invent structure the annotation never claimed.
    """
    n = len(sse)
    elem = np.full(n, -1, dtype=np.int32)
    off = np.full(n, -1, dtype=np.int32)
    e = -1
    for i in range(n):
        if sse[i] == SSE_ABSENT:
            continue
        if i == 0 or sse[i] != sse[i - 1] or elem[i - 1] < 0:
            e += 1
            off[i] = 0
        else:
            off[i] = off[i - 1] + 1
        elem[i] = e
    return elem, off


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Signed torsion about the p1-p2 axis, in radians, one per row. NaN propagates.

    The standard praxeolitic formulation: project the two outer bonds onto the plane
    perpendicular to the central bond and take the signed angle between them. Signed
    matters -- a backbone and its mirror image have torsions of opposite sign, and a
    magnitude-only angle would make the two indistinguishable.
    """
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    # Normalise the central bond so the rejections below are a true projection.
    n1 = np.linalg.norm(b1, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        b1 = b1 / n1
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    x = (v * w).sum(-1)
    y = (np.cross(b1, v) * w).sum(-1)
    ang = np.arctan2(y, x)
    # A zero-length central bond gives a meaningless angle rather than an error.
    ang[np.squeeze(n1, -1) == 0] = np.nan
    return ang.astype(np.float32)


def backbone_dihedrals(
    n: np.ndarray, ca: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(phi, psi)`` per residue in radians, NaN where undefined.

    phi(i) needs C(i-1), N(i), CA(i), C(i) -- so residue 0 has none.
    psi(i) needs N(i), CA(i), C(i), N(i+1) -- so the last residue has none.

    Chain termini are therefore ABSENT, not zero: a terminal residue does not have a
    torsion of 0 radians, it has no torsion, and zero is a real angle that would place it
    in the middle of the alpha-helical basin. Any residue whose own or whose neighbour's
    backbone atoms are unresolved comes out NaN by propagation, which is the same path.
    """
    L = len(ca)
    phi = np.full(L, np.nan, dtype=np.float32)
    psi = np.full(L, np.nan, dtype=np.float32)
    if L < 2:
        return phi, psi
    phi[1:] = dihedral(c[:-1], n[1:], ca[1:], c[1:])
    psi[:-1] = dihedral(n[:-1], ca[:-1], c[:-1], n[1:])
    return phi, psi


def burial_counts(ca: np.ndarray, resolved: np.ndarray) -> np.ndarray:
    """CA neighbours within `BURIAL_RADIUS_A`, excluding self. NaN where unresolved.

    Unresolved residues neither have a count nor contribute to anyone else's: a residue whose
    position is unknown cannot be established as near anything, and counting it at the origin
    would make every structure look like it had a dense core there.
    """
    out = np.full(len(ca), np.nan, dtype=np.float32)
    idx = np.flatnonzero(resolved)
    if len(idx) < 2:
        return out
    pts = ca[idx]
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    out[idx] = (d < BURIAL_RADIUS_A).sum(1).astype(np.float32)
    return out


# --- End of the verbatim copy. ---


def _xyz(rows) -> np.ndarray:
    """One atom's coordinates as float32, a Parquet null read as NaN."""
    return np.asarray([[np.nan if v is None else v for v in xyz] for xyz in rows], dtype=np.float32)


def build_pack(source_root: str, out: str, *, source: str, splits: str = SPLITS) -> dict:
    """Write morphe's nine arrays and ``meta.json`` into ``out`` from every ``*.parquet`` under
    ``source_root``; return the meta. Follows morphe's ``build()`` line for line from the split
    selection on; ``meta["source"]`` is ``source`` and ``meta["splits_file"]`` a package path.
    ``imprinter.data.materialise`` hands it a staging tree of the verified source files only, so
    the glob cannot pick up stray files from a broader download."""
    try:
        import biotite.structure  # noqa: F401  (backbone_sse imports it lazily, after the reads)
        import pyarrow.parquet as pq
    except ImportError as e:
        from imprinter.api import ComponentError
        raise ComponentError("DATA_SOURCE", f"building the CATH pack needs biotite and pyarrow "
                             f"({e.name} is missing); install imprinter[cath,hub]") from e

    splits_path = splits
    with open(splits_path) as f:
        splits = json.load(f)
    # The file calls it 'validation'; morphe and topos both call it 'val'.
    wanted = {"train": splits["train"], "val": splits["validation"], "test": splits["test"]}
    index = {name: (split, i) for split, names in wanted.items() for i, name in enumerate(names)}

    found: dict[str, dict] = {}
    seen: set[str] = set()
    for p in sorted(glob.glob(os.path.join(source_root, "**", "*.parquet"), recursive=True)):
        for rec in pq.read_table(p, columns=["name", "seq", "coords"]).to_pylist():
            name = rec["name"]
            if name in seen:
                raise ValueError(f"{name}: appears twice in the source")
            seen.add(name)
            if name in index:
                found[name] = rec

    missing = sorted(set(index) - set(found))

    order = []
    for split in ("train", "val", "test"):
        names = [n for n in wanted[split] if n in found]
        order.extend((split, n) for n in names)
    counts = {s: sum(1 for sp, _ in order if sp == s) for s in ("train", "val", "test")}

    stoi = residue_vocab([found[n]["seq"] for _, n in order])
    pad_id = stoi["<pad>"]

    tokens, tok_off = [], [0]
    coords, burial, sse_cls, sse_elem, sse_off, resolved_all = [], [], [], [], [], []
    dihed = []
    extents, core_frac = [], []
    for k, (_, name) in enumerate(order):
        rec = found[name]
        seq = rec["seq"]
        ca = _xyz(rec["coords"]["CA"])
        bb_n = _xyz(rec["coords"]["N"])
        bb_c = _xyz(rec["coords"]["C"])
        # The token count comes from the sequence and every per-residue field's length from the
        # coordinates, so a record where they disagree misaligns every coordinate in every
        # LATER record as well. Downstream sees only the totals (FieldStructure.check against
        # tok_off[-1]), which names no record and, worse, passes silently when two records'
        # errors cancel. Fail here, where the record has a name.
        if len(seq) != len(ca):
            raise ValueError(f"{name}: {len(seq)} residues in the sequence but {len(ca)} CA "
                             "coordinates; every per-residue field would be misaligned")
        resolved = ~np.isnan(ca).any(1)
        # Torsions BEFORE centring: they are rotation- and translation-invariant, so the
        # centring is irrelevant to them, but computing first keeps them independent of
        # anything done to the coordinates afterwards.
        phi, psi = backbone_dihedrals(bb_n, ca, bb_c)
        # Centre on the resolved residues. Differences are translation-invariant, so this
        # changes no pairwise angle -- it only keeps the raw values inside the span the
        # slow plane is set for.
        if resolved.any():
            ca = ca - ca[resolved].mean(0)
        ca[~resolved] = np.nan

        sse = backbone_sse(ca, resolved)
        elem, off = sse_runs(sse)
        bur = burial_counts(ca, resolved)

        tokens.extend(stoi[c] for c in seq)
        tok_off.append(len(tokens))
        coords.append(ca)
        burial.append(bur)
        sse_cls.append(sse)
        sse_elem.append(elem)
        sse_off.append(off)
        dihed.append(np.stack([phi, psi], axis=1))
        resolved_all.append(resolved)
        if resolved.sum() > 1:
            extents.append(float((ca[resolved].max(0) - ca[resolved].min(0)).max()))
            core_frac.append(float((bur[resolved] >= CORE_NEIGHBOURS).mean()))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "tokens.npy", np.asarray(tokens, dtype=np.int16))
    np.save(out / "tok_off.npy", np.asarray(tok_off, dtype=np.int64))
    np.save(out / "coords.npy", np.concatenate(coords).astype(np.float32))
    np.save(out / "burial.npy", np.concatenate(burial).astype(np.float32))
    np.save(out / "sse_class.npy", np.concatenate(sse_cls).astype(np.int8))
    np.save(out / "sse_elem.npy", np.concatenate(sse_elem).astype(np.int32))
    np.save(out / "sse_off.npy", np.concatenate(sse_off).astype(np.int32))
    np.save(out / "dihedral.npy", np.concatenate(dihed).astype(np.float32))
    np.save(out / "resolved.npy", np.concatenate(resolved_all))

    ext = np.asarray(extents)
    lens = np.diff(tok_off)
    bundled = os.path.realpath(splits_path) == os.path.realpath(SPLITS)
    meta = dict(
        source=source,
        splits_file=("imprinter_extensions/cath/chain_set_splits.json" if bundled
                     else os.path.basename(splits_path)),
        n_records=len(order),
        n_train=counts["train"],
        n_val=counts["val"],
        n_test=counts["test"],
        block_size=int(lens.max()),
        vocab_size=len(stoi),
        stoi=stoi,
        eot=pad_id,
        # The no-alias span: the largest axis extent any structure reaches, i.e. the largest
        # absolute DIFFERENCE two residues can have along one axis. NOT the max coordinate
        # magnitude -- see CoordSpec.spatial, where reading it that way aliases by 2x.
        span_max_axis_extent=float(ext.max()),
        span_p99=float(np.percentile(ext, 99)),
        span_median=float(np.median(ext)),
        burial_radius_a=BURIAL_RADIUS_A,
        core_neighbours=CORE_NEIGHBOURS,
        core_fraction_mean=float(np.mean(core_frac)),
        unresolved_fraction=float(1 - np.concatenate(resolved_all).mean()),
        # Torsions are absent wherever a backbone atom is missing AND at both chain termini
        # (phi undefined at the first residue, psi at the last). Recorded so the rate can be
        # checked against that prediction rather than assumed correct.
        dihedral_absent_phi=float(np.isnan(np.concatenate(dihed)[:, 0]).mean()),
        dihedral_absent_psi=float(np.isnan(np.concatenate(dihed)[:, 1]).mean()),
        dihedral_termini_fraction=float(len(order) / len(tokens)),
        missing_from_file=missing,
    )
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta
