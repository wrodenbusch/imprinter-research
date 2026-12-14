"""The CATH builder is a faithful port of morphe's build_protein_pack.py: the same rows, given as
Parquet in a shuffled order, build byte-identical arrays to morphe's own builder fed JSON lines."""
import json
import os
import sys

import numpy as np
import pytest

pytest.importorskip("imprinter_extensions")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
MORPHE = "/home/will/morphe-linear"
ARRAYS = ("tokens", "tok_off", "coords", "burial", "sse_class", "sse_elem", "sse_off", "dihedral",
          "resolved")


def chains(n=9, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        L = int(rng.integers(12, 40))
        ca = np.cumsum(rng.normal(0, 2.2, (L, 3)), 0)
        rec = {"name": f"{i + 1}abc.A", "seq": "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), L)),
               "coords": {a: (ca + rng.normal(0, 0.7, (L, 3))).tolist() for a in ("N", "CA", "C", "O")}}
        for j in rng.choice(L, 3, replace=False):                       # unresolved residues
            for a in ("N", "CA", "C", "O"):
                rec["coords"][a][j] = [float("nan")] * 3
        out.append(rec)
    return out


@pytest.mark.skipif(not os.path.isdir(MORPHE), reason="morphe-linear is absent")
def test_build_matches_morphe_byte_for_byte(tmp_path):
    pytest.importorskip("biotite")                                     # morphe's builder and ours
    from imprinter_extensions.cath.build import build_pack
    sys.path.insert(0, MORPHE)
    import build_protein_pack as morphe
    recs = chains()
    # a split name with no record anywhere, which both builders must skip
    splits = {"train": [r["name"] for r in recs[:5]] + ["absent.X"],
              "validation": [r["name"] for r in recs[5:7]], "test": [r["name"] for r in recs[7:]],
              "cath_nodes": {}}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    # one record in no split, with letters no in-split record has: a leak would change the vocab
    stray = dict(recs[0], name="9zzz.Z", seq="B" * len(recs[0]["seq"]))
    with open(tmp_path / "chain_set.jsonl", "w") as f:
        for r in recs + [stray]:
            f.write(json.dumps(r) + "\n")
    morphe.build(tmp_path / "chain_set.jsonl", tmp_path / "splits.json", tmp_path / "m")
    src = tmp_path / "hub" / "data"
    src.mkdir(parents=True)
    shuffled = [recs[i] for i in (8, 3, 0, 6, 1, 7, 2, 5, 4)] + [stray]
    # the Hub writes an unresolved residue as Parquet nulls, not NaN
    shuffled[0] = dict(shuffled[0], coords={a: [[None] * 3 if any(v != v for v in xyz) else xyz
                                                for xyz in rows]
                                            for a, rows in shuffled[0]["coords"].items()})
    for part, rows in (("a", shuffled[:4]), ("b", shuffled[4:])):  # two files, any order
        pq.write_table(pa.Table.from_pylist(rows), src / f"{part}.parquet")
    meta = build_pack(str(tmp_path / "hub"), str(tmp_path / "i"), source="hf://datasets/x/y@" + "0" * 40,
                      splits=str(tmp_path / "splits.json"))
    for a in ARRAYS:
        assert (tmp_path / "m" / f"{a}.npy").read_bytes() == (tmp_path / "i" / f"{a}.npy").read_bytes(), a
    mm = json.load(open(tmp_path / "m" / "meta.json"))
    assert {k: v for k, v in meta.items() if k not in ("source", "splits_file")} == \
        {k: v for k, v in mm.items() if k not in ("source", "splits_file")}
    assert meta["source"].startswith("hf://") and not meta["splits_file"].startswith("/")


def test_a_name_in_two_files_is_refused(tmp_path):
    from imprinter_extensions.cath.build import build_pack
    recs = chains(3)
    splits = {"train": [recs[0]["name"]], "validation": [recs[1]["name"]], "test": [recs[2]["name"]]}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    (tmp_path / "src").mkdir()
    pq.write_table(pa.Table.from_pylist(recs), tmp_path / "src" / "a.parquet")
    pq.write_table(pa.Table.from_pylist(recs[:1]), tmp_path / "src" / "b.parquet")
    with pytest.raises(ValueError, match="twice"):
        build_pack(str(tmp_path / "src"), str(tmp_path / "out"), source="x",
                   splits=str(tmp_path / "splits.json"))


def test_the_bundled_split_file_is_ingrahams():
    import hashlib
    from imprinter_extensions.cath.build import SPLITS
    d = json.load(open(SPLITS))
    assert (len(d["train"]), len(d["validation"]), len(d["test"])) == (18024, 608, 1120)
    local = "/mnt/ai/datasets/cath42/chain_set_splits.json"
    if os.path.exists(local):
        assert hashlib.sha256(open(SPLITS, "rb").read()).digest() == hashlib.sha256(open(local, "rb").read()).digest()


@pytest.mark.parametrize("lib", ["biotite", "pyarrow"])
def test_a_missing_build_library_says_how_to_install(tmp_path, monkeypatch, lib):
    import builtins
    from imprinter.api import ComponentError
    from imprinter_extensions.cath.build import build_pack
    real = builtins.__import__

    def no_biotite(name, *a, **k):
        if name.startswith(lib):
            raise ImportError(name=name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_biotite)
    with pytest.raises(ComponentError) as e:
        build_pack(str(tmp_path), str(tmp_path / "out"), source="x")
    assert e.value.code == "DATA_SOURCE" and "imprinter[cath,hub]" in str(e.value)


def test_the_split_files_mit_notice_ships_beside_it():
    from imprinter_extensions.cath.build import SPLITS
    notice = open(os.path.join(os.path.dirname(SPLITS), "LICENSE-chain_set_splits.txt")).read()
    assert "MIT License" in notice and "John Ingraham" in notice


def test_a_record_whose_sequence_and_coordinates_disagree_is_refused(tmp_path):
    """Found in review. The token count comes from the sequence and every per-residue field's
    length from the coordinates, so one record where they disagree misaligns every coordinate
    in every later record too. Downstream only ever sees the totals, which name no record and
    pass silently when two records' errors cancel -- so the builder must refuse by name."""
    pytest.importorskip("biotite")
    from imprinter_extensions.cath.build import build_pack
    recs = chains(n=3)
    recs[1]["seq"] = recs[1]["seq"][:-2]                        # two residues short
    splits = {"train": [r["name"] for r in recs], "validation": [], "test": [], "cath_nodes": {}}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    src = tmp_path / "hub" / "data"
    src.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(recs), src / "a.parquet")
    with pytest.raises(ValueError) as e:
        build_pack(str(tmp_path / "hub"), str(tmp_path / "out"),
                   source="hf://datasets/x/y@" + "0" * 40, splits=str(tmp_path / "splits.json"))
    assert recs[1]["name"] in str(e.value) and "misaligned" in str(e.value)
