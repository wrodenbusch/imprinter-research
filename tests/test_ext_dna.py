"""The two DNA packs: the tokens decode back to the source sequences, the phase fields agree with
the position they claim to encode, the two packs partition the source exactly, the published
train/test boundary is not crossed, an unexpected symbol is refused, and the build is
deterministic."""
import csv
import gzip
import json
import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("imprinter_extensions.dna")
from imprinter_extensions.dna import (CODON, EOT, FIELDS, FORMATS, HELIX_TWO_TURNS, LICENCE,
                                      SEQ_LEN, SOURCE_FILES, STOI, VOCAB_SIZE)
from imprinter_extensions.dna.build import (SOURCE_ROOT, VAL_FRACTION, build_coding,
                                            build_intergenomic)

SRC = SOURCE_ROOT
pytestmark = pytest.mark.skipif(
    not all(os.path.exists(os.path.join(SRC, n)) for n in SOURCE_FILES),
    reason="the Genomic Benchmarks source archives are absent")

#: The published shape of ``demo_coding_vs_intergenomic_seqs``, balanced by construction.
N_SRC = {"train": 75000, "test": 25000}
BUILDERS = {"coding": build_coding, "intergenomic": build_intergenomic}


def _source_rows(split):
    """``{label: [sequence, ...]}`` from one source archive, in the file's own order."""
    out = {"coding": [], "intergenomic": []}
    with gzip.open(os.path.join(SRC, f"demo_coding_vs_intergenomic_seqs_{split}.csv.gz"),
                   "rt", newline="") as f:
        r = csv.reader(f)
        next(r)
        for seq, lab in r:
            out[lab].append(seq)
    return out


@pytest.fixture(scope="module")
def source():
    return {s: _source_rows(s) for s in ("train", "test")}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Both packs, built once: ~1.5 s for the pair."""
    root = tmp_path_factory.mktemp("dna")
    out = {}
    for label, build in BUILDERS.items():
        d = str(root / label)
        meta = build(SRC, d)
        arrays = {n: np.load(os.path.join(d, f"{n}.npy")) for n in ("tokens", "tok_off", *FIELDS)}
        out[label] = (meta, arrays, d)
    return out


def _records(arrays):
    """The pack's records as sequence strings, decoded through the vocabulary."""
    itos = {i: c for c, i in STOI.items()}
    toks, off = arrays["tokens"], arrays["tok_off"]
    codes = np.array([ord(itos[i]) if len(itos[i]) == 1 else 0 for i in range(VOCAB_SIZE)],
                     dtype=np.uint8)
    whole = codes[toks].tobytes().decode("ascii")
    return [whole[int(off[r]):int(off[r + 1])] for r in range(len(off) - 1)]


def test_the_counts_are_the_published_ones(built):
    for label, (meta, a, _) in built.items():
        # 37,500 train + 12,500 test rows per label, and the val split comes out of train.
        assert meta["n_records"] == 50000 == len(a["tok_off"]) - 1, label
        assert meta["n_tokens"] == 10_000_000 == len(a["tokens"]), label
        assert meta["n_test"] == 12500, label
        assert meta["n_val"] == round(37500 * VAL_FRACTION) == 3750, label
        assert meta["n_train"] + meta["n_val"] + meta["n_test"] == meta["n_records"], label
        assert meta["block_size"] == SEQ_LEN == 200, label
        assert meta["vocab_size"] == VOCAB_SIZE == 5 and meta["eot"] == EOT, label
        assert np.array_equal(np.diff(a["tok_off"]), np.full(50000, SEQ_LEN)), label
        # The pad symbol is the eot marker and never appears inside the stream.
        assert not (a["tokens"] == EOT).any(), label


def test_the_tokens_decode_back_to_the_source_sequences(built, source):
    """The round trip. If the vocabulary or the concatenation is wrong, every coordinate in the
    campaign is measured against sequences the source never contained."""
    for label, (_, a, _) in built.items():
        got = _records(a)
        want = source["train"][label] + source["test"][label]
        assert len(got) == len(want), label
        assert sorted(got) == sorted(want), label
        assert all(len(s) == SEQ_LEN for s in got), label


def test_the_two_packs_partition_the_source_exactly(built, source):
    """The specificity control is a comparison between the two packs, so a row appearing in both
    (or in neither) would contaminate the contrast the round is built on."""
    per_label = {label: _records(a) for label, (_, a, _) in built.items()}
    total = sum(len(v) for v in per_label.values())
    assert total == N_SRC["train"] + N_SRC["test"] == 100000
    for split, n in N_SRC.items():
        assert sum(len(v) for v in source[split].values()) == n
    # Every source row lands in exactly one pack: compare as multisets, since a sequence may
    # legitimately occur twice in the source and both copies must survive.
    from collections import Counter
    got = Counter(per_label["coding"]) + Counter(per_label["intergenomic"])
    want = Counter()
    for split in N_SRC:
        for label in BUILDERS:
            want.update(source[split][label])
    assert got == want
    # And the two packs share no sequence, which is what makes "coding" and "intergenomic"
    # disjoint populations rather than two samples of one.
    assert not (set(per_label["coding"]) & set(per_label["intergenomic"]))


def test_the_published_train_test_boundary_is_not_crossed(built, source):
    """Val is carved out of the source TRAIN rows and the test split is exactly the source test
    rows. A builder that resplit across the boundary would make every number on this corpus
    incomparable to the benchmark it is named after."""
    for label, (meta, a, _) in built.items():
        got = _records(a)
        n_fit = meta["n_train"] + meta["n_val"]
        assert set(got[:n_fit]) <= set(source["train"][label]), label
        assert set(got[n_fit:]) == set(source["test"][label]), label
        # Row for row, not just as sets: the test split must be the whole published test set.
        from collections import Counter
        assert Counter(got[n_fit:]) == Counter(source["test"][label]), label


def test_the_source_s_own_train_test_overlap_is_recorded_not_removed(built, source):
    """The published splits share a few exact-duplicate sequences. They stay -- removing them
    would alter the published test set -- so the count is recorded in meta.json and pinned here:
    0.25% of the coding test rows and 0.02% of the intergenomic ones. A future source file with a
    worse overlap fails this test instead of producing a quietly flattering number."""
    expected = {"coding": 31, "intergenomic": 3}
    for label, (meta, a, _) in built.items():
        got = _records(a)
        n_fit = meta["n_train"] + meta["n_val"]
        fit = set(got[:n_fit])
        assert sum(1 for s in got[n_fit:] if s in fit) == expected[label], label
        assert meta["test_rows_also_in_train"] == expected[label], label
        assert meta["test_rows_also_in_train"] / meta["n_test"] < 0.003, label
    # The two populations themselves never share a sequence, which is what makes the
    # coding-versus-intergenomic contrast a contrast between disjoint data.
    both = set(source["train"]["coding"]) | set(source["test"]["coding"])
    other = set(source["train"]["intergenomic"]) | set(source["test"]["intergenomic"])
    assert not (both & other)


def test_phase3_is_the_position_within_the_record_mod_3(built):
    """The coordinate the round exists to measure. ``phase3`` must count from each record's own
    start: a phase continued across the concatenation would be wrong at every boundary, and with
    200 bases (not a multiple of 3) it would drift by a different amount in every record."""
    assert SEQ_LEN % CODON != 0           # so a run-on phase would visibly desynchronise
    want3 = np.arange(SEQ_LEN) % CODON
    want21 = np.arange(SEQ_LEN) % HELIX_TWO_TURNS
    for label, (_, a, _) in built.items():
        p3, p21, off = a["phase3"], a["phase21"], a["tok_off"]
        for r in (0, 1, 7, 33749, 33750, 49999):       # includes both split boundaries
            lo, hi = int(off[r]), int(off[r + 1])
            assert np.array_equal(p3[lo:hi], want3), (label, r)
            assert np.array_equal(p21[lo:hi], want21), (label, r)
        # And over the whole array at once, not only the sampled records.
        assert np.array_equal(p3, np.tile(want3, 50000)), label
        assert np.array_equal(p21, np.tile(want21, 50000)), label
        # 200 is not a multiple of 3, so the three phase classes are NOT equally frequent:
        # positions 0 and 1 occur 67 times per record and position 2 sixty-six times. Pinned
        # because it is the kind of 0.5% imbalance that gets mistaken for a signal later.
        assert list(np.bincount(p3)) == [67 * 50000, 67 * 50000, 66 * 50000], label


def test_phase21_is_two_full_helical_turns_not_ten_bases(built):
    """The twist is ~10.5 bases, so ``% 10`` would slip half a base every turn and ``% 21`` is
    exact. The check is that one period of the field is two turns of the helix."""
    assert HELIX_TWO_TURNS == 21 == round(2 * 10.5)
    for label, (_, a, _) in built.items():
        p21 = a["phase21"][:SEQ_LEN]
        # 21 bases apart is the same helical phase; 10 apart is the opposite face, not the same.
        assert p21[0] == p21[21] and p21[5] == p21[26]
        assert p21[0] != p21[10], label


def test_an_unexpected_symbol_is_refused_rather_than_mapped(tmp_path):
    """Both full files are exactly ACGT today. A future file carrying N must stop the build: an
    ambiguity code silently mapped onto a real base would put a fabricated target into the loss.
    """
    from imprinter.api import ComponentError
    src = tmp_path / "src"
    src.mkdir()
    good = "ACGT" * 50
    rows = [(good, "coding"), (good, "intergenomic")]
    for name in SOURCE_FILES:
        with gzip.open(src / name, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sequence", "label"])
            w.writerows(rows)
    assert build_coding(str(src), str(tmp_path / "ok"))["n_records"] == 2    # the control

    bad = [("N" + good[1:], "coding"), (good, "intergenomic")]
    for name in SOURCE_FILES:
        with gzip.open(src / name, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sequence", "label"])
            w.writerows(bad)
    with pytest.raises(ComponentError) as e:
        build_coding(str(src), str(tmp_path / "bad"))
    assert e.value.code == "DATA_SOURCE" and "'N'" in e.value.message


def test_a_short_sequence_is_refused(tmp_path):
    """The block size is declared as the fixed length, so a row of another length would be padded
    or truncated by whatever read it next rather than reported."""
    from imprinter.api import ComponentError
    src = tmp_path / "src"
    src.mkdir()
    for name in SOURCE_FILES:
        with gzip.open(src / name, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sequence", "label"])
            w.writerows([("ACGT" * 49, "coding"), ("ACGT" * 50, "intergenomic")])
    with pytest.raises(ComponentError) as e:
        build_coding(str(src), str(tmp_path / "bad"))
    assert e.value.code == "DATA_SOURCE" and "196 bases" in e.value.message


def test_the_build_is_deterministic(tmp_path):
    """Two builds of the same bytes must be byte-identical: the cache key, the content-addressed
    corpus and ``imprint reproduce`` all rely on it. The row order here is a content hash rather
    than an RNG precisely so this holds across numpy and Python versions."""
    a, b = tmp_path / "a", tmp_path / "b"
    m1, m2 = build_coding(SRC, str(a)), build_coding(SRC, str(b))
    assert m1 == m2
    for n in ("tokens", "tok_off", *FIELDS):
        assert open(a / f"{n}.npy", "rb").read() == open(b / f"{n}.npy", "rb").read(), n
    assert open(a / "meta.json").read() == open(b / "meta.json").read()


def test_the_recorded_fingerprints_match_a_fresh_build(built):
    """``source.json`` is what ``dna_corpus`` hands the harness as the corpus's identity. If it
    drifts from what the builder produces, a cached result is attributed to bytes that no longer
    exist."""
    from imprinter.share import data_files
    from imprinter_extensions.dna import fingerprints
    import types
    for label, (_, _, d) in built.items():
        want = fingerprints(label)
        assert data_files(types.SimpleNamespace(pack=d, structure=d)) == want["files"], label
        assert want["n_tokens"] == 10_000_000 and want["n_records"] == 50000, label


def test_the_format_opens_each_pack_and_reads_its_fields(built):
    from imprinter import resolve
    from imprinter.spec import Corpus
    for label, (meta, a, d) in built.items():
        corpus = Corpus(f"dna_{label}", d, d, meta["render"], meta["block_size"],
                        meta["vocab_size"], meta["eot"], format=FORMATS[label])
        st = resolve.format_of(corpus).obj(corpus)
        assert st.check() == [], label
        assert st.n_records == 50000, label
        rec = st.record(0)
        assert set(FIELDS) <= set(rec.fields)
        assert rec.n_tokens == SEQ_LEN
        assert list(rec.fields["phase3"][:6]) == [0, 1, 2, 0, 1, 2]
    # The generic fields format reads them too, because meta.json declares its own fields.
    meta, _, d = built["coding"]
    corpus = Corpus("dna_generic", d, d, meta["render"], meta["block_size"], meta["vocab_size"],
                    meta["eot"], format="imprinter.formats.fields:fields_pack")
    assert resolve.format_of(corpus).obj(corpus).check() == []


def test_the_two_packs_are_distinct_corpora(built):
    """The whole design: the control is a second corpus, not a label field. The packs must differ
    in their tokens and agree in their phase fields, so a contrast between campaigns is a
    contrast in the data and not in the coordinate."""
    (mc, ac, _), (mi, ai, _) = built["coding"], built["intergenomic"]
    assert not np.array_equal(ac["tokens"], ai["tokens"])
    for n in FIELDS:
        assert np.array_equal(ac[n], ai[n]), n
    assert mc["label"] == "coding" and mi["label"] == "intergenomic"
    assert FORMATS["coding"] != FORMATS["intergenomic"]


def test_the_coding_half_is_gc_richer_which_is_why_gc_must_not_be_a_coordinate(built):
    """Recorded as a guard, not a property of the format: GC content separates the two
    populations by many points, so a GC-window coordinate would encode the label itself. Codon
    phase is a function of the index alone and cannot."""
    gc = {}
    for label, (meta, _, _) in built.items():
        b = meta["base_counts"]
        gc[label] = (b["C"] + b["G"]) / sum(b.values())
    assert gc["coding"] - gc["intergenomic"] > 0.10
    assert all(abs(1 - sum(m["base_counts"].values()) / m["n_tokens"]) < 1e-12
               for m, _, _ in built.values())


def test_the_data_is_redistributable_with_attribution():
    """CC-BY-4.0 with a citable DOI, so publish may upload it -- unlike the chorales."""
    from imprinter.publish import REDISTRIBUTABLE
    assert LICENCE["redistributable"] is True
    assert LICENCE["spdx"] == "CC-BY-4.0" and LICENCE["spdx"] in REDISTRIBUTABLE
    assert "10.5281/zenodo.16605299" in LICENCE["attribution"]
    assert "CC BY 4.0" in LICENCE["attribution"]


def test_dna_corpus_builds_once_reuses_and_refuses_tampered_bytes(tmp_path):
    """The content-addressed path, which is the whole point of fingerprinting a corpus whose
    source cannot be auto-fetched: a first call builds, a second reuses, and a single flipped
    base is refused rather than trained on."""
    from imprinter import data
    from imprinter.api import ComponentError
    from imprinter.spec import Corpus
    from imprinter_extensions.dna import FORMATS, RENDER, dna_corpus
    root = str(tmp_path / "data")
    c = dna_corpus("coding", root=root)
    assert c.content_addressed and len(c.files) == 5
    assert os.path.isfile(os.path.join(c.pack, "tokens.npy"))
    assert dna_corpus("coding", root=root).pack == c.pack        # reused, not rebuilt

    p = os.path.join(c.pack, "tokens.npy")
    a = np.load(p)
    a[0] = (a[0] + 1) % 4
    np.save(p, a)
    bad = Corpus("dna_coding", c.pack, c.pack, RENDER, SEQ_LEN, VOCAB_SIZE, EOT,
                 format=FORMATS["coding"], files=c.files)
    with pytest.raises(ComponentError) as e:
        data.materialise(bad)
    assert e.value.code == "DATA_MISMATCH"


def test_the_licence_travels_with_the_pack(built):
    """A pack copied out of the cache keeps its attribution: the requirement CC-BY places on us
    is not satisfied by a note in a Python module nobody ships with the data."""
    for label, (_, _, d) in built.items():
        with open(os.path.join(d, "meta.json")) as f:
            m = json.load(f)
        assert m["licence"]["spdx"] == "CC-BY-4.0", label
        assert m["doi"] == "10.5281/zenodo.16605299", label


# ------------------------------------------------- the labelled corpus and the benchmark baselines

PACK_BOTH = "/mnt/ai/imprinter/packs/dna/both"
_needs_both = pytest.mark.skipif(not os.path.isdir(PACK_BOTH), reason="the both pack is not built")


@_needs_both
def test_the_labelled_pack_keeps_the_published_split_exactly():
    """An accuracy is comparable with a published one only if it is measured on the published test
    rows. So: the source's test rows become the test split untouched, and the val split is carved
    out of the source's TRAIN rows -- the benchmark has no val split, and taking one out of test
    would quietly shrink the thing every published number is measured on."""
    with open(os.path.join(PACK_BOTH, "meta.json")) as f:
        m = json.load(f)
    assert m["n_test"] == 25000, "the published test split is 25,000 rows"
    assert m["n_train"] + m["n_val"] == 75000, "the published train split is 75,000 rows"
    assert m["n_records"] == 100000 and m["n_classes"] == 2
    assert m["classes"] == ["intergenomic", "coding"], "index 1 must be coding"


@_needs_both
def test_every_split_of_the_labelled_pack_carries_both_classes():
    """The harness reads a split as a CONTIGUOUS RANGE of records, so an order that grouped the
    labels would hand the classifier a class-pure train split and a class-pure test split. The
    content-hash order mixes them; this is the test that would catch a sort that stopped doing so.
    """
    labels = np.load(os.path.join(PACK_BOTH, "labels.npy"))
    with open(os.path.join(PACK_BOTH, "meta.json")) as f:
        m = json.load(f)
    a, b = m["n_train"], m["n_train"] + m["n_val"]
    for name, lo, hi in (("train", 0, a), ("val", a, b), ("test", b, len(labels))):
        frac = float(labels[lo:hi].mean())
        assert 0.45 < frac < 0.55, (name, frac)
    assert set(np.unique(labels)) == {0, 1}


@_needs_both
def test_the_labelled_pack_shares_its_token_stream_with_the_single_class_packs():
    """The classification corpus and the two language-modelling corpora must be the same bases,
    or round seven is not measuring round six's coordinate on round six's data. Checked by
    multiset of records rather than by order, because the orders differ by construction."""
    import hashlib

    def record_hashes(pack):
        t = np.load(os.path.join(pack, "tokens.npy"))
        off = np.load(os.path.join(pack, "tok_off.npy"))
        return {hashlib.sha256(t[a:b].tobytes()).hexdigest()
                for a, b in zip(off[:-1], off[1:])}
    both = record_hashes(PACK_BOTH)
    parts = set()
    for lab in ("coding", "intergenomic"):
        d = f"/mnt/ai/imprinter/packs/dna/{lab}"
        if not os.path.isdir(d):
            pytest.skip(f"{lab} pack is not built")
        parts |= record_hashes(d)
    assert both == parts, (len(both), len(parts), len(both ^ parts))


@_needs_both
def test_the_duplicate_test_rows_stay_a_known_small_quantity():
    """Recorded, not removed: dropping them would alter the published test set. Pinned so a future
    source file with a worse leak is caught by a test rather than by a suspiciously good result.
    For scale, an independent reproduction found 38% leakage in the same suite's human-enhancer
    dataset, so this one is small -- but 'small' has to be asserted, not assumed."""
    with open(os.path.join(PACK_BOTH, "meta.json")) as f:
        dup = json.load(f)["test_rows_also_in_train"]
    assert dup == 34, f"the recorded overlap moved to {dup}"
    assert dup / 25000 < 0.005


def test_the_benchmark_baselines_are_internally_consistent():
    """The reference table that makes a classification accuracy interpretable. Not recomputed here
    -- that needs the source archives and about two minutes -- but the relationships that carry
    the argument are pinned, so an edit that broke one would fail rather than mislead.

    Recompute with ``python -m imprinter_extensions.dna.baselines``, which compares every measured
    value against the recorded one and exits non-zero on drift.
    """
    pytest.importorskip("imprinter_extensions")
    from imprinter_extensions.dna import baselines as B
    L = B.LOCAL
    assert L["majority class"] == 50.00
    # The claim the round rests on: the frame-free three-base rhythm adds to composition.
    assert B.PERIOD3_GAIN_OVER_CODON_COMPOSITION == round(
        L["3-mer + period-3 power (69)"] - L["3-mer frequencies (64)"], 2)
    assert B.PERIOD3_GAIN_OVER_CODON_COMPOSITION > 2.0
    # Rhythm alone beats GC alone and every single-base frequency: it is not a GC proxy.
    assert L["period-3 power alone (5, frame-free)"] > L["GC content alone (1 feature)"]
    assert L["period-3 power alone (5, frame-free)"] > L["single-base frequencies (4)"]
    # Composition alone already matches the published PyTorch CNN, which is why this benchmark
    # has little room to separate architectures.
    assert abs(L["3-mer frequencies (64)"]
               - B.PUBLISHED["CNN (PyTorch, official baseline)"][0]) < 1.0
    # 69 hand-built numbers land within two points of the best published model.
    assert B.PUBLISHED["HyenaDNA"][0] - L["3-mer + period-3 power (69)"] < 2.0
    # The leakage warning, as a number: GC alone is most of the way to a respectable score.
    assert B.GC_ONLY_ACCURACY > 70.0
    for name, (acc, where) in B.PUBLISHED.items():
        assert 50.0 < acc < 100.0 and where, name
