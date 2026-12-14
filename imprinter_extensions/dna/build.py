"""Build a one-label DNA pack from the Genomic Benchmarks CSVs: tokens, tok_off and the two
phase fields, in the layout ``imprinter.formats.fields`` reads.

**One pack per label.** ``data.materialise`` calls ``build(source_root, out, source=...)`` and
passes nothing that could say *which* label to emit, so the label is bound by the entry point:
``build_coding`` and ``build_intergenomic`` both call ``_build``, and each is attached to its own
format. A single parameterised builder would have no way to learn its parameter.

**The split.** The source ships train (75,000) and test (25,000) and no validation split, but the
harness selects a checkpoint on validation loss and stores splits as three contiguous ranges. So
the source *train* rows are divided 90/10 into train and val, and the source *test* rows become
the test split -- the published train/test boundary is never crossed.

**The order is a content hash, not an RNG.** Rows are ordered by ``sha256`` of the sequence
(ties broken by source position), which is a deterministic shuffle that depends on no random
generator, no seed convention and no library version -- two builds of the same bytes give
byte-identical arrays in any Python, which is what the cache key and ``imprint reproduce`` rely
on. Shuffling at all matters because the split is positional: taking the last tenth of the file
as validation would inherit whatever ordering the source happens to have. (Measured, that
ordering looks benign here -- labels interleave in runs averaging 2.0 and GC drifts 0.2-0.5
percentage points head to tail against a 13.6-point between-class gap -- but the shuffle costs
nothing and removes the question.)

**An unexpected symbol is refused, not mapped.** Both full files are exactly ACGT, with no ``N``
or other ambiguity code (checked over all 20,000,000 bases, not sampled). Rather than carry a
dead ``N`` path, the builder raises: a future file from this source that *does* contain ambiguity
codes must be a deliberate decision, not a silent remapping of unknown bases onto real ones. The
same argument as cath's refusal to collapse B/O/U/X into X.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os

#: Where the Zenodo archives live. On this machine the root disk is nearly full, so the default
#: is on /mnt/ai; ``IMPRINTER_DNA_SOURCE`` overrides it.
SOURCE_ROOT = os.environ.get("IMPRINTER_DNA_SOURCE", "/mnt/ai/imprinter/sources/dna")
#: Fraction of the source *train* rows held back for validation. The published train/test
#: boundary is never crossed, so this only subdivides training data.
VAL_FRACTION = 0.1


def _here():
    from imprinter_extensions import dna
    return dna


def fetch_source(root: str | None = None) -> str:
    """Make sure both pinned archives are at ``root`` with the right bytes; return ``root``.

    This exists because ``imprinter.data.fetch_hf`` -- the only fetcher core has -- accepts only
    ``hf://datasets/<org>/<name>@<commit>``, and this corpus's pinned source is a Zenodo DOI.
    Everything it does (download exactly the named files, re-hash each against its sha256, refuse
    on a mismatch) mirrors ``fetch_hf``; it is here rather than there only because touching core
    was out of scope for this corpus.
    """
    import urllib.request
    from imprinter.api import ComponentError
    from imprinter.resolve import file_sha256
    dna = _here()
    root = root or SOURCE_ROOT
    os.makedirs(root, exist_ok=True)
    for name in dna.SOURCE_FILES:
        want = dna.SOURCE_SHA256[name]
        p = os.path.join(root, name)
        if os.path.isfile(p) and "sha256:" + file_sha256(p) == want:
            continue
        url = f"{dna.SOURCE}/files/{name}?download=1"
        tmp = p + ".part"
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        got = "sha256:" + file_sha256(tmp)
        if got != want:
            os.remove(tmp)
            raise ComponentError("DATA_MISMATCH",
                                 f"{url}: fetched bytes hash {got}, the pinned record {want}")
        os.replace(tmp, p)
    return root


def _rows(path: str, label: str) -> list[str]:
    """The sequences of one label from one gzipped CSV, in content-hash order.

    Every row is validated here: the alphabet, the length, and that the file has the two columns
    this dataset is documented to have. A row that fails names its line number, because the
    totals downstream (``FieldStructure.check`` against ``tok_off[-1]``) name no row and pass
    silently when two rows' errors cancel.
    """
    from imprinter.api import ComponentError
    dna = _here()
    ok = set(dna.STOI) - {"<pad>"}
    out: list[tuple[bytes, int, str]] = []
    labels: set[str] = set()
    with gzip.open(path, "rt", newline="") as f:
        r = csv.reader(f)
        head = next(r, None)
        if head != ["sequence", "label"]:
            raise ComponentError("DATA_SOURCE", f"{path}: expected the columns "
                                 f"['sequence', 'label'], found {head}")
        for i, row in enumerate(r):
            if len(row) != 2:
                raise ComponentError("DATA_SOURCE", f"{path}:{i + 2}: {len(row)} columns, not 2")
            seq, lab = row[0], row[1]
            labels.add(lab)
            if lab != label:
                continue
            bad = sorted(set(seq) - ok)
            if bad:
                raise ComponentError("DATA_SOURCE",
                                     f"{path}:{i + 2}: the symbols {bad} are outside "
                                     f"{sorted(ok)}; refusing rather than mapping an ambiguity "
                                     "code onto a real base")
            if len(seq) != dna.SEQ_LEN:
                raise ComponentError("DATA_SOURCE", f"{path}:{i + 2}: {len(seq)} bases, not "
                                     f"{dna.SEQ_LEN}; this pack's fixed length is declared as "
                                     "the block size")
            out.append((hashlib.sha256(seq.encode()).digest(), i, seq))
    if label not in labels:
        raise ComponentError("DATA_SOURCE",
                             f"{path}: no rows labelled {label!r}; found {sorted(labels)}")
    out.sort()
    return [s for _, _, s in out]


def _build(source_root: str, out: str, label: str, source: str) -> dict:
    """Write the pack for one label into ``out`` and return its meta."""
    import numpy as np
    dna = _here()
    train_csv, test_csv = (os.path.join(source_root, n) for n in dna.SOURCE_FILES)
    for p in (train_csv, test_csv):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{p}: the dna source archive is missing; "
                                    "call imprinter_extensions.dna.build.fetch_source first")
    # Records are stored train, then val, then test, which is how the harness reads a split as a
    # contiguous range. The source train rows supply the first two: already content-hash
    # shuffled, so the last tenth is an arbitrary tenth.
    pool = _rows(train_csv, label)
    n_val = int(round(len(pool) * VAL_FRACTION))
    records = pool + _rows(test_csv, label)
    counts = {"train": len(pool) - n_val, "val": n_val, "test": len(records) - len(pool)}

    # ACGT -> 0..3 by table lookup over the byte value, which is exact and needs no per-base
    # Python. The alphabet was validated row by row above, so an out-of-table byte is impossible.
    table = np.full(256, -1, np.int16)
    for ch, i in dna.STOI.items():
        if len(ch) == 1:
            table[ord(ch)] = i
    flat = np.frombuffer("".join(records).encode(), dtype=np.uint8)
    tokens = table[flat]
    if (tokens < 0).any():
        raise AssertionError("an unvalidated symbol reached the token table")

    n = dna.SEQ_LEN
    # Phase is the index WITHIN the record, as the chorale pack's step and beat are: records are
    # independent sequences, so a phase counted across the concatenation would be meaningless at
    # every record boundary. Fixed length makes it one tile, repeated.
    idx = np.arange(n, dtype=np.int64)
    phase3 = np.tile((idx % dna.CODON).astype(np.int8), len(records))
    phase21 = np.tile((idx % dna.HELIX_TWO_TURNS).astype(np.int8), len(records))
    tok_off = np.arange(len(records) + 1, dtype=np.int64) * n

    # A handful of sequences occur in both the published train and test rows: 31 of 12,500 test
    # rows in the coding half (0.25%) and 3 in the intergenomic half (0.02%). They are NOT
    # removed -- dropping them would alter the published test set and make a number here
    # incomparable to anything else measured on this benchmark -- but the count is recorded so
    # the leak is a known quantity rather than a surprise, and so a future source file with a
    # worse one is caught by a test rather than by a suspiciously good result.
    fit = set(records[:len(pool)])
    dup = sum(1 for s in records[len(pool):] if s in fit)

    meta = {
        "source": source or f"{dna.SOURCE} (doi:{dna.DOI})",
        "test_rows_also_in_train": dup,
        "doi": dna.DOI,
        "dataset": "demo_coding_vs_intergenomic_seqs",
        "label": label,
        "render": dna.RENDER,
        # So the generic imprinter.formats.fields:fields_pack can read this pack too, not only
        # the two formats in this extension.
        "fields": dict(dna.FIELDS),
        "n_records": len(records),
        "n_train": counts["train"],
        "n_val": counts["val"],
        "n_test": counts["test"],
        "block_size": n,
        "seq_len": n,
        "vocab_size": dna.VOCAB_SIZE,
        "stoi": dict(dna.STOI),
        "eot": dna.EOT,
        "n_tokens": int(len(tokens)),
        "codon_period": dna.CODON,
        "helix_two_turns": dna.HELIX_TWO_TURNS,
        "order": "sha256 of the sequence, ascending",
        "val_fraction": VAL_FRACTION,
        "base_counts": {b: int((tokens == i).sum())
                        for b, i in sorted(dna.STOI.items(), key=lambda kv: kv[1])
                        if len(b) == 1},
        "licence": dict(dna.LICENCE),
    }
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "tokens.npy"), tokens)
    np.save(os.path.join(out, "tok_off.npy"), tok_off)
    np.save(os.path.join(out, "phase3.npy"), phase3)
    np.save(os.path.join(out, "phase21.npy"), phase21)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return meta


def _rows_labelled(path: str) -> list[tuple[str, str]]:
    """Every row of one gzipped CSV as ``(sequence, label)``, in content-hash order.

    The same validation ``_rows`` does, over both labels at once. Content-hash order mixes the
    classes within every contiguous range, which matters: the harness reads a split as a
    contiguous range of records, so an order that grouped the labels would give a class-pure
    train split and a class-pure test split.
    """
    from imprinter.api import ComponentError
    dna = _here()
    ok = set(dna.STOI) - {"<pad>"}
    out: list[tuple[bytes, int, str, str]] = []
    with gzip.open(path, "rt", newline="") as f:
        r = csv.reader(f)
        head = next(r, None)
        if head != ["sequence", "label"]:
            raise ComponentError("DATA_SOURCE", f"{path}: expected the columns "
                                 f"['sequence', 'label'], found {head}")
        for i, row in enumerate(r):
            if len(row) != 2:
                raise ComponentError("DATA_SOURCE", f"{path}:{i + 2}: {len(row)} columns, not 2")
            seq, lab = row[0], row[1]
            if lab not in CLASSES:
                raise ComponentError("DATA_SOURCE", f"{path}:{i + 2}: label {lab!r} is not one "
                                     f"of {CLASSES}")
            bad = sorted(set(seq) - ok)
            if bad:
                raise ComponentError("DATA_SOURCE",
                                     f"{path}:{i + 2}: the symbols {bad} are outside "
                                     f"{sorted(ok)}; refusing rather than mapping an ambiguity "
                                     "code onto a real base")
            if len(seq) != dna.SEQ_LEN:
                raise ComponentError("DATA_SOURCE", f"{path}:{i + 2}: {len(seq)} bases, not "
                                     f"{dna.SEQ_LEN}")
            out.append((hashlib.sha256(seq.encode()).digest(), i, seq, lab))
    out.sort()
    return [(s, l) for _, _, s, l in out]


#: Label index order, fixed here so a rebuild cannot silently swap the classes. Index 1 is
#: coding, so "positive" reads the way the benchmark's name does.
CLASSES = ("intergenomic", "coding")


def build_both(source_root: str, out: str, *, source: str = "") -> dict:
    """**The classification pack**: both classes in one corpus, with a label per record.

    This is the corpus the published benchmark is defined on, and it is a separate pack from the
    two single-class ones rather than a replacement for them, because they answer different
    questions. The single-class packs measure next-token loss, where the coding/intergenomic
    contrast is a SPECIFICITY CONTROL -- does codon phase pay where the rhythm exists and not
    where it does not. This pack measures the benchmark's own task, where the contrast IS the
    label and the same codon rhythm is the discriminative signal rather than a modelling aid.

    The split is the published one: the source's train rows become train and val (the last tenth
    of the content-hash order), and the source's test rows become test, untouched. Nothing is
    deduplicated or rebalanced, so an accuracy measured here is comparable with a published one.

    **The leakage line, which matters far more here than for next-token loss.** GC content is
    about 54% in the coding rows and 40% in the intergenomic rows, and a logistic regression on
    GC alone reaches 74.6% on this test split. So a coordinate computed from sequence CONTENT can
    carry most of the label. ``phase3`` and ``phase21`` are functions of the token index and are
    safe; anything derived from the bases is not, and the harness cannot catch it for you.
    """
    import numpy as np
    dna = _here()
    train_csv, test_csv = (os.path.join(source_root, n) for n in dna.SOURCE_FILES)
    for p in (train_csv, test_csv):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{p}: the dna source archive is missing; "
                                    "call imprinter_extensions.dna.build.fetch_source first")
    pool = _rows_labelled(train_csv)
    n_val = int(round(len(pool) * VAL_FRACTION))
    rows = pool + _rows_labelled(test_csv)
    counts = {"train": len(pool) - n_val, "val": n_val, "test": len(rows) - len(pool)}
    records = [s for s, _ in rows]
    labels = np.array([CLASSES.index(l) for _, l in rows], np.int8)

    table = np.full(256, -1, np.int16)
    for ch, i in dna.STOI.items():
        if len(ch) == 1:
            table[ord(ch)] = i
    flat = np.frombuffer("".join(records).encode(), dtype=np.uint8)
    tokens = table[flat]
    if (tokens < 0).any():
        raise AssertionError("an unvalidated symbol reached the token table")

    n = dna.SEQ_LEN
    idx = np.arange(n, dtype=np.int64)
    phase3 = np.tile((idx % dna.CODON).astype(np.int8), len(records))
    phase21 = np.tile((idx % dna.HELIX_TWO_TURNS).astype(np.int8), len(records))
    tok_off = np.arange(len(records) + 1, dtype=np.int64) * n

    fit = set(records[:len(pool)])
    dup = sum(1 for s in records[len(pool):] if s in fit)
    bounds = {"train": (0, counts["train"]),
              "val": (counts["train"], counts["train"] + counts["val"]),
              "test": (counts["train"] + counts["val"], len(records))}
    balance = {k: round(float(labels[a:b].mean()), 5) for k, (a, b) in bounds.items()}

    meta = {
        "source": source or f"{dna.SOURCE} (doi:{dna.DOI})",
        "test_rows_also_in_train": dup,
        "doi": dna.DOI,
        "dataset": "demo_coding_vs_intergenomic_seqs",
        "label": "both",
        "n_classes": len(CLASSES),
        "classes": list(CLASSES),
        #: Fraction of each split that is class 1 (coding). The published dataset is balanced and
        #: nothing here rebalances it, so these should all sit at 0.5; recorded because a
        #: classification number is meaningless without them.
        "class_balance": balance,
        "render": dna.RENDER,
        "fields": dict(dna.FIELDS),
        "n_records": len(records),
        "n_train": counts["train"],
        "n_val": counts["val"],
        "n_test": counts["test"],
        "block_size": n,
        "seq_len": n,
        "vocab_size": dna.VOCAB_SIZE,
        "stoi": dict(dna.STOI),
        "eot": dna.EOT,
        "n_tokens": int(len(tokens)),
        "codon_period": dna.CODON,
        "helix_two_turns": dna.HELIX_TWO_TURNS,
        "order": "sha256 of the sequence, ascending, both classes together",
        "val_fraction": VAL_FRACTION,
        "licence": dict(dna.LICENCE),
    }
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "tokens.npy"), tokens)
    np.save(os.path.join(out, "tok_off.npy"), tok_off)
    np.save(os.path.join(out, "phase3.npy"), phase3)
    np.save(os.path.join(out, "phase21.npy"), phase21)
    np.save(os.path.join(out, "labels.npy"), labels)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return meta


def build_coding(source_root: str, out: str, *, source: str = "") -> dict:
    """The coding half: where a codon rhythm exists."""
    return _build(source_root, out, "coding", source)


def build_intergenomic(source_root: str, out: str, *, source: str = "") -> dict:
    """The intergenomic half: the specificity control, with no codon rhythm."""
    return _build(source_root, out, "intergenomic", source)


def write_source_json(packs: dict, path: str | None = None) -> dict:
    """Record each built pack's fingerprints in ``source.json``, so ``dna_corpus`` can name bytes
    rather than paths. ``packs`` maps a label to the directory its pack was built into."""
    from imprinter.share import data_files
    dna = _here()
    s = {"source": dna.SOURCE, "doi": dna.DOI,
         "source_files": dict(dna.SOURCE_SHA256),
         "block_size": dna.SEQ_LEN, "vocab_size": dna.VOCAB_SIZE, "eot": dna.EOT,
         "labels": {}}
    import types
    for label, d in sorted(packs.items()):
        c = types.SimpleNamespace(pack=d, structure=d)
        with open(os.path.join(d, "meta.json")) as f:
            m = json.load(f)
        s["labels"][label] = {"files": data_files(c), "n_records": m["n_records"],
                              "n_tokens": m["n_tokens"], "n_train": m["n_train"],
                              "n_val": m["n_val"], "n_test": m["n_test"]}
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "source.json")
    with open(path, "w") as f:
        json.dump(s, f, indent=2, sort_keys=True)
        f.write("\n")
    return s


def main(argv=None) -> int:
    """``python -m imprinter_extensions.dna.build <out_root>`` -- fetch, build both packs, record
    their fingerprints."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__ and __doc__.splitlines()[0])
    ap.add_argument("out_root", help="directory to write <label>/ packs into")
    ap.add_argument("--source-root", default=None, help=f"archives (default {SOURCE_ROOT})")
    ap.add_argument("--no-source-json", action="store_true",
                    help="build only; do not rewrite the extension's source.json")
    a = ap.parse_args(argv)
    src = fetch_source(a.source_root)
    packs = {}
    for label, build in (("coding", build_coding), ("intergenomic", build_intergenomic)):
        d = os.path.join(a.out_root, label)
        m = build(src, d)
        packs[label] = d
        print(f"{label}: {m['n_records']} records, {m['n_tokens']} tokens "
              f"({m['n_train']}/{m['n_val']}/{m['n_test']} train/val/test) -> {d}")
    if not a.no_source_json:
        s = write_source_json(packs)
        for label, e in sorted(s["labels"].items()):
            print(f"{label}: {len(e['files'])} pack files fingerprinted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
