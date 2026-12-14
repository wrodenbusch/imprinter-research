"""Build DNA packs that differ ONLY in how much training data they hold.

This is the round that tests the project's largest open confound. `RESULTS.md` says effect size
across the five domains tracks how much DATA each model has rather than the route or the domain,
which would make most results a data-starvation finding. A model-size sweep cannot test that --
raising capacity at fixed data makes a model more over-parameterised, not less, so "the gain holds"
is predicted either way, and the chorale ladder measured it flat anyway: 27x the parameters moved
the loss 0.015 nats while the coordinate moved it 0.041. The only way to test a claim about data is
to vary the data.

DNA coding is the right corpus: 33,750 training records against the chorales' 229, the project's
tightest floor (0.00030 at 6,000 steps), and a `codon_rot` effect replicated three times at -0.0020
to -0.0025. If that effect grows as the training set shrinks, the confound is confirmed. If it stays
flat, the confound is dead and every effect size means what it says.

THE TRAP THIS FILE EXISTS TO AVOID. `ImprintedPack` takes the splits as CONTIGUOUS RANGES off
`meta.json` (`imprinter/pack.py:74`):

    train = (0, n_train)
    val   = (n_train, n_train + n_val)
    test  = (n_train + n_val, n_records)

So merely lowering `n_train` slides val and test backwards onto records that used to be training
data. Each data size would then be EVALUATED ON A DIFFERENT SET, and comparing effect sizes across
sizes -- the entire round -- would be comparing numbers measured on different test sets. The packs
must instead be rebuilt as

    [the first N training records] + [the SAME 3,750 val records] + [the SAME 12,500 test records]

so that only the training block changes. This file asserts that byte-for-byte afterwards rather
than trusting the arithmetic.

Which N records: `meta.json` records `order: sha256 of the sequence, ascending`, so record order is
already a content hash and "the first N" is a uniform random subsample, not a biased one.

NOT HANDLED HERE, and it is the next thing owed: a 337-record training set at 6,000 steps is about
850 passes over the data and will overfit far sooner than 33,750 records do. **The schedule and the
floor must be measured per size, not inherited.** Stage -1 is three baselines, not one.
"""
import json
import os

import numpy as np

SRC = "/mnt/ai/imprinter/packs/dna/coding"
DST = "/mnt/ai/imprinter/packs/dna"
#: (suffix, training records, first training record). The full pack already has this exact layout,
#: so it IS the 1/1 arm and is not rebuilt -- rebuilding it would only risk a transcription
#: difference.
#:
#: `coding_t337b` is a SECOND, DISJOINT 337-record draw (parent records 337-674). The t337 training
#: set is one draw: seeds vary initialisation and batch order but never WHICH 337 records, so
#: subsample-draw variance appears in no error bar. Composition is within 0.2% of the parent, so
#: the difference should be small -- but a "the effect grew tenfold at small data" conclusion would
#: otherwise rest on a single draw of 337 sequences out of 33,750. Thirty minutes buys the second
#: draw. (Raised by gate review.)
SIZES = (("coding_t3375", 3375, 0), ("coding_t337", 337, 0), ("coding_t337b", 337, 337))
PER_TOKEN = ("tokens.npy", "phase3.npy", "phase21.npy")


# NOTE: there is deliberately no local sha256 helper here. `imprinter.share.data_files` is the
# canonical hasher and it hashes EVERY .npy and .json in the pack directory. A first version of
# this file wrote its own FILES.json manifest INTO the pack, which added a sixth file to a
# five-file corpus and made every spec built against it fail with DATA_MISMATCH -- the bookkeeping
# broke the thing it was bookkeeping. Nothing but pack data goes in a pack directory, and the
# hashes come from the harness's own function so they agree by construction.


def build(name: str, n_train: int, first: int = 0) -> dict:
    meta = json.load(open(f"{SRC}/meta.json"))
    full_train, n_val = int(meta["n_train"]), int(meta["n_val"])
    n_rec = int(meta["n_records"])
    seq = int(meta["seq_len"])
    assert first + n_train <= full_train, f"{first}+{n_train} > {full_train} available"
    assert seq * n_rec == len(np.load(f"{SRC}/tokens.npy", mmap_mode="r"))

    out = f"{DST}/{name}"
    os.makedirs(out, exist_ok=True)
    # Record index ranges in the SOURCE pack. val and test are taken whole and unchanged.
    blocks = [(first, first + n_train), (full_train, full_train + n_val), (full_train + n_val, n_rec)]
    kept = sum(b - a for a, b in blocks)

    for f in PER_TOKEN:
        a = np.load(f"{SRC}/{f}", mmap_mode="r")
        np.save(f"{out}/{f}", np.concatenate([a[lo * seq:hi * seq] for lo, hi in blocks]))
    np.save(f"{out}/tok_off.npy", np.arange(0, kept * seq + 1, seq, dtype=np.int64))

    # Count the train/test overlap for THIS pack rather than copying the parent's. The parent
    # records 31; measured by exact record bytes it is 29 there, 5 at 3,375 records and 0 at 337.
    # A copied figure is a falsehood inside a content-addressed file, and it pointed the wrong way:
    # contamination FALLS as the training set shrinks, so it cannot manufacture the growth this
    # round looks for. (Raised by gate review.)
    tok = np.load(f"{SRC}/tokens.npy", mmap_mode="r")
    def _rows(lo, hi):
        return {np.asarray(tok[i * seq:(i + 1) * seq]).tobytes() for i in range(lo, hi)}
    overlap = len(_rows(first, first + n_train) & _rows(full_train + n_val, n_rec))

    m = dict(meta)
    m.update(n_records=kept, n_train=n_train, n_val=n_val, n_test=n_rec - full_train - n_val,
             n_tokens=kept * seq, test_rows_also_in_train=overlap,
             subsample_of="dna/coding", subsample_first_record=first,
             subsample_note=(
                 f"Training records {first} to {first + n_train} of {full_train}. "
                 f"{overlap} of them also appear in the test split (the parent has 29 of 33,750; "
                 f"contamination FALLS as the training set shrinks). The validation and test "
                 f"blocks are the SAME records as the parent pack, byte-for-byte, so losses are "
                 f"comparable across data sizes -- which is the only reason this pack exists. "
                 f"Built by campaigns/make_dna_subsample_packs.py, which asserts that identity."))
    json.dump(m, open(f"{out}/meta.json", "w"), indent=1, sort_keys=True)
    return {"out": out, "n_train": n_train, "kept": kept, "blocks": blocks, "seq": seq,
            "full_train": full_train, "n_val": n_val, "n_rec": n_rec, "first": first,
            "overlap": overlap}


def verify(info: dict) -> None:
    """The guarantee the round depends on: identical evaluation data at every size."""
    out, seq = info["out"], info["seq"]
    n_train, n_val = info["n_train"], info["n_val"]
    full_train, n_rec = info["full_train"], info["n_rec"]
    for f in PER_TOKEN:
        src = np.load(f"{SRC}/{f}", mmap_mode="r")
        new = np.load(f"{out}/{f}", mmap_mode="r")
        # val
        a = src[full_train * seq:(full_train + n_val) * seq]
        b = new[n_train * seq:(n_train + n_val) * seq]
        assert np.array_equal(a, b), f"{f}: VAL block differs from the parent pack"
        # test
        a = src[(full_train + n_val) * seq:n_rec * seq]
        b = new[(n_train + n_val) * seq:]
        assert np.array_equal(a, b), f"{f}: TEST block differs from the parent pack"
        # train is the parent's leading N records
        first = info["first"]
        assert np.array_equal(src[first * seq:(first + n_train) * seq],
                              new[:n_train * seq]), f"{f}: TRAIN differs"
    print(f"    verified: val and test blocks byte-identical to {SRC} in all "
          f"{len(PER_TOKEN)} per-token arrays")


def main() -> int:
    import dataclasses

    from imprinter.share import data_files
    from imprinter.spec import Spec

    base = Spec.from_json(open("campaigns/dna-period-curve/specs/base.json").read())
    for name, n_train, first in SIZES:
        info = build(name, n_train, first)
        verify(info)
        out = info["out"]
        corpus = dataclasses.replace(base.corpus, pack=out, structure=out)
        files = data_files(corpus)
        print(f"  {out}: records {info['first']}-{info['first']+n_train} train + "
              f"{info['n_val']} val + {info['n_rec'] - info['full_train'] - info['n_val']} test "
              f"= {info['kept']} records, {len(files)} hashed files, "
              f"{info['overlap']} train rows also in test")
        # Written BESIDE the pack, never inside it -- see the note above sha256's grave.
        json.dump(files, open(f"{out}.files.json", "w"), indent=1, sort_keys=True)
        print(f"      manifest: {out}.files.json")
    print(f"\n  the 1/1 arm is {SRC} unchanged -- it already has this exact layout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
