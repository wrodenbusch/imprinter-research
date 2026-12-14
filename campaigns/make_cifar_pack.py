"""CIFAR-10 as raster pixel sequences, with 2-D position baked in as fields.

The arm this serves. RoPE-ViT (Heo et al., ECCV 2024, arXiv 2403.13298) reports that 2-D rotary
position transfers across test resolution where absolute position collapses: ViT-S trained at 224
scores 80.4 at 224 and **35.4** at 96 with absolute position, against 80.9 and **55.9** with
rotary. Twenty points. That is the only vision position result large enough to measure at this
project's scale -- the native-resolution gains are +0.2 to +0.5 points and would vanish inside a
five-seed floor.

**The confound worth challenging, and nobody has isolated it.** Rotary and absolute differ in TWO
ways at once: rotary is *relative*, and rotary's angle is a *continuous function of the coordinate*,
defined at any value. A learned absolute table has one row per grid cell and is simply undefined
off-grid. At a new resolution the second difference alone could explain the collapse -- and standard
practice is to *interpolate* position embeddings when changing resolution, which the paper's
baseline may not do. So the experiment holds the information constant (row, col) and varies only
the delivery, including a delivery that is absolute but continuous:

    none        no position coordinate            ViT's own Table 8 control (0.614 vs 0.640)
    abs_grid    learned table, one row per cell   the paper's APE
    abs_norm    row/col normalised to [0,1]       NOTHING IN THE PAPER -- the challenge arm
    rot_axial   row and col on separate planes    the paper's RoPE-Axial

If `abs_norm` recovers most of `rot_axial`'s advantage at the shifted resolution, the paper's
attribution to rotation is wrong and the effect is about off-grid definedness. A literature check
(local arXiv, 3.2M abstracts) found the mechanistic comparison of APE and RoPE in ViTs
(2610.13992, a month old) but it works at FIXED resolution and does not touch this; LookHere
(2405.13985) and ResFormer (2212.00776) address resolution by changing the architecture rather than
isolating the cause.

WHY FIELDS AND NOT AN EXTRACTOR. `row` and `col` have to be correct for each record's own width,
because the whole point is that the same model sees a 32-wide grid in training and a 16-wide one at
evaluation. Baking them into the pack makes that automatic -- exactly how the DNA pack bakes
`phase3` and `phase21` -- and needs no new extractor: the existing `field` extractor reads them.
`rown`/`coln` are stored scaled to 0..255 so that **row 8 of 16 and row 16 of 32 both give 128**,
which is the alignment the challenge arm depends on and the thing a grid-indexed table cannot do.

THIS BUILDS THE NATIVE-RESOLUTION PACK ONLY, deliberately. The two-resolution version needs records
of two different lengths in one pack, and whether the harness micro-batches that cleanly is
unverified. Three designs today were built on unverified assumptions about the harness and all
three were wrong. Prove this one loads and trains first.

Tokens: luma grayscale quantised to 16 levels, vocab 17 with 16 as the pad id. Coarse on purpose --
pixel precision is not what a position-encoding experiment measures, and 16 levels keeps the task
learnable at 14M parameters while leaving ln 16 = 2.77 nats of headroom.
"""
import json
import os
import pickle
import tarfile

import numpy as np

ARCHIVE = "/mnt/ai/datasets/cifar-10-python.tar.gz"
OUT = "/mnt/ai/imprinter/packs/cifar32"
SIDE = 32
LEVELS = 16
PAD = LEVELS            # one past the last level, as the DNA pack uses 4 for a 4-base alphabet
#: CIFAR ships 5 training batches of 10,000 and one test batch of 10,000. The last 5,000 of the
#: training half become validation, so the published test split stays untouched as test.
N_TRAIN, N_VAL, N_TEST = 45000, 5000, 10000


def load() -> tuple:
    """(images, labels) with images uint8 (n, 3, 32, 32), train batches then the test batch."""
    xs, ys = [], []
    with tarfile.open(ARCHIVE) as tf:
        names = sorted(n for n in tf.getnames() if "/data_batch_" in n or n.endswith("test_batch"))
        names = [n for n in names if "data_batch" in n] + [n for n in names if "test_batch" in n]
        for n in names:
            f = tf.extractfile(n)
            d = pickle.load(f, encoding="latin1")
            xs.append(np.asarray(d["data"], np.uint8).reshape(-1, 3, SIDE, SIDE))
            ys.append(np.asarray(d["labels"], np.int64))
    return np.concatenate(xs), np.concatenate(ys)


def tokens_of(img: np.ndarray) -> np.ndarray:
    """One image (3, S, S) uint8 -> (S*S,) tokens in [0, LEVELS), raster order.

    Luma, then a uniform quantiser. Integer arithmetic throughout so the result is exactly
    reproducible on any machine -- a pack is content-addressed and a float rounding difference
    would change its hash.
    """
    r, g, b = img[0].astype(np.int32), img[1].astype(np.int32), img[2].astype(np.int32)
    luma = (299 * r + 587 * g + 114 * b) // 1000          # 0..255, integer luma
    return (luma * LEVELS // 256).astype(np.int16).reshape(-1)


def main() -> int:
    if not os.path.isfile(ARCHIVE):
        print(f"  missing {ARCHIVE}")
        return 1
    imgs, labels = load()
    n = len(imgs)
    assert n == N_TRAIN + N_VAL + N_TEST, f"{n} images, expected {N_TRAIN+N_VAL+N_TEST}"
    print(f"  loaded {n} images, {imgs.shape[1:]} each")

    os.makedirs(OUT, exist_ok=True)
    per = SIDE * SIDE
    toks = np.concatenate([tokens_of(im) for im in imgs])
    assert len(toks) == n * per and toks.min() >= 0 and toks.max() < LEVELS
    np.save(f"{OUT}/tokens.npy", toks)
    np.save(f"{OUT}/tok_off.npy", np.arange(0, n * per + 1, per, dtype=np.int64))

    # Position, per token, correct for THIS record's width. One record's worth, tiled.
    rows = np.repeat(np.arange(SIDE, dtype=np.int16), SIDE)
    cols = np.tile(np.arange(SIDE, dtype=np.int16), SIDE)
    np.save(f"{OUT}/row.npy", np.tile(rows, n))
    np.save(f"{OUT}/col.npy", np.tile(cols, n))
    # Normalised so that a position ALIGNS across grid sizes: row 8 of 16 and row 16 of 32 both
    # give 128.
    #
    # The denominator is SIDE, not SIDE-1, and that is the whole point. A first version used
    # `row*255//(SIDE-1)`, the usual "map endpoints onto [0,1]" convention -- which normalises the
    # ENDS and misaligns everything between them: 8/15 = 0.5333 against 16/31 = 0.5161, giving 136
    # and 131, which land in different bins. `row*256//SIDE` gives row*16 at SIDE=16 and row*8 at
    # SIDE=32, so every position of the coarser grid lands exactly on a position of the finer one.
    # The brief claimed the alignment while the arithmetic denied it; a gate review computed both.
    rn = (rows.astype(np.int32) * 256 // SIDE).astype(np.int16)
    cn = (cols.astype(np.int32) * 256 // SIDE).astype(np.int16)
    np.save(f"{OUT}/rown.npy", np.tile(rn, n))
    np.save(f"{OUT}/coln.npy", np.tile(cn, n))
    np.save(f"{OUT}/label.npy", labels.astype(np.int16))

    meta = {
        "dataset": "cifar-10-python",
        "source": "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz",
        "archive_sha256": "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce",
        "render": "raster-pixels-grayscale",
        "side": SIDE, "seq_len": per, "block_size": per,
        "levels": LEVELS, "vocab_size": LEVELS + 1, "eot": PAD,
        "n_records": n, "n_train": N_TRAIN, "n_val": N_VAL, "n_test": N_TEST,
        "n_tokens": int(len(toks)),
        "order": "the five published training batches in order, then the published test batch",
        "fields": {"row": 1, "col": 1, "rown": 1, "coln": 1},
        "normalisation": "rown = row*256//side, so a position aligns across grid sizes",
        "tokeniser": ("integer luma (299R+587G+114B)//1000, then luma*16//256 -- integer "
                      "arithmetic throughout so the pack hash is machine-independent"),
        "licence": {"spdx": "unknown", "redistributable": False,
                    "attribution": "CIFAR-10 (Krizhevsky 2009), "
                                   "https://www.cs.toronto.edu/~kriz/cifar.html. No explicit "
                                   "licence; research use. NOT redistributed by this project."},
        "note": ("Native-resolution pack only. The resolution-shift arm needs a second pack whose "
                 "evaluation records are 16x16; whether the harness micro-batches two record "
                 "lengths in one pack is unverified, so that is deliberately not built yet."),
    }
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1, sort_keys=True)
    print(f"  wrote {OUT}: {n} records x {per} tokens, vocab {LEVELS + 1}")
    print(f"    splits  train {N_TRAIN}  val {N_VAL}  test {N_TEST} (the published test batch)")
    print(f"    fields  row col rown coln")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
