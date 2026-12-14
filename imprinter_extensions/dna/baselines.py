"""Reference baselines for ``demo_coding_vs_intergenomic_seqs``, published and local.

**Why this file exists.** A classification accuracy means nothing on its own. Two numbers make it
interpretable: what a published model gets on the same test split, and what a trivial feature
model gets. Without the second, a respectable-looking accuracy can be almost entirely a GC
detector; without the first, there is no way to say whether the harness is in the right ballpark
at all. Both sets are recorded here rather than quoted in prose so they can be audited and
recomputed.

**The local numbers are recomputed by ``main()``, not trusted.** Run
``python -m imprinter_extensions.dna.baselines`` to reproduce the table; it needs only the source
archives and torch, takes about two minutes on CPU, and prints what it measured beside what is
recorded below so a drift is visible rather than inferred.

**What the local numbers establish, and it is the point of the file.** A logistic regression over
64 codon counts reaches 87.0%, which is the published PyTorch CNN baseline. Adding five
*frame-free* period-3 power numbers -- the strength of the three-base rhythm, with the phase
deliberately discarded because the reading frame is arbitrary in each 200-base excerpt -- takes it
to 89.4%, which is the published TensorFlow CNN baseline and within two points of HyenaDNA. So
the three-base rhythm carries about **2.4 accuracy points that codon composition alone does
not**, and that is exactly the quantity a codon-phase imprint is supposed to deliver. It is also
why this benchmark cannot separate architectures by much: 69 hand-built numbers get within two
points of the best published result.
"""
from __future__ import annotations

import csv
import gzip
import itertools
import os
from collections import Counter

#: Published results on this dataset's own test split. From the Genomic Benchmarks results tables
#: (github.com/ML-Bioinfo-CEITEC/genomic_benchmarks/tree/main/experiments) and the papers named.
#: Recorded as a locator plus a number because none of it is reproducible here: these are other
#: people's models trained on other people's compute, and several were pretrained on whole
#: genomes while anything this harness runs is trained from scratch on this dataset alone.
PUBLISHED = {
    "CNN (PyTorch, official baseline)": (87.6, "Grešová et al. 2023, results tables"),
    "CNN (TensorFlow, official baseline)": (89.6, "Grešová et al. 2023, results tables"),
    "CNN (re-run, 5 seeds)": (89.2, "ConvNova / JanusDNA tables, ±0.8"),
    "GPT": (88.8, "ENBED table, arXiv:2311.02333"),
    "HyenaDNA": (91.3, "Genomic Benchmarks results tables"),
    "Caduceus-Ph": (91.5, "JanusDNA table, arXiv:2505.17257"),
    "DNABERT": (92.5, "ENBED table, arXiv:2311.02333"),
    "ENBED": (93.0, "arXiv:2311.02333"),
    "ConvNova": (94.3, "arXiv:2502.18538"),
}

#: Measured locally on 2026-10-25 by ``main()`` against the pinned source archives: a logistic
#: regression (LBFGS, L2 1e-4, standardised features) fitted on all 75,000 published train rows
#: and scored on all 25,000 published test rows. Deterministic, so a rerun that disagrees means
#: the data or the code moved.
LOCAL = {
    "majority class": 50.00,
    "GC content alone (1 feature)": 74.58,
    "single-base frequencies (4)": 75.82,
    "2-mer frequencies (16)": 81.53,
    "period-3 power alone (5, frame-free)": 78.04,
    "2-mer + period-3 power (21)": 86.85,
    "3-mer frequencies (64)": 86.98,
    "3-mer + period-3 power (69)": 89.36,
    "4-mer frequencies (256)": 88.14,
    "5-mer frequencies (1024)": 89.48,
}

#: What the whole table is for, in one number: the three-base rhythm's contribution on top of
#: codon composition. Compare it against a codon-phase imprint's effect in the same units.
PERIOD3_GAIN_OVER_CODON_COMPOSITION = round(LOCAL["3-mer + period-3 power (69)"]
                                            - LOCAL["3-mer frequencies (64)"], 2)

#: The leakage warning, as a number rather than a caution. GC is ~54% in coding and ~40% in
#: intergenomic, and GC alone classifies at 74.58%. So a coordinate computed from sequence
#: CONTENT can carry most of the label, and on this task it would look like a spectacular result.
#: ``phase3`` and ``phase21`` are functions of the token index and cannot.
GC_ONLY_ACCURACY = LOCAL["GC content alone (1 feature)"]


def _load(source_root: str, split: str):
    """The published rows of one split as ``(sequences, labels)``, labels 1 for coding."""
    from imprinter_extensions.dna import SOURCE_FILES, SEQ_LEN
    name = next(n for n in SOURCE_FILES if f"_{split}." in n)
    xs, ys = [], []
    with gzip.open(os.path.join(source_root, name), "rt", newline="") as f:
        for row in csv.DictReader(f):
            s = row["sequence"].strip().upper()
            if len(s) != SEQ_LEN:
                raise ValueError(f"{name}: a row is {len(s)} bases, not {SEQ_LEN}")
            xs.append(s)
            ys.append(1.0 if row["label"] == "coding" else 0.0)
    return xs, ys


def gc(xs):
    import numpy as np
    return np.array([[sum(c in "GC" for c in s) / len(s)] for s in xs], np.float32)


def kmer(xs, k: int):
    """Normalised k-mer frequencies. Composition only: no positional information survives."""
    import numpy as np
    keys = {"".join(p): i for i, p in enumerate(itertools.product("ACGT", repeat=k))}
    out = np.zeros((len(xs), len(keys)), np.float32)
    for r, s in enumerate(xs):
        c = Counter(s[i:i + k] for i in range(len(s) - k + 1))
        n = sum(c.values())
        for key, v in c.items():
            j = keys.get(key)
            if j is not None:
                out[r, j] = v / n
    return out


def period3_power(xs):
    """**Frame-free** period-3 strength: the squared DFT magnitude at frequency 1/3 of each base's
    indicator sequence, plus their total. Five numbers.

    The magnitude is kept and the **phase is discarded on purpose**. The phase is where in the
    codon the excerpt begins, and that is arbitrary per excerpt in this dataset (GC by position
    mod 3 is 53.85 / 53.89 / 54.01, a 0.16-point spread). So this feature says "there IS a
    three-base rhythm and here is how strong", never "here is where it starts" -- which is the
    same frame-invariance a period-3 ROTATION has and an absolute phase table does not. That
    correspondence is why this is the right classical feature to compare an imprint against,
    and it is the one spectral gene finders have used since the 1980s.
    """
    import numpy as np
    idx = {c: i for i, c in enumerate("ACGT")}
    a = np.zeros((len(xs), len(xs[0]), 4), np.float32)
    for r, s in enumerate(xs):
        for i, c in enumerate(s):
            j = idx.get(c)
            if j is not None:
                a[r, i, j] = 1.0
    n = a.shape[1]
    w = np.exp(-2j * np.pi * np.arange(n) / 3.0)
    f = (a * w[None, :, None]).sum(1)
    pw = (np.abs(f) ** 2 / n).astype(np.float32)
    return np.concatenate([pw, pw.sum(1, keepdims=True)], 1)


def logreg(Xtr, ytr, Xte, yte) -> float:
    """Test accuracy of an L2 logistic regression. LBFGS with strong-Wolfe line search from a
    zero start, so it is deterministic and needs no seed or learning rate."""
    import numpy as np
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as bce
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-8
    A = torch.from_numpy((Xtr - mu) / sd)
    B = torch.from_numpy((Xte - mu) / sd)
    ya = torch.as_tensor(ytr, dtype=torch.float32)
    yb = torch.as_tensor(yte, dtype=torch.float32)
    w = torch.zeros(A.shape[1], 1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=600, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = bce((A @ w).squeeze(1) + b, ya) + 1e-4 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return float((((B @ w).squeeze(1) + b > 0).float() == yb).float().mean()) * 100.0


def measure(source_root: str) -> dict[str, float]:
    """Recompute every entry of ``LOCAL``. Deterministic."""
    import numpy as np
    tr_x, tr_y = _load(source_root, "train")
    te_x, te_y = _load(source_root, "test")
    p3 = (period3_power(tr_x), period3_power(te_x))
    k = {n: (kmer(tr_x, n), kmer(te_x, n)) for n in (1, 2, 3, 4, 5)}
    out = {"majority class": round(max(sum(te_y), len(te_y) - sum(te_y)) / len(te_y) * 100, 2)}
    todo = [
        ("GC content alone (1 feature)", (gc(tr_x), gc(te_x))),
        ("single-base frequencies (4)", k[1]),
        ("2-mer frequencies (16)", k[2]),
        ("period-3 power alone (5, frame-free)", p3),
        ("2-mer + period-3 power (21)", (np.hstack([k[2][0], p3[0]]), np.hstack([k[2][1], p3[1]]))),
        ("3-mer frequencies (64)", k[3]),
        ("3-mer + period-3 power (69)", (np.hstack([k[3][0], p3[0]]), np.hstack([k[3][1], p3[1]]))),
        ("4-mer frequencies (256)", k[4]),
        ("5-mer frequencies (1024)", k[5]),
    ]
    for name, (a, b) in todo:
        out[name] = round(logreg(a, tr_y, b, te_y), 2)
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", default="/mnt/ai/imprinter/sources/dna")
    ap.add_argument("--tolerance", type=float, default=0.3,
                    help="accuracy points of drift from the recorded value that is an error")
    a = ap.parse_args(argv)
    got = measure(a.source_root)
    print(f"{'feature set':38s} {'measured':>9s} {'recorded':>9s}  drift")
    bad = []
    for name, want in LOCAL.items():
        have = got[name]
        d = have - want
        flag = "" if abs(d) <= a.tolerance else "  <-- DRIFT"
        if flag:
            bad.append((name, want, have))
        print(f"  {name:36s} {have:8.2f}% {want:8.2f}%  {d:+5.2f}{flag}")
    print(f"\nperiod-3 rhythm's gain over codon composition alone: "
          f"{got['3-mer + period-3 power (69)'] - got['3-mer frequencies (64)']:+.2f} points "
          f"(recorded {PERIOD3_GAIN_OVER_CODON_COMPOSITION:+.2f})")
    print("\npublished, on this same test split (not reproducible here):")
    for name, (acc, where) in sorted(PUBLISHED.items(), key=lambda kv: kv[1][0]):
        print(f"  {name:36s} {acc:8.2f}%   {where}")
    if bad:
        print(f"\n{len(bad)} feature set(s) drifted beyond {a.tolerance} points: "
              f"{[n for n, _, _ in bad]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
