"""Coding and intergenomic DNA as two "fields" structures: a periodic phase the model cannot
read off its position planes.

**Why this corpus exists.** The one coordinate this project has confirmed through more than one
route is *metrical phase* -- where in the bar a note sits, worth 4.3% perplexity on the chorales
through the embedding and 3.1% as a rotation. The finding that generalised was not "beat
matters" but the condition under which it mattered: a **periodic phase the model cannot recover
from the position encoding it already has**. Absolute position was the worst arm this project has
run (+0.089 nats); relative distance it already had was worth nothing.

Coding DNA has exactly that structure and sharper. Protein-coding sequence is read in codons, so
base statistics repeat with **period 3**; the double helix also twists once per ~10.5 bases, so
nucleosome and groove-facing effects repeat with that period. Neither is recoverable from the
standard position encoding: on 16 geometric planes the *fastest* plane has a period of 6.3
tokens, so a period-3 signal is above its Nyquist limit and aliases. The model is therefore in
the same position a position-aware transformer was in on the chorales -- it has position, and it
still cannot see the phase.

**And the dataset supplies its own specificity control, which no earlier corpus here did.**
``demo_coding_vs_intergenomic_seqs`` contrasts coding sequence against intergenomic sequence, and
intergenomic DNA has no codon rhythm. So codon phase should help on one and do nothing on the
other. On the chorales that control had to be invented (a shuffled twin); on the proteins an
invented control -- a structurally meaningless period-5 phase -- harmed *identically* to the real
3.6-base helix phase, which is how we learned those rotary planes were not free. Here the two
populations differ in precisely whether the periodicity exists, so the control is the data.

**The reading frame is arbitrary, and it decides which route can work.** These are 200-base
excerpts, and they do not begin at codon boundaries. Measured over 20,001 training sequences, GC
content by position mod 3 in the coding half is 53.85 / 53.89 / 54.01 -- a spread of 0.16
percentage points, which is noise. Frame-aligned coding sequence would show a pronounced
third-position GC bias of several points. So position 0 of one excerpt is codon position 2 of
another, and:

* a **rotation** at period 3 exposes only *differences*, so "these two bases are in the same
  codon phase" holds whatever the unknown offset is. Frame-invariant by construction.
* an **absolute embedding** of ``position mod 3`` labels the three phase classes in an order that
  is randomly permuted per sequence. It cannot encode "this is a codon start".

That makes this corpus the inverse of the chorales, where the embedding won *because* the
absolute part of metrical phase was what mattered. Same kind of coordinate, opposite prediction,
from a property of the data -- which is the sharpest available test of whether
``docs/GUESSES.md``'s route rule ("rotation for relations, embedding for absolutes")
predicts rather
than merely describes.

**But see the note on the embedding in ``FIELDS`` below: the prediction that it is useless is
probably too strong**, and the reason is worth understanding before the round runs.

**Two packs, not one.** The specificity control is a comparison between two corpora, which needs
no per-class metric -- and the harness has none. One pack carrying a label field would need
machinery that does not exist.

**Leakage.** Codon phase is computed from the token index alone, so it carries no information
about the coding/intergenomic distinction and is safe. A **GC-content coordinate would not be**:
GC is 53.8% in the coding half against 40.2% in the intergenomic half, so a GC window would
substantially encode the label. That matters for the classification task the Genomic Benchmarks
are designed for, not for next-token loss on a single-class pack -- but it is written here
because it is the obvious coordinate to reach for and it would produce a spectacular, meaningless
result.

Data and licence. ``demo_coding_vs_intergenomic_seqs`` from Genomic Benchmarks version 1, Zenodo
record 16605299, **CC-BY-4.0** -- the best provenance of any corpus in this project: a citable
DOI, version-pinned, and properly redistributable with attribution. 75,000 train and 25,000 test
sequences, every one exactly 200 bases, perfectly balanced, alphabet exactly ACGT with no
ambiguity codes in either full file (checked, not sampled).
"""
from __future__ import annotations

from imprinter import api

#: Per-token fields, materialised so the built-in ``field`` extractor can read them. Both are
#: pure functions of the token index, exactly as the chorale pack's voice/step/beat are, so
#: neither can leak the future.
#:
#: **These exist only for EMBED arms.** A *rotation* at either period needs no field at all:
#: ``seq`` with ``RotaryAllocation(spectrum="period", period=3.0)`` and ``Kind.CYCLIC`` computes
#: the angle from the index directly. Do not materialise what an allocation can express.
#:
#: ``phase21``, not ``phase10``. The helical twist is ~10.5 bases, which is not an integer and so
#: cannot index a table; two full turns are **exactly 21 bases**, so ``index % 21`` captures the
#: helical phase exactly where ``% 10`` would drift half a base per turn. For a rotation the
#: question does not arise: the ``period`` spectrum takes a float, so 10.5 is exact there.
FIELDS = {"phase3": 1, "phase21": 1}
#: One token is one nucleotide.
RENDER = "nucleotides"

#: The pinned public source. **Not an ``hf://`` locator**, and that is a limitation rather than a
#: choice: ``imprinter.data.parse_source`` accepts only
#: ``hf://datasets/<org>/<name>@<40-hex commit>``, so a Zenodo DOI cannot be auto-fetched by
#: ``data.materialise`` however well pinned it is. ``dna_corpus`` therefore fetches the source
#: itself before materialising, and the corpus is still content-addressed, so
#: ``imprint reproduce`` verifies the bytes exactly as it does for CATH. See the module report:
#: this is a gap in the platform's data story, because a DOI is the canonical way science shares
#: data and the harness cannot consume one.
SOURCE = "https://zenodo.org/records/16605299"
DOI = "10.5281/zenodo.16605299"
SOURCE_FILES = ("demo_coding_vs_intergenomic_seqs_train.csv.gz",
                "demo_coding_vs_intergenomic_seqs_test.csv.gz")
#: sha256 of the two source archives as fetched 2026-10-25, so a re-fetch is verifiable even
#: though the fetch is not done by the core fetcher.
SOURCE_SHA256 = {
    "demo_coding_vs_intergenomic_seqs_train.csv.gz":
        "sha256:0c45fe6441d6686a6cfcb6c38dda6dfca8ba0b7ed73fc34a18424f3d3502563d",
    "demo_coding_vs_intergenomic_seqs_test.csv.gz":
        "sha256:283b5f1c76a46df05ccab4edc102faa35fe22c755bf69b6efa9525b92cd06e3b",
}
LICENCE = {"spdx": "CC-BY-4.0", "redistributable": True,
           "tags": ["genomics", "dna", "coding-sequence", "genomic-benchmarks"],
           "attribution": "Genomic Benchmarks version 1 (Gresova et al.), Zenodo record "
                          "16605299, doi:10.5281/zenodo.16605299, CC BY 4.0. Dataset "
                          "demo_coding_vs_intergenomic_seqs. Package code: Stanford/ILIAD "
                          "genomic-benchmarks, MIT."}

#: Nucleotide ids. Fixed here rather than derived from the data so the vocabulary cannot shift
#: between builds of different splits or labels; ``<pad>`` is the EOT symbol.
STOI = {"A": 0, "C": 1, "G": 2, "T": 3, "<pad>": 4}
EOT = STOI["<pad>"]
VOCAB_SIZE = len(STOI)
#: Every sequence in this dataset is exactly this long, checked over both full files.
SEQ_LEN = 200
#: Codon period, and two full turns of the double helix (2 x 10.5 bases).
CODON = 3
HELIX_TWO_TURNS = 21


def _open(corpus):
    from imprinter.formats.fields import FieldStructure
    return FieldStructure.open(corpus.structure, corpus.pack, FIELDS)


@api.format(api=1, version=1, render=RENDER, layout="fields")
def dna_coding_pack(corpus):
    """Protein-coding excerpts only: the half of the dataset where a codon rhythm exists."""
    return _open(corpus)


@api.format(api=1, version=1, render=RENDER, layout="fields")
def dna_intergenomic_pack(corpus):
    """Intergenomic excerpts only: the specificity control, with no codon rhythm to find."""
    return _open(corpus)


@api.format(api=1, version=1, render=RENDER, layout="fields")
def dna_both_pack(corpus):
    """**Both classes with a label per record: the published benchmark's own corpus.**

    A separate corpus from the two single-class packs rather than a replacement, because the two
    measure different things. On a single-class pack the coding/intergenomic contrast is a
    SPECIFICITY CONTROL for next-token loss -- does codon phase pay where the rhythm exists and
    not where it does not. Here the contrast IS the target, and the same codon rhythm is the
    discriminative signal. Measured locally on this test split, a logistic regression over 64
    codon counts reaches 87.0% and adding five frame-free period-3 power numbers takes it to
    89.4%, so the rhythm carries 2.4 points that composition alone does not -- which is the
    quantity a codon imprint is supposed to deliver.
    """
    return _open(corpus)


from imprinter_extensions.dna.build import (build_both, build_coding,  # noqa: E402
                                            build_intergenomic, fetch_source)

dna_coding_pack.build = build_coding
dna_intergenomic_pack.build = build_intergenomic
dna_both_pack.build = build_both

#: Which format serves which label.
FORMATS = {"coding": "imprinter_extensions.dna:dna_coding_pack",
           "intergenomic": "imprinter_extensions.dna:dna_intergenomic_pack",
           "both": "imprinter_extensions.dna:dna_both_pack"}
#: Record labels, only for the ``both`` corpus. Index 1 is coding.
N_CLASSES = {"both": 2}


def fingerprints(label: str) -> dict:
    """The recorded entry for one label from ``source.json``: ``files`` and the record counts."""
    import json
    import os
    from imprinter.api import ComponentError
    if label not in FORMATS:
        raise ComponentError("COMPONENT_ARGS",
                             f"{label!r}: a dna corpus label is one of {sorted(FORMATS)}")
    with open(os.path.join(os.path.dirname(__file__), "source.json")) as f:
        s = json.load(f)
    if label not in s["labels"]:
        raise ComponentError("COMPONENT_ARGS",
                             f"source.json holds no fingerprints for {label!r}; rebuild it with "
                             "build.write_source_json after building the packs")
    return s["labels"][label]


def dna_corpus(label: str, root: str | None = None, pack: str | None = None,
               source_root: str | None = None):
    """The content-addressed corpus for one label, built from the pinned Zenodo record.

    ``label`` is ``"coding"`` or ``"intergenomic"``. ``pack`` names an already-built pack to use;
    without it the pack is built under ``root`` (default ``<IMPRINTER_CACHE>/data``) in the same
    ``<data id>`` directory ``imprinter.data.materialise`` would use, fetching the source
    archives first if they are absent. Either way the result goes through ``materialise``, so the
    bytes are checked against ``files`` before the corpus is handed back and a tampered or
    half-written pack is refused rather than trained on.

    The fetch and the build are done here rather than by ``materialise`` because core's only
    fetcher takes ``hf://`` locators and this corpus's pinned source is a Zenodo DOI (see
    ``SOURCE``). That is the one thing this extension cannot express through the platform.
    """
    import os
    from imprinter import data
    from imprinter.spec import Corpus
    from imprinter_extensions.dna import build as _build
    files = fingerprints(label)["files"]

    def corpus(d: str):
        return Corpus("dna_" + label, d, d, RENDER, SEQ_LEN, VOCAB_SIZE, EOT,
                      format=FORMATS[label], files=files,
                      n_classes=N_CLASSES.get(label, 0))

    if pack is None:
        if root is None:
            from imprinter.cache import cache_root
            root = os.path.join(cache_root(), "data")
        pack = os.path.join(root, data.data_id(files)[:16])
        if not data.matches(corpus(pack)):
            src = _build.fetch_source(source_root)
            getattr(globals()[f"dna_{label}_pack"], "build")(src, pack)
    return data.materialise(corpus(pack))
