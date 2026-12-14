# Imprinter research

Experiments on **what a model is told about each token beyond its identity**, and on *how* that
information should be delivered. Most data declares structure beyond a sequence index: an AST
has depth, an image has rows and columns, coding DNA has a reading frame, a radio signal has a
phase. Does giving a model such a coordinate help, by how much, and **which delivery route does
each coordinate need?**

The harness is a separate repository, [imprinter](https://github.com/wrodenbusch/imprinter). This
one holds the domain extensions, the experiment definitions and the results.

## Results

Every contrast is paired across seeds, false-discovery-rate corrected, and judged against a
pre-registered resolution floor; confirmation rounds rerun on fresh seeds and the held-out test
split. Results by domain are in [docs/RESULTS.md](docs/RESULTS.md), and each campaign's
`notes.md` holds its own tables.

## Contents

```
campaigns/              96 campaigns: specs, generators, pre-registered predicates, write-ups
campaigns/rf/           the radio programme: IQ, OFDM and array generators, ROUNDS.md
docs/RESULTS.md         findings by domain
docs/RULES.md           rules about the harness and about running these experiments
docs/MEASURED.md        measurements; docs/GUESSES.md, explicitly unverified
docs/prior-art/         literature and novelty checks
imprinter_extensions/   domain extensions: CATH proteins, DNA, Bach chorales, Python AST, chat,
                        robot manipulation (LIBERO, MiniVLA), ProGen2 and Qwen2 backbones
tools/                  analysis scripts
tests/                  tests for the extensions and campaign machinery
```

The radio corpora are on Hugging Face as
[wrodenbusch/imprinter-rf](https://huggingface.co/datasets/wrodenbusch/imprinter-rf), with per-sample
ground truth, and regenerate exactly from `campaigns/rf/`. Other corpora and model weights come
from their original sources under their own licences, which each extension declares.

## Running

The harness is pinned to an exact commit in `pyproject.toml`. Arm ids are content-addressed over
the spec and the code (including these extensions), so a different commit gives different ids.

```
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

Each round is two campaigns: a **search** stage, then a **confirmation** stage on fresh seeds with
the test split. Every family's arms, contrasts, seeds and floor are fixed before it runs, and a
round reports its predicate's verdict.

## Licence

MIT, for the code only. Corpora keep their own terms.
