# Round six: is codon phase to genomes what metrical phase is to music?

One researcher, one card. Read `IDEAS.md` first, then
`/home/will/imprinter-m1/docs/ROUTES.md`, then
`/home/will/imprinter-m1/docs/AUTORESEARCH-PROTOCOL.md` (stages 0 to 8).

## Read this first: the screen is already run, and the prediction held

Five seeds of four arms, full length, **validation split only** (no test split was touched).
Paired against `seq` at the same seed, in millinats, negative better:

    seq        1.28988 nats/base, seed sd 0.40 millinats     the baseline
    codon_rot     -2.20   sd 0.51   t  -9.69   5/5 negative   period-3 ROTATION
    codon_emb     -0.24   sd 0.62   t  -0.89   3/5 negative   index mod 3 as a TABLE
    seq40         +0.12   sd 0.29   t  +0.92                  base-40 baseline

**Rotation beats embedding by 1.95 millinats, paired, t = −9.07.** That is the direction
`docs/ROUTES.md` predicted from the frame measurement *before any run*, and it is the first time
the primer's route rule has predicted rather than described. It is also the first time this
project has a corpus where the two routes for one coordinate are cleanly separated in the
direction the data's structure implies.

**Your job is therefore not to rediscover this.** It is to (a) confirm it to the project's
standard — fresh seeds 5–9, the test split, which this screen deliberately did not touch — and
(b) find out *why* and whether anything else helps. Specifically:

* **The embedding is a null here, and the binding argument predicted it might not be.** The
  interesting question is now sharper: does the embedding fail because the model cannot bind to a
  per-sequence-arbitrary tag at all, or because binding costs more context than a 200-base window
  gives? Measure the embed arm's advantage *as a function of position within the sequence*. If it
  is negative early and positive late, the model binds and the window is the limit. That would be
  the round's best finding; `IDEAS.md` I1 says why.
* **The baseline audit is answered: it does not matter.** `seq40` is indistinguishable from `seq`,
  so more than a third of the position encoding addressing distances the data does not contain
  costs nothing measurable. Record it as a Stage 8 lesson and move on — do not spend the round on it.
* **Scale honestly.** 2.20 millinats is **0.22% perplexity**, against the chorales' 4.3%. The
  model finds 93 millinats below the order-0 entropy on its own; the imprint adds 2.2 more, about
  2.4% on top of what the model found unaided. Real, clean, and small. Do not write it up as
  though it were a chorale-sized effect.

Everything below was written before that screen and is still the brief; where it says to
establish the floor, the floor is **0.0006 nats** and it is in the campaign's terms.

## The question

The most transferable finding in this project is that **periodic phase the model cannot read off
its position planes is what pays** — metrical phase on the chorales is worth 4.3% perplexity,
confirmed on fresh seeds and the test split, while absolute position was the worst arm ever run
here (+0.089 nats) and relative distance the model already had was worth nothing.

Coding DNA has the same structure, more sharply. **Protein-coding sequence is read in codons, so
base statistics repeat with period 3.** With 16 geometric rotary planes the fastest plane has a
period of 6.3 tokens, so a period-3 rhythm is *shorter than anything in the model's positional
spectrum* and aliases.

**And the specificity control is the data.** Two packs are built from one source, split by label:
`dna_coding` and `dna_intergenomic`. Only the first has a codon rhythm. Round four had to invent
its control — a structurally meaningless period-5 phase — and that fake control is what revealed
the protein planes were already occupied. Here the control is a property of the corpus.

## What was measured before this campaign, and what it changes

Everything in this section was measured on the built packs, twice by different code. **Read it
before designing an arm: three of the four numbers moved the design.**

**1. The comb is real and label-specific.** Mutual information between bases *k* apart, in
millinats, over 4M bases:

    lag          1     2     3     4     5     6     9    10    12    21
    coding      25.9   3.5   6.1   0.7   0.6   5.4   4.9   0.6   4.6   3.4
    intergenomic 30.5  5.5   1.4   2.3   1.2   2.3   1.6   1.6   1.5   0.5

Every multiple of three in coding carries 3.4 to 6.1 millinats against 0.6 to 0.7 at
non-multiples — an eightfold comb — and intergenomic has no comb at all. **Note the first column.**
Intergenomic has *stronger* nearest-neighbour structure and more total short-range structure
(53 millinats of 6-mer headroom against coding's 46). The control isolates *periodicity*; it is
not a hard-corpus/easy-corpus contrast, and a difference in absolute loss between the two packs
means nothing.

**2. The 6-mer headroom is 46 millinats, and it is NOT the ceiling.** Entropy of the coding half:
order-0 1.3825, order-1 1.3566, order-5 (6-mer) 1.3367 nats per base. That looked like the
binding constraint — chorale effects were 32 to 44 millinats, so a chorale-sized effect here would
be the corpus's entire predictable structure. **Then the baseline was trained and it reached 1.337
at step 100 and 1.318 at step 200**, and the two codon arms were near 1.299 by step 600. The
transformer passes a 6-mer model within a hundred steps and keeps going, so 46 millinats is a
floor on what the model finds rather than a ceiling on what exists. **Establish the real headroom
yourself — converged baseline against the order-0 entropy of 1.3825 — and do it before
interpreting any arm.** The expected effect is still small and the resolution floor is still the
thing that decides whether this round can conclude anything; the 6-mer figure simply is not the
number to compare against.

**3. The standard baseline is mis-sized for 200-base sequences, so the round runs two.** At base
10000 with 16 planes the periods run from 6.3 out to about 35,000 tokens. **These sequences are
200 bases.** Only 7 of the 16 planes complete a rotation inside a sequence and 6 turn less than
one radian across the whole of it, so more than a third of the position encoding addresses
distances the data does not contain. `seq` keeps base 10000 because every earlier result in this
project used it; `seq40` is base 40, where all 16 planes turn at least once. **Report every arm
against both.** Which baseline is right for a short-sequence corpus is a result of this round, not
an assumption of it — and if the answer is clear it is a primer rule, not a quirk.

**4. Every arm starts where it should, and the two baselines do not start together.** Step-0
validation loss, one seed, before any training:

    seq              1.7476226078033448    (the reference)
    codon_emb        1.7476226078033448    bit-identical
    codon_emb_shuf   1.7476226078033448    bit-identical
    helix_emb        1.7476226078033448    bit-identical
    helix_rot        1.7476032720565795    -0.02 millinats
    codon_rot        1.7477499345779420    +0.13 millinats
    codon_both       1.7477499345779420    +0.13 millinats
    seq40            1.7507253690719604    +3.10 millinats

The three zero-init embed tables are bit-identical to the baseline, as the discipline requires.
The rotation arms are not, because adding a plane changes the attention geometry at step 0 — but
at 0.13 millinats the offset is a hundredfold smaller than round four's rotary arms on a
pretrained backbone, which started 0.15 *nats* behind. **`seq40` starting 3.10 millinats behind
`seq` is the number to keep in mind**: it is the same order as the effects this round is looking
for, so never compare an arm built on one baseline against the other baseline's number.

## The central prediction, which INVERTS the music result

These are 200-base *excerpts* and they are **not reading-frame aligned**: GC content by
position-mod-3 in coding is 53.85 / 53.89 / 54.01, a spread of 0.16 percentage points, which is
noise. Frame-aligned coding sequence shows a pronounced third-position bias. So each excerpt
begins at an arbitrary offset into the codon frame, and:

* **a rotation at period 3 is frame-invariant** — rotation exposes *differences*, so two positions
  three apart sit at the same angle whatever the unknown offset is;
* **an absolute embedding of `index % 3` labels the three classes in a per-sequence random order**,
  so it cannot encode "this is a codon start".

The prediction is therefore **rotation beats embedding here** — the reverse of the chorales, where
embedding won because the absolute part of metrical phase was what mattered. Same kind of
coordinate, opposite route, from a property of the data. **This is the first time the primer's
route rule makes a falsifiable prediction before the runs rather than describing results after
them.**

**Attack the prediction, because it is probably too strong.** A transformer can *bind* to a tag
that is arbitrary across sequences but stable within one: after ten or twenty bases the codon
statistics identify the frame, and from there three embedding rows are a usable within-sequence
coordinate. The premise survives measurement — adding absolute `index % 3` to a Markov model buys
0.00 to 0.43 millinats — but a Markov model cannot bind and a transformer can. **Two live
hypotheses, not one.** If the embedding works, the result worth reporting is the mechanism: show
that its advantage *grows with position* inside a sequence while the rotation's is flat from the
first base. That would be direct evidence of binding, and it would be this round's best finding.

## The leakage line

GC content is 54% in coding against 40% in intergenomic.

* **`phase3` and `phase21` are safe**: functions of the token index alone, carrying no label
  information, exactly as the chorale pack's voice/step/beat are.
* **A GC-window coordinate is not**: it substantially encodes the label, and on a classification
  task it would produce a spectacular and meaningless result.

Any coordinate derived from sequence *content* rather than position needs this checked before it
is proposed. Say in `notes.md` which side of the line each of your coordinates falls on.

## Two things already fixed, so you do not rediscover them

Both were caught by smoke-training all eight arms for ten steps before this brief was written —
which is the check round four skipped at a cost of 4.5 GPU-hours.

* The token-index extractor is called **`seq`**, not `index`. `imprint validate` passes a spec
  naming a non-existent extractor; `imprint build` is what refuses it.
* An **EMBED allocation over a float field needs `bins`, `lo` and `hi`.** The materialised fields
  are floats, so `phase3` is `bins=3, lo=0.0, hi=3.0` and `phase21` is `bins=21, lo=0.0, hi=21.0`
  — exact binning, value *k* into cell *k*.

All eight shipped arms validate, build and train. The coordinate caches are already built.

## Provenance

Genomic Benchmarks version 1 (Gresova et al.), dataset `demo_coding_vs_intergenomic_seqs`, Zenodo
record 16605299, DOI 10.5281/zenodo.16605299, **CC-BY-4.0**. The best-provenanced corpus in this
project: citable, version-pinned, redistributable with attribution, and content-addressed so the
bytes are verifiable by `imprint reproduce`. 50,000 sequences per label, every one exactly 200
bases, alphabet exactly ACGT with no ambiguity codes.

Two recorded imperfections, both left in place and pinned in a test rather than silently fixed:
**31 of the 12,500 coding test sequences also appear in train** (3 of 12,500 intergenomic), and
the pinned source is a **Zenodo DOI, which `imprinter.data.parse_source` cannot consume** — it
accepts only `hf://datasets/<org>/<name>@<40-hex>`, so the extension fetches its own source
before materialising. That is a gap in the platform's data story and it is written down as one.

## Rules

- **Compute: use card 3, 5 or 6. Cards 0, 1 and 2 are running another project — never touch
  them — and card 7 is never used by this project at all.** Cards 4, 5 and 6 are shared with the
  round-five chorale campaign, so check what is on a card before you fill it; four of this round's
  runs died of contention OOM when they were launched onto a card another job had just claimed.
- Runs are cheap: a full 2,500-step run is about **3 minutes**, so the budget is not the
  constraint and there is no reason to shorten a schedule or skimp on seeds. Spend the budget on
  seeds and on controls.
- **One blocking wait per family**, never `imprint status` in a loop: use
  `imprint run FID --campaign campaign.json --wait --timeout-h 6`. Measured across round four:
  535 status polls, almost no waits, and it was most of those sessions' cost.
- `campaign.json` is pinned; the harness refuses on a change and names what moved.
- Edit this campaign's `components/`, never `/home/will/imprinter-m1`.
- Pair every values claim with its `shuffled_field` twin.
- **Stage 8 is not optional.** This round is the first where the primer's route rule predicts
  before the runs, and the first corpus imprinter builds itself from a pinned public DOI. Both
  belong in the lessons whichever way the numbers come out — including "the rule failed to
  predict", if that is what happens.
