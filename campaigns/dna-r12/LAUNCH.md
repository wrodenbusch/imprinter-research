# Round 12 — does the field's own answer to reading frame beat ours, or combine with it?

Read this, then `docs/COMMON.md` — the claims that apply to every round, in the order the method
runs. Then, from `docs/RULES.md`, `docs/MEASURED.md` and `docs/GUESSES.md`, the sections matching
this round's declared scope: **`site=rotary`**, and the `corpus=` sections for the DNA packs. Read
the **"Controls, every time"** claims in `COMMON.md` before designing a family: three rounds in
two days lost their headline to a control, and this round carries one that has already killed a
result.

The four files are generated from the claims themselves (`tools/build_primers.py`), partitioned by
kind so you can see at a glance what is binding, what was measured, and what is still a guess you
are invited to refute. A **RULE** with no `(enforced: …)` note is honour-system.

## The question, and why it is not rhetorical

Round 6 is this project's one confirmed improvement on DNA: a period-3 rotation worth **−2.35
millinats per base** on fresh seeds and the held-out test split, 5/5 seeds, q=0.003, surviving its
own shuffled twin and beating the same coordinate delivered as a table.

Its novelty claim is: *no prior art, because the field solves reading frame by **tokenising in
triplets*** — CodonBERT, CaLM, cdsBERT, GenSLMs, EnCodon/DeCodon all work at codon level, which
bakes the frame into token boundaries and makes a positional prior redundant.

**We never measured the field's solution.** If triplets beat the rotation, round 6 is a worse
answer to a solved problem. If they combine, that is new and useful. The claim currently on the
dashboard rests on an untested premise, and that is what this round is for.

## Why the comparison is fair rather than us-against-a-better-method

Those models tokenise in triplets because their inputs are **frame-aligned** coding sequences
beginning at a start codon. These excerpts are not: GC content by position mod 3 is
**53.85 / 53.89 / 54.01**, a 0.16-point spread, which is noise. So a triplet here straddles real
codons two thirds of the time. **The field's answer assumes data this corpus does not provide**,
and whether it still helps is open.

## The measurement problem, already solved — do not undo it

**Tokenisation starts ahead.** Order-0 entropy is 1.3824 nats/base on the base stream and
**1.3628 on the codon stream**, because a codon token already carries its own within-triplet
composition. That is ~20 millinats/base of head start — **ten times round 6's entire confirmed
effect**. A naive comparison hands tokenisation the win on that alone.

**So the only honest metric is total nats per RECORD over identical bases.** `scored_span` is set
on both corpora so each scores **exactly bases 6–197 (192 bases)**: base span `(5, 198)` at
`unit_scale=1`, codon span `(1, 66)` at `unit_scale=3`. That equality is asserted in
`campaigns/make_round12_dna.py` — if you change a span, keep the assertion passing.

**The harness now enforces all of this, so you cannot get it wrong quietly.** `unit_scale` says
how many bases one token spans, `Corpus.scored_units()` turns each span into the base interval it
covers, and `Family.validate` refuses a family whose arms read different packs unless those
intervals are *equal* — printing both when they are not. It also refuses any contrast in such a
family that is not on `val_nats_page` / `test_nats_page`, because a base token and a codon token
are different units and a per-token comparison would report the tokenisation rather than the
model. You do not need to remember these rules; you need to not fight them.

* The old route for this was `Contrast.mask`, which the scorer has never implemented. That is
  unchanged and still refused — the span-and-scale check replaces it, and is a verification
  rather than a declaration.
* **The campaign permits two corpora**, named in its pinned terms (`corpus` plus `alt_corpora`).
  That is the operator's choice and part of the terms; an arm reading anything else is refused.

## The arms, built and cached

    base          base stream, position only                        the base baseline
    base_codon    + period-3 rotation                               round 6's CONFIRMED winner
    base_p7       + period-7 rotation                               THE CONTROL (see below)
    codon         codon stream, position only                       the FIELD'S answer
    codon_helix   + helical rotation at 3.5 codons (10.5 bases)     the COMBINED case

`codon_helix` is the combination that matters: tokenisation cannot express a period longer than
one token, so a helical rotation at 3.5 codons carries exactly what the tokenisation cannot.

## Carry the period-7 control. This is not optional.

On DNA **classification**, a structurally meaningless period-7 rotation matched the codon period
**exactly** on fresh seeds and the published test split: +2.22 accuracy points against +2.19,
difference −0.03. Round 7 therefore closed with no confirmed improvement, and the finding was
that a short-period rotary plane helps regardless of whether its period means anything.

Round 6's language-modelling result survived its own controls, so the two tasks disagree. **This
round is where that disagreement gets settled on one corpus with one metric.** If `base_p7`
matches `base_codon` here too, round 6's mechanism claim needs revisiting — which is a finding,
not a failure.

## What is already measured, so you do not spend seeds rediscovering it

* **Floor: 0.1152 nats per RECORD**, which is the measured 0.0006 nats per BASE (five seeds of
  the base baseline; seed sd 0.40 millinats, paired sds 0.29–0.62) times the 192 bases every
  record scores in both streams. **A floor has units.** Both campaigns were pinned with the
  per-base number while the round's only honest metric is per-record, which declared a
  resolution 192 times finer than the measurement supports — it would have passed noise as a
  finding. If you ever change a span, the floor moves with it.
* Baseline converges to **1.28988 nats/base** at 2,500 steps; the model finds 93 millinats below
  the order-0 entropy, twice what a 6-mer model finds.
* **Base-40 vs base-10000 baseline is unresolved** (−0.265 millinats, CI [−1.361, +0.830], q=0.75)
  on fresh test. Do not re-litigate it.
* Runs are **~3 minutes** at 2,500 steps. The budget is not the constraint — spend it on seeds
  and controls.
* **The two campaigns.** `dna-r12` is the search: 2,500 steps, 20 GPU-hours, `eval_test_records=0`
  — it cannot see the held-out split. `dna-r12-confirm` is the confirmation: same schedule, 10
  GPU-hours, `eval_test_records=12500` (the whole test split), one family only. It retrains that
  family's arm specs under its own schedule, so a confirmation gets fresh seeds and test numbers
  with no editing. Search first, then confirm the one family that looks real.
* 31 of 12,500 coding test records also appear in the source's train rows. Round 6 predeclared a
  sensitivity and the gain survived on the 12,469 non-overlapping records. Do the same if you
  make a test claim.

## Open questions worth your judgement

1. **Overlapping k-mers.** DNABERT tokenises with *overlapping* 3-mers, keeping base-level
   resolution and codon identity at once. That is a third representation the field actually uses
   and this round does not have. Is it worth an arm? Building the pack is cheap; say yes or no
   with a reason.
2. **Is `codon` even a fair baseline?** It has 66 positions against the base stream's 200, so it
   sees a third as many attention positions for the same bases. Is that a confound or the point?
3. **What would make the combination claim safe?** If `codon_helix` beats `codon`, the gain must
   be separated from "any extra plane helps" — which needs a meaningless-period control on the
   codon stream too. It is not in the shipped arms. Add it if you make that claim.

## Rules

* **One GPU, the one named in your launch prompt.** Never another card. This project uses cards 5 and 6 only; 3 belongs to another project, 4 is reserved, 7 is never ours.
* **If the brief and the pinned terms disagree, say so and stop — do not work around it.** The
  brief is written by the operator before the round; the pins are what the harness enforces during
  it. When they contradict each other one of them is a mistake, and only the operator can fix the
  pins. This round's own launch was blocked exactly that way: the brief asked for a longer schedule
  and a held-out confirmation while both campaigns were pinned to a schedule that forbade the first
  and an `eval_test_records=0` that made the second impossible. The researcher reported it instead
  of improvising, three broken campaigns got fixed, and the harness now refuses to pin that shape
  at all. A worked-around contradiction produces a number nobody can interpret.
* **Never poll.** One blocking `imprint run FID --campaign campaign.json --wait --timeout-h 6`
  per family. Round four's researchers made 535 status calls and almost no waits; it was most of
  those sessions' cost.
* `campaign.json` is pinned; the harness refuses on a change and names what moved.
* Edit only `campaigns/dna-r12/components/`.
* Write `campaigns/dna-r12/notes.md` as you go: every family and why, every number, every idea's
  verdict, every refutation of your own earlier claims, and a close-out saying plainly whether
  anything improved the model by the confirmation standard — fresh seeds **and** the held-out test
  split — in nats and perplexity percent.
* **Stage 8 is not optional.** Whichever way this goes it bears on a claim already published on
  the project's dashboard, and "the field's tokenisation is better" is as valuable a lesson as the
  reverse.
