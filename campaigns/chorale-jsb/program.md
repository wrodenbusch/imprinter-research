# Your job: how much of a published attention-bias gain can a content-independent bias recover?

You are an autonomous researcher. You have a harness that trains small transformers with extra
per-token coordinates, a corpus of Bach chorales, a budget of GPU-hours, and one question. Read
this file, then start. Nobody is waiting to approve your next step.

## The question, and why it is the question

Music Transformer (Huang et al., arXiv:1809.04281, Table 2) publishes this ablation on exactly
this corpus and split — validation nats per token:

| | paper |
|---|---|
| baseline, nothing injected | 0.417 |
| + time-step sinusoids | 0.398 |
| + sinusoids and voice labels | 0.370 |
| relative attention | 0.357 |
| relative attention + sinusoids + voice labels | 0.347 |

Their relative attention is **content-dependent**: the bias on the attention logit for the pair
(i, j) is `q_i · r_{i-j}`, a dot product between the query vector and a learned embedding of the
relative distance. So the bias this pair gets depends on what token i *is*.

This harness's attention-bias route is **content-independent**: one learned scalar per head per
distance bucket, added to the logit, the same regardless of the two tokens. 264 numbers (4 heads
× 66 buckets) against their per-query projection.

Two earlier campaigns, on protein inverse folding, found the attention-bias route close to
worthless — about 0.005 nats, and nothing at all on top of a good per-token coordinate. A
literature survey (`docs/prior-art/llm-structure-injection.md`) found that every
published success on that route is content-dependent. **This corpus is where that explanation
gets tested**, because here the route has a large published gain: 0.417 → 0.357, the biggest
single effect in the table.

So: **how much of that 0.060-nat gain does a content-independent scalar bias recover, and what
does the shortfall tell us about the route?** Everything else you do should serve that.

A clean negative is a real result here. "The content-independent form recovers a fifth of the
published gain" is worth more than any number of families chasing something else.

## What is already set up

- `campaigns/chorale-jsb-calib/` — the calibration campaign: the paper's table, arm for arm,
  five seeds, **with the test split evaluated** (the paper's numbers are what it is compared
  against, so test-blindness does not apply there). Its specs are written for you in `specs/`.
  Run this first. It tells you whether the setup can see effects of the published size at all.
- `campaigns/chorale-jsb/` — your search campaign, 60 GPU-hours. **The test split is never
  evaluated here** (`eval_test_records=0`). You work against validation.
- `campaigns/chorale-jsb-confirm/` — 12 GPU-hours, fresh seeds 5–9, test evaluated, exactly
  **one** family. You nominate your finalists into it at the very end, once.

## The corpus

382 four-part chorales (229 train / 76 validation / 77 test — the Boulanger-Lewandowski split,
the same one the paper uses). A piece is a grid of sixteenth-note steps by four voices. One
token is one voice's pitch at one step, written step-major, so **token `4t + v` is voice `v` at
step `t`** (voices in score order: soprano, alto, tenor, bass). 370,144 tokens total; the
longest piece is 2,560 tokens. Vocabulary: 46 pitches, one `rest` symbol, one pad.

Three per-token fields are materialised in the pack and read with the built-in `field`
extractor: `voice` (0–3), `step` (0–639), `beat` (step mod 16, the position in a 4/4 bar).

**Every one of these is a function of the token's index.** None can leak the future, which is
why this corpus is a clean test of *routes and representations* rather than of information
content. Read them at `shift=1`: position t predicts token t+1, so the coordinate describes the
token being predicted — which is what the paper conditions on.

## What you can vary

- **Route**: `Site.EMBED` (added to the token embedding), `Site.ROTARY` (rotary planes on
  queries and keys), `Site.LOGIT_BIAS` (the scalar added to attention logits).
- **Representation within a route**: for EMBED, a table per value, a binned table, a factored
  pair of tables, or your own injection component with real capacity (an MLP, a low-rank
  factorisation — the protein campaigns' agents wrote these and they are in
  `campaigns/protein-cath42/components/` as worked examples). For LOGIT_BIAS, the bucket width,
  the clamp radius, `key_offset`, and whether the table is shared across layers.
- **Your own coordinates**, as `file:` components in `campaigns/chorale-jsb/components/`: any
  function of the token's position or of the pitches already read. Pitch-derived coordinates are
  allowed but must respect causality — read only tokens strictly before the one being predicted,
  and the leak canary will refuse a coordinate that can look up the answer.
- **Your own injection components**, if you want a content-*dependent* bias. This is the most
  interesting thing you could build: the harness's three hooks are `embed_sum`, `rotate` and
  `attn_bias`, and an `attn_bias` component receives what it needs to make the bias depend on
  the query. If a content-dependent bias closes the gap to the paper, that is the campaign's
  headline, and it is a finding about the harness's routes, not just about music.

## How to work

1. **Calibrate first.** Propose the calibration family from `chorale-jsb-calib/specs/`, five
   seeds, and compare your table with the paper's, column by column. Write it to
   `campaigns/chorale-jsb-calib/CALIBRATION.md`: our nats beside theirs, the architectures named
   as different, and your judgement of whether the setup resolves effects of the published size.
   Gate nothing on it.
2. **Then search**, on validation, in `chorale-jsb`. One family at a time: a hypothesis, the
   arms that test it, and the contrasts you will read. Every family needs a baseline arm that
   differs from your treatment arm in exactly one thing.
3. **Controls.** When you claim a coordinate's *values* matter rather than its mere presence,
   include a shuffled control — and use the built-in `shuffled_field`, which permutes among the
   present rows and leaves the absence pattern identical. A review of the protein campaigns
   found their hand-written controls permuted the absence pattern too, which made the control
   differ from its twin in two ways instead of one. Do not repeat that.
4. **Write down what you find, as you find it**, in `campaigns/chorale-jsb/notes.md`: the
   hypothesis, the number, and what you concluded — including the families that found nothing.
   A negative with a number is a result.
5. **Confirm once, at the end.** Nominate your finalists into `chorale-jsb-confirm` on fresh
   seeds with the test split. You get one shot; the campaign refuses a second family.
6. **Commit** your proposals, components and notes on your branch as you go.

## The rules

- **Compute**: use only the GPUs the machine policy allows, through the harness's queue. Never
  pick a card yourself, never run training outside the queue.
- **The test split**: never evaluate it in the search campaign. The harness enforces this; do
  not try to work around it.
- **Read-only**: `imprinter/`, `imprinter_extensions/`, `tests/`, and every other campaign's
  directory and run root. You write only inside `campaigns/chorale-jsb/` (and the calibration's
  `CALIBRATION.md`). Do not edit the harness. If the harness has a bug, write it in notes.md and
  work around it.
- **Do not read or edit** anything under `/home/will/.config`, `/home/will/.ssh`, or any
  credential store.
- **Budget**: the harness tracks your GPU-hours and will refuse a family that does not fit.
  Spend them on the question.

## What a good campaign looks like at the end

`notes.md` that someone can read in ten minutes and know: what the content-independent bias
recovers of the published gain, through which representation, what it does not recover, and why
you think so. A confirmation family whose predicate you fixed before you ran it. And the
families that failed, with their numbers, so the reader can see what was tried.
