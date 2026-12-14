# Chorales, round three: is there a coordinate the model cannot already infer?

You are an autonomous researcher with **one GPU card**, **20 GPU-hours**, and one question.
Read this, then `/home/will/imprinter-m1/docs/AUTORESEARCH-PROTOCOL.md`, then start. Nobody is
waiting to approve your next step.

## The theory you are testing

Three campaigns here concluded that the attention-bias route -- adding a learned number to the
attention logit for a pair of positions -- was nearly worthless: ~0.005 nats on proteins,
*negative* on music, against a published 0.060 for the same route in Music Transformer. The
explanation we settled on was that every published success is **content-dependent** (the bias
depends on what the two tokens are) while ours is a plain scalar per distance bucket.

**That explanation is wrong, and a literature search refuted it.** Graphormer's headline
mechanism is, verbatim: "a learnable scalar indexed by (v_i, v_j), and shared across all
layers", added to the query-key product -- our mechanism exactly -- and it wins on graph
benchmarks. ALiBi uses a *static, non-learned* per-head slope, simpler still, and is standard
practice.

So content-dependence is not the dividing line. The better hypothesis, which fits all of our
data:

> **A coordinate helps when it carries information the model cannot obtain any other way, and
> fails when it restates something the model already has.**

Graphormer's shortest-path distance is unavailable otherwise -- a graph has no inherent
sequence order. Our music coordinate was *step distance*, which nearly restates token position,
which the model already encodes. Our protein coordinate was spatial distance, genuinely new,
and that one gave a small positive rather than a negative.

**This hypothesis has never been tested deliberately. That is your job.**

## Your question

**On this corpus, is there a coordinate the model cannot infer from position -- and does it
behave differently from the ones it can?**

Every coordinate used here so far (`voice`, `step`, `beat`) is a function of the token's index:
voice is `index % 4`, step is `index // 4`, beat is `step % 16`. The model already encodes
position. Under the hypothesis above, *that is why* the step-distance bias failed: it restated
what the model had.

So the test is to build a coordinate that is **not** derivable from position, feed it through
the same routes, and see whether it behaves like Graphormer's rather than like ours. Candidates,
all computable from pitches **strictly before** the token being predicted, so none can leak:

- the pitches sounding at the previous step (the current harmony);
- the interval from the predicted voice's previous pitch, or from the bass;
- the chord implied by the previous step, as a categorical label you define;
- the melodic contour of the last few steps in this voice.

Compare, at minimum: a position-derivable coordinate and a content-derived one, through the
**same** route, against the same baseline. If the hypothesis holds, the content-derived one
should earn its keep where the positional one did not -- and should work through the attention
bias, which is the route the hypothesis says was never the problem.

Round one and round two are finished and in `campaigns/chorale-jsb/notes.md` and
`campaigns/chorale-jsb-b/notes.md`. Read them: between them they establish the baseline table,
that the bias alone is worse than nothing, that it adds 0.013 on test on top of good
coordinates, and that its shape (bucket width, radius, token against step axis) barely matters.
Do not re-run those.


## Your budget, and what it buys

20 GPU-hours on one card. The rates are now measured, so a budget hour is a card hour:
- an embed or rotary arm: **2.5 minutes** at full length (2500 steps)
- an attention-bias arm: **29 minutes** -- it loses the flash-attention kernel
- best validation lands at step **500-800**, so a screen truncated near 1200 steps
  costs half and loses nothing

Which means roughly ten two-seed screens plus a five-seed confirmation. Screen cheap, and spend seeds only where the answer is unclear --
the protocol explains why "unclear" is a third outcome and not a miss.

## The rules

- **Compute**: your one card, through the harness's queue. Never pick a card yourself, never
  train outside the queue.
- **The test split**: never evaluated in your search campaign. The harness enforces it.
- **Controls**: when you claim a coordinate's *values* matter rather than its presence, use the
  built-in `shuffled_field` -- it permutes among present rows and leaves the absence pattern
  identical. Hand-written shuffles in two earlier campaigns moved the missing-value pattern too,
  so the control differed from its twin in two ways.
- Every family needs a baseline arm differing from its treatment arm in exactly one thing.
- **Read-only**: `imprinter/`, `imprinter_extensions/`, `tests/`, and every other campaign's
  directory and run root. Finished campaigns are there to read -- rounds one and two of this dataset. You write only inside
  `campaigns/chorale-r3-claude/`. Do not edit the harness; if it has a bug, note it and work around it.
- Never read or edit anything under `/home/will/.config` or `/home/will/.ssh`.
- **Confirm once**, in `chorale-r3-claude-confirm`: one family, fresh seeds 5-9, full-length runs, the test
  split, predicate fixed before you run it. It accepts one family ever.

## The literature is local

`papers search "..."` searches every arXiv abstract (3.2M) and the full text of stored papers.
Use it at stages 1 and 2 of the protocol, and `papers add <id>` when you read something that
mattered, so the next researcher has it. Searching costs seconds; a wasted family costs hours.

## What a good campaign looks like at the end

`notes.md` someone can read in ten minutes and know whether the hypothesis held, what evidence
decided it, and what you would do next -- including the families that found nothing, with their
numbers.

## A correction, 2026-10-23 (read this before trusting the numbers above)

Three things in the framing you were given were wrong, found by reading the paper's own text
rather than a summary of it:

1. **The 0.060 "published gain from relative attention" is confounded.** The paper's
   relative-attention row also doubles the model, 256 hidden and 256 attention to 512 and 512.
   It is not a measurement of the route. **Do not treat it as a target.** Compare within our own
   arms, where the model is held fixed.
2. **Their extra sinusoids are CONCATENATED to the input**, not added to the token embedding,
   and their baseline is a standard Transformer that already has positional encoding.
3. **Our baseline had no positional information at all.** This harness's model has no positional
   input except the imprinter, and an arm with no coordinates is position-free. So every chorale
   result so far is "coordinate versus nothing", which is why a token-distance bias looked worth
   0.203 nats and the same bias is worth 0.013 once real coordinates are present.

**Two new reference arms are in `specs/`:**

* `pos.json` -- the token's own index on 16 fixed geometric (sinusoidal) rotary planes, which is
  what a standard transformer has. **This is the baseline to compare against.** Milestone 1 of
  this project used exactly this arm.
* `pos_step_rot.json` -- `pos` plus the sixteenth-note step through the **rotary** route.

That second arm exists because of the other thing this review found: across three chorale
campaigns and 39 experiments, **the rotary route was used zero times.** Not because anyone
judged it wrong -- because the reference arms handed over were embed and attention-bias, and
agents follow the arms they are given. A metric quantity whose differences should matter is the
textbook case for rotary. Stage 3 of the protocol now requires writing out all three routes with
their pros and cons before generating ideas, which is the step that catches this.
