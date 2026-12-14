# Proteins, round three: does redundancy with the sequence prior predict the gain?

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

**Does the gain from a structural coordinate track how much of it the sequence prior already
knows?**

That is the hypothesis stated as a measurement on this data. The pieces are already here:

- the whole-structure environment descriptor is worth **0.2256 nats** on a 4.7M model trained
  from scratch and only **0.071** on ProGen2-small fine-tuned -- a pretrained model with no
  structure at all matches a from-scratch model *given* the backbone;
- round two localised most of what remains to the **neighbouring residues' backbone torsions**
  (-0.0157, 5 of 5 seeds), and found the gain depends on values being aligned to the right
  residue rather than on the presence pattern (-0.099 and -0.100);
- two badly scaled channels were swamping the embedding MLP; rescaling bought 0.020.

Under the hypothesis, the descriptor shrank on the pretrained model because the sequence prior
already implies much of it. **That is directly measurable.** For each group of channels, ask how
well it can be predicted from sequence alone -- `imprint lookup` is CPU-only and scores how much
a coordinate predicts on its own, and you can build the reverse direction as a component -- and
then ask whether the groups the prior cannot predict are the ones that still help.

If redundancy predicts the gain, we have a design principle for every later campaign: measure a
coordinate's redundancy before spending a card on it. If it does not, the hypothesis is wrong
and we need another.

Round two is finished and in `campaigns/protein-cath42-ft-codex/notes.md`, with the earlier
from-scratch campaigns in `campaigns/protein-cath42/REPORT.md`. Read them first; do not re-run
what they settled.


## Your budget, and what it buys

20 GPU-hours on one card. The rates are now measured, so a budget hour is a card hour:
- a full 2000-step run: **1.5 hours** (2.64 s/step), and the confirmation is ten
  of them, so it alone is 15 of your 20 hours
- round two's agent screened at 450 steps for 0.33 h, which is the right instinct

Which means roughly four or five truncated screens plus the confirmation -- plan accordingly. Screen cheap, and spend seeds only where the answer is unclear --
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
  directory and run root. Finished campaigns are there to read -- round two, and the from-scratch campaigns. You write only inside
  `campaigns/protein-r3-claude/`. Do not edit the harness; if it has a bug, note it and work around it.
- Never read or edit anything under `/home/will/.config` or `/home/will/.ssh`.
- **Confirm once**, in `protein-r3-claude-confirm`: one family, fresh seeds 5-9, full-length runs, the test
  split, predicate fixed before you run it. It accepts one family ever.

## The literature is local

`papers search "..."` searches every arXiv abstract (3.2M) and the full text of stored papers.
Use it at stages 1 and 2 of the protocol, and `papers add <id>` when you read something that
mattered, so the next researcher has it. Searching costs seconds; a wasted family costs hours.

## What a good campaign looks like at the end

`notes.md` someone can read in ten minutes and know whether the hypothesis held, what evidence
decided it, and what you would do next -- including the families that found nothing, with their
numbers.
