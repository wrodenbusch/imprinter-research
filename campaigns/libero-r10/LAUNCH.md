# Round 10 — does an explicit 2-D coordinate help a model that already has one?

Read `docs/COMMON.md` first — that is the method, and it applies to every round. Then, from
`RULES.md`, `MEASURED.md` and `GUESSES.md`, read the sections your declared scope selects: this
round is `corpus=libero`, `site=rotary` and `site=embed`, `backbone=pretrained`, `task=read`. Do
not read the three files end to end; they are the complete record, not your reading list.

Every claim in them is labelled. **RULE** is binding, and `(enforced: …)` names the code that
refuses — a RULE without that note is honour-system, and two thirds of them are. **MEASURED** is
an observation with its scope. **GUESS** is a hypothesis you are invited to refute; refuting one
is a result.

## The question

MiniVLA puts **nothing** explicit in its language model about where a patch is. 2-D position
lives in the vision encoder, and whatever survives the projector is all the language model gets.
Nobody in the field adds patch coordinates to the language half of a vision-language-action model.

So: **does telling the language model where each patch is help a model that already has that
information upstream?** A clean null is a real answer here — if the projector and the language
model reconstruct patch layout perfectly well from the vision tower's own embedding, the
coordinate should be worth nothing, and that is worth knowing.

## Why this is not a repeat of rounds 8 and 9

**Round 8 gave a from-scratch model three coordinates as learned tables and all three made it
worse.** Round 9 could not separate anything. Round 11 could not either — its detection limit was
~0.09 nats against effects of 0.0065 to 0.0325, which was knowable before it ran.

Three things differ here, and the third is the one that makes this round new:

1. **The model is pretrained**, so this is the fine-tuned regime rather than from scratch.
2. **It already has spatial information**, which rounds 8 and 9 did not — their patches carried
   raw pixels with no positional encoding anywhere.
3. **Qwen2.5 spends every one of its 64 channels per head on position.** There is no spare rotary
   capacity. A rotary coordinate here cannot occupy an empty plane; it must **share** one, adding
   its angle to an angle already in use. Every previous rotary arm in this project took spare
   capacity. This is the first that cannot, and the primers record the consequences as unmeasured.

## The published claim you can test, which nobody has

ViT's own positional-embedding ablation (Dosovitskiy et al., 2010.11929, Table 8), few-shot
accuracy:

    no position at all   0.6138
    1-D raster order     0.6421      <- the best
    2-D row + column     0.6400
    relative             0.6403

On 2-D images, telling the model the 2-D layout **does not beat** pretending the patches are a
flat sequence. Having *any* coordinate is worth 2.8 points; *which* coordinate is worth 0.2. Their
own conclusion is "no large differences between the different ways of encoding spatial
information" — reported as single numbers, **with no seeds and no error bars**.

Both of their encodings are **tables**. This project's route rule says relational quantities
belong in rotations, and "which patch is adjacent to which" is relational. ViT could not test
that in 2020. **You can.** Whether the 1-D/2-D tie is a fact about images or an artifact of
delivering both as tables is an open question with a published number attached to it.

## What is built, verified, and yours to use

* **The backbone.** `imprinter_extensions.qwen2` reproduces `transformers`' own Qwen2 forward pass
  on these weights to a maximum logit difference of **exactly 0.0** in fp32. Three registered
  arms: `qwen2_frozen` (0 of 521,584,768 trainable), `qwen2_lora` (540,672 trainable, 0.1%, peak
  4.6 GiB of 15.6), `qwen2_tuned` (all of them — **it will not fit; do not use it**).
* **The weights** load with zero unmapped tensors, architecture inferred from the tensors rather
  than a config (there is no architecture config in this checkpoint). The checkpoint is pinned to
  the corpus, so a forgotten environment variable cannot silently swap in base Qwen — that
  mistake cost a day.
* **The corpus**: ten tasks from `libero_90`, the suite this checkpoint was trained on. 256 patch
  positions carrying pre-projector 2176-wide features, a prompt, then 7 action tokens. Only the
  action tokens are scored, by token id. Splits are by **episode**, 40/5/5 per task — a timestep
  split would report memorisation as generalisation.

## The numbers

    baseline, LoRA with no coordinate   2.8154 nats   (best milestone, 5 seeds)
    seed sd                             0.0083
    FLOOR (paired sd), MEASURED         0.0117
    resolution at 5 seeds               0.0134   (~0.5% of the loss)
    resolution at 8 / 12 seeds          0.0106 / 0.0087
    budget                              60 GPU-hours search, 30 confirm
    schedule                            4,000 steps; best milestone measured at 2,400

All measured on 2026-10-29, from five seeds of the baseline arm on this pack. **The baseline is
LoRA-with-no-coordinate, not the frozen arm** — a frozen arm with no coordinate has zero trainable
parameters, so it never trains and repeated seeds return an identical number. It is the pretrained
model's loss, not a baseline. Your arms train adapters plus a coordinate; the baseline trains the
same adapters and nothing else, so a contrast isolates the coordinate.

**READ EFFECTS AT THE BEST VALIDATION MILESTONE. This is load-bearing here, not a convention.**
Read at the endpoint instead and the seed spread is **1.9x larger** and the mean shifts **0.035
nats** — two and a half times the resolution. The milestone choice is a bigger effect than the
smallest effect this round can see, so an arm read at the wrong milestone produces a number
dominated by that choice.

**Two operational limits, both measured the hard way.** Do not run two arms on one card: this
model OOMs at two concurrent runs, and the failed runs **exit with status 0**, so check the step
count in `train.jsonl` rather than trusting a clean exit. And `qwen2_tuned` is not permitted — full
fine-tuning needs ~8 GB of optimiser state and will not fit on these cards.

Two things already known about the metric, both costly to rediscover:

* **Loss is over the full 151,936-token vocabulary**, not the 256 action bins. That is what the
  published model's own training loss was computed over, so it is the comparable figure. Uniform
  is 11.93 nats. The backbone *can* narrow the softmax to the bins; that is a different, easier
  task and not what this round measures.
* **Read effects at each seed's best validation milestone, not the final step.** On the robot
  corpus, read at the final step, pairing seeds cancelled *nothing* — the paired spread was no
  better than the raw. At the best milestone it roughly halved. That choice moved the resolution
  by more than the size of every effect in round 11.

## The arms are yours to propose

You are not given arms. Earlier rounds were handed six pre-built, pre-validated ones, and both
researchers responded by auditing the setup rather than designing anything — which found six real
defects but produced no research. Propose your own: that is the work.

Two constraints on them, and one is an arm with a job rather than a hypothesis:

* **The frozen arm is an EQUIVALENCE demonstration, not a treatment.** Its purpose is to show the
  coordinate changes essentially nothing when the backbone cannot move. That needs a **margin
  declared in advance**: "we could not detect a difference" is not evidence of equivalence, it is
  what low power produces regardless. Report the interval against the margin. Label it in
  `notes.md` as an equivalence arm, or a future reader will file its null as a failed treatment.
* **A zero-init coordinate must be EXACTLY inert.** Assert `torch.equal`, not `allclose`. A
  zero-scale arm once scored 0.062 nats *better* than its baseline because bf16 was corrupting
  position angles, and the only reason anyone noticed is that zero is supposed to be zero. The
  backbone and the LoRA adapter both already pass this; your arms must too.

## What this round must not claim

**It does not measure the project's "7% fine-tuned" figure.** That came from full fine-tuning on
protein data. Full fine-tuning does not fit on these cards — ~8 GB of optimiser state for 521M
parameters against 15.6 GB — so this round uses LoRA, which trains 0.1% of the weights. The
three-regime bracketing the round was originally designed for does not survive the hardware. Say
so in the close-out rather than letting the comparison stand by implication.

It also does not measure anything about the vision tower, which is frozen and whose features are
pre-computed. The pack records that, so the assumption is visible in the data rather than hidden
in the code. A round that wants to train the tower needs a different pack and should build one.

## Rules

* **One GPU, the one named in your launch prompt.** Never another card. This project uses cards 5 and 6 only; 3 belongs to another project, 4 is reserved, 7 is never ours. Your card is
  recorded at `/mnt/ai/imprinter/runs/libero-r10/card`; a second researcher cannot be given it.
* **Never poll.** One blocking `imprint run FID --campaign campaign.json --wait --timeout-h 6` per
  family. Round four's researchers made 535 status calls and almost no waits; it was most of those
  sessions' cost.
* **If this brief and the pinned terms disagree, say so and stop.** Only the operator can change
  pins. A researcher did exactly that this week and three broken campaigns were found as a result
  — every one would have produced numbers nobody could interpret. Block on contradictions with the
  pinned terms (schedule, floor, budget, corpus, permitted statistics, test-record policy); for
  anything else, proceed and record the concern.
* Edit only `campaigns/libero-r10/components/`.
* **A LoRA checkpoint and a non-LoRA checkpoint cannot be loaded into each other** — wrapping the
  attention projections renames them. Relevant if you want to splice or re-score across arms.
* Write `campaigns/libero-r10/notes.md` as you go: every family and why, every number, every
  idea's verdict, every refutation of your own earlier claims, and a close-out stating plainly
  whether anything improved the model by the confirmation standard — fresh seeds **and** the
  held-out test split — in nats and perplexity percent.
* **Stage 8 is not optional.** Whichever way this goes, it is the first test of a coordinate that
  must share rotary capacity rather than take spare capacity, and the first test of whether an
  explicit coordinate helps a model that already has one. "It is worth nothing here" is as useful
  a lesson for the primer as the reverse, and more useful than a result nobody can resolve.
