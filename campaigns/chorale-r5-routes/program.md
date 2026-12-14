# Round five: do the three new delivery routes do anything?

One researcher, one card, 20 GPU-hours — which on this corpus is **444 runs**, because a run is
three minutes. Compute is not your constraint; ideas are.

Read in this order: **`IDEAS.md`**, then
**`/home/will/imprinter-m1/docs/ROUTES.md`** (what each of the five routes is for, and the
five-seed route-by-coordinate grid your predecessor on this corpus produced), then
**`/home/will/imprinter-m1/docs/AUTORESEARCH-PROTOCOL.md`** (stages 0 to 8, both ends included,
and stage 6b on combining).

## The question

**Hold the coordinate fixed, vary only the mechanism.** Beat-in-bar is the one coordinate in this
project with a confirmed effect through more than one route, so its references are already
measured on fresh seeds and the test split:

| beat delivered by | against the `pos` baseline |
|---|---:|
| the embedding | **-0.044** (4.3% perplexity) |
| the query side of attention (`QK_SUM`) | **-0.039** (3.8%) |
| a rotation | **-0.032** (3.1%) |
| a content-independent pair bias (`LOGIT_BIAS`) | -0.007 (0.7%, not separable) |

Three routes have **never been measured at all**, and this campaign exists to measure them:

* **`VALUE_SUM`** — a vector added to `v`. Every other route changes *who attends to whom*; this
  changes **what is retrieved** once attention has decided. Nothing in this project bears on it.
* **`QK_SCALE`** — a per-token factor on `q`. On the query side alone it is a per-token attention
  **temperature**: it provably preserves the ordering of a token's attention while changing its
  entropy. With `to_k=True` it becomes an exact rank-1 **multiplicative gate** on the logits.
* **`RESIDUAL_GATE`** — a factor on the block's contribution: how loudly a token **speaks**
  rather than who hears it. At zero it silences a block exactly.

## Supplied arms, validated and smoke-trained

| arm | note |
|---|---|
| `pos` | 16 fixed geometric rotary planes on the token index — **the baseline**, already trained at 5 seeds |
| `pos_beat_embed` | the measured best, **already trained at 5 seeds**; its runs carry over |
| `pos_beat_vsum` | beat added to the values |
| `pos_beat_qkscale` | beat as a per-token temperature (`to_q` only) |
| `pos_beat_resgate` | beat gating the residual |

Beat is binned 16 on [0,16) in **every** arm, so a contrast is the mechanism alone.

**All three new arms start at exactly the baseline's step-0 validation loss (4.0346), measured.**
Each route begins at its own identity — nothing added, factor exactly one — so a difference later
is the coordinate and not the initialisation. That is a property the rotary route does *not*
have (a fixed rotation is nonzero from the first forward pass), so these arms are cleaner
contrasts than any rotary arm in this project.

## Two warnings, each from something that already went wrong

**`RESIDUAL_GATE` is about ten times stronger than `QK_SCALE` at the same factor.** With one
factor applied, the gate moved the output by 0.795 and the scale by 0.076. **Sweep each on its
own range.** Round four's helix arm died of precisely this: a scale chosen without measuring the
displacement it induced, which then read as "the route does not work".

**The multiplicative entry in the primer's unexplored list is only PARTLY retired.** `QK_SCALE`
on both sides is an exact rank-1 gate, but rank-1 **cannot mask a single pair** — that needs a
whole row or column zeroed. Do not record "multiplicative gating" as done.

## Scope, which belongs in every claim you write

A null here means *"this mechanism does not carry metrical phase on a 4.7M model trained from
scratch on 229 chorales"*. It does **not** mean the mechanism is useless. `docs/ROUTES.md` already
records a route that equals the best on this corpus and is worth nothing on a pretrained protein
backbone. State the scope or the finding will be read wider than it is.

## Costs, measured

- A screen is **1200 of 2500 steps**; best validation lands at step 300–500 for every `pos` arm,
  and the learning-rate schedule is unchanged, so a screen is a bit-identical **prefix** of a
  full run.
- **78–97 ms a step** for the new routes, measured on card 4; `RESIDUAL_GATE` is the slow one.
  A run is about three minutes.
- A `LOGIT_BIAS` arm still costs 0.5 h — eleven times a normal run. Budget those separately.

## Waiting: one blocking call, never a poll

Measured across round four's researchers: **535 `imprint status` calls and almost no
`imprint wait`.** `imprint status` returns immediately, so a status loop is a busy-wait that
re-sends your whole conversation each time and learns nothing. Use one blocking call per family:

    imprint run FID --campaign campaign.json --wait --timeout-h 6

Never `imprint status` in a loop. `imprint results FID --partial` is one call for progress and is
never a verdict. Do every CPU-only thing — `papers search`, `imprint lookup`, writing up the last
family — **before** you wait, because the wait holds your shell.

## Rules

- **Card 4 only.** The machine file enforces it. Never card 7, never a card running another
  project's job.
- **An arm with no coordinates is POSITION-FREE and is not a baseline.** `pos` is the baseline.
  This corpus once produced a 0.203-nat result that was mostly a position-free model acquiring
  position.
- **`campaign.json` is pinned** in the run root; the harness refuses to propose or run if it
  changes, naming the changed setting. Need different terms? Say so in `notes.md` and ask.
- **Edit this campaign's `components/`, never `/home/will/imprinter-m1`.** If the harness refuses
  something you need, say so and ask rather than patching the shared tree.
- **Put each component function in its own file.** Appending to one a family has pinned changes
  its hash and silently retrains the arms.
- Pair every claim about a coordinate's values with its `shuffled_field` twin.
- Write `notes.md` as you go, one section per family **including the ones that found nothing,
  with their numbers**. Stage 8 is not optional: this campaign is the first to measure three of
  the five routes, and their primer sections are written from algebra alone.
