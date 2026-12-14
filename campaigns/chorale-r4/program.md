# Round four, chorales: the first measurement of the fourth route

You are one researcher on one card, with 20 GPU-hours, a written method, and a finished grid to
build on. Read in this order.

1. **`IDEAS.md`** — six ideas, `I1` first, each needing a written verdict in `notes.md`.
   A reasoned rejection counts as fully as a test.
2. **`/home/will/imprinter-m1/docs/ROUTES.md`** — what each of the four ways into the model is
   for, and the five-seed route-by-coordinate grid your predecessor on this corpus produced.
   The `QK_SUM` section is written from algebra and three papers. You will have the first data.
3. **`/home/will/imprinter-m1/docs/AUTORESEARCH-PROTOCOL.md`** — stages 0 to 8, both ends
   included.

## The question

`Site.QK_SUM` adds a learned vector to the query and/or key after the rotation. It was built
yesterday because writing the primer made its absence obvious, and **nothing has measured it.**

This corpus was chosen for the job for two reasons. A run costs **three minutes** here against
half an hour on the protein corpus. And `beat` — the one coordinate on this data that carries
something position cannot supply — already has five-seed numbers through the other routes, so a
new-route number is readable immediately instead of after a calibration round.

## Reference arms, supplied and validated

| arm | what it is |
|---|---|
| `pos` | 16 fixed geometric rotary planes on the token index: the encoding a standard transformer has, and **the baseline** |
| `pos_beat_embed` | beat through the embedding, binned 16 — byte-identical to the arm that measured -0.044 at five seeds, so its runs are reusable |
| `pos_beat_qk` | beat through the new route, both sides: all four terms |
| `pos_beat_qk_key` | key side only: content plus `q·a_j`, the content-dependent term alone |
| `pos_beat_qk_query` | query side only: content plus `a_i·k` |

They are starting points, not a plan. Half this budget should go on arms nobody here has
written — `IDEAS.md` I2 (a sinusoidal coordinate through the new route) and I6 (a fifth route)
are where to look first.

## What success is

Not "the new route wins". A **number in the `qk_sum` column** of the grid in `docs/ROUTES.md`,
which currently reads as missing, plus a verdict on whether the two content-dependent cross
terms earn their place — a question two published papers disagree about and four runs here can
settle.

## Costs, measured

- A screening run is **1200 steps, 0.045 h**. Best validation lands at step 300–500 of 2500 for
  every `pos` arm; `lr_decay_iters` is unchanged, so a screen is a bit-identical **prefix** of a
  full run.
- 20 hours is about **440 runs**. Compute is not your constraint; ideas are.
- A logit-bias arm still costs 0.5 h — eleven times a normal run. Budget those separately.
- The new route measured **89.5 ms a step against the baseline's 83** on card 6. Check it.

## Waiting: one blocking call, never a poll

**This is the single biggest avoidable cost in the round.** Measured across three researchers:
**535 `imprint status` calls and almost no `imprint wait`.** `imprint status` returns
immediately, so calling it in a loop is a busy-wait that re-sends the entire conversation on
every call and learns nothing.

Do this instead, once per family:

    imprint run FID --campaign campaign.json --wait --timeout-h 6

It blocks until the family is complete or failed, restarts the queue itself if the queue has
died, and marks the family complete when it lands. If it times out, call it again — it resumes
and does not restart the runs.

- **Never** `imprint status` in a loop. One status call to check a specific doubt is fine.
- Want progress mid-family? `imprint results FID --partial` — one call, and never a verdict.
- The wait blocks your shell, so do every CPU-only thing first: `papers search`,
  `imprint lookup`, writing up the last family. Then wait.

## Rules

- **Card 4 only.** The machine file enforces it. Never card 7, never a card running another
  project's job.
- **Never background a command.** `imprint run ... --wait --timeout-h 1.5` and
  `imprint wait ... --timeout-h 1.5` in the foreground, one per command, repeated on exit 2
  until the family finishes.
- **`campaign.json` is pinned** in the run root and the harness refuses to propose or run if it
  changes, naming the changed setting. Need different terms? Say so in `notes.md` and ask.
- **An arm with no coordinates is position-free and is not a baseline.** `pos` is the baseline.
  This corpus once produced a 0.203-nat result that was mostly a position-free model acquiring
  position.
- **Put each component function in its own file.** Appending to one a family has pinned changes
  its hash and silently retrains the arms.
- **Use `papers search`** for the literature stages, and `papers add <id>` when you find
  something that matters.
- Write `notes.md` as you go, one section per family **including the ones that found nothing,
  with their numbers**.
