# Round four, frozen: does a coordinate pay with no fine-tuning at all?

One researcher, card 5, 20 GPU-hours. Read in this order.

1. **`IDEAS.md`** — six ideas; `I1` is the operator's own argument and the reason this campaign
   exists. Each needs a written verdict in `notes.md`.
2. **`/home/will/imprinter-m1/docs/ROUTES.md`** — five routes now. The `POS_SHIFT` section is
   this campaign's subject and is written from algebra; you will have the first measurements.
3. **`/home/will/imprinter-m1/docs/AUTORESEARCH-PROTOCOL.md`** — stages 0 to 8, both ends.

## The question

A coordinate's value scales with how much the model may reorganise around it: **-0.008** frozen,
**0.071** fine-tuned, **0.226** from scratch. The frozen case fails because EMBED, LOGIT_BIAS and
QK_SUM all hand the model something it was never trained to read.

`Site.POS_SHIFT` does not. It adds a per-residue scalar to ProGen2's **own position index**, so
the relative angle between two residues becomes `(t_i − t_j) + λ(c_i − c_j)` — the model reads the
pair as nearer or further than their chain separation, in units its attention heads were
pretrained on. Nothing new has to be read, and the arm trains **one scalar, or none**.

## Reference arms, supplied, validated and smoke-trained

| arm | what it is |
|---|---|
| `nostruct` | the frozen model untouched, training nothing — a true zero-parameter reference |
| `dihedral` | torsions through the embedding: the route that already failed here, kept so the comparison sits in your table rather than in a footnote |
| `burial_shift` | λ learned, **starting at 0** so the arm begins bit-identical to `nostruct` |
| `burial_shift_001` | λ fixed at 0.01 — trains nothing |
| `burial_shift_005` | λ fixed at 0.05 — trains nothing |

Half the budget should go on arms nobody here has written. `IDEAS.md` I3 (is burial even the
right coordinate?) and I6 (what else is the model already fluent in?) are where to look.

## Two things measured before you started, both of which should shape your first family

**This model is very fragile to position jitter.** A burial shift at scale 0.5 — about ±3
residues — moved step-0 validation from 2.424 to 2.909 with accuracy at chance. Keep shifts
sub-residue. That fragility is itself a finding and `IDEAS.md` I2 asks you to map it.

**A precision bug was fixed on the way in.** ProGen2's position angles were computed via
`torch.einsum`, which mixed precision runs in bfloat16, giving angle errors up to 1.64 radians.
Forming them in float32 moved a frozen model from 2.486 to 2.424 with nothing trained. Your
baseline is the fixed one; results from earlier campaigns quote the old number. `IDEAS.md` I5
asks the follow-up that matters.

## Costs

- A screen is **700 steps**; `hours_per_run` is declared at **0.75 and is a guess**. Measure it
  in your first family and write it down.
- The confirmation is a separate campaign at full length, fresh seeds 5–9, one family ever.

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

- **Card 5 only.** The machine file enforces it. Never card 7, never a card running another
  project's job.
- **Never background a command.** `imprint run ... --wait --timeout-h 1.5` and
  `imprint wait ... --timeout-h 1.5` in the foreground, one per command, repeated on exit 2.
- **`campaign.json` is pinned**; the harness refuses to propose or run if it changes.
- **Edit this campaign's `components/`, never `/home/will/imprinter-m1`.** That library is shared
  with two other live campaigns. If the harness refuses something you need, say so in `notes.md`
  and ask.
- **Pair every claim about a coordinate's values with its `shuffled_field` twin.** This campaign
  is unusually exposed to "position noise acts as a regulariser" — see `IDEAS.md` I4.
- Write `notes.md` as you go, one section per family **including the ones that found nothing,
  with their numbers**.
