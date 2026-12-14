# Round four: how do you deliver a coordinate to a pretrained protein model?

You are one researcher on one card, with 20 GPU-hours and a written method. Everything you need
is named here; read in this order.

1. **`IDEAS.md`** — the operator's inbox, agreed before you started. Six ideas, `I1` first,
   each needing a written verdict in `notes.md`. A reasoned rejection counts as fully as a test.
2. **`/home/will/imprinter-m1/docs/ROUTES.md`** — what each of the four ways into the model is
   for, what has been measured about each, and what has not. Parts of it are wrong and only you
   can find out which.
3. **`/home/will/imprinter-m1/docs/AUTORESEARCH-PROTOCOL.md`** — the method, stages 0 to 8.
   Stage 0 is the ideas file. Stage 8 is not optional.

## The question

The corpus is CATH 4.2 inverse folding: given a backbone structure, predict the sequence.
The backbone is ProGen2-small, fine-tuned end to end, which already carries sequence position on
the first 32 channels of each 64-channel head and **leaves 16 rotary planes free**.

Four campaigns on this data have fed structure through the embedding and nothing else. The
question this round is **whether that was the right route**, and `IDEAS.md` I1 is the specific
version of it the operator chose: the periodicity of an α-helix, 3.6 residues, as a phase on one
rotary plane — because the one coordinate that worked on the other corpus in this project was a
*periodic phase*, and ProGen2's fastest position plane has period 6.28, so a 3.6-residue cycle
is shorter than anything in its spectrum.

## Reference arms, supplied and validated

| arm | what it is |
|---|---|
| `nostruct` | fine-tuning with no coordinates: the honest baseline, so a gain cannot be "fine-tuning helps" |
| `dihedral` | phi and psi through a 24x24 learned embedding table: the structure reference of four campaigns |
| `dihedral_rot` | the same two angles as rotations of two free planes (`IDEAS.md` I2) |
| `helix` | the residue index as a phase at exactly 3.6 residues, one fixed plane (I1) |
| `helix_strand` | helix phase plus a plane at a β-strand's period of 2 |
| `dihedral_helix` | helix phase on top of the structure reference: same information, or additive? |

They are starting points, not a plan. Round three's post-mortem found supplied arms anchoring
every proposal — the rotary route went unused in 66 consecutive experiments because the arms
handed over were embed and bias. Half this budget should go on arms nobody here has written.

## Costs, measured

- A screening run is **700 steps, 0.50 h**. Best validation landed at step 350-450 of 2000 in
  all five of round three's runs, and the 1,550 steps after it cost 1.1 of each run's 1.43
  hours. `lr_decay_iters` is unchanged, so a screen is a bit-identical **prefix** of a full run.
- 20 hours is about **40 runs**: four three-arm, three-seed screens with room to spare.
- The confirmation is a separate campaign (`../protein-r4-confirm`), full length at 1.45 h a run,
  fresh seeds 5-9, the test split evaluated, one family only, ever.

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

- **Card 6 only.** The machine file enforces it. Never card 7, never a card running another
  project's job.
- **Never background a command.** `imprint run ... --wait --timeout-h 1.5` and
  `imprint wait ... --timeout-h 1.5` in the foreground, repeated on exit 2 until the family
  finishes. One wait per command.
- **`campaign.json` is pinned** in the run root and the harness refuses to propose or run if it
  changes, naming the changed setting. Need different terms? Say so in `notes.md` and ask.
- **Put each component function in its own file.** Appending to a file a family has already
  pinned changes its hash and silently retrains the arms; round three lost half an hour to this.
- **Use `papers search`** for the literature stages. If you find a paper that matters,
  `papers add <id>` so the next researcher has it.
- Write `notes.md` as you go, one section per family **including the ones that found nothing,
  with their numbers**.
