> **CANCELLED 2026-10-30 — DO NOT RUN.** This brief's central premise is false and its
> question is already answered at the confirmation standard. Read `CANCELLED.md` in this
> directory instead. Kept as the record of how the error was made.

# Round: what is an EMPTY table worth on the chorales?

Read `docs/COMMON.md` first. Then, from `RULES.md`, `MEASURED.md` and `GUESSES.md`, the sections
your scope selects: `corpus=chorales`, `site=embed`, `task=read`. Labels are binding (**RULE**),
observed (**MEASURED**) or refutable (**GUESS**).

## The question

The project has carried a **GUESS** since round 6: *a small zero-init table or a fixed rotary plane
hands the model cheap, easily-learnable capacity in a useful place, which on these corpora is worth
something by itself.* Nobody has ever measured it alone.

It is not a footnote. It sets the **unit** every confirmed gain should be quoted in. The confirmed
chorale result is a 16-row learned table keyed to `beat` — the sixteenth-note position in the bar —
worth about **0.040 nats**. If a 16-row table is worth 0.030 nats *empty*, that result is mostly
plumbing. If it is worth nothing empty, the result is entirely the beat. Those are different
papers, and the difference is one family of runs.

**Why chorales and not somewhere else.** This corpus is the most exposed case in the project:
the smallest training set, the second-largest effect (~4%), and an effect only about **3x its own
floor**. "The 14M model is data-starved and any extra parameters help" is exactly the alternative
explanation a tiny corpus makes plausible, and it has never been checked here.

## What DNA already says, and why it does not settle this

On 2026-10-30 every arm of round 6 was re-read off disk (`docs/RESULTS.md`, "Rounds 6 and 12, every
arm, re-read from disk"). **All nine of its shuffled controls are null** — between −0.00033 and
+0.00023 against floors of 0.00056 to 0.00074 — at the rotary route and the embedding route, in
both the search and the confirmation.

**But only four of those nine bear any capacity, and that correction is load-bearing for this
round.** Five are rotary with `learned=False`, and a built model puts the cost of a period-3 rotary
arm at **one** parameter out of 14,164,224. There is nothing there to empty, so a shuffled rotary
twin is a *damaged* baseline, not a capacity-matched one: shuffling a plane's values over the token
index makes the angle a random function of position, so the kernel stops being a function of the
lag and becomes noise. Those five nulls are a robustness result, not a capacity result. The four
that do bear capacity — `codon_emb_shuf` at the embedding and `codon_q_shuf`, `codon_qk_shuf`,
`codon_v_shuf` at the attention sites — carry a **three-row** table, about 1,152 parameters or
0.008% of the model, and all four are null.

So the existing evidence against the capacity hypothesis is **four small-table nulls on one
corpus**, not nine. That is why this round is worth a card.

Do not carry even that over. DNA is the corpus with the project's **smallest** effect and its
**largest** training set — precisely the regime where spare capacity should matter least. Chorales
are the opposite on both counts. A null there is weak evidence about here.

## What the hypothesis has to claim, measured

Build the models and count:

    chorale baseline                       14,180,736 parameters
    chorale beat_emb (16-row table)        14,186,880   -- the coordinate is 6,144, or 0.0433%
    chorale beat_rand (16-row table)       14,186,880   -- identical count, by construction

The effect is about **0.040 nats against a 0.573 baseline — 7% of the loss — from 0.0433% more
parameters.** At that ratio "cheap capacity" cannot mean *more parameters help*; it would be a 160x
leverage and nothing else in this project behaves that way.

**So state the hypothesis in its only defensible form before you measure it**: that a per-token
input vector arriving at a well-chosen site helps *however it is keyed*. That is a sharper claim
than the GUESS's wording, it is the one `beat_rand` actually tests, and it is why `beat_rand` and
`beat_emb` are built to the same parameter count rather than merely the same row count — which the
table above confirms they are.

## The control ladder, and the rung that has never been run

Four arms against one baseline, each answering a different question. **Read them as a ladder, in
this order**, because a result only means something relative to the rung below it.

| arm | what the key is | the question it answers |
|---|---|---|
| `beat_emb` | `beat`, the real coordinate | the yardstick — reproduces the confirmed result |
| `beat_shuf` | `beat`'s values permuted | *do the VALUES carry information?* |
| **`beat_rand_s*`** | **a draw from `range(16)`, independent of the music** | ***does the TABLE buy anything?*** |
| `beat_const` | one value, so one live row | the shape of the machinery with no capacity at all |

**`beat_rand` is the arm this round exists for, and it is new.** The existing controls cannot
answer the capacity question:

* `shuffled_field` keeps `beat`'s alphabet **and its marginal distribution** and permutes only the
  mapping. That is the right control for "do the values carry information" and the **wrong** one
  for "does the table buy anything" — a permutation of a periodic quantity stays correlated with
  the record's own periodicity, so a shuffled-beat table is not an empty table.
* `constant` has one live row, so its capacity is not matched to a 16-row table at all.

`random_value` is the missing rung: same 16 rows, same zero init, same absence pattern, key drawn
from `range(16)` with no reference to the music. Added to `imprinter/extract/controls.py` with
tests (`tests/test_random_value.py`), including the prefix-stability property the causality audit
checks.

**Three table draws, not one, and this is pre-registered.** One random table is one sample from a
distribution over tables; the claim is about tables in general. Seeds 1729, 2027 and 90125 give
three different tables at the same arm. **Read them together** — report the mean across draws and
the spread between them. If the three disagree by more than the paired floor, say so plainly: that
itself is the answer ("what a random table is worth depends on which random table"), and it would
make any single-draw capacity control, including every `shuffled` arm in the project, a one-sample
estimate.

## The numbers, all measured, none typed

    baseline (chorale-r5-routes arm ed135944cc71278f, 5 seeds, 1,200 steps)   0.57287 nats
    seed sd                                                                   0.00513
    this arm's own floor (sd * sqrt 2)                                        0.00725
    MEDIAN floor over 88 arms of that campaign                                0.01056   <- gates
    median over 158 arms in four chorale campaigns                            0.0100
    best validation milestone                                                 step 400 of 1,200
    schedule                                                                  1,200 steps
    the effect being chased (confirmed beat_emb)                              about 0.040

**Stage −1 needed no GPU time.** All of the above came off runs already on disk, which is why this
round could be made ready in an afternoon.

**The pinned floor is `0.01056`, the campaign median, and that is deliberate.** This baseline arm's
own spread is tighter (0.00725), but a *new* arm's spread is unknown and chorale arms range
0.00197 to 0.01780. The median is the entry threshold for an arm you have not run; the looser of
the two gates. **And neither decides whether a contrast resolved** — the per-contrast paired sd and
its MDE do that, which is why every scored contrast reports `below_resolution` and an `mde`.

**Why 1,200 steps.** Already the re-pinned chorale schedule. Across 1,640 chorale runs the median
best milestone is 25% of the schedule and 1,638 of them overfit afterwards; at 1,200 the best
milestone is step 400, which is **not the last** — the convergence precondition for a truncated
read holds. See `docs/RESULTS.md`, "Schedules, measured".

**RULE: read effects at the best validation milestone.** Do not average over a "plateau" — no
pinned campaign in this project has one, and averaging over a sloped window erased one confirmed
result and inflated another sixteenfold when it was tried.

## What is built, and what is yours

Seven validated arm specs in `campaigns/capacity-twin-chorale/specs/`, all passing `check_arm`
against the search campaign: `base`, `beat_emb`, `beat_rand_s1729`, `beat_rand_s2027`,
`beat_rand_s90125`, `beat_shuf`, `beat_const`. `beat_emb`'s allocation is byte-identical to the
confirmed `chorale-r5-routes` arm.

**The arms are given; the families are yours** — but the first one is named.

**First family: all seven arms at three seeds.** They are cheap (about 0.1 GPU-hours each, so the
whole family is around two hours) and the ladder is only readable whole. Then add seeds wherever
the answer is unclear.

**Score `beat_emb − beat_rand` as the headline, not `beat_rand − base`.** The question is how much
of the confirmed result survives emptying the table, and the arm-against-arm form cancels the
shared baseline — which matters because a 0.040 effect against a 0.0106 floor has less margin than
it looks. Report `beat_emb − base` and `beat_rand − base` beside it, and `beat_shuf` and
`beat_const` beneath.

## Pre-register these three readings

| result | reading |
|---|---|
| `beat_rand` null, `beat_emb` at ~0.040 | the confirmed chorale result is **entirely the beat**. The GUESS dies on this corpus too, and every confirmed gain can be quoted as-is |
| `beat_rand` matches `beat_emb` | the confirmed chorale result is **capacity**. Round 5's routes comparison is about parameter placement, not about beat, and the project owes a retraction |
| `beat_rand` resolves but is clearly smaller | the honest and most likely case. **Then the number you produce is the project's within-corpus unit**: quote every chorale gain as a multiple of its own empty-table twin |

**A `beat_rand` below resolution reads as UNRESOLVED, not as zero.** With a 0.0106 floor, "smaller
than we can see" is not "nothing" — give the MDE beside it and say what size of capacity effect
this family could not have detected.

## Controls, and one honest weakness

* **The ladder *is* the control.** There is nothing to shuffle about a random table, so do not add
  a rung below `beat_const`.
* **`beat_rand` is a harder learning problem than `beat_emb`, not just an emptier one.** A key with
  no structure gives the table 16 rows that each see a sixteenth of the tokens at random, so the
  rows stay near their zero init and the arm may underperform the baseline slightly. **That is a
  real asymmetry and you must name it in `notes.md`**: a null here is consistent with "the table
  buys nothing" *and* with "a random key is too noisy to learn from". `beat_const` bounds the
  second reading from below — it is the same machinery with the easiest possible key.
* `random_value` is new code. **Before the first family, run `tests/test_random_value.py` and
  confirm it passes**, and spot-check one record's extracted values for width 16 and full coverage.

## Rules

* **One GPU, the one named in your launch prompt.** Cards 5 and 6 only; 3 belongs to another
  project, 4 is reserved, 7 is never ours. **Never two runs on one card.**
* **A clean exit is not proof a run finished.** `imprint train` refuses with a non-zero status if it
  falls short of the schedule, but check the final step in `train.jsonl` before trusting any
  number — four runs once died of out-of-memory and reported success.
* **Never poll.** One blocking wait per family; never `imprint status` in a loop.
* **If this brief and the pinned terms disagree, say so and stop.** Only the operator changes pins.
* Edit only `campaigns/capacity-twin-chorale/components/` — create it; it does not exist yet.
* Write `campaigns/capacity-twin-chorale/notes.md` as you go: every family and why, every number
  with its paired sd and MDE, every idea's verdict, every refutation of your own earlier claims,
  and a close-out saying plainly whether anything improved the model by the confirmation standard —
  fresh seeds **and** the held-out test split.
* **Stage 8 is not optional.** This round can retire a GUESS the project has leaned on for six
  rounds, or it can convert it into a number every other result gets divided by. Say which
  happened, and say what it does to the confirmed chorale result specifically. If the answer is
  "capacity explains most of it", write that down in those words.
