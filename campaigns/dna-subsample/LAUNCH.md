# Round: does the codon effect grow when the data runs out?

Read `docs/COMMON.md` first. Then, from `RULES.md`, `MEASURED.md` and `GUESSES.md`, the sections
your scope selects: `corpus=dna`, `site=rotary`, `task=read`. Labels are binding (**RULE**),
observed (**MEASURED**) or refutable (**GUESS**).

## The question, which is the project's largest open confound

`docs/RESULTS.md` states it against the project's own interest: effect size across the five
domains tracks **how much data each model has**, not the route and not the domain. Protein from
scratch 20%, protein fine-tuned 7%, chorales 4%, Python under 1%, DNA 0.2% — and the chorale corpus
is 229 training records while DNA has 33,750. If that is the whole story, most of this project's
results are a **learnability finding about data-starved models** rather than facts about
coordinates. The document's own verdict: *"a scale sweep would settle it and nothing else will."*

**A model-size sweep cannot settle it, and that was tried.** `scale-sweep-chorale` was built, gated
and demoted for a reason worth carrying: raising capacity at fixed data makes a model *more*
over-parameterised, so under the confound's own mechanism the gain holds or grows **either way** —
"holds" is predicted by both hypotheses and discriminates nothing. The measurement agreed: 27x the
parameters moved the chorale loss 0.015 nats while the coordinate moved it 0.041.

**So vary the data.** Three sizes of one corpus, one coordinate, everything else fixed.

## What is built, and the trap it was built around

| rung | training records | schedule | turnover | floor (measured) | seeds | MDE |
|---|---|---|---|---|---|---|
| `full` | 33,750 | 8,000 | step 5,200 | 0.00052 | 5 | 0.00065 |
| `fullat1400` *(control)* | 33,750 | 1,400 | — | 0.00047 | 8 | 0.00039 |
| `fullat400` *(control)* | 33,750 | 400 | — | 0.00048 | 60 | 0.00013 |
| `t337b` *(second draw)* | 337 | 400 | — | **0.00317** | **60** | 0.00086 |
| `t3375` | 3,375 | 1,400 | step 800 | 0.00061 | 8 | 0.00051 |
| `t337` | 337 | 400 | step 200 | **0.00317** | **60** | 0.00086 |

Two arms at each rung: `base` (`seq` on 16 geometric planes) and `codon_rot` (one fixed rotary
plane at period 3, **byte-identical in allocation to round 6's confirmed arm**). Six specs, six
campaigns, all passing `check_arm`. `tools/already_run.py` reports no arm on disk sharing any of
their frames — genuinely new, which matters because two rounds died this week on questions already
answered.

**THE TRAP, and it would have been silent.** `ImprintedPack` takes the splits as contiguous ranges
off `meta.json`: train `(0, n_train)`, val `(n_train, +n_val)`, test the rest. So simply lowering
`n_train` slides val and test **backwards onto records that used to be training data** — every data
size would be evaluated on a *different* set, and comparing effect sizes across sizes is the entire
round. The losses would still have looked perfectly reasonable.

Each pack is therefore built as `[subsampled train] + [the SAME 3,750 val records] + [the SAME
12,500 test records]`, and the builder **asserts** that the val and test blocks are byte-identical
to the parent pack in all three per-token arrays before it writes a hash. Verified at every size.
Record order is a content hash (`sha256` of the sequence, ascending), so "the first N" is a uniform
random subsample and not a biased one. The parent pack records 31 test rows also present in train;
each pack now **counts its own** rather than copying the parent's, which was a falsehood inside a
content-addressed file: measured by exact record bytes it is **29** in the parent, **5** at
`t3375`, **0** at `t337` and **1** at `t337b`. Contamination *falls* as the training set shrinks,
so it cannot manufacture the growth this round looks for.

**The second draw's real payoff was an honest floor, not draw variance.** It was added to put
subsample-draw variance into an error bar. The draws turn out **indistinguishable** — floors 1.23x
apart at fifteen seeds each, with overlapping intervals — so that worry is answered negatively. What it actually bought is
this: **the `t337` floor was 0.00135 on five seeds and is 0.00317 pooled over twenty-five runs
across both draws -- the FINE-GRID runs only. A five-seed floor estimate was 2.2x too LOW.**

That is not surprising in hindsight — a standard deviation from five seeds has a 95% interval of
0.48x to 2.87x — but it is the difference between a rung that answers the round and one that
cannot. At 15 seeds the corrected MDE is 0.00167, *exactly* the flat-case effect. **So the small
rungs now run 60 seeds, not 15**, giving an MDE of 0.00086. The rung survives only because a
337-record run takes about a minute: 60 seeds x 2 arms is 2 GPU-hours per draw.

Pooling across the draws is legitimate *because* they are indistinguishable: the floor is a
property of "337 records at 400 steps", not of which 337.

**The draw does move the baseline** — by 0.00307 nats, nearly twice the effect being chased. That
is harmless here and worth knowing why: the round reads a **paired** contrast within a draw, so a
shift in the baseline cancels. What the two draws test is whether the draw moves the *effect*,
which is a different and open question.

**Total cost: about 16 GPU-hours of search, not the 10 an earlier draft budgeted.** The reason is
worth more than the number. The small rungs were sized on "a 337-record run takes about a minute",
measured on the **probe** runs — which evaluated **9** times. The pinned rungs evaluate **41**
times, and **the validation set does not shrink when the training set does**: it stays at 3,750
records at every rung. Solving for the cost of one evaluation across the two grids on disk gives
**2.26 s per evaluation against 29 s of everything else**, so at 337 records **evaluating is 69% of
the run** and a run takes **135 s, not 60**. Three of the six rungs are 60-seed rungs, which is
where the extra six hours land. Confirmed against the fifteen second-draw runs already on disk, at
136 s each.

**That is an interaction between two of this round's own corrections**: the finer evaluation grid
(added so a shifted valley is not read as a loss difference) and the raised seed count (added so
the corrected floor could still be resolved) multiply exactly on the rungs where evaluation already
dominates. *(Found by the researcher before it cost anything.)* The small rungs are 6 of those 10 and are also the cheapest per run — 60
seeds at a minute each. That is the price of a floor measured honestly rather than on five seeds.

**And `t337`'s training set is one draw.** Seeds vary initialisation and batch order but never
*which* 337 records, so subsample-draw variance sits in no error bar. `t337b` is a second,
**disjoint** 337-record draw (parent records 337–674) at the same schedule. Its composition is
within 0.2% of the parent's, so expect the difference to be small — but the strong-form reading
would otherwise rest on a single draw of 337 sequences out of 33,750. **If `t337` and `t337b`
disagree by more than their floors, the draw matters more than the data and the round says so.**

## The pinned terms

All twelve campaigns are pinned. **If your reading of this brief and the pinned terms disagree,
say so and stop** — only the operator changes a pin. The id is the `terms_id` field of
`/mnt/ai/imprinter/runs/<campaign>/campaign.pin`.

    full                   affc79c4288cc5b7
    full-confirm           d04a4cb6040cadbd
    t3375                  34162c0f008d488f
    t3375-confirm          61378e3f66a7e00e
    t337                   b2428f22b731e750
    t337-confirm           5bf6d8e5479f4fe4
    t337b                  21830a6cf823abda
    t337b-confirm          9c4fd86a5558d793
    fullat400              9ef99e6b5c33185e
    fullat400-confirm      f6b33d00043172ca
    fullat1400             d2282c64d4e334d4
    fullat1400-confirm     47f079b3f1938300

*(An earlier draft of this block listed twelve bare `{` characters instead of ids: the script that
wrote it took the pin file's first whitespace-delimited token, and a pin file is JSON. The
researcher recovered the ids itself and verified no drift, so the check still happened — but it was
told to verify against something empty. Fixed here and in the generator.)*

## Why every number here had to be measured rather than inherited

**The schedules move 20x across the ladder** — turnover at step 200, 800 and 5,200 — so no schedule
could be inherited. They are not typed either: `make_dna_subsample.py` reads the probe logs and
places the turnover at 65% of the schedule, and **refuses to generate** if a probe is missing, short
of its 8,000 steps, or has its best milestone at its last step.

**The floors move 2.5x, and one of them moved 83% when measured.** The `full` rung's floor is
**0.00052**, not the 0.00030 on record for this corpus — that figure was measured at 6,000 steps and
this rung runs at 8,000. A floor does not transfer across schedules — a RULE written after two
rounds were sunk by assuming it does, which I then proceeded to assume. **Do not read the size of
the change as the size of the error**: at four or five seeds a standard deviation's own interval
spans roughly 0.6x to 2.9x, so 0.00030 and 0.00052 are not statistically distinguishable. Using the
larger is simply conservative, and measuring it rather than inheriting it is the point.

**The seeds are set per rung from its own floor** so that every rung can resolve the same effect.
That is the exact shape that left three robot rounds unreadable, and it is the ceiling
`dna-period-curve` is living with now. The noisy rungs happen to be the cheap ones, which is the
only reason the corrected budget is affordable: **about 10 GPU-hours of search and the same again
to confirm**, with the three 60-seed rungs making up 6 of the 10 at roughly a minute per run.

## The round's own risk, measured and cleared

A model trained on 337 records might have learned so little that no coordinate could help it — the
small rung would then report a vanishing effect for a trivial reason. Against DNA's order-0 ceiling
of ln 4 = 1.38629:

| rung | baseline | below the ceiling | share of what the full model finds |
|---|---|---|---|
| `t337` | 1.32575 | 0.06054 | **60%** |
| `t3375` | 1.30260 | 0.08370 | 83% |
| `full` | 1.28547 | 0.10082 | 100% |

The small rung still captures three fifths of the structure, and its headroom is **45x** the
coordinate's effect. Viable. And the baseline spans **0.040 nats across the 100x data range — 24x
the effect being chased** — so there is real dynamic range for the effect to move in.

## The confound the round is really fighting, and the control for it

**Varying data forces different schedules, which forces different read points, which changes the
effect on its own.** Measured at FULL data, `codon_rot − base` is −0.00136 at step 500, −0.00244 at
2,500 and −0.00172 at 6,000 — a **1.8x swing from the read point alone**. And the rungs are read at
steps 150–200 (`t337`), 580–754 (`t3375`) and 4,995–6,327 (`full`): the small rungs sit where the
effect is naturally largest and the full rung where it is smallest. **Growth would appear in the
ladder with zero data effect.** This was found by gate review, not by me, and it would have
inverted the round's conclusion.

So two **matched-schedule controls** are part of the round, not optional: the **full** pack run at
400 steps (**60 seeds**) and at 1,400 steps (8 seeds), both arms.

    t337      337 recs @  400 steps   vs   fullat400    33,750 recs @  400 steps
    t3375   3,375 recs @ 1400 steps   vs   fullat1400   33,750 recs @ 1400 steps

**The controls' floors are measured and they are TIGHTER than the rungs they match** — 0.00048
and 0.00047 against `t337`'s 0.00135 and `t3375`'s 0.00061, because more data gives less
seed-to-seed spread at a fixed schedule. So each matched comparison is limited by its small rung:

    t337  vs fullat400    SE 0.00053   MDE 0.00106 at 60 seeds each
    t3375 vs fullat1400   SE 0.00027   MDE 0.00058 at  8 seeds each

Against a strong-form prediction of about 0.027 nats and a two-fold reading of about 0.002, both
comparisons resolve either. **The design now separates data from schedule, which it did not before.**

**And the baselines alone already price the two axes**, which is why the control was needed:

    t337       337 recs @   400 steps   1.32575
    fullat400 33,750 recs @  400 steps   1.30391     100x data at fixed schedule: 0.0218 nats
    full      33,750 recs @ 8,000 steps  1.28541     the schedule at fixed data:  0.0185 nats

Two axes of almost identical size, which is exactly why mixing them was fatal.

### The matched pairs match the SCHEDULE but not the READ PHASE — so read them at a fixed step

A gate found this and it is the subtler half of the same confound. The pairs share a learning-rate
schedule; they do **not** share where they are read:

| | read at | learning rate there | epochs over its own data |
|---|---|---|---|
| `t337` | its best milestone, step 150–210 | 6.2e-4 to 7.5e-4 | 57 |
| `fullat400` | its best milestone, step 390–400 | **8e-5** | 0.6 |

And this project's own mechanism claim — *"a relative-phase plane accelerates learning more than it
improves the converged model"* — says the effect is **largest mid-schedule at high learning rate**,
which is exactly where the small rung is read and exactly where its control is not. **So the
read-phase confound the control was added to remove re-enters through the reading rule**, and a
"~2x with the matched pairs agreeing" result could be produced by read phase alone.

**PRIMARY MATCHED COMPARISON: read both legs of each pair at a FIXED STEP** — step **180** for the
400-step pair (`t337`'s median best is 180) and step **700** for the 1,400-step pair (`t3375`'s is
696). The harness supports it directly: `read_arm(run_dirs, at_step=180)` truncates to milestones
at or below that step, then `at="final"`.

**The fixed-step read has its own floors and they are not the best-milestone ones.** Measured:

    at step 180   fullat400  floor 0.00244 (5 seeds)   t337  floor 0.00288   t337b floor 0.00564
    at step 700   fullat1400 floor 0.00077 (5 seeds)   t3375 floor 0.00163

    t337  vs fullat400  at step 180:  SE 0.00049  MDE 0.00096 at 60 seeds each
    t3375 vs fullat1400 at step 700:  SE 0.00023  MDE 0.00049 at  8 seeds each

Both resolve the strong form (~0.027) and the two-fold reading (~0.002). Note `t337b`'s step-180
floor is **0.00564**, twice `t337`'s — so the second draw is the weakest leg at a fixed step and
its MDE there is 0.00146. Report it, do not quietly drop it.

**PRE-REGISTER THIS TOO:** growth in the best-milestone matched pair that is **absent at the fixed
step** is a **read-phase effect**, not a data effect. That is a third possible outcome and it has
its own row below.

**PRE-REGISTER THIS:** growth that appears in the best-milestone ladder **but not** in the
matched-schedule pairs is a **read-regime effect and not a data effect**. The matched pairs are the
round's actual test; the ladder is the thing being explained.

### OPERATOR WAIVER, signed, for the two matched-schedule controls only

`COMMON.md` carries a **RULE**: *"A baseline whose best validation milestone is its last has not
converged; do not read arm effects against it."* `fullat400`'s baseline has its best at step 400 in
three of five seeds and at 390 in the other two. `fullat1400`'s is at 1,295–1,365 of 1,400. Both
violate that RULE, and this brief elsewhere tells you to **stop** on any brief/RULE disagreement —
which would halt you at the round's primary test.

**So this is an explicit operator waiver, and it is narrow.** The RULE is waived for
`fullat400` and `fullat1400` **only**, and only because a matched-schedule control is read at a
**matched step** rather than for convergence: its purpose is to show what the *same data* does in
the *same read regime*, and a control deliberately truncated at 400 steps cannot converge by
construction. **The waiver does not extend to any other rung**, and no number from these two
controls may be quoted as a property of a converged model. If you find yourself wanting to lengthen
their schedules to satisfy the RULE, stop — that would destroy the matching and the round with it.

## Pre-register these readings

The quantity is the `codon_rot − base` effect at each rung. The comparison is **across campaigns**,
so it carries no q-value: within a rung the paired contrast is a hypothesis test, and the
difference between rungs is several tests and a shape. Write the criterion down before you look.

**What magnitude does the confound actually predict?** Across domains the project sees roughly a
20x spread in effect over a 147x spread in corpus size — an exponent near 0.6, which over 100x of
data predicts about **16x**, i.e. an effect near **−0.027 nats** at `t337`. That is the strong
form. Quote the prediction before measuring against it.

| result | reading |
|---|---|
| `t337` effect **≥10x** `full`'s, **and** the matched-schedule pairs show it too | **the strong form holds.** The domain ordering in `RESULTS.md` is a data-starvation result and every cross-domain effect-size comparison needs restating. The project's largest retraction |
| effect **~2x** with the matched pairs agreeing | data contributes a minor part. The ordering mostly stands; quote effects with a corpus-size caveat rather than withdrawing them |
| **flat** within intervals across 100x of data | **the STRONG form is falsified on this corpus.** Not "the confound is dead" — the weak form, that chorales' 4% is inflated by having 229 records, is untouched by any DNA outcome and needs its own round |
| growth in the ladder, **absent** in the matched pairs | **a read-regime effect.** The ladder's apparent growth is where each rung is read, not how much data it has. Report it as such — this is the outcome the controls exist to catch |
| growth in the matched pairs at **best milestone** but not at the **fixed step** | **a read-PHASE effect.** The pair shares a schedule but was read at 7.5e-4 on one side and 8e-5 on the other. The fixed-step reading is the one that counts; say which you are quoting |
| the effect **shrinks** as data shrinks | the informative surprise. Note that `MEASURED.md`'s "worth nothing early and everything late" runs in REVERSE on this corpus, so the schedule mechanism predicts growth at the small rungs; shrinkage would mean the data effect is real and opposes it |
| `t337` unresolved | say so and stop. Its MDE is 0.00075 and no seeds remain. **Do not read an unresolved rung as flat** |

## Controls

* **No shuffled twin, and do not add one.** These arms have **zero trainable parameters**
  (`learned=False`); a built model puts a period-3 rotary arm at **one** extra parameter out of
  14,164,224. There is no capacity to match. Cite that from your own accept report rather than
  round 6's nine shuffled nulls — five of those were rotary and were never capacity controls.
* **The baseline at each rung is the control**, and it is what makes this a data comparison.
* **The identical evaluation set is the round's load-bearing control.** If you touch the packs,
  re-run `campaigns/make_dna_subsample_packs.py` and let it re-assert the byte-identity.

## Rules

* **One GPU, the one named in your launch prompt.** Cards 5 and 6 only; 3 belongs to another
  project, 4 is reserved, 7 is never ours. **Never two runs on one card.**
* **Do NOT try to wrap your runs in a timeout, and the brief was wrong to ask.** The harness
  builds the job command itself (`imprinter/agent/api.py:558-563`), so a researcher driving
  `imprint propose`/`imprint run` cannot wrap it — and does not need to: **the queue already has
  the watchdog**, killing and requeueing any job whose `train.jsonl` has gone unwritten for 900 s
  (`imprinter/queue/runqueue.py:83-91`). The earlier instruction claimed `imprint train` "has no
  watchdog"; that is true only of a direct `imprint train` from a shell, which is how the operator
  launches stage −1 and is not your path. **The watchdog's gap is the slow-but-alive run**, which
  keeps writing its log and never stalls — so verify completion from the data: every run's final
  step against `max_iters`, shorts dropped and counted.
* **A clean exit is not proof a run finished, and a readable log is not proof either.** Check the
  final step in `train.jsonl` against the rung's `max_iters` before trusting any number.
* **Recompute the MDE per contrast.** The harness reports one figure for every contrast in a family
  because it derives it from the pinned floor, and the floor is the entry threshold only.
* **Read at the best validation milestone, never at the final step** — and the magnitudes here were
  wrong in an earlier draft, by about twentyfold and in the wrong order. It said final-minus-best is
  +6.7 nats at 337 records and +7.8 at 3,375. Those are the **8,000-step probe** figures, where a
  337-record model trained twenty times past its turnover; they do not describe the pinned 400- and
  1,400-step schedules. Measured over the same 50 Stage −1 runs the rest of this brief draws on,
  it is **0.29 nats at 337 records and 0.022 at 3,375** — so the smallest rung overfits **fifteen
  times worse than the middle one**, not slightly better as the inverted figures implied. The
  instruction is unchanged and the reason is stronger than the wrong numbers suggested: a third of
  a nat is still **170x** the effect being chased. *(Caught by the researcher during verification.)*
* **Never poll.** One blocking wait per family.
* **If this brief and the pinned terms disagree, say so and stop.** Only the operator changes pins.
* Edit only `campaigns/dna-subsample/components/` — create it; it does not exist yet.
* Write `campaigns/dna-subsample/notes.md` as you go: every family and why, every number with its
  paired sd and **its own** MDE, and per family what effect size it could and could not have
  detected.

## Stage 8

This round can retire the project's largest open confound or confirm it and force its largest
retraction. Say which, in one sentence, with the three intervals beside it. And state what it does
**not** settle: one corpus, one coordinate, one route. If the effect grows here, the same test is
owed on chorales — where the corpus is 229 records and the confound was first suspected.
