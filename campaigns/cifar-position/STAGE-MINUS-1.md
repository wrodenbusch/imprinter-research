# Stage −1 for the vision arm: the corpus works, and it is the best-conditioned one here

Built and smoke-tested 2026-10-30. **No new code was needed** — the pack loads through the
*generic* `imprinter.formats.fields:fields_pack`, which reads its field list out of
`meta.json["fields"]`. No extension module, no new extractor: `field{"name": "row"}` reads the
baked position arrays the way the DNA pack's `phase3` is read.

## What is built

`/mnt/ai/imprinter/packs/cifar32` — CIFAR-10 as raster pixel sequences.

    60,000 records x 1,024 tokens     32x32, raster order
    vocab 17                          16 grey levels, 16 as the pad id
    splits                            45,000 train / 5,000 val / 10,000 test
    test split                        the PUBLISHED test batch, untouched
    fields                            row, col, rown, coln

Tokens are integer luma `(299R+587G+114B)//1000` then `luma*16//256` — integer arithmetic
throughout, so the pack hash is machine-independent. A pack is content-addressed and a float
rounding difference would change it.

`rown`/`coln` are row and column scaled to 0..255, so **row 8 of 16 and row 16 of 32 both give
128**. That alignment is the whole point: it is what a normalised coordinate can express across a
change of grid size and a grid-indexed table cannot.

## The smoke, on card 6, 200 steps

    step    0    2.55836 nats/token
    step   50    1.66216
    step  100    1.59437
    step  150    1.32562
    step  200    1.24039        elapsed 17 seconds

## Why these numbers make the arm worth running

**The dynamic range is enormous by this project's standards.** The order-0 entropy of the 16-level
marginal is **2.6924** nats (ln 16 = 2.7726). In 200 steps the model is already at 1.24 — it has
captured **1.45 nats** of structure. For comparison, DNA's entire headroom below its order-0
ceiling is **0.10 nats**, and the codon effect this project has spent three rounds on is 0.0017.
A position effect here has two orders of magnitude more room to show up in.

**And it is cheap.** 200 steps in 17 seconds, so a 2,000-step run is about three minutes — the
fastest corpus in the project, faster than the 337-record DNA subsample.

**What that means for the paper's claim.** RoPE-ViT's reachable result is the resolution shift
(ViT-S at 96px: absolute 35.4, rotary 55.9 — twenty points). The native-resolution gains of +0.2
to +0.5 points are unreachable at any seed count we can afford. With 1.45 nats of headroom and
three-minute runs, the resolution-shift question is comfortably inside budget.

## What is deliberately NOT built

**The second pack, whose evaluation records are 16x16.** That needs two record lengths in one pack,
and whether the harness micro-batches that cleanly is unverified. Three designs today were built on
unverified assumptions about the harness and all three were wrong, so this one gets proven first.
The native pack above is the proof; the two-resolution pack is the next step.

## The schedule probe: this corpus does not turn over

Two probes, one seed, same corpus:

| schedule | best validation | at step | wall clock |
|---|---|---|---|
| 4,000 | 1.00156 | 3,900 of 4,000 | 4 min 42 s |
| 12,000 | **0.97938** | 11,750 of 12,000 | 11 min 42 s |

**Three times the schedule buys 0.0222 nats — 1.3% of the 1.71 already captured.** And the best
milestone is one grid step from the last in *both* probes, so the corpus is **still descending at
12,000 steps**: there is no turnover to bracket, the way DNA turns over at 5,200 and the chorales
at step 400.

So CIFAR joins DNA and Python as a **descending** corpus, and `RULES.md` is explicit about what to
do: *read a descending trace at its final step, an overfitting trace at its best-validation
checkpoint*. Two consequences:

**The schedule is a budget decision, not a convergence one.** 4,000 steps buys 98.7% of what
12,000 does for a third of the card time, so that is the schedule.

**CORRECTED: 4,000 steps is a budget choice, not a convergence impossibility.** An earlier version
of this section said the convergence precondition is "unachievable on a descending corpus at any
affordable schedule". A gate review checked the slopes rather than the best-milestone location:
over the **last 1,000 of 12,000** steps the loss drops **0.00065**, noise-level, so 12,000 has
essentially converged; over the last 1,000 of **4,000** it drops **0.0084**, about **7.6 seed-sd**,
so 4,000 genuinely is still descending. The "best milestone is its last" test is close to a coin
flip here — of five floor seeds, two peak at 4,000, two at 3,900, one at 3,800 — which is why the
*slope* is the right diagnostic and the milestone's location is not.

So: read at the final step per the trajectory-shape rule, and **quote every number as a
schedule-conditional lower bound at 4,000 steps**, which is what `RULES.md` already says about
reading before convergence. Not a waiver of anything.

## Still owed before a brief

* the 16x16 evaluation pack, and a check that mixed record lengths micro-batch correctly;
* a measured floor at this corpus and schedule — five baseline seeds, about fifteen minutes;
* the four arms (`none`, `abs_grid`, `abs_norm`, `rot_axial`) and `tools/already_run.py` on each;
* a gate.
