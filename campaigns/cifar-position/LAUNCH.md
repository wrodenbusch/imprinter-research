# Round: does rotary position transfer across resolution because it ROTATES, or because it is DEFINED?

Read `docs/COMMON.md` first. Then, from `RULES.md`, `MEASURED.md` and `GUESSES.md`, the sections
your scope selects: `corpus=cifar32`, `site=embed`, `site=rotary`, `task=read`. Labels are binding
(**RULE**), observed (**MEASURED**) or refutable (**GUESS**).

## The published claim, and the confound in it

**RoPE-ViT** (Heo et al., ECCV 2024, arXiv 2403.13298, Tables A.3–A.5) reports that 2-D rotary
position survives a change of test resolution where absolute position collapses:

| | 224 px | **96 px** |
|---|---|---|
| absolute position (APE) | 80.4 | **35.4** |
| 2-D rotary (RoPE-Axial) | 80.9 | **55.9** |

Twenty points, and the paper attributes it to the rotation.

**Rotary and absolute differ in two ways at once, and the paper separates neither.** Rotary is
*relative*; and rotary's angle is a **continuous function of the coordinate**, defined at any
value. A learned absolute table has one row per grid cell and is **simply undefined off-grid**. At
a new resolution the second difference alone could explain the collapse — and the standard remedy
in practice is to *interpolate* position embeddings, which the paper's baseline may not do.

**So hold the information constant and vary only the delivery**, including a delivery that is
absolute but continuous.

## The arms

| arm | what it delivers | paper analogue |
|---|---|---|
| `none` | **no position coordinate at all** | NoPE — *not* ViT's Table 8; see below |
| `base` | the token index on 16 geometric rotary planes | a standard transformer's position |
| `abs_grid` | row and col as learned 32-row tables | the paper's **APE** |
| `rot_axial` | row and col on separate rotary planes | the paper's **RoPE-Axial** |

**The challenge arm is NOT in this round, and a gate review is why.** `abs_norm` — row and column
normalised rather than grid-indexed — was to be the arm the paper lacks. At **32×32 it is the same
computation as `abs_grid`, bin for bin**: a 32-bin embedding over 32 distinct integers is a 32-row
lookup whatever the integers are labelled, so any monotone relabelling collapses back to the same
indices. Verified for all 32 rows. A contrast between them here would measure kernel
non-determinism and nothing else.

**That arm can only differ where the number of distinct values differs — at another grid size — so
it belongs to the transfer round.** Its spec is kept and validated, and it is excluded from every
family here.

The pack's normalisation was also wrong for the purpose and is fixed: `row*256//side`, not
`row*255//(side-1)`. The old convention maps the *endpoints* onto 0–255 and misaligns everything
between them — row 8 of 16 gave 136 and row 16 of 32 gave 131, which bin differently. The brief
claimed they both gave 128 while the arithmetic denied it. They do now.

Row and column are **two coordinates, not one**, and that is not a convenience: arXiv 2610.13992
(a month old) shows that in RoPE-ViTs row and column are separately encoded and independently
removable. This is the paper's mechanism as its own literature describes it.

**Five specs, all passing `check_arm` against both campaigns. `tools/already_run.py` reports none
of them shares a frame with anything on disk.** `none` is the only arm that *removes* the
baseline's coordinate rather than adding to it, so it sits **below** the baseline in the ladder.

## What this round can and cannot do

**IT DOES NOT YET TEST THE RESOLUTION SHIFT.** That needs a second pack whose evaluation records
are 16×16 — two record lengths in one pack — and whether the harness micro-batches that cleanly is
**unverified**. Four designs in this project were built on unverified harness assumptions and all
four were wrong, so that arm is deliberately absent. **Do not invent it.**

**What it does test, and these are worth having on their own:**

1. **`none` versus `base` — and this is NOT ViT's Table 8.** A gate review caught the mislabelling
   and it matters. ViT is a **bidirectional encoder**, where removing the position embedding makes
   the model **permutation-invariant over patches** — so its 0.614-against-0.642 gap measures the
   cost of having no position information at all. This harness is a **causal LM**, where a
   transformer with no positional encoding **recovers position from the attention mask**: the NoPE
   literature (arXiv 2203.16634, 2305.13571, 2501.00073) finds it competitive with explicit
   encodings, converging more slowly. So this contrast is **NoPE versus 1-D rotary on a causal
   pixel model**, which is a different and still-interesting question — and the 0.3 nats the
   200-step smoke showed is **the slow-start signature**, not the final gap. **Pre-register the
   4,000-step gap as a schedule-conditional lower bound**, per `RULES.md` on coordinates that are
   worth nothing early and everything late.
2. **`abs_grid` versus `abs_norm` versus `rot_axial` at native resolution** — the paper's own
   finding is that these are nearly equal at native resolution (80.4 / 80.9). If that reproduces
   here, it establishes the *baseline* for the transfer round: three deliveries, equal at 32×32, so
   any divergence at 16×16 is about the shift and not about the delivery's general quality.
   **That is the precondition the transfer round needs and cannot assume.**

## The pinned terms

**If your reading of this brief and the pinned terms disagree, say so and stop** — only the
operator changes a pin. The id is the `terms_id` field of
`/mnt/ai/imprinter/runs/<campaign>/campaign.pin`.

    cifar-position           c60cac10517184e2
    cifar-position-confirm   a12657b45ca78870

## The numbers, all measured before any arm was written

    baseline (seq only, 4,000 steps, 5 seeds, read at the FINAL step)   1.00177 nats
    seed sd                                                            0.00110
    FLOOR                                                              0.00155
    MDE at 5 seeds                                                     0.00193
    (the floor rests on five seeds, whose sd has a 95% interval of [0.6x, 2.9x] --
     so it could be as high as 0.0045, and the PER-CONTRAST MDE is what actually
     protects an "equal" reading. Recompute it; do not lean on the pin.)
    order-0 ceiling (the 16-level marginal)                             2.69236
    headroom captured                                                   1.6906 nats
    wall clock per run                                                  4.7 minutes

**Headroom-to-floor is 1088 here against DNA's 194** — 5.6x the best regime this project has
worked in. A 200-step smoke already puts `none` at 1.55561 against `base`'s 1.24039: **removing
position costs about 0.3 nats, roughly 200x the floor.** (Those two smokes used different
`eval_records`, 512 and 256, so treat 0.3 as approximate until both run inside one family — which
is what family 1 does.)

## READ AT THE FINAL STEP. This corpus does not turn over.

Two probes, one seed: at **4,000** steps the best validation is at step 3,900 of 4,000; at
**12,000** it is at 11,750 of 12,000. One grid step from the last, both times. Tripling the
schedule buys **0.0222 nats of 1.71**.

So this is a **descending** corpus, like DNA and Python, and `RULES.md` is explicit: *read a
descending trace at its final step, an overfitting trace at its best-validation checkpoint.*

**Two consequences, and the second is a waiver you need in writing:**

* **The schedule is a budget decision, not a convergence one.** 4,000 steps buys 98.7% of what
  12,000 does for a third of the card time.
* **OPERATOR WAIVER, and the earlier wording of it was wrong on my own data.** It claimed the
  convergence RULE "cannot be satisfied on this corpus at any affordable schedule". A gate checked
  the probes: over the **last 1,000 of 12,000** steps the loss drops **0.00065**, which is
  noise-level, so **12,000 has essentially converged**. Over the last 1,000 of **4,000** it drops
  **0.0084**, about **7.6 seed-sd**, so 4,000 genuinely is still descending. The honest statement
  is therefore **"4,000 steps is a budget choice, and every number from it is a
  schedule-conditional lower bound"** — which is what `RULES.md` says about coordinates read before
  convergence, and not a waiver of anything.

  `COMMON.md`'s RULE is still waived for `cifar32` at this schedule, narrowly: read effects at the
  final step per the trajectory-shape rule, do not stop on the disagreement, and **do not lengthen
  the schedule to satisfy it** — but quote every number as a lower bound at 4,000 steps rather than
  as a property of a converged model. Whether "best is last" fires here is close to a coin flip
  anyway: of the five floor seeds, two peak at 4,000, two at 3,900 and one at 3,800.

## First family, and the pre-registered readings

**Family 1: four arms at FIVE seeds** — `none`, `base`, `abs_grid`, `rot_axial`. Twenty runs,
about 95 minutes. `abs_norm` is excluded: see above. Five and not three because the contrast the
round actually carries, `abs_grid − rot_axial`, is the *small* one, and a three-seed paired sd is a
two-degree-of-freedom estimate — this project has twice had a five-seed floor come in 2.2x low, and
three seeds is worse. The ladder is only
readable whole, and `none` versus `base` is the cheapest large result in the project.

**You cannot add seeds, and an earlier version of this line told you to.** This campaign's pinned
terms allow seeds 0–4 — exactly five — and family 1 uses all five, so there is no headroom to
spend on an unclear result. The confirmation campaign's seeds 5–9 are a *disjoint* set reserved
for fresh-seed confirmation; they are not spare search capacity. **So if a contrast comes back
unclear, report it as unresolvable at five seeds and name the seed cap as the reason.** Do not
reach for card time you do not have, and do not read an unresolved contrast as flat. Only the
operator can raise a pinned seed list.

**Score `abs_grid − rot_axial` as an arm-against-arm contrast**, not each against the baseline:
the question is whether the three deliveries differ, and the shared baseline cancels.

| result | reading |
|---|---|
| `none` much worse than `base`, by ≫0.002 | **an explicit position encoding beats NoPE on a causal pixel model at this schedule.** NOT ViT Table 8 — a causal model recovers position from the mask, so this is a convergence-speed result and the gap is a lower bound at 4,000 steps |
| `abs_grid` and `rot_axial` **equal** at native resolution | **the precondition for the transfer round holds.** Any later divergence at 16×16 is about the shift, not the delivery's general quality. This is the most useful outcome |
| `rot_axial` beats `abs_grid` at **native** resolution | unexpected, and it would mean the paper's native-resolution near-tie does not reproduce at this scale. Report it before drawing any conclusion about transfer |
| `rot_axial` and `abs_grid` differ at native resolution | the transfer round's precondition fails: the two deliveries are not equivalent before any shift, so a divergence after one could not be attributed to the shift. That would need fixing before the transfer round is worth building |

**Pre-register this:** nothing in this round speaks to the paper's twenty-point claim. The strongest
honest statement available is *"the three deliveries are equivalent at native resolution, so the
transfer comparison is well posed"* — or its negation.

## Controls

* **`none` is the control that matters** and it is a real arm, not a shuffle. There is nothing to
  shuffle: a position coordinate's values *are* the position. It is verified to build, train and
  score — scoring reads `val_nats_tok` by (arm, seed) and never touches coordinates, and
  `Family.validate` has no minimum-coordinate rule.
* **`none` is the only LOW arm in this project's history, so its contrast runs the other way.**
  Write it as `a=none, b=base` and make the predicate `mean > 0` — `none` is *worse*. Every other
  family here is phrased for an arm that improves on its baseline, and copying that sign
  convention would invert the verdict.
* **`abs_grid` carries two 32-row tables.** Confirm the count from your own accept report
  (`model.imprint.report()`), not from this brief — two of this brief's numbers were wrong.
* **`rot_axial` IS UNDER-PROVISIONED AGAINST THE PAPER, and say so in `notes.md` before reading
  its result.** It gets **one** period-32 plane per axis; RoPE-ViT's own sentence is *"the number of
  frequencies is halved to cover both (x, y) dimensions with d_head"*, which at head_dim 96 is
  about **24 planes per axis** with a geometric spectrum — so this arm is roughly **24x short**,
  not the 2x an earlier draft implied. One plane is a single cosine of Δrow and **cannot sharply express
  "directly above"**. So if `rot_axial` loses to `abs_grid` at native resolution, **the first
  explanation is the plane budget, not the paper's near-tie failing to reproduce.** Do not report
  it the other way round.
* `rot_axial`'s planes are `learned=False`, so they add **zero trainable parameters** — the
  `step` tensor is a Parameter with `requires_grad=False` (`imprinter/sites/rotary.py:122`)
  and the smoke header reports `rotary_params: 0` for the identically-configured `seq`
  plane. An earlier draft said two. Cite your own accept report, not this brief.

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
* **Never pipe a command whose exit code you need.** A pipeline returns its last element's status,
  so `imprint run --wait | tail` discards the harness's own code — which distinguishes 0 complete,
  1 failed, 2 timed out. Redirect to a file and capture `$?`. `set -o pipefail` is **not** a fix.
* **A clean exit is not proof a run finished, and a readable log is not proof either.** Check the
  final step against 4,000, and drop runs short of their peers.
* **A run that has just started looks exactly like one that has died.** Read the log's
  modification time and the process table before calling anything dead.
* **Recompute every MDE per contrast** from its own paired spread. The harness derives one figure
  for a family from the pinned floor, and the floor is the entry threshold only.
* **Never poll.** One blocking wait per family.
* **If this brief and the pinned terms disagree, say so and stop.** Only the operator changes pins.
* Edit only `campaigns/cifar-position/components/` — it exists and is empty.
* Write `campaigns/cifar-position/notes.md` as you go: every family and why, every number with its
  paired sd and **its own** MDE, and per family what effect size it could and could not detect.

## Stage 8

This round's value is mostly **enabling**: it establishes whether three position deliveries are
equivalent at native resolution, which the transfer round needs and cannot assume. Say plainly
whether that precondition holds. And state what is **not** settled: the twenty-point resolution
claim is untouched, because the 16×16 pack does not exist yet and building it on an unverified
harness assumption is how four earlier designs failed.
