> **CANCELLED 2026-10-30 — DO NOT RUN.** This campaign already exists on disk, twice, at
> ten seeds: it is round 6's campaign under a different extractor name. Worse, this brief
> quotes the answer in its own motivation. Read `CANCELLED.md`.

# Round: is period 3.5's effect a transient? The clean schedule test

Read `docs/COMMON.md` first. Then, from `RULES.md`, `MEASURED.md` and `GUESSES.md`, the sections
your scope selects: `corpus=dna`, `site=rotary`, `task=read`. Labels are binding (**RULE**),
observed (**MEASURED**) or refutable (**GUESS**).

## The question, and the published result it bears on

Round 6 reported two findings on this corpus at a 2,500-step schedule: a period-3 rotary plane at
**−0.00247**, and a period-3.5 plane at **−0.00075**. The second is the one at issue.

`dna-period-curve` re-ran those arms at a measured 6,000-step schedule and read every milestone of
every run. Two things came out of it:

**Read at step 2,500 it reproduces round 6 almost exactly** — `p3` −0.00244 against −0.00247.
That is the strongest reproduction check this harness has been given.

**Read within a single run, period 3.5's advantage decays away entirely.** Comparing step 2,500
against step 6,000 *inside the same run* — so seed, initialisation, data order and card are all
fixed and only the read point moves — `p3_5` loses **+0.00176** of advantage, paired sd 0.00030,
**t +10.0**, three of three seeds agreeing within 25%. Its interval at 6,000 excludes round 6's
published value under either reading rule.

**But that is a comparison of read points, not of schedules, and the researcher who found it said
so.** Step 2,500 of a 6,000-step cosine decay sits at a learning rate of about 4.9e-4; a true
2,500-step run has annealed to its 8e-5 floor. Those are different models. `check_arm` refuses to
let an arm fake another campaign's schedule, which is why this is a separate campaign and not a
repin — repinning would have invalidated the terms family 1 was already scored against.

**So: run the same three arms at 2,500 steps with their own full decay, and find out whether
period 3.5's effect is there.**

## What is primary, and why it is NOT the obvious one

**PRIMARY: does `p3_5` show a resolved negative effect at 2,500 steps?** At 6,000 it is
unresolved and *positive* (+0.00029). If it comes out at about −0.0012 here, the transience
finding is confirmed by a second, independent route and round 6's second finding is a
schedule artefact. **If it does not reproduce, the transience finding is wrong** — and that is
worth more than any confirmation, because the 6,000-step result is already in `RESULTS.md`.

**SECONDARY, and pre-registered as probably unresolvable: is `p3`'s magnitude schedule-dependent?**
This was going to be the headline until the period-curve researcher pointed out that it cannot be.
Here is the arithmetic, because the brief should carry it rather than the researcher rediscovering
it:

| contrast | effect sought | MDE at 5 seeds | verdict |
|---|---|---|---|
| `p3_5` effect **within** this campaign | 0.00116 | 0.00073 | **resolves** |
| `p3` effect **within** this campaign | 0.00244 | 0.00073 | **resolves** |
| `p3_5` decay, 2,500 **vs** 6,000 across campaigns | 0.00176 | 0.00068 | **resolves** |
| `p3` shrinkage, 2,500 **vs** 6,000 across campaigns | **0.00072** | **0.00068** | **6% margin — do not call it a test** |

A six percent margin is a coin flip wearing a confidence interval. **Pre-register `p3`'s shrinkage
as expected-unresolved** and report it with its interval rather than a verdict. The robot rounds
produced three unresolved results by chasing effects at the size of their floor; this is the same
shape, caught before it ran.

The within-campaign numbers are the cheap, clean readings and both resolve. Lead with those.

## The numbers, all measured, each at its own anneal

    this campaign: 2,500 steps, decay 2,500
      FLOOR                              0.00059   (round 6's own baseline, 5 seeds at 2500/2500)
      MDE at 5 seeds                     0.00073
      baseline                           about 1.28998

    the comparison leg: dna-period-curve, 6,000 steps, decay 6,000
      FLOOR                              0.00030   (dna-floor-6k, 5 seeds at 6000/6000)
      baseline                           1.28538

**All three campaigns have `max_iters == lr_decay_iters`, checked rather than assumed.** Two rounds
were sunk today by a schedule the brief did not claim, and a third by a decay horizon inherited
from runs that never used it. `max_iters` is not the schedule.

**Stage −1 is done and needed no GPU time** — both floors already existed, each measured at its own
anneal. That is the whole reason this round is cheap: 3 arms × 5 seeds = **15 runs, about 1.2
GPU-hours**.

## A precondition that fails on purpose

**The 2,500-step baseline reaches its best validation loss at step 2,500 — its LAST milestone.**
That is the condition `COMMON.md` refuses to read an arm against, and it is the reason 6,000 was
measured in the first place.

It is accepted here deliberately: **reading a non-converged model is exactly what round 6 did**,
and pricing that is the round's question. Do not treat it as a defect to fix, and do not quietly
lengthen the schedule to avoid it — that would destroy the comparison. **Say it in `notes.md` as a
known property of this leg**, and do not generalise any number from this campaign to a converged
setting.

## Pre-register these readings

| result | reading |
|---|---|
| `p3_5` resolves negative at ≈−0.0012 | **transience confirmed by a second route.** Round 6's second finding is a schedule artefact, and the honest mechanism claim is that a non-codon plane speeds learning without improving the converged model |
| `p3_5` is null here too | **the transience finding is wrong**, and the 6,000-step result in `RESULTS.md` needs withdrawing. Say so plainly; this is the outcome that matters most |
| `p3` resolves near −0.0024 | round 6's headline reproduces under its own schedule with its own decay — a clean replication, worth stating on its own |
| `p3` shrinkage resolves either way | a bonus, not the test. Report the interval |

## Controls

* **The shuffled twin is not useful here and do not add one.** These arms have **zero trainable
  parameters** (`learned=False`); a built model puts a period-3 rotary arm at **one** extra
  parameter out of 14,164,224, so there is no capacity to match. Cite the parameter count from
  your own accept report, not the nine shuffled nulls of round 6 — five of those were rotary and
  were never capacity controls.
* **The baseline at each schedule is the control.** That is what makes this a schedule comparison.
* **Do not compute a trend q-value across the two campaigns.** Corpus, geometry and schedule are
  all fixed per campaign, so nothing in the harness crosses them: within a schedule the paired
  contrast is a hypothesis test, and the difference between schedules is two tests and a
  subtraction.

## Rules

* **One GPU, the one named in your launch prompt.** Cards 5 and 6 only; 3 belongs to another
  project, 4 is reserved, 7 is never ours. **Never two runs on one card.**
* **Wrap every run in a timeout** at 4x the measured rate (0.08 h per run here, so 1,200 s is
  ample). A run hung today at 100% CPU and 0% GPU for forty minutes while its siblings finished in
  four; `imprint train` verifies completion on exit but has no watchdog. **Exit 124 is hung, not
  slow, and a timed-out run is not data.**
* **A clean exit is not proof a run finished, and a readable log is not proof either.** Check the
  final step in `train.jsonl` against 2,500 before trusting any number.
* **Recompute the MDE per contrast.** The harness reports one figure for every contrast in a family
  because it derives it from the pinned floor, and the floor is the entry threshold only.
* **Never poll.** One blocking wait per family.
* **If this brief and the pinned terms disagree, say so and stop.** Only the operator changes pins.
* Edit only `campaigns/dna-period-schedule/components/` — create it; it does not exist yet.
* Write `campaigns/dna-period-schedule/notes.md` as you go: every family and why, every number with
  its paired sd and its own MDE, and **per family, what effect size it could and could not have
  detected**. That last sentence is what the robot rounds lacked.

## Stage 8

This round can retire or restore a published finding of this project's own. Say which, in one
sentence, with the interval beside it. And state what it does **not** settle: a 2,500-step read is
a non-converged read, so nothing here licenses a claim about the converged model — that is what the
6,000-step round is for.
