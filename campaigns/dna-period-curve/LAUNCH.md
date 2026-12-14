# Round: is period 3 special to this data, or merely short?

Read `docs/COMMON.md` first. Then, from `RULES.md`, `MEASURED.md` and `GUESSES.md`, the sections
your scope selects: `corpus=dna`, `site=rotary`, `task=read`. Labels are binding (**RULE**),
observed (**MEASURED**) or refutable (**GUESS**).

## The question, and why it reopens a confirmed result

Round 6 is this project's **one advance prediction** of its route rule: the rule said a relational
quantity belongs in a rotation, and a period-3 rotation then beat its shuffled twin and the
embedding route on fresh seeds and held-out test. It is the project's flagship result.

Now read the arm. `codon_rot`'s extractor is **`seq`** — the token index, one rotary plane, period
3. So the arm is a position plane at period 3, and a first reading of that says the "codon phase"
label was never doing any work.

**That first reading is wrong, and the correction is the point of this round.** These records do
not begin at codon boundaries and the absolute frame is unknown — so `phase3` *is* `index mod 3`
on this corpus, and the codon-phase coordinate and the period-3 position plane are **literally the
same tensor**. But at a rotary site that is not a defect: a rotation delivers *"j is in the same
phase as i"* whatever the record's unknown offset. That is **relative** phase, which is the only
frame information this corpus contains, and it is exactly the relational quantity the route rule
put in a rotation. "Frequency, not coordinate" is a false dichotomy.

So round 6 stands, and **what is genuinely untested is period specificity**: is 3 the peak of a
sharp spike, or of a broad hump that any short plane would partly climb?

**This round measures the curve.** One plane at each period k = 2…12, against a position-only
baseline. Three outcomes, three different claims:

| result | reading |
|---|---|
| a sharp spike at **3**, coprime periods at zero | three-base periodicity is specific, and round 6's mechanism claim is exactly right |
| a **broad hump** with 3 on top | a short plane helps generally and 3 helps most — round 6's effect is partly a frequency-coverage effect |
| no peak | the effect is not about period at all, and something else explains round 6 |

**The prior is a broad hump, not a spike.** Every arm of rounds 6 and 12 was re-read off disk on
2026-10-30 at its own best validation milestone, paired against the baseline that shares its rotary
base *and its corpus* (`python tools/reread_contrasts.py /mnt/ai/imprinter/runs/dna-r6`). Three
independent campaigns, 2,500 steps, five seeds each:

    period          r6 search    r6 confirm    r12 confirm    floor there
    3               -0.00247      -0.00248      -0.00204      0.00056-0.00074
    3.5             -0.00075      -0.00096          --        0.00059, 0.00074
    7               -0.00010      -0.00038      -0.00024      0.00056-0.00074
    3 shuffled      +0.00013      -0.00014      +0.00021      (the twin, for scale)

Read three things off that table.

**Period 3 replicates three times** at −0.0020 to −0.0025, three to four times its floor. Not in
doubt.

**Period 3.5 resolves twice** — −0.00075 at t −3.3 in search and −0.00096 at t −6.1 on fresh seeds
and held-out test — at **30-40% of period 3's effect, at a period no biology predicts.** This is
the single most important number in the brief: do **not** expect coprime or non-integer periods to
sit at zero, and do not read a non-zero coprime arm as a failed experiment.

**Period 7 is a consistent null, not a discordance.** An earlier draft of this brief called
−0.00010 and −0.00057 "two discordant measurements". Re-read uniformly the three values are
−0.00010, −0.00038 and −0.00024, every one inside its own floor. Pooled ≈ −0.00024: 7 does nothing
measurable at this schedule. The superseded −0.00057 came from reading one campaign a different way.

**One more thing the re-read settles, and it is a gift to this round.** All nine of round 6's
shuffled controls sit between −0.00033 and +0.00023 against floors of 0.00056-0.00074 — every one
null. A plane or table whose values are destroyed buys **nothing** on this corpus. So a non-zero
coprime arm here cannot be explained away as capacity, and you do not need to run a shuffled twin
of every period to rule that out. (The brief already said the shuffled twin is weak here for a
different reason: these arms have no trainable parameters at all.)

**Harmonics at 6 and 12 are confounded and a null there means nothing.** The baseline's geometric
spectrum already has planes at wavelengths 6.28 and 11.17 — within 5–7% of 6 and 12 — so those
arms duplicate frequencies the model already has. Periods 2–5 are novel; 6–12 are not. That is
**two regimes, not one curve**, and it also undercuts reading a decline across k as a single trend.
Period 2 is the Nyquist plane, where the sine term is identically zero: half a plane, worth running
only as a lower bound.

## What is built

Fourteen arm specs in `campaigns/dna-period-curve/specs/`, validated, all passing `check_arm`
against both campaigns: `base` (position only) and `p2`, `p2_5`, `p3`, `p3_5`, `p4`…`p12`. `p3` is round 6's confirmed arm,
byte-identical in its allocation.

**The arms are given; the families are yours** — but the first one is named, because the decisive
contrasts are arm-against-arm rather than arm-against-baseline.

**First family: `base`, `p2`, `p3`, `p3_5`, `p5`, `p7` at three seeds.** Then add seeds only where
the answer is unclear, and run `p6`/`p12` **only if 3 peaks** — they are the confounded pair.

**Score the spike-vs-hump question as `p3 − p5`, `p3 − p7`, `p3 − p3_5`, `p3 − p4`**, not as each
arm against the baseline. The difference between a spike and a hump hinges on whether the coprime
arms sit at 0 or at ~0.0003–0.0005, which is *at* the resolution — so arm-vs-arm contrasts, where
the shared baseline cancels, are the only form that can separate them at this seed count.

**Pre-register this:** a coprime arm coming out *below resolution* reads as **unresolved**, not as
evidence of a sharp spike. Fourteen arms at five seeds is ~75 runs, which is only about 7 GPU-hours
— the budget is not the constraint, the design is.

## The numbers, all measured

    baseline, read at each seed's best milestone   1.28538 nats
    seed sd                                        0.00021
    FLOOR (paired sd), pooled over 5 seeds         0.00030
    resolution at 5 seeds                          0.00037   (t=2.78, df=4)
    resolution at 8 seeds                          0.00025
    schedule                                       6,000 steps
    best milestone observed                        4,500-5,500 of 6,000
    budget                                         24 GPU-hours search, 12 confirm

For scale: round 6's effect was **−0.00235** at its 2,500-step horizon, and **−0.00145** on a
one-seed probe reading both arms at their own best checkpoint (**−0.00096** at a matched step
6,000). Either is 3–6× this floor, so the big effect is measurable — unlike the robot rounds, where
the floor exceeded everything being chased.

**Treat the pinned floor as the ENTRY THRESHOLD, not as what resolves a contrast.** It is a point
estimate from five seeds — four degrees of freedom — so its own 95% interval is
**[0.00018, 0.00086]**, which contains the old 2,500-step figure of 0.00062. And it was measured on
the *baseline*: it does not transfer automatically to an arm with a plane added. Round 12 measured
arm-dependent spread on this very corpus — period 7 was twice period 3 — and paired spreads within
one family there ranged 0.00022 to 0.00088. **So the per-contrast paired sd and its MDE decide
whether a contrast resolved; the pinned floor only decides whether an arm is worth entering.**

**Why 6,000 and not round 6's 2,500.** At 2,500 this corpus is still descending: the best milestone
is the *last* one in all 299 historical runs, so round 6 was read before convergence. The floor
there is 0.00062 — **twice as loose**. A longer schedule buys convergence *and* precision, because
seeds disagree more while they are still falling. A 10,000-step probe turns over at ~5,250, so
6,000 brackets the optimum without training past it.

**RULE: read effects at the best validation milestone.** Do not average over a "plateau" — no
pinned campaign in this project has one, and averaging over a sloped window erased one confirmed
result and inflated another sixteenfold when it was tried.

## Controls

* **The shuffled twin is weak here and you should say so.** These arms have **zero trainable
  parameters** (`learned=False`), so there is no capacity to match and nothing for a shuffled
  control to equalise. The meaningful control is a *different period* — which is what the curve is.
* **A coprime period is the real control for any peak you claim.** If you report 3, report 5 and 7
  beside it; if you report 6, report 5 and 7 beside it.
* Period 2 is worth running even though no biology predicts it: it is the shortest possible plane
  and bounds the "any short plane" reading from below.

## Rules

* **One GPU, the one named in your launch prompt.** Cards 5 and 6 only; 3 belongs to another
  project, 4 is reserved, 7 is never ours. **Never two runs on one card.**
* **A clean exit is not proof a run finished.** `imprint train` now refuses with a non-zero status
  if it falls short of the schedule, but check the final step in `train.jsonl` before trusting any
  number — four runs once died of out-of-memory and reported success.
* **Never poll.** One blocking `imprint run FID --campaign campaign.json --wait --timeout-h 6` per
  family.
* **Do not read `dna-r6-confirm/scored/*.json` as round 6's result.** It holds only the *first* of
  39 contrasts — `seq40 − seq`, −0.00027 at q 0.755, which is an unresolved baseline comparison and
  not the codon result at all. Round 6's numbers are in its round record and in this brief above.
* **If this brief and the pinned terms disagree, say so and stop.** Only the operator changes pins.
* Edit only `campaigns/dna-period-curve/components/` — create it; it does not exist yet.
* Write `campaigns/dna-period-curve/notes.md` as you go: every family and why, every number, every
  idea's verdict, every refutation of your own earlier claims, and a close-out saying plainly
  whether anything improved the model by the confirmation standard — fresh seeds **and** the
  held-out test split.
* **Stage 8 is not optional.** This round bears on the project's only advance prediction, and the
  honest framing is **period specificity** rather than "frequency versus coordinate" — a rotation
  at period 3 delivers relative codon phase whatever the record's unknown offset, so round 6's
  mechanism claim is not in doubt. What is in doubt is how *specific* it is. A sharp spike at 3
  leaves round 6 exactly as stated. A broad hump means the effect is partly frequency coverage and
  the advance prediction was less precise than claimed. Say which, with the coprime arms beside it.
