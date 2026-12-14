# dna-period-curve — researcher's notes

Round: **is period 3 special to this data, or merely short?**
Researcher: child agent, card `cuda:5` only. Opened 2026-10-30.

Campaigns, both pinned and both verified against their pin before anything ran:

    dna-period-curve           f6c3c003955ddb79   search,  seeds 0-4, eval_test_records 0
    dna-period-curve-confirm   fdcd90a08cb8bd0f   confirm, seeds 5-9, eval_test_records 12500

`imprint pin-campaign --campaign <each>` reports exactly those two ids, so **the brief and the
pinned terms agree** and there is nothing to block on. Schedule 6,000 steps, floor
`pooled:dna_coding` = 0.00030, baseline 1.28538 nats, 0.2 GPU-hours per run.

## Stage −1 — the operator's baseline, checked not assumed

The brief states the baseline was run at five seeds: 1.28538 nats, seed sd 0.00021, paired floor
0.00030, best milestone at 4,500–5,500 of 6,000. That last number is what makes this schedule
legitimate: `COMMON.md` refuses to let an arm be read against a baseline whose best milestone is
its *last*, and DNA's was its last in all 299 runs at the old 2,500-step schedule. At 6,000 it is
not. So the convergence precondition for reading effects holds here and did not hold in round 6 —
round 6's numbers are lower bounds read on a still-descending model, and this round's are not
directly comparable to them in absolute size for that reason.

**Reading rule declared, as `RESULTS.md` now requires per round: the best validation milestone,
not the plateau mean.** Two reasons. The floor this campaign is pinned to (0.00030) was itself
measured that way, so any other reading would be scored against a floor measured under a different
rule; and `RESULTS.md`'s own table shows the best-milestone floor is the tighter of the two on DNA
specifically (0.00062 vs 0.00046 at 2,500 steps is the other direction — but the 6,000-step
five-seed measurement that produced 0.00030 is a best-milestone number and is the one pinned).
I note the known cost: reading at the best milestone is the minimum of several draws and sits
~1.4 sd below the plateau, which does not cancel in a paired contrast when two arms have different
trajectory noise. Round 12 measured exactly that on this corpus — period 7's spread was twice
period 3's — which is why **every number below is reported with its own paired sd and its own MDE,
and the pinned floor is used only as the entry threshold.**

## Stage 0 — the operator's ideas

There is no `IDEAS.md` in this campaign. The brief's three-outcome table (sharp spike / broad hump /
no peak) is the operator's framing of the question and is answered in Stage 8. The brief's two
named design decisions — the first family's composition, and scoring the question arm-against-arm
rather than arm-against-baseline — are adopted; see Family 1.

## Stage 1 — what has been done on this exact problem

**Closest prior work is inside this project, and it is unusually complete.** Round 6 put `index mod 3`
on one rotary plane and got −0.00247 (t −13.6) in search and −0.00248 (t −10.1) on fresh seeds and
the held-out test split; round 12 reproduced it at −0.00204 (t −6.7). Three independent campaigns.
What round 6 *measured*, re-read off disk on 2026-10-30, also settles several things this round
would otherwise have had to spend compute on:

* **All nine shuffled controls are null** (−0.00033 to +0.00023 against floors of 0.00056–0.00074).
  On DNA language modelling a plane whose values are destroyed buys nothing. So a non-zero arm in
  this round **cannot** be explained as extra capacity, and I do not need a shuffled twin per
  period. (These arms have `learned=False` — zero trainable parameters — so there was nothing for a
  capacity control to match anyway.)
* **Exactly one of five routes works**: the same quantity delivered as rotary −0.00247, embedding
  −0.00002, q-sum −0.00016, qk-sum +0.00005, v-sum +0.00017.
* **Period 7 is a consistent null**: −0.00010, −0.00038, −0.00024, each inside its own floor.
* **Period 3.5 resolves twice**: −0.00075 in search, −0.00096 on fresh seeds and held-out test.

**What all of that leaves open is period specificity, and only period specificity.** No campaign in
this project has run more than two periods against one baseline, so the curve has never been
measured. That is this round.

A correction to the first reading of the arm, which the brief makes and I agree with: `p3`'s
extractor is `seq`, the token index, so "codon phase" and "period-3 position plane" are the same
tensor on this corpus — the records do not begin at codon boundaries and the absolute frame is
unknown. At a **rotary** site that is not a defect: the rotation delivers "j is in the same phase as
i" whatever the record's offset, which is relative phase, which is the only frame information the
corpus contains. Round 6's mechanism claim stands. What is untested is how specific 3 is.

## Stage 2 — the same mechanism in another field

Two fields, and both say something this round needs.

**Genomics knew the answer to the spike-vs-hump question before the question was asked, and the
answer is hump.** The three-base periodicity of coding DNA is the classic Fourier signal used to
find protein-coding regions, but the DNA periodicity literature is explicit that it is *not the
only* periodicity in a genome. "Coexistence of different base periodicities in prokaryotic genomes
as related to DNA curvature, supercoiling, and transcription" (arXiv:1107.4220, q-bio.QM) maps
three coexisting periodicities in *E. coli* — the three-base one from coding regions, plus B-helix
pitch at ~10.2–10.5 bp and A-helix pitch at ~10.8–11.1 bp — all present in the same genome. And
"Spectral sum rules and search for periodicities in DNA sequences" (arXiv:1104.0541) makes the
measurement-theory point directly: latent DNA periodicities are smeared by mutation and
indels, so the spectrum is broad, and significance has to be judged against random-sequence
counterparts rather than read off a peak. **Translated into this round's terms: a genome has power
at many periods, so a model gaining from a plane at period 5 or 3.5 is not an anomaly to be
explained away, and a broad hump is the biologically expected shape.** Added to the local store:
`papers add 1107.4220 1104.0541`.

**The positional-encoding literature has the other half: which rotary wavelengths exist is itself a
lever, independent of what the wavelength means.** AdaRoPE (arXiv:2607.19363) shows heads with
different functional roles need distinct frequency *ranges* and that a uniform frequency schedule
is the wrong default; "Fourier Position Embedding" (arXiv:2412.17739) finds that the spectrum RoPE
supplies, and the components it is missing, changes attention's behaviour on its own. Added:
`papers add 2607.19363`. Nobody in that literature sweeps a single added plane's period against a
fixed baseline on a corpus with a known periodicity and asks whether the gain tracks the corpus's
period or the plane's rate. That is the gap this round sits in, and it is a small one — which is
the honest statement of this round's novelty.

Note also arXiv:2606.11275 (RoVE) and arXiv:2606.05345 (PJ-RoPE), which formalise a relative-position
kernel as a response function of the lag `d = i−j` with RoPE supplying "simple Fourier roots". That
is exactly the frame in which Stage 3's arithmetic below is written, and it is not my invention.

## Stage 3 — what the model needs and does not have, and the arithmetic of these arms

**What it needs.** The model sees nucleotides and the token index on 16 geometric planes. Coding DNA
is read in codons, so the conditional distribution of base *i* depends on `i mod 3` relative to the
reading frame. The records do not start at a codon boundary and the frame is not in the data, so the
*absolute* phase is unavailable to anyone — the model cannot infer it and neither can I. What is
available is **relative** phase: whether two positions are in the same codon slot. A rotation is
the only route that carries a relative quantity by construction, which is why round 6's result is
at the rotary site and why its four rivals are flat.

**What the baseline already has.** The 16 geometric planes, base 10000, step `base**(-p/16)`, have
periods 6.283, 11.173, 19.869, 35.3, 62.8, 111.7, 198.7, 353.3, and on up to 35,333. Computed, not
quoted. Two consequences the brief states and I confirm:

* **The baseline's fastest plane is 6.283. Every period below that is novel frequency content; 6
  (−4.5%) and 12 (+7.4% of 11.173) are near-duplicates of planes the model already has.** So
  periods 2–5 and 6–12 are two regimes, not one curve, and a decline across *k* is not a single
  trend to fit.
* **Period 7 sits 11.4% above 6.283** — not a duplicate, but the nearest arm to one. Its measured
  null is therefore ambiguous between "7 is useless" and "7 is redundant", and that ambiguity is
  itself a design problem this round should route around rather than inherit.

**The arithmetic that reorganises the whole arm set.** A single rotary plane at period *k* contributes
to `q·k` only through `cos(2π(i−j)/k)` and `sin(2π(i−j)/k)`: a function of the lag Δ alone, at one
frequency. So each arm is fully described by the partition of lags its kernel can distinguish.
Computed over Δ = 0…21:

    k     novel?        distinct kernel levels   the partition of lags
    2     yes           2                        even / odd           (same parity)
    2.5   yes           3                        Δ mod 5              (2nd harmonic of 1/5)
    3     yes           2                        Δ≡0 mod 3 / not      (SAME CODON PHASE)
    3.5   yes           4                        Δ mod 7              (2nd harmonic of 1/7)
    4     yes           3                        Δ mod 4
    5     yes           3                        Δ mod 5              (1st harmonic of 1/5)
    7     semi-dup      4                        Δ mod 7              (1st harmonic of 1/7)

Three things fall out, and they change which contrasts are decisive.

**1. `p2` is the geometry-matched control for `p3`, and it is the best control in the set.** Period 2
and period 3 are the only two arms whose kernel is a clean **two-level indicator at full contrast** —
"same parity" and "same codon phase" respectively. (Period 2 is the Nyquist plane: the sine channel
is identically zero, so the plane cannot express a phase offset, but it still delivers `cos(πΔ)`,
the parity indicator, at full amplitude. "Half a plane" undersells it for this purpose.) Same
number of levels, same contrast, same novelty, one of them biologically meaningful and one not. So
**`p3 − p2` is a sharper specificity test than `p3 − p5` or `p3 − p7`**, whose kernels have three
and four levels and therefore differ from `p3` in shape as well as in meaning. The brief names
`p3 − p5`, `p3 − p7`, `p3 − p3_5`, `p3 − p4`; I run all of those and add `p3 − p2` as the one I
expect to carry the most weight.

**2. Period 3.5 and period 7 induce the *identical* partition of lags** — {0,7,14,21}, {1,6,8,13,…},
{2,5,9,12,…}, {3,4,10,11,…} — because 3.5 is just the second harmonic of 1/7. They differ in which
Fourier component of Z/7 they supply and in angular rate, not in which lags they can tell apart.
Measured, they differ by a factor of three to four (−0.00096 vs −0.00024). **So the one existing
non-integer result cannot be a fact about lag-mod-7 information; it is a fact about rate or about
novelty.** Both readings are "frequency coverage", neither is "codon phase" — which is already most
of the brief's broad-hump prior, derived rather than assumed.

**3. The clean test of that is a pair the brief does not name: `p2_5` against `p5`.** Periods 2.5 and
5 also induce the identical partition (Δ mod 5), 2.5 being the second harmonic of 1/5 — but unlike
3.5/7, **both are below 6.283, so both are novel.** The 3.5-vs-7 pair confounds angular rate with
redundancy against the baseline's own 6.283 plane; the 2.5-vs-5 pair isolates rate. If `p2_5` beats
`p5` by about what `p3_5` beats `p7` by, the curve is driven by rate and "period 3" is a point on a
smooth function of 1/k. If `p2_5 ≈ p5`, then 3.5's advantage over 7 was redundancy, and 7's null
has to be re-read as uninformative rather than as a null. **This is the main thing I am adding to
the brief's design.** Both arms already exist as specs.

**Routes the harness does not have, for completeness.** Nothing here needs one: the question is about
the allocation of an existing route, not about a new way in. Worth recording that the question
"what if a *pair* of planes at two periods interacts" is expressible today (round 6's
`codon_rot + period35` arm, −0.00281, the largest number in round 6) and that a *learned* period —
one trainable scalar, the plane's frequency, fitted by the optimiser — is **not** expressible by
`RotaryAllocation`, whose `spectrum: "period"` takes the period as a constant. That is the one
genuine gap this round touches and I am not proposing to build it: a one-parameter period would
answer "what period does the data want?" in a single arm instead of eleven, which is the natural
sequel to this round and a reasonable candidate for the fifth-route argument `GUESSES.md` invites.

## Stage 4 — candidates, before screening

Generated against the question "is 3 special or merely short", not against the arm list.

 1. **The named curve**: one plane each at k = 2…12 against position-only. The round's spine. *Run.*
 2. **`p3 − p2`, the geometry-matched indicator control.** Stage 3 §1. *Run, family 1.*
 3. **`p2_5 − p5`, rate isolated from novelty.** Stage 3 §3. *Run, family 2.*
 4. **`p3_5 − p7` re-run inside one family at one seed set.** The existing comparison is across two
    campaigns at different schedules; inside one family it is a paired contrast. *Run, family 1.*
 5. **Fit the curve as a function of 1/k and test for an excess at 3 over the fit.** Free, no GPU: it
    is the natural statistic for "spike on a hump". Not a `allowed_statistics` entry, so it is
    *descriptive only* and cannot gate anything. *Report, never claim.*
 6. **Harmonic arms at 6 and 12.** Confounded by the baseline's own 6.283 and 11.173 planes; the
    brief says run them only if 3 peaks, and a null there means nothing either way. *Dropped —
    see verdict below.*
 7. **A shuffled twin per period.** Round 6's nine nulls already rule out the capacity reading on
    this corpus, and these arms have no trainable parameters. *Dropped, and the brief agrees.*
 8. **Period 3 at two planes (harmonics 1 and 2).** Tests whether the gain is the fundamental or the
    frame indicator; `spectrum: "harmonic"` expresses it. Not in the shipped spec set, so it needs
    a new spec I am not allowed to write. *Dropped on scope, recorded as the cheapest sequel.*
 9. **A learned period: one trainable frequency scalar.** Not expressible (Stage 3). *Dropped,
    proposed as a harness change in Stage 8.*
10. **Same-seed repeat of one arm.** `RULES.md` asks for it before planning seed counts, and
    `RESULTS.md` lists it as genuinely unmeasured on DNA. One run. *Considered and dropped: the
    paired floor at this schedule was measured from five real seeds of this exact baseline
    (0.00030, reproduced independently to the digit), which is the quantity the design needs. A
    same-seed repeat would tell me how much of that is trajectory noise rather than seed variance —
    interesting, on this round's critical path for nothing.*
11. **Period 3 on more than one plane / more than one layer.** A different question (allocation, not
    period) and it breaks the one-thing-at-a-time contrast with every other arm. *Dropped.*
12. **An embedding arm at some period.** Round 6 measured the embedding route at −0.00002 against
    rotary's −0.00247. Answered. *Dropped.*
13. **A non-integer period that is coprime to 3 *and* novel *and* not a harmonic of any other arm** —
    e.g. 4.5 (= 2nd harmonic of 1/9). Would add a third point to the rate series. No spec exists.
    *Dropped on scope.*
14. **Period 2 as the lower bound on "any short plane".** Already arm 2 above; the brief asks for it
    as a bound and Stage 3 shows it is much more than that. *Run.*
15. **Reading the curve at a second metric (test split) in search.** Refused by construction:
    `eval_test_records` is pinned to 0 in the search campaign. *Correctly impossible.*

Ranked by expected value per GPU-hour, that is: the named curve first (it is the round), with `p2`
and the `p3_5`/`p7` pair folded into the same family at no extra arm cost, then the 2.5/5 rate pair,
then seeds where the answer is unclear. `imprint lookup` is not run: these arms differ only in the
period of a fixed rotation over the same extractor (`seq`), so every one of them has the identical
marginal lookup score and lookup cannot order them. Recording that because the protocol asks for
lookup to order cheap screens, and here it provably cannot.

**Verdict on idea 6 (`p6`/`p12`), recorded now rather than after seeing results.** I do not intend to
run them whatever family 1 shows, and the reason is not budget. Their periods are within 5–7% of
planes the baseline already carries, so a null is uninformative (the frequency was already there)
and a gain is uninterpretable (it duplicates an existing plane at a different amplitude). Neither
outcome bears on spike-versus-hump. The brief's "run them only if 3 peaks" is a weaker condition
than the confound warrants. If the operator wants them, they are 10 runs and 2 GPU-hours.

## Stage 5 — the screen, and what would make it count

Both of `COMMON.md`'s preconditions for a truncated screen are satisfied and neither is being
relied on, because **I am not truncating**: every run in this round is the campaign's full 6,000
steps. The schedule is the measured one. There is no short screen to be an artefact of — which is
the mistake that cost round 7 ten accuracy points.

What the screen is instead is **seed-count staged**: three seeds first, five where the answer is
unclear. At three seeds and a paired sd of 0.00030, the two-sided MDE is
`t(0.05, df 2) × sd / √3 = 4.303 × 0.00030 / 1.732 = 0.00075`. At five seeds it is
`2.776 × 0.00030 / 2.236 = 0.00037`. **Pre-registered consequence: three seeds can resolve period 3
(effect ~0.0025, three times the MDE) and cannot resolve a coprime arm sitting at 0.0003–0.0005.
So family 1 decides the peak and family 2 decides the baseline level of the hump, by design, and a
coprime arm reading below resolution in family 1 is recorded as unresolved, never as a zero.** The
brief pre-registers exactly this and I am restating it because it is the single easiest way to get
this round's answer wrong.

Both MDEs use the pinned floor, which is a five-seed point estimate with a 95% interval of
[0.00018, 0.00086]. Every contrast below reports its own paired sd and its own MDE instead, and
those decide. The floor decides only whether an arm is worth entering.

---

## Family 1 — the named family: where is the peak?

Six arms at three seeds (0, 1, 2), 18 runs, 3.6 GPU-hours. The composition is the brief's; the
contrast set adds `p3 − p2` and `p3_5 − p7` for the reasons in Stage 3.

    base   position only, 16 geometric planes          (the reference)
    p2     + one plane, period 2    novel, 2-level indicator, no biology
    p3     + one plane, period 3    novel, 2-level indicator, CODON PHASE   (round 6's arm)
    p3_5   + one plane, period 3.5  novel, 4-level, lag mod 7               (resolved twice before)
    p5     + one plane, period 5    novel, 3-level, lag mod 5
    p7     + one plane, period 7    semi-duplicate, 4-level, lag mod 7      (null three times)

**Why this family and not another.** The decisive comparisons are between arms, not against the
baseline, for two independent reasons. Methodologically, `RULES.md` records that the contrasts
surviving in this project have been between-arm ones, because both arms sit in the same trajectory
noise and pairing then cancels more. And arithmetically, the spike/hump distinction turns on whether
the coprime arms sit at 0 or at ~0.0003–0.0005, which is *at* the five-seed resolution and below
the three-seed one — so only a contrast where the shared baseline cancels can separate them at this
seed count. The baseline arm is still in the family, because a between-arm number with no
arm-versus-untouched number beside it is how `RULES.md`'s rotary section says a useless coordinate
comes to look valuable.

Ten contrasts, every one pre-registered, all at `best_val` on the validation split (the search
campaign cannot see the test split and `eval_test_records` is pinned to 0):

    the curve          p2 vs base, p3 vs base, p3_5 vs base, p5 vs base, p7 vs base
    the peak           p3 vs p2, p3 vs p3_5, p3 vs p5, p3 vs p7
    rate vs. lag info  p3_5 vs p7

**Pre-registered predicate**, fixed before the family was queued:

    mean('p3 vs base') < 0 and q('p3 vs base') < 0.05
      and mean('p3 vs p5') < 0 and mean('p3 vs p7') < 0

In words: period 3 reproduces at the 6,000-step schedule, **and** it is the peak of whatever curve
this turns out to be. It deliberately says nothing about the coprime arms' own level, because three
seeds cannot resolve that and a predicate this family cannot test is not a pre-registration. Note
the Benjamini-Hochberg correction spans all ten contrasts, so at three seeds `p3 vs base` needs
`p ≲ 0.005` to clear `q < 0.05`; with an expected effect of 0.0025 against a paired sd near 0.00030
that is `t ≈ 14`, `p ≈ 0.005`. **It is genuinely marginal, and that is a property of two degrees of
freedom rather than of the effect.** If it fails on q alone I will say so and read the family as the
screen it is, not as a refutation of round 6.

_(Results below, written when the family finishes.)_

### Operator rulings received while family 1 was training (2026-10-30)

All four decisions recorded above were ruled on and stand unchanged: the best-milestone reading
rule, the unconditional drop of `p6`/`p12`, the `p2_5`/`p5` pair for family 2, and this round's own
one-card machine file. Three things in the ruling change what this document should say.

**The default machine file was carrying a genuinely wrong assignment and has been fixed centrally.**
`~/.config/imprinter/machine.toml` still held the 2026-10-16 split (`devices = [3, 4]`,
`jobs_per_device = 3`, `max_concurrent = 6`) after the 2026-10-29 ruling moved imprinter to cards 5
and 6; nobody updated it. Any round without its own file would have trained three deep on two cards
that are not ours. It now reads cards 5 and 6, one job per card, cap one. This round keeps its own
file regardless, because the default cannot pin to card 5 specifically and card 6 may go to a
second researcher.

**`docs/RESULTS.md` has been amended on two points this round's Stage 3 arithmetic corrected, so the
brief's framing is superseded where the two disagree.** First, the period-7 null is *uninformative*,
not informative: `RESULTS.md` had pooled three readings to -0.00024 and concluded "7 does nothing
measurable", and at 11% above the baseline's fastest plane that conclusion does not follow -- the
null is ambiguous between useless and redundant and only the first bears on period specificity.
Second, the 3.5 result is **not** evidence of a "broad hump", which is what both the brief and
`RESULTS.md` called it; 3.5 and 7 sort the lags identically, so they cannot differ three- to
fourfold because of what the lags tell the model. The empirical facts in the brief's table are
solid -- 3 replicates three times, 3.5 resolves twice -- but the mechanism sentence attached to them
was weaker than the derivation, and Stage 8 answers the operator's question against the derivation.

### Do I believe the capacity argument the brief rests on? Written before any result is read.

The brief argues that a non-zero coprime arm here cannot be explained away as capacity, because all
nine of round 6's shuffled controls are null (-0.00033 to +0.00023 against floors of
0.00056-0.00074). **I believe the conclusion and I do not believe the route to it, and the
distinction matters for what the curve can and cannot settle.**

The conclusion is safe for a stronger and simpler reason that the accept report confirmed directly:
`imprinter_params` is **0** for every arm in this family, `base` included. These are fixed rotations
with `learned=False`. There is no capacity to add, so there is no capacity explanation to exclude,
and no shuffled control was ever needed to exclude it.

The route is weaker than it looks, because a rotary shuffle is not a capacity-matched control -- it
is a **damaged** baseline, as `RULES.md`'s rotary section says in those words. Shuffling a period-k
plane's values over the token index does not leave the plane intact with meaningless contents; it
makes the angle a random function of position, so `cos(theta_i - theta_j)` stops being a function of
the lag at all and becomes noise in the attention kernel. What the nine nulls therefore establish is
that **injecting an incoherent perturbation into one of 17 planes costs nothing measurable on this
corpus** -- a robustness result, and a useful one, but not a statement about capacity.

Why the difference is not pedantry: it changes which alternative explanation is still live. The
shuffled controls cannot bear on "any *coherent* short-range relative-position signal helps,
whatever its period", because a shuffled plane is not a coherent signal at any period. That
explanation is the whole of the spike-versus-hump question, and the only control that touches it is
**a different period** -- which is this round. So the nine nulls do not pre-empt this round's
question; they clear capacity out of the way, by a route that was redundant, and leave the real
alternative exactly where the brief puts it. If `p2`, `p5` or `p7` come out non-zero I will read it
as a coherent-short-plane effect, and what entitles me to that is the zero parameter count, not the
shuffled twins.

**Measured, 2026-10-30, superseding the paragraphs above where they differ.** The operator built the
models and counted rather than leaving this at argument. A period-3 rotary arm adds **one parameter
to 14,164,224**. Not "negligible": one. So there was never capacity in these arms to match or to
empty, and the zero parameter count is the whole of the reason a capacity explanation does not
apply here.

The nine shuffled controls split five/four and the claim is now narrowed to the four.
**Five bear no capacity at all** -- `codon_rot_shuf`, `codon_double_shuf`, `period7_shuf`,
`period35_shuf`, and the `codon_rot_shuf + period35_shuf` pair, every one a `RotaryAllocation` with
`learned=False`. **Four do** -- `codon_emb_shuf` at the embedding and `codon_q_shuf`,
`codon_qk_shuf`, `codon_v_shuf`, each a three-row table of about 1,152 parameters, 0.008% of the
model. All four are null. So the capacity reading is excluded by four small tables, not by nine
arms, and five of the nine were never evidence about capacity in the first place -- they are
evidence that an incoherent perturbation of one plane costs nothing, which is the robustness result
and not the capacity one.

**What this round therefore cites: the zero trainable-parameter count in its own accept report, not
the nine nulls.** `MEASURED.md` and `GUESSES.md` carry the narrowing, `RESULTS.md` carries the
one-parameter figure, and `MEASURED.md` now records what a rotary shuffle does to the kernel.

---

## Family 1 — results. `89e26682b81e`, verdict TRUE. A sharp spike at 3.

**Completion verified, not assumed.** All 18 runs reach step 6,000 (`train.jsonl` final `step`,
checked per run; the `--wait` also exited 0). `partial: false`. Six arms, three seeds, ledger
position 1 of 1.

    contrast         mean      paired sd       t        p        q      MDE    won   resolved?
    p3   vs base   -0.00167     0.00038    -7.59   0.0169   0.0460  0.00075   3/3   YES
    p2   vs base   -0.00014     0.00042    -0.56   0.6306   0.7007  0.00075   2/3   below resolution
    p3_5 vs base   +0.00029     0.00035    +1.46   0.2825   0.4036  0.00075   1/3   below resolution
    p5   vs base   +0.00022     0.00057    +0.66   0.5765   0.7007  0.00075   1/3   below resolution
    p7   vs base   -0.00002     0.00029    -0.09   0.9360   0.9360  0.00075   1/3   below resolution
    p3   vs p2     -0.00153     0.00046    -5.73   0.0291   0.0582  0.00075   3/3   q just misses
    p3   vs p3_5   -0.00196     0.00047    -7.27   0.0184   0.0460  0.00075   3/3   YES
    p3   vs p5     -0.00188     0.00041    -7.94   0.0155   0.0460  0.00075   3/3   YES
    p3   vs p7     -0.00165     0.00023   -12.32   0.0065   0.0460  0.00075   3/3   YES
    p3_5 vs p7     +0.00031     0.00024    +2.27   0.1516   0.2526  0.00075   0/3   below resolution

The pre-registered predicate is **TRUE**: `p3` beats the baseline at q 0.046 and is the peak.

**I scored this independently of the operator's read and we agree to the digit** on all five
arm-versus-baseline means and paired sds. So the numbers are not an artefact of one reader. (The
operator's reader reports a floor of 0.00044 where the campaign's pinned floor is 0.00030; that is
their own spread estimate, and nothing here turns on it, because every contrast above is judged
against its own paired sd and its own MDE.)

**The headline is period specificity, and it is the opposite of what I was primed to expect.** At
the measured 6,000-step schedule only period 3 does anything. `p2`, `p3_5`, `p5` and `p7` are all
below resolution, and three of the four are the *wrong sign*. The arm-versus-arm contrasts are
large and consistent: 3 beats every other period by 0.0015-0.0020, 3 for 3 seeds in every case.

**The control that matters most behaved exactly as the Stage 3 arithmetic said it should.** `p2` is
the geometry-matched twin of `p3` -- the only other arm whose kernel is a clean two-level indicator
at full contrast, same novelty, same zero parameters, "same parity" instead of "same codon phase".
It is null at -0.00014, and `p3 - p2` is -0.00153. So the effect is **not** "a short two-level
relative-position indicator helps"; it is specifically three. That is the rival I said in advance
was the only live one, and it is dead. `p3 - p2` is the single most informative number in the round.

Two honest qualifications on it. Its q is **0.0582** -- it misses the correction at three seeds,
and the Benjamini-Hochberg denominator of ten was my choice. And two of the three `p2` runs peak at
their *final* milestone, where the baseline never does, which biases `p2` to look slightly worse
than it is; the bias is in the direction that flatters my conclusion, so family 2 buys the seeds
rather than leaving it there.

### What I withdraw: the "broad hump" prior, including my own version of it

**Refuted, and it was the brief's central prior and `RESULTS.md`'s.** Period 3.5 resolving twice at
2,500 steps (-0.00075 search, -0.00096 fresh seeds and held-out test) was called "the strongest
evidence the project has that round 6's effect is a broad hump rather than a spike". At 6,000 steps
`p3_5` is **+0.00029** -- null and the wrong sign. The hump was a short-schedule artefact.

**I also withdraw my own Stage 3 §3 proposal on the strength of it.** I argued that the 3.5-versus-7
gap had to be about angular rate or redundancy rather than lag information, and that `p2_5` against
`p5` was the clean way to separate those. The arithmetic behind that is still correct -- 3.5 and 7
do sort the lags identically -- but it was an explanation for an effect that does not exist at this
schedule. There is nothing left for rate to explain. `p2_5` is still worth running, for a different
reason, and I say which below.

### The schedule finding, measured inside these same runs at no GPU cost

The validation trace of every run is on disk at twelve milestones, so the paired gap can be read as
a function of training step within the same runs and the same seeds -- no cross-campaign pairing,
no second schedule. Paired mean of (arm - base), three seeds, nats:

    step      p3         p2        p3_5       p5         p7      base loss
       0  +0.00030   +0.00029   +0.00028   +0.00027   +0.00025    1.79329
     500  -0.00136   -0.00009   -0.00050   +0.00047   +0.00067    1.30248
    1000  -0.00239   -0.00084   -0.00087   -0.00028   -0.00056    1.29785
    1500  -0.00224   -0.00087   -0.00140   -0.00106   -0.00052    1.29556
    2500  -0.00244   -0.00050   -0.00116   -0.00003   +0.00046    1.29100
    3500  -0.00189   -0.00004   -0.00079   -0.00048   +0.00000    1.28742
    4500  -0.00157   -0.00056   -0.00024   -0.00011   -0.00038    1.28596
    5500  -0.00167   +0.00007   +0.00056   +0.00041   +0.00006    1.28548
    6000  -0.00172   -0.00010   +0.00060   +0.00050   +0.00002    1.28551

**Read at step 2,500, these runs reproduce round 6 almost exactly.** `p3` -0.00244 here against
round 6's -0.00247; `p3_5` -0.00116 against -0.00075; `p7` +0.00046 against -0.00010, both null.
Then both real effects decay with further training: `p3` peaks at step 2,500 and **retains 70%** of
its peak at 6,000, while `p3_5` peaks at step 1,500 (-0.00140) and retains **none** of it.

**So the brief's claim that round 6's number is "a lower bound read before convergence" is
refuted, and the direction is the opposite: the short schedule inflates these effects.** Round 6's
-0.00247 is an overestimate of the converged effect by about 40%, and round 6's second finding --
period 3.5 -- is an artefact of reading a transient. The honest restatement is that a relative-phase
plane **accelerates learning more than it improves the converged model**: at step 1,000-2,500, where
the baseline is at 1.293-1.298, the planes are worth two to three times what they are worth once the
baseline reaches 1.2855.

Three caveats I will not let this claim outrun. **(1)** Step 2,500 of a 6,000-step cosine decay is
not a 2,500-step run: my learning rate is still mid-decay where round 6's had fully annealed. The
near-exact agreement on `p3` (-0.00244 vs -0.00247) suggests the confound is small in practice, but
it is a suggestion, not a control. **(2)** The clean test -- the same arms at a 2,500-step schedule
-- I **cannot run**: `max_iters` and `lr_decay_iters` are pinned campaign-wide and `check_arm`
refuses any arm whose schedule differs, so only the operator can repin. I am not treating that as a
block, because the within-run trajectory above answers the mechanism question and the round's
conclusion is read at the pinned schedule either way. **(3)** `MEASURED.md` carries the opposite
claim -- "a coordinate can be worth nothing early and everything late" (round 7, DNA
classification). Both can hold: that was classification accuracy, this is language-modelling nats.
What does not survive is *assuming* a direction. Stage 8 proposes the correction.

**One thing the step-0 row measures for free.** Every arm starts +0.00025 to +0.00030 worse than the
baseline, essentially independent of period. That is `RULES.md`'s "a rotary arm does not start at
its baseline" -- the fixed rotation is nonzero from the first forward pass -- quantified on this
corpus for the first time: the initial disturbance is about 0.0003 nats, which is the size of the
whole floor, and it is paid by every period equally.

### A flag that cannot be false, and should be read as carrying no information

Every row above reports `still_moving: true`. At `at='best_val'` that flag is `selected_late`: some
seed's validation-chosen step is its final milestone or in the last third of them. This campaign has
twelve milestones, so the last third is steps 4,500-6,000 -- and the schedule was deliberately
pinned at 6,000 *because* `RESULTS.md` measured DNA's turnover at about 5,250. **So the flag is true
by construction here and cannot be false at any schedule sized to bracket the optimum.** The check
that actually binds is `COMMON.md`'s, and it passes: the baseline's best milestone is **not** its
last in any seed (5,000 / 5,500 / 5,000), and the last-minus-best gap is +0.00010 to +0.00017. Of
all 18 runs, 13 turn over before the end. Reading arm effects against this baseline is legitimate.

## Family 2 — the decision, and why it is not the family the brief named

Eight arms at five seeds: `base`, `p2`, `p2_5`, `p3`, `p3_5`, `p4`, `p5`, `p7`. The six existing
arms need seeds 3 and 4 only (12 runs); `p2_5` and `p4` are new and need all five (10 runs). **22
new runs, 4.4 GPU-hours**, against 20.4 remaining.

**Why seeds, and why this is the highest-value compute left in the search.** The round's conclusion
is now a *negative* about five periods, and a negative needs resolution. At three seeds the MDE is
0.00075 -- twice the size of the effects I am claiming are absent. At five seeds it is 0.00037 on
the pinned floor and 0.00036-0.00071 on these arms' own measured spreads. More concretely: `p3 - p2`
is the contrast the whole specificity claim rests on and its q is **0.0582**, a miss. Twelve runs
fix that. This is the one place `COMMON.md` says extra seeds are worth buying -- where the answer is
unclear -- and it is unclear in exactly the place that matters.

**Why `p2_5` survives on a different justification than the one I proposed it under.** Not as the
rate test; that question lost its effect. As **the spike's missing left shoulder.** Family 1 measured
3's neighbours at -1 (`p2`), +0.5 (`p3_5`), +2 (`p5`) and +4 (`p7`). There is no point at -0.5. A
spike claim whose left side is sampled a whole unit away is weaker than one sampled at half a unit,
and `p4` fills +1 on the same argument -- it is also one of the four contrasts the brief named.
Five runs each.

**Why not a schedule family, which the operator raised as the alternative.** It is the more
interesting question and I cannot run it: the schedule is a pinned term. The within-run trajectory
above already extracts what a second schedule would have told me about the mechanism, for free, and
Stage 8 proposes the repin for whoever comes next.

**`p6`/`p12` stay dropped** on the reason recorded before any result, now with the extra point that
3 peaking does not make a confounded arm interpretable.

**Pre-registered predicate for family 2** -- the sharp-spike claim, fixed before queueing, with an
equivalence bound at -0.0005 (about 30% of `p3`'s 6,000-step effect, and above the five-seed MDE, so
it is a bound this design can actually test):

    mean('p3 vs base') < 0 and q('p3 vs base') < 0.05 and won('p3 vs base') >= 4
      and mean('p3 vs p2') < 0 and q('p3 vs p2') < 0.05
      and mean('p2 vs base') > -0.0005 and mean('p2_5 vs base') > -0.0005
      and mean('p3_5 vs base') > -0.0005 and mean('p4 vs base') > -0.0005
      and mean('p5 vs base') > -0.0005 and mean('p7 vs base') > -0.0005

In words: 3 resolves against the baseline **and** against its geometry-matched control, in at least
4 of 5 seeds, and no other period retains even a third of 3's effect.

### Correction to family 1's write-up: "sharp spike" was overstated, and so was its rebuttal

Two corrections, one to my reading and one to the correction I was sent. Both matter, and they do
not cancel.

**Mine first. I called the four non-3 arms "null" and the result "a sharp spike". That was wrong
and my own Stage 5 pre-registered the right word: UNRESOLVED.** The harness reported an MDE of
0.00075 for all ten contrasts, identical, because it computes the MDE from the campaign's **pinned
floor** (0.00030) rather than from each contrast's own spread. The brief is explicit that the floor
is the entry threshold only and that "the per-contrast paired sd and its MDE decide whether a
contrast resolved". Recomputed from each contrast's own paired sd at df 2:

    contrast           mean    paired sd    MDE(floor)   MDE(own sd)   resolved by own sd?
    p3   vs base    -0.00167    0.00038       0.00075       0.00094     YES
    p2   vs base    -0.00014    0.00042       0.00075       0.00105     no
    p3_5 vs base    +0.00029    0.00035       0.00075       0.00086     no
    p5   vs base    +0.00022    0.00057       0.00075       0.00142     no
    p7   vs base    -0.00002    0.00029       0.00075       0.00073     no
    p3   vs p2      -0.00153    0.00046       0.00075       0.00115     YES (q 0.0582)
    p3   vs p3_5    -0.00196    0.00047       0.00075       0.00116     YES
    p3   vs p5      -0.00188    0.00041       0.00075       0.00102     YES
    p3   vs p7      -0.00165    0.00023       0.00075       0.00058     YES
    p3_5 vs p7      +0.00031    0.00024       0.00075       0.00058     no

So `p2`, `p2_5`'s absent neighbours, `p3_5`, `p5` and `p7` are **unresolved against zero**, and
"three of four the wrong sign" was a description of noise. Struck.

**Now the correction I was sent, which goes too far.** It says *"this family cannot distinguish '3.5
does nothing' from '3.5 does what it did before'"*. **That is false, and the reason is that an MDE
and a confidence interval answer different questions.** The MDE is symmetric about zero and asks
whether an effect is detectable. Excluding a *specific hypothesised value* is a different question,
and it is answered by the interval — which here is one-sidedly informative, because the point
estimate sits on the far side of zero from the prior:

    p3_5 vs base    +0.00029    95% CI [-0.00057, +0.00116]
      round 6 search  -0.00075   OUTSIDE the interval -- excluded at 95%
      round 6 confirm -0.00096   OUTSIDE the interval -- excluded at 95%

**So family 1 does not show that 3.5 is zero, and it does exclude the effect 3.5 was run to
re-test.** Both of those are true at once, and only the second bears on the hump. For contrast, the
same test on the other two arms with a prior value is uninformative: `p7 vs base` has CI
[-0.00074, +0.00071], which contains round 6's -0.00038, and `p3 vs base` has CI
[-0.00261, -0.00072], which contains round 6's -0.00247 -- so **`p3`'s shrinkage is NOT resolved by
this comparison**, contrary to what I wrote above and to "both resolve". Struck.

This exclusion is a pre-specified comparison against a value named in the brief, one test per arm.
It is **not** inside the family's Benjamini-Hochberg correction, which covers the ten contrasts
against zero. I am reporting it as what it is.

### The schedule finding, redone within-run and paired, which is where it holds up

Comparing my 6,000-step number to round 6's 2,500-step number is a cross-campaign contrast and
`p3`'s interval swallows it. The tight version uses the same runs at two steps, so the seed, the
initialisation, the data order and the card are all held fixed and only the read point moves. Per
seed, `(gap at 6,000) - (gap at 2,500)`; positive means the arm lost advantage:

    arm     gap@2500   gap@6000    change   paired sd      t      MDE     per-seed
    p3_5    -0.00116   +0.00060   +0.00176   0.00030   +10.02  0.00075   +.00209 +.00149 +.00169
    p3      -0.00244   -0.00172   +0.00072   0.00034    +3.69  0.00084   +.00071 +.00107 +.00039
    p5      -0.00003   +0.00050   +0.00053   0.00085    +1.09  0.00210   -.00033 +.00136 +.00057
    p2      -0.00050   -0.00010   +0.00041   0.00025    +2.84  0.00062   +.00036 +.00067 +.00019
    p7      +0.00046   +0.00002   -0.00044   0.00022    -3.41  0.00056   -.00029 -.00033 -.00070

**One row resolves and it is the one that matters: `p3_5` loses +0.00176 of advantage between step
2,500 and step 6,000, t +10.0, all three seeds agreeing in sign and within 25% in magnitude.**
Period 3.5's entire effect is transient. That is the resolved mechanism behind the CI exclusion
above, and the two agree.

**`p3`'s own shrinkage is +0.00072 against an MDE of 0.00084 — 3 of 3 seeds in the same direction,
and short of resolution.** So I withdraw the specific claim I made earlier that "round 6's -0.00247
overestimates the converged effect by about 40%". The direction is consistent in every seed and in
both the cross-campaign and within-run readings, but the magnitude is not established at three
seeds. At five seeds the MDE on this quantity falls to 0.00042 and 0.00072 would resolve, so family
2 settles it either way.

What survives, stated at the strength the data supports: **period 3 works at the converged schedule
and period 3.5 does not, and 3.5's disappearance is a resolved within-run fact rather than an
inference across campaigns.** Whether period 3 is *also* somewhat inflated by a short schedule is
likely and not yet resolved.

### What spike-versus-hump now stands at, precisely

The brief's hump prior rested on one arm: period 3.5, "the strongest evidence the project has that
round 6's effect is a broad hump rather than a spike". **That specific support is gone** — excluded
by interval and explained by transience. But the hump has a shallower version the brief also named,
in which coprime periods sit at 0.0003-0.0005, and **nothing in family 1 excludes that**: `p2`,
`p5` and `p7` are unresolved against zero with intervals roughly ±0.0010 wide. So the position is
neither "sharp spike, settled" (my error) nor "wide open" (the correction's): **the hump's one
piece of positive evidence has been withdrawn, and a shallow hump remains untested.**

### The seed ceiling, which is pinned and binds this round's conclusion

The suggestion was to size the family from the MDE, at 8 or 12 seeds. **Those are not reachable:
`seeds_available` is pinned to `[0, 1, 2, 3, 4]` in the search campaign and `[5, 6, 7, 8, 9]` in
the confirmation — five each, and a family cannot span the two campaigns.** Family 2 is already
running at five, the ceiling. What five seeds buys, from these arms' own measured spreads
(`t(0.05, df 4) = 2.776`):

    contrast type              sd range            MDE at 3 seeds    MDE at 5 seeds
    arm vs base                0.00029-0.00057     0.00073-0.00142   0.00036-0.00071
    arm vs arm (tighter)       0.00023-0.00047     0.00058-0.00116   0.00029-0.00058

**So, said plainly, as the robot rounds failed to:** family 1 could detect 0.0007-0.0014 and could
not detect anything smaller. Family 2 can detect 0.0003-0.0007 against the baseline and
0.0003-0.0006 arm-against-arm. **A coprime period sitting at 0.0003 is at the very edge of what this
round can ever resolve, and if family 2 leaves it unresolved, that is the round's answer and no
further seeds are available to improve it.** The arm-against-arm contrasts are the tighter route, as
the brief predicted, which is why they carry the pre-registered predicate.

**Nothing about family 2 changes as a result of this correction** — it was already eight arms at the
five-seed ceiling, and the two reasons I gave for it (resolution on a negative, and the missing
shoulders at -0.5 and +1) are exactly the reasons the correction argues for. It stays as queued.
