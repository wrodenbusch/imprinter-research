# dna-subsample — does the codon plane's benefit grow as the data runs out?

Researcher notes, round `dna-subsample`, 2026-10-30. Card `cuda:5` only, one job at a time,
via `~/.config/imprinter/machine-dna-subsample.toml` (`IMPRINTER_MACHINE`).

**The objective.** `RESULTS.md` says the project's cross-domain effect-size ordering may track how
much data each model has rather than the route or the domain. This round varies data 100x on one
corpus with one coordinate and everything else fixed. It can retire that confound's strong form or
force the project's largest retraction.

---

## Stage −1 — verification of the operator's measurements (NOT re-measured)

The brief says Stage −1 is complete and tells me not to re-measure it, and to say so rather than
quietly replace a number I think is wrong. I verified rather than re-measured: I recomputed every
Stage −1 figure from the 50 run directories already on disk under
`/mnt/ai/imprinter/runs/dna-subsample-floors`, using `measure_floor.py`'s own convention
(paired sd = seed sd × √2, read at the best validation milestone after step 0).

**All 50 floor runs reached their rung's `max_iters`.** None short, none dropped.

| rung | n | baseline mean | seed sd | paired floor | pinned floor | best milestone |
|---|---|---|---|---|---|---|
| `full` | 5 | 1.28541 | 0.00037 | 0.00052 | 0.00052 ✓ | 4,995–6,327 of 8,000 |
| `fullat1400` | 5 | 1.29331 | 0.00033 | 0.00047 | 0.00047 ✓ | 1,295–1,365 of 1,400 |
| `fullat400` | 5 | 1.30391 | 0.00034 | 0.00048 | 0.00048 ✓ | 390–400 of 400 |
| `t3375` | 5 | 1.30260 | 0.00043 | 0.00061 | 0.00061 ✓ | 580–754 of 1,400 |
| `t337` (fine, 10) | 10 | 1.32635 | 0.00219 | 0.00310 | — | 170–210 of 400 |
| `t337b` (15) | 15 | 1.32309 | 0.00227 | 0.00321 | — | 150–190 of 400 |
| `t337`+`t337b` pooled **within draw**, 25 fine runs | 25 | — | 0.00224 | **0.00317** | 0.00317 ✓ | — |

**The pinned 0.00317 is the pooled WITHIN-DRAW sd over the 25 fine-grid runs, and it reproduces
exactly.** My first attempt pooled the 25 runs as one group and got 0.00387, which is wrong: the
two draws have different means (1.32635 vs 1.32309), so a naive pool charges the draw shift to the
noise. Pooling the variances about each draw's own mean gives 0.002239 × √2 = 0.00317. Recording
the wrong version too, because the distinction is the reason the pin is defensible.

Also reproduced exactly: the five-seed `t337` floor of **0.00135** at mean 1.32575 (the coarse-grid
runs — this is the figure the brief says was 2.3x too low, and the brief's `t337` baseline of
1.32575 in its risk table is this 5-seed coarse mean, not the 15-run mean of 1.32615); the
fixed-step floors **0.00244** (`fullat400` @180), **0.00288** (`t337` @180, all 15), **0.00564**
(`t337b` @180), **0.00077** (`fullat1400` @700) and **0.00163** (`t3375` @700); and every MDE in
the brief's table to within rounding.

**The RULE on convergence, checked per rung.** `COMMON.md`: a baseline whose best validation
milestone is its *last* has not converged. `full` (6,327 of 8,000), `t3375` (580–754 of 1,400),
`t337` (170–210 of 400) and `t337b` (150–190 of 400) all satisfy it. `fullat400` does not (400 of
400 in three seeds, 390 in two) and `fullat1400` is within one milestone (1,365 of 1,400). Those
two are covered by the **narrow operator waiver** in the brief, which I am relying on and which I
am not extending: no number from `fullat400` or `fullat1400` is quoted below as a property of a
converged model. They exist only to show what the *same data* does in the *same read regime*.

### The round's load-bearing control, verified independently

The evaluation split must be identical across data sizes or the round is meaningless. I hashed the
val and test blocks of all four packs directly from the `.npy` files, slicing by `tok_off` at each
pack's own `n_train`:

    val   3,750 records / 750,000 tokens    tokens 5ccd2bfa34647994  phase3 9742be0541cc984e  phase21 5a28eb31ff70bca6
    test 12,500 records / 2,500,000 tokens  tokens 3303061ec4ae76a4  phase3 602cffc22f23559e  phase21 06f243f163bda629

**`coding_t337`, `coding_t3375` and `coding_t337b` are byte-identical to the parent `coding` pack
in both blocks and in all three per-token arrays.** The trap the brief describes — lowering
`n_train` sliding val and test backwards onto former training records — is not present. Train sizes
are 33,750 / 3,375 / 337 / 337 (`subsample_first_record` 0, 0, 0, **337**, so the two draws are
disjoint), and `test_rows_also_in_train` falls 31 → 5 → 0 → 1 as the training set shrinks, so
contamination cannot manufacture the growth this round looks for.

### Three Stage −1 discrepancies, reported rather than replaced

1. **Two floors were measured on a coarser milestone grid than the arms will be read on.** The
   `t3375` floor runs log 26 milestones (`eval_interval` 58) and the `full` floor runs 26
   (`eval_interval` 333), while the pinned campaigns use 35 and 200 → 41 milestones each. A
   best-of-milestones statistic over 41 draws is not the same estimator as over 26: it is biased
   lower and its spread can differ. The brief shows the project already knows this matters — it
   pools the `t337` floor over "the FINE-GRID runs only" for exactly this reason, and the 5-seed
   coarse `t337` floor (0.00135) against the 10-seed fine one (0.00310) is the demonstration.
   **Consequence here: small, and it only moves an entry threshold.** Every MDE I report below is
   recomputed from the arms' own paired spread, as the brief requires.
2. **The `t3375` step-700 floor was actually read at step 696.** Its floor runs are on a 58-step
   grid, which has no milestone at 700, so `read_arm(at_step=700)` truncates to 672 — I reproduce
   the brief's 0.00163 at step 696/672, confirming that is what was measured. **My `t3375` arms are
   on the pinned 35-step grid and do have a milestone at exactly 700**, so the fixed-step read
   itself is clean; only the floor it is compared against was taken four steps early.
3. **The brief's overfit figures are wrong by about 20x, and the ordering is inverted.** It states
   final-minus-best is "+6.7 nats at 337 records and +7.8 at 3,375, against +0.004 at full size".
   Measured over the same 50 runs: **+0.287 at `t337` (10 fine runs), +0.330 at `t337b`, +0.022 at
   `t3375`, +0.003 at `full`, +0.000 at both controls.** So 337 records overfit **15x worse than**
   3,375, not slightly better, and the absolute penalty is a third of a nat rather than seven nats.
   **The brief's advice is unaffected and I am following it** — read at the best validation
   milestone, never at the final step; a 0.287-nat penalty is still 170x the effect being chased.
   Only the magnitudes are wrong.

Two cosmetic ones, noted for the record and not acted on: the brief's risk table gives `full`'s
baseline as 1.28547 where the 5-seed mean is 1.28541, and gives the draw shift as 0.00307 where I
measure 0.00327.

---

## The pinned terms, and the one thing the brief did not deliver

**The brief's twelve pin ids are blank** — the "pinned terms" block lists the twelve campaign names
each followed by a bare `{` and nothing else, so there was nothing to check against. I recovered
them myself instead: `imprint pin-campaign` on each of the twelve campaign files reports **no drift
between any `campaign.json` and its pinned terms**. The twelve ids are

    full        affc79c4288cc5b7    full-confirm        d04a4cb6040cadbd
    t3375       34162c0f008d488f    t3375-confirm       61378e3f66a7e00e
    t337        b2428f22b731e750    t337-confirm        5bf6d8e5479f4fe4
    t337b       21830a6cf823abda    t337b-confirm       9c4fd86a5558d793
    fullat400   9ef99e6b5c33185e    fullat400-confirm   f6b33d00043172ca
    fullat1400  d2282c64d4e334d4    fullat1400-confirm  47f079b3f1938300

**I checked the brief against the pins on every term the pins carry — schedule, floor, corpus,
seeds, statistic, test-record policy — and they agree.** Schedules 8,000 / 1,400 / 400 / 1,400 /
400 / 400, floors as tabulated above, seeds 5 / 8 / 60 / 60 / 60 / 8, `paired_t` only,
`eval_test_records` 0 in every search campaign and 12,500 in every `-confirm`. **No contradiction,
so no stop.**

One term does disagree with the brief, and it is permissive rather than contradictory, so I
proceeded and record it here. **Every campaign pins `budget_gpu_hours: 0.0` and
`hours_per_run: 0.0`, while the brief budgets "about 10 GPU-hours of search".** The `BUDGET`
refusal computes `hours = n_runs × hours_per_run = 0.0` against `remaining = 0.0`, and `0.0 > 0.0`
is false, so nothing is refused and the round can run. The cost is that the ledger will report
**zero GPU-hours for 402 runs**, against `COMMON.md`'s RULE that "budget accounting rates are part
of the terms — whenever a schedule changes, check that `hours_per_run` still matches a real run, or
the ledger reports hours that do not exist". Six rungs have six different real rates, so one
`hours_per_run` could not be right for all of them anyway; `hours_by_site` is the field shaped for
that and it is `{}`. Flagged for the operator; not blocking.

### The budget itself is 1.6x the brief's estimate, and the reason is worth keeping

The brief says ~10 GPU-hours of search, from "a 337-record run takes about a minute". Measured from
`elapsed_s` in the floor runs' own logs, at **the grid each rung is actually pinned to** (41
milestones everywhere):

| rung | runs | s/run | GPU-h | brief's assumption |
|---|---|---|---|---|
| `t337` | 120 | 135 | 4.5 | ~1 min → 2.0 |
| `t337b` | 120 | 135 | 4.5 | ~1 min → 2.0 |
| `fullat400` | 120 | 102 | 3.4 | ~1 min → 2.0 |
| `t3375` | 16 | 196 | 0.87 | ~3 min → 0.8 |
| `fullat1400` | 16 | 204 | 0.91 | ~3 min → 0.8 |
| `full` | 10 | 557 | 1.55 | ~16 min → 2.7 |
| **total** | **402** | | **15.7** | **~10** |

The brief's one-minute figure is the **coarse-grid** `t337` run: 49.7 s at 9 milestones. At the
pinned `eval_interval=10` the same run takes 135 s, because solving for the per-eval cost across
`t337`'s two grids gives **2.26 s per evaluation and 29 s of everything else** — so 41 evaluations
over the 3,750-record validation set cost 93 s and **evaluation is 69% of a 337-record run**. The
validation set does not shrink when the training set does. `t337b`'s 15 fine-grid runs confirm it
directly at 136 s. This is a real correction to the round's cost, not an overrun: 15.7 GPU-hours on
one card, which I am proceeding with because the pins permit it and the seed counts are pinned for
a measured reason I must not undercut.

---

## Stage 0 — the operator's ideas

No `IDEAS.md` in this campaign. The brief's two gate findings function as the ideas and both are
adopted in full: the matched-schedule controls, and the fixed-step read as the primary comparison.
Verdict lines for both are in the pre-registration below.

## Stage 1 — the closest prior work, and what it leaves open

* **Round 6, DNA language modelling** — the confirmed result this round's coordinate *is*. One
  fixed rotary plane at period 3 on `dna_coding`, **−0.00247 at t −13.6** against a position-only
  baseline at five paired seeds, floor 0.00059; re-read off disk 2026-10-30, where the same
  quantity through four other routes (embed −0.00002, q-sum −0.00016, qk-sum +0.00005, v-sum
  +0.00017) is flat. **Leaves open:** it was measured at one data size, which is this round.
* **`dna-period-curve`, 2026-10-30** — the sharpest and most cautionary neighbour. At a measured
  6,000-step schedule it reproduces round 6 at step 2,500 (`p3` −0.00244) and then shows that
  **`p3_5`'s entire advantage is transient**: it loses +0.00176 between step 2,500 and 6,000,
  paired sd 0.00030, t +10.0. `p3`'s own magnitude is **not resolved** — it loses +0.00072 in all
  three seeds against an MDE of 0.00084 and its interval still contains −0.00247. **Leaves open,
  and it is a warning aimed straight at this round:** the period-3 effect's *size* is a function of
  where it is read, so a ladder whose rungs are read at different steps measures the read point.
* **`scale-sweep-chorale`** — built, gated, demoted. Raising capacity at fixed data makes a model
  more over-parameterised, so the confound's own mechanism predicts the gain holds or grows either
  way and the test discriminates nothing. Measured anyway: 27x the parameters moved the chorale
  loss 0.015 nats (not resolved, se 0.00987) while the coordinate moved it 0.041 (resolved, t
  −12.8). **Leaves open:** everything about *data*, which is why this round varies data.
* **`RESULTS.md`, "One model size, twelve rounds"** — the model size has never been varied, so the
  confound cannot be touched by re-reading anything on disk. New compute was required.

**Nothing on disk answers this round's question.** `tools/already_run.py` on all eight distinct
arm specs reports *"no arm on disk shares this frame AND allocation — genuinely new"* for every
one. And checking the brief's motivation against its hypothesis, per the RULE that killed a round
this week: the brief quotes round 6's −0.00247 as *context* at full data and proposes to measure
how that number changes with data, which is not on disk at any size but the one.

## Stage 2 — the same mechanism in another field, and it is not a speculation there

Searched the local arXiv copy by meaning for the mechanism in plain English rather than by our
vocabulary. **The confound this round tests is the default expectation in computer vision**, where
it has a name — *inductive bias and data efficiency* — and a decade of demonstrations. ConViT
(`arXiv:2103.10697`, cs.CV) states it in one sentence: convolutions' *"hard inductive biases enable
sample-efficient learning, but come at the cost of a potentially lower performance ceiling"*, and
the whole ViT-on-small-data literature (`2210.05958`, `2305.08551`, `2401.12511`, `2509.22719`)
exists because a structural prior's advantage over a generic attention model is largest when data
is scarce and shrinks as data grows. Knowledge-distillation work puts it in the same terms —
*"having the right inductive biases can be crucial where data or computing resources are a limiting
factor"* (`2006.00555`, cs.LG).

**Why this matters for how the round is read, and it cuts against the project's interest.** A fixed
period-3 rotary plane *is* a hard structural prior and `base` *is* the generic model. In the field
that has studied this shape most, the strong form is the expected outcome, not the surprising one.
So a **flat** result here is the informative surprise and needs the tighter intervals, which the
60-seed small rungs are sized to give. Added to the store for later agents: `papers add 2103.10697`
and `papers add 2006.00555` (keyword-searchable now; I did not run `papers encode-now` because it
wants a card and this round owns one).

No prior work found on *varying corpus size to audit a coordinate's effect size* — the search turns
up data-scaling laws for loss, and inductive-bias-vs-data for architectures, but not a
subsample ladder used as a confound control on a positional coordinate. That is this round's
contribution and it is a method contribution.

## Stage 3 — what the model needs and cannot get, and the levers

**What it needs.** These are protein-coding DNA records with no annotated reading frame. Nucleotide
identity alone does not expose that the sequence is organised in triplets; a model can only infer
codon phase from statistical regularities at lag 3, which costs capacity and data to learn. What a
period-3 rotary plane hands it for free is *relative* phase: `cos(2π(i−j)/3)` makes "same codon
position" a first-class feature of every query-key pair at every layer from the first forward pass.
It is relative and nothing else — these records have no known frame, so there is no absolute phase
to carry — which is exactly the payload the route rule says a rotation can carry and a table
cannot, and round 6's five-route comparison is that prediction confirmed.

**Why this round does not audit the levers.** Enumerating routes is the right move for a round
asking *how* to carry a quantity. This round asks a question about **data**, and its validity
depends on holding the coordinate and the route **byte-identical** across six rungs. Trying a
second route here would add a second difference to every comparison and destroy the round. The
route question is answered on disk already (round 6: rotary −0.00247, the other four flat) and the
period question is `dna-period-curve`'s. **Recorded as a deliberate non-divergence, not an
oversight** — the stage 4 "ten to twenty candidates" generator does not apply to a round whose
treatment is pinned by design, and the one moonshot a round owes is owed by a search round.

## Stage 4/5 — the six families, and why there are exactly six

One family per rung, because **a family may not mix corpora or schedules** (`SCHEDULE_MISMATCH`,
and `check_arm` refuses an arm whose schedule differs from its campaign's). Each rung has both its
own pack and its own schedule, so six rungs is six families in six campaigns — which is why the
cross-rung comparison carries no q-value and is a shape rather than a test.

Each family is two arms differing in exactly one thing:

* `base` — `seq` on 16 fixed geometric rotary planes, base 10000, `learned=False`: the position
  encoding a standard transformer has.
* `codon_rot` — the same, **plus one** fixed rotary plane at period 3.

**No shuffled twin, and this is the citation the brief asked me to make from my own accept report
rather than from round 6.** All six acceptances report `imprinter_params: 0` for *both* arms, with
`rotated_planes` 16 → 17 and `idle_planes` 32 → 31. There are zero trainable parameters on either
side, so there is no capacity to match and a "capacity control" would be incoherent; a shuffled
rotary plane is a *damaged* baseline, not a neutral one (`RULES.md`, site=rotary). **The baseline at
each rung is the control**, and the identical evaluation split verified above is what makes the
comparison a data comparison.

All six were proposed **before any run started**, so all six predicates are in the ledger ahead of
every number:

| family | rung | id | seeds | runs | floor | MDE at entry |
|---|---|---|---|---|---|---|
| 1 | `full` | `709e5522decd` | 5 | 10 | 0.00052 | 0.00065 |
| 2 | `t3375` | `645334b94e3a` | 8 | 16 | 0.00061 | 0.00051 |
| 3 | `t337` | `e683525746c7` | 60 | 120 | 0.00317 | 0.00082 |
| 4 | `t337b` | `b3b4b1f3e7df` | 60 | 120 | 0.00317 | 0.00082 |
| 5 | `fullat400` | `9ef9468938cb` | 60 | 120 | 0.00048 | 0.00012 |
| 6 | `fullat1400` | `f8fec17443d5` | 8 | 16 | 0.00047 | 0.00039 |

Every one accepted with **no warnings**. Per-family predicate, identical in form:
`mean('codon_rot vs base') < 0 and q('codon_rot vs base') < 0.05`, on `val_nats_tok` at
`at="best_val"` — the reading rule each rung's floor was measured under.

**Run order** (my decision; the brief did not pin one): `full` → `t3375` → `fullat1400` → `t337` →
`fullat400` → `t337b`. This completes the cheap matched pair and the ladder's top first (~4.9 h),
then the expensive 60-seed matched pair (~7.9 h) which is the round's primary test, and leaves the
second draw — a robustness leg, not part of the primary answer — last at 4.5 h. Whatever time runs
out, the most decisive result is already in hand.

---

## PRE-REGISTRATION — written before any result was read

Locked here with all six families already in the ledger and no run finished. The within-rung tests
are the six predicates above. The cross-rung readings below are **not** hypothesis tests: the
comparison is across campaigns, so it carries no q-value and is several tests and a shape.

**The quantity:** paired `codon_rot − base` in validation nats/token, per rung.

**The prediction, quoted before measuring against it.** Across domains the project sees roughly a
20x spread in effect over a 147x spread in corpus size — an exponent near 0.6, which over 100x of
data predicts about **16x**, i.e. an effect near **−0.027 nats** at `t337` against `full`'s
≈ −0.002. That is the strong form.

**The two readings, and which one counts.**

1. **PRIMARY — the fixed-step matched pairs.** `t337` vs `fullat400` read at **step 180**, and
   `t3375` vs `fullat1400` read at **step 700**. Both legs of each pair share the schedule *and*
   the read point, so neither the schedule nor the read phase can produce a difference. Computed
   from the same runs with `stats.paired.read_arm(run_dirs, metric="val_nats_tok", at_step=S)`
   followed by `at="final"` and `paired_t`, because `Contrast` has no `at_step` field and the
   harness cannot express it. Pre-registered floors: `fullat400` 0.00244, `t337` 0.00288, `t337b`
   **0.00564**, `fullat1400` 0.00077, `t3375` 0.00163 — `t337b` is the weakest leg at a fixed step
   and will be reported, not dropped. I verified my arms have a milestone at exactly step 180
   (`eval_interval` 10) and step 700 (`eval_interval` 35).
2. **SECONDARY — the best-milestone ladder.** What the harness scores. This is the thing being
   *explained*, not the test: the rungs' best milestones fall at steps 170–210, 580–754 and
   4,995–6,327, and at full data the effect swings **1.8x with the read point alone** (−0.00136 at
   step 500, −0.00244 at 2,500, −0.00172 at 6,000), so growth can appear in the ladder with zero
   data effect.

**The outcome table, verbatim from the brief, fixed before looking:**

| result | reading |
|---|---|
| `t337` effect ≥10x `full`'s, **and** the matched pairs show it too | **the strong form holds.** The `RESULTS.md` domain ordering is a data-starvation result and every cross-domain effect-size comparison needs restating. The project's largest retraction |
| effect ~2x with the matched pairs agreeing | data contributes a minor part. The ordering mostly stands; quote effects with a corpus-size caveat rather than withdrawing them |
| flat within intervals across 100x of data | **the STRONG form is falsified on this corpus.** Not "the confound is dead" — the weak form, that chorales' 4% is inflated by having 229 records, is untouched by any DNA outcome and needs its own round |
| growth in the ladder, **absent** in the matched pairs | **a read-regime effect.** The ladder's apparent growth is where each rung is read, not how much data it has |
| growth in the matched pairs at **best milestone** but not at the **fixed step** | **a read-PHASE effect.** The pair shares a schedule but was read at 7.5e-4 on one side and 8e-5 on the other. The fixed-step reading is the one that counts |
| the effect **shrinks** as data shrinks | the informative surprise. `MEASURED.md`'s "worth nothing early and everything late" runs in REVERSE on this corpus, so the schedule mechanism predicts growth at the small rungs; shrinkage would mean the data effect is real and opposes it |
| `t337` unresolved | say so and stop. **Do not read an unresolved rung as flat** |

**Also pre-registered:** if `t337` and `t337b` disagree by more than their floors, the draw matters
more than the data and the round says so.

**Every MDE below is recomputed from its own contrast's paired spread.** The floors in the table
above are entry thresholds only — on this corpus a five-seed floor came in 2.3x too low once 25
runs existed, so a harness MDE derived from the pinned floor is not the MDE of the contrast.

**Verification applied to every run before its number is used:** final `step` in `train.jsonl`
equal to the rung's `max_iters`; any run short of its peers dropped with the count stated; log
modification time and the process table consulted before calling anything dead.

---

## Results

*(filled in per family as each completes; nothing read before its family was complete)*

### Family 1 — `full`, 33,750 records at 8,000 steps (`709e5522decd`)

The ladder's TOP anchor: the number every smaller rung is measured against. Ran 08:24–09:48 UTC
2026-10-30, 10 runs, **all ten at step 8,000** — none short, none dropped.

    codon_rot - base   =  -0.00158    paired sd 0.00056   se 0.00025
                          t -6.26     p 0.0033   q 0.0033   won 5/5
                          ci95 [-0.00228, -0.00088]
                          OWN MDE 0.00070  (harness MDE 0.00065, from the pinned floor)
                          baseline 1.28545

**Predicate TRUE** (`mean < 0 and q < 0.05`). **Resolved**: |−0.00158| is 2.3x its own MDE.

**What this family could and could not have detected.** Recomputed from its own paired spread
rather than from the floor: at 5 seeds it resolves **0.00070** and cannot resolve anything smaller.
So it can see this effect (2.3x the MDE) but it could **not** have distinguished −0.00158 from
round 6's published −0.00247 — the two differ by 0.00089, only 1.3x the MDE, and a 5-seed interval
is too wide to separate them. It could not have resolved a halving of the effect either. It is
sized to anchor the ladder, not to re-measure round 6.

**It is nonetheless smaller than round 6's −0.00247, and that was predicted.** The interval
[−0.00228, −0.00088] **excludes** −0.00247. This is not a contradiction of round 6 and it is not
news: `dna-period-curve` established on 2026-10-30 that this effect decays with the read point
(−0.00244 at step 2,500, −0.00172 at step 6,000 at full data), and this family's best milestones
fall at **4,800–5,600 (`base`) and 5,600–6,200 (`codon_rot`)**, right where that curve predicts
≈ −0.0017. Measured −0.00158. **The read-point sensitivity this round was built around is
reproduced here as a precondition, in the round's own runs.**

Two flags, both expected and neither informative: `still_moving` is true, which `MEASURED.md` says
is **true by construction** at any schedule sized to bracket its own optimum; the check that binds
is whether the baseline's best milestone is its last, and it is not (4,800–5,600 of 8,000).
`selected_late` likewise. The arms' best milestones differ systematically — `codon_rot` peaks ~600
steps later than `base` in every seed — which is itself consistent with a plane that accelerates
learning rather than improving the converged model.

**Pre-registered consequence.** The strong form needs `t337` at ≥10x this, i.e. **≤ −0.0158**, and
the exponent-0.6 prediction is **−0.027**. A two-fold reading needs ≈ −0.0032. `t337`'s own MDE
will be ≈ 0.0008, so both are comfortably resolvable there and the round's decisive rung is not
resolution-limited.

**Process note against my own conduct.** The harness's completion notification did not reach me and
**card 5 sat idle for about 39 minutes** after this family finished at 09:48 UTC before the operator
asked about it. The runs and the numbers are unaffected. The lesson is that "the notification is the
wait" has a failure mode — a notification that never arrives is indistinguishable from a family
still running — and the cheap guard is a single bounded re-wait when the elapsed time passes the
family's own projected duration, which was 1.55 h here against 1.4 h actual. **It then happened a
second time** on family 2, caught at eleven minutes by the operator applying this guard, so it is a
pattern in the harness's notification path and not a one-off.

### Family 2 — `t3375`, 3,375 records at 1,400 steps (`645334b94e3a`)

The ladder's MIDDLE rung: 10x less data than `full`. Ran 10:29–11:21 UTC, 16 runs, **all sixteen at
step 1,400** — none short, none dropped.

**Best milestone** (the harness's reading, `at="best_val"`):

    codon_rot - base   =  -0.00147    paired sd 0.00079   se 0.00028
                          t -5.28     p 0.0011   q 0.0011   won 8/8
                          ci95 [-0.00213, -0.00081]
                          OWN MDE 0.00066  (harness MDE 0.00051, from the pinned floor)
                          baseline 1.30282
                          best milestones: base 525-770 (median 630), codon_rot 490-700 (median 647)

**Fixed step 700** (pre-registered as this pair's primary leg; every run carries a milestone at
exactly 700, verified by the reader, so this is not a comparison of read points):

    codon_rot - base   =  -0.00140    paired sd 0.00109   se 0.00039
                          t -3.63     p 0.0084   won 7/8
                          ci95 [-0.00231, -0.00049]
                          OWN MDE 0.00091

**Predicate TRUE.** Resolved at both readings — 2.2x its own MDE at best milestone, 1.5x at the
fixed step. **The two readings agree** (−0.00147 vs −0.00140), so for this rung read phase is not
doing the work; the fixed-step leg is noisier (sd 0.00109 against 0.00079) because a single
milestone gets no minimum-over-milestones smoothing, which is the expected direction.

**What this family could and could not have detected.** At 8 seeds it resolves **0.00066** at best
milestone and **0.00091** at the fixed step. It could therefore see this effect, and could have seen
any growth of 1.5x or more over `full`. It could **not** have resolved a 30% change in the effect,
and it could not have separated −0.00147 from `full`'s −0.00158 — nor does it need to, because the
round's question is about multiples, not percentages.

**The harness MDE was 1.3x optimistic here** (0.00051 against the contrast's own 0.00066), because
it is derived from the pinned floor of 0.00061 while this contrast's actual paired spread is
0.00079. Second instance in two families; the brief's instruction to recompute per contrast is
doing real work.

### First reading of the ladder, after two rungs

| rung | records | schedule | effect | ci95 | own MDE |
|---|---|---|---|---|---|
| `full` | 33,750 | 8,000 | −0.00158 | [−0.00228, −0.00088] | 0.00070 |
| `t3375` | 3,375 | 1,400 | −0.00147 | [−0.00213, −0.00081] | 0.00066 |

**10x less data moves the effect by 0.00011 nats — a 7% change, against intervals of about
±0.0007.** The two are indistinguishable.

**The strong form predicted 4x growth here and did not get it.** The data-starvation exponent of
0.6 over a 10x data reduction predicts 10^0.6 ≈ 4x, i.e. an effect near **−0.0063**. The measured
−0.00147 excludes that by a wide margin — the far end of its interval is −0.00213, still a factor of
3 short. **This rung alone puts the strong form in serious trouble.**

Two cautions against over-reading it. This is the middle rung, not the 100x one; `t337` is where the
prediction is boldest (−0.027) and it has not run. And the ladder is the thing being *explained* —
until `fullat1400` lands, even the 7% is not attributable to data rather than to the schedule
dropping from 8,000 steps to 1,400.
