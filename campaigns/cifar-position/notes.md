# cifar-position — round notes

Researcher's log for the round `cifar-position`, this project's first image round. Written as the
round ran. Card 6 only; the dna-subsample researcher held card 5 throughout.

**Pins checked before anything else.** `terms_id` of
`/mnt/ai/imprinter/runs/cifar-position/campaign.pin` is `c60cac10517184e2` and of
`cifar-position-confirm/campaign.pin` is `a12657b45ca78870`. Both match the brief verbatim. No
disagreement between the brief and the pinned terms, so nothing to block on.

---

## Stage 0 — the operator's ideas

There is no `IDEAS.md` in this campaign, so there are no ideas to give verdict lines to. What the
campaign does carry instead is `TRANSFER-NOT-WORTH-BUILDING.md`, which is an operator ruling rather
than an idea: the resolution-transfer follow-on is **not to be built**, and the reasons are
verified below in Stage 3. I accept it and add one small confirmation of my own.

---

## Stage 1 — what has been done on this exact problem

**The paper this round cites, and what it actually claims.** RoPE-ViT (Heo et al., ECCV 2024,
arXiv 2403.13298, stored locally, 59,434 chars). Tables A.3–A.5 report ViT-S at a changed *test*
resolution: at 224 px absolute position scores 80.4 and 2-D rotary 80.9; at 96 px, 35.4 against
55.9. Twenty points, attributed to the rotation.

**This round does not challenge that claim and must not be reported as if it did.** Two independent
reasons, both established before any run:

1. RoPE-ViT's quantity is a **classification accuracy**, dominated by global layout. A per-pixel
   next-token loss is blind to exactly that, so no outcome here reproduces or refutes 35.4-vs-55.9
   at any seed count. (`TRANSFER-NOT-WORTH-BUILDING.md`, which I verified.)
2. The resolution shift is **not in this round at all** — there is no 16×16 pack, and
   `seq` is in every arm, so a transfer round would first need `seq` dropped from every arm.

**`none` versus `base` is NOT ViT's Table 8, and the distinction is the whole of deliverable 1.**
ViT is a bidirectional encoder: removing its position embedding makes the model
**permutation-invariant over patches**, so its 0.614-against-0.642 gap is the cost of having no
position information whatsoever. This harness trains a **causal** LM, where position is recoverable
from the attention mask. The NoPE literature says so directly, and all three references the brief
cites are real and in the local index:

* arXiv 2203.16634 — *Transformer Language Models without Positional Encodings Still Learn
  Positional Information*. Causal LMs with no explicit encoding still learn position.
* arXiv 2305.13571 — NoPE's length-generalisation behaviour.
* arXiv 2501.00073 — *Position Information Emerges in Causal Transformers Without Positional
  Encodings via Similarity of Nearby Embeddings*. A mechanism for how it emerges.

Two further papers found in the search that bear directly on the arms here and were not in the
brief:

* **arXiv 2606.06160, *Where does Absolute Position come from in decoder-only Transformers?*** —
  RoPE-trained decoders distinguish *absolute* position in their attention patterns although RoPE's
  inner product encodes only relative offsets. This matters for deliverable 2: it is a published
  reason to expect a rotary delivery to recover some of what a lookup table gives, which is one
  mechanism by which `abs_grid` and `rot_axial` could come out equal. Added to the local store.
* **arXiv 2505.13137, *Learning to Adapt to Position Bias in Vision Transformer Classifiers*** —
  how discriminative absolute position is depends on the dataset.

**What is open.** I found no prior work measuring NoPE against an explicit encoding on an
**autoregressive pixel** model in nats/token. The NoPE results are all language; the pixel-LM
literature (PixelCNN and successors, 1612.08185, 1903.04933, 2503.10696) supplies position by
construction and does not ablate it. So deliverable 1 is, as far as the local index reaches, an
unreported measurement — with the caveat that the index is arXiv-only.

---

## Stage 2 — the same mechanism in another field

The mechanism to translate: **a periodic code for a spatial coordinate, and how many distinct
periods it needs.** `rot_axial` delivers row as *one* cosine of Δrow at period 32.

**Ranging and phase unwrapping (stat.AP / cs.IT), arXiv 1508.04126.** Estimating a distance from
the phase of a single sinusoid "is only capable of unambiguous range estimation within one
wavelength"; practical systems use a **basis of several frequencies** and unwrap. That is the same
statement as RoPE's geometric spectrum, arrived at in a field that does not cite the position-encoding
literature at all. It is also the cleanest available statement of why one plane per axis is weak: a
single period cannot both localise sharply and cover the range.

**Grid cells (q-bio.NC / cs.NE), arXiv 2405.16865 and 2406.10322's GridPE line (2406.07049).**
Biological 2-D position codes are explicitly *multi-scale* periodic — several spatial frequencies,
because one cannot disambiguate. GridPE builds a position embedding on that argument for arbitrary
dimensions.

**And the paper's own literature.** arXiv 2606.12146 (*nD-RoPE*) and 2608.29715
(*Higher-Dimensional RoPE*) both treat axis-split rotary as the baseline to improve on and
concentrate on how frequencies are allocated across axes; nD-RoPE reports visible **axis-aligned
artefacts** for axis-wise embedding. arXiv 2610.13992 shows row and column are separately encoded
and independently removable in RoPE-ViTs, which is why row and column are two coordinates here and
not one. `papers add` run for 2606.06160 and 2606.12146 so the next agent has them.

---

## Stage 3 — what the model needs, and the levers

**One paragraph on the information.** The model sees 1,024 tokens of one CIFAR image in raster
order, 16 grey levels. To predict pixel *(r, c)* the two most predictive neighbours are the pixel
to its left (token *i−1*) and the pixel directly above (token *i−32*). The left neighbour is
available from recency alone. **"Directly above" is the thing a bare causal model has to work for**:
it is a fixed lag of 32 in the token stream, so the information is not missing — it is latent in the
index, and a position coordinate's job here is to make the lag-32 relation *cheap to express*,
not to supply something absent. `COMMON.md` is explicit that where the answer is "something it can
already infer from position", the expected payoff from any route is nothing; the interesting case
here is the reverse direction — what it costs to take the index away (`none`).

**The levers, including the ones not run.** `rotary` (relative, continuous, zero parameters),
`embed` (absolute, one row per value, 384 parameters per row), `logit_bias` (pairwise, layer-shared,
content-independent), `qk_sum` (pairwise and content-dependent), `value_sum`, `qk_scale`,
`residual_gate`. **The route this task most obviously wants and that is not in the family: a rotary
plane at period 32 is a cheap statement of "same column", and a `logit_bias` keyed on
Δseq = −32 would state "the pixel above" directly and is expressible** (the bias is a difference,
so `form="rel"` applies — at the cost of the slow kernel). It is not in family 1 because family 1
is the pre-registered ladder; it is the first thing I would add with more budget, recorded here as
the generated-and-not-run option rather than left unenumerated.

**Routes the harness does not have, that this task wants.** A *2-D* convolutional or
neighbourhood-restricted attention mask. The information "the pixel above" is a mask, not a
coordinate, and no site in this harness writes the mask. Naming it rather than squeezing it into a
coordinate.

**Verifying the operator's transfer ruling, since it is the premise for what this round may claim.**
`cells_torch` ends `z = z.long().clamp(0, bins - 1)` (`imprinter/sites/binning.py:37`), so a 32-row
table evaluated on a 16×16 grid is well defined — it reads the rows learned for the top half of the
image. Off-grid absolute position in this harness is **misaligned, not undefined**, so the
"challenge arm" the round was originally built around isolates nothing. Confirmed.

**And I confirmed the `abs_norm` collapse myself rather than taking the brief's word.** Read
straight out of the pack: `row` ∈ {0…31} with `bins=32, lo=0, hi=32` gives bin = row; `rown` =
row·8 ∈ {0, 8, …, 248} with `bins=32, lo=0, hi=256` gives
`floor(row·8/256·32) = row`. **Identical for all 32 rows, verified over 4,096 tokens of the real
pack.** A contrast between `abs_grid` and `abs_norm` here would measure kernel non-determinism.
`abs_norm`'s spec is kept and validates clean; it is in no family.

---

## Stage 4 — candidates generated, and what was screened

The ladder in family 1 is fixed by the brief, so this is the generated set around it, for the
record and for whoever runs the next family. Ranked by expected value per GPU-hour.

1. **`none` — remove the position coordinate entirely.** Run. The cheapest large result available.
2. **`base` — token index on 16 geometric rotary planes.** Run. The baseline the floor was measured on.
3. **`abs_grid` — row and col as two learned 32-row tables.** Run. The paper's APE analogue.
4. **`rot_axial` — row and col as one period-32 rotary plane each.** Run. The paper's RoPE-Axial analogue, under-provisioned (below).
5. **`rot_axial_wide` — row and col on several geometric planes each**, which is what the paper
   actually does. **Not run, and this is the round's biggest known gap** (see the caveat below).
6. **A `logit_bias` at Δseq = −32** — "the pixel above" stated directly as a pairwise term. Not run; costs the slow kernel.
7. **`qk_sum` on row and col** — lets the query decide how much it cares about which row it is in. Not run.
8. **Row only, and column only** — a drop test on `abs_grid`, which would attribute the 2-D effect to one axis. Not run; cheap and the natural follow-up.
9. **A shuffled twin of `abs_grid`'s two tables** (`shuffled_field`) — the capacity control. **Run, as family 2**, after the operator overruled my ranking of it; see "no capacity control" below for why it is not needed for three of the four arms and *is* required for `abs_grid`.
10. **`abs_norm`** — excluded by arithmetic, above. Not a candidate at this grid size.
11. **A longer schedule (12,000 steps)** — already probed by the operator: buys 0.0222 nats of 1.71 for 3x the card time. Rejected on budget, and the reason every number here is a lower bound.
12. **A 16×16 evaluation pack** — ruled out by the operator before the round opened, verified above. Not a candidate.

**No `imprint lookup` was run.** `COMMON.md` is explicit that a lookup score is neither necessary
nor sufficient and is for ordering cheap screens; the ladder's order was fixed by the brief, so
there was nothing for it to order.

---

## Pre-registered before reading any result

Everything in this section was written **before** family 1 returned.

### `rot_axial` is under-provisioned against the paper, and by a factor I can now put a number on

**Say this before reading its result, because it is the first explanation for any loss.**
`rot_axial` gets **one** period-32 plane per axis. One plane is a single cosine of Δrow: it cannot
sharply express "directly above", for the reason the phase-unwrapping literature gives — a single
frequency localises to within one wavelength and no better.

RoPE-ViT's own text says what it uses: *"the number of frequencies is halved to cover both (x, y)
dimensions with d_head"*. This model has `n_embd=384`, `n_head=4`, so `head_dim=96` and **48 rotary
plane pairs**; the paper's RoPE-Axial would therefore give **about 24 planes per axis with a
geometric spectrum**. `rot_axial` has **one, at a single period**. (The brief said "roughly
head_dim/2 per axis"; read against the paper's sentence that is head_dim/4 per axis — 24 here, not
48. Either way the gap is about twenty-fourfold.)

**So if `rot_axial` loses to `abs_grid`, the first explanation is the plane budget, and this round
has NOT shown a published near-tie failing to reproduce.** It would have shown that a one-plane
axial rotary is not enough, which is a statement about this arm and not about the paper.

### The reading rule, and why every number is a lower bound

Read at the **final step** (`at="final"`, `val_nats_tok`, `split="val"`). Two operator probes put
the best validation milestone one grid step from the last at both 4,000 and 12,000 steps, so this is
a **descending** corpus and `RULES.md` says read a descending trace at its final step.

4,000 steps is a **budget** choice, not convergence: the loss still drops **0.0084 over the last
1,000 steps, about 7.6 seed-sd**, where at 12,000 it drops 0.00065 and has essentially converged.
**Every number in this round is a schedule-conditional lower bound at 4,000 steps.** For
`none` in particular this matters in a specific direction: the NoPE literature's finding is that
NoPE converges *more slowly*, so a gap read before convergence is biased **against** `none` and the
headline is an upper bound on the final-model cost of removing position, read as a
convergence-speed result.

### The sign convention, which runs the other way here

**`none` is the only LOW arm in this project's history.** Its contrast is written `a=none, b=base`
with predicate `mean > 0`, because `none` is *worse*. Every other family in this project is phrased
for an arm that improves on its baseline and copying that convention would invert the verdict.

### The predicate, verbatim

    mean('none vs base') > 0 and q('none vs base') < 0.05
      and mean('rot_axial vs abs_grid') > -0.00193
      and mean('rot_axial vs abs_grid') < 0.00193

The equivalence band ±0.00193 is the **pinned** floor's MDE at five seeds, fixed before the run
because a band taken from the family's own spread would be circular. The floor rests on five seeds,
whose sd has a 95% interval of [0.6x, 2.9x] — it could be as high as 0.0045 — so **the recomputed
per-contrast MDE, not the pin, is what protects an "equal" reading**, and it is reported beside
every number below.

### No capacity control, and why that is right for three arms and not the fourth

Read from **built models**, not from the brief or the accept report:

| arm | total trainable | imprinter params | rotated planes |
|---|---|---|---|
| `none` | 14,168,832 | 0 | 0 of 48 |
| `base` | 14,168,832 | 0 | 16 of 48 |
| `abs_grid` | **14,193,408** | **24,576** | 16 of 48 |
| `rot_axial` | 14,168,832 | 0 | 18 of 48 |

`abs_grid` carries **two** tables of 32 rows — 2 × 32 × 384 = 24,576 parameters, 0.17% of the
model. Count confirmed from `model.imprint.report()` on a built model, as the brief required; the
brief's claim of two tables is right.

`none`, `base` and `rot_axial` have **zero** trainable imprinter parameters: the rotary planes are
`learned=False` and the `step` tensor is a Parameter with `requires_grad=False`
(`imprinter/sites/rotary.py:122`). There is no capacity in a fixed plane to match or to empty, and
round 6's five rotary "shuffled" nulls were *damaged baselines* rather than capacity controls. So no
shuffled twin is run for those three.

**`abs_grid` is the one arm that would need one**, and it is not in family 1. That is a real
limitation: `abs_grid − base` cannot distinguish the row/column information from 24,576 parameters
of cheap capacity, and on chorales a matched-width empty table was a resolved *cost* while on
protein it was a large one, so the sign is not predictable. It does **not** affect the round's two
deliverables — `none − base` has no capacity difference in it at all, and `rot_axial − abs_grid` is
arm-against-arm — but any statement of the form "2-D position is worth X" from `abs_grid − base`
carries that confound. **This was corrected inside the round rather than left as a limitation: the
control is family 2 below**, a `shuffled_field` twin of the two tables, which needed no new code.
I had ranked it below two other claims on the card and the operator overruled that, correctly —
without it the contrast is not blunt, it is uninterpretable.

---

## Family 1 — the whole ladder at five seeds

`imprint propose` accepted as family **`9857913d1180`**: 20 new runs, 0 reused, 1.6 estimated
GPU-hours. Four arms, seeds 0–4, four declared contrasts, Benjamini–Hochberg corrected within the
family.

**Checks run before launching, because six guards failed on this box the day before:**

* **`imprint validate` on all five specs** (the four arms and the excluded `abs_norm`): exit 0, no
  findings, arm ids `2a2562f3a652d311` (`none`), `98641fc2578933b8` (`base`),
  `f6331d232af9fade` (`abs_grid`), `1a5b7fcb42dbef81` (`rot_axial`), `ee0370a7b76f4bae`
  (`abs_norm`). `check_arm` compares corpus, geometry and schedule only and never calls
  `validate()`, so "passes `check_arm`" is the weaker claim; these pass the stronger one.
* **`tools/already_run.py` on all four arms**: none shares a frame *and* allocation with anything on
  disk. Genuinely new.
* **One card, one job.** Wrote `~/.config/imprinter/machine-cifar-position.toml` with
  `devices = [6]`, `max_concurrent = 1`, `jobs_per_device = 1`,
  `exclude = [0,1,2,3,4,5,7]`, `foreign_process_check = true`, and exported `IMPRINTER_MACHINE` on
  the call that queues — the detached queue inherits the variable from the process that starts it.
  The default machine file allows cards 5 **and** 6, and card 5 was training another researcher's
  job throughout, so the file is the thing standing between this round and a collision. Verified
  once after launch: the only job on card 6 is this family's, and card 5's foreign job is still
  card 5's.
* **Wait discipline.** One blocking `imprint run ... --wait --timeout-h 1.9`, backgrounded, exit
  code captured by redirection and `$?` rather than through a pipe — a pipeline returns its last
  element's status and would discard the harness's 0/1/2. No `imprint status` call was made at any
  point.

**On the per-run timeout, which the brief asked for and which I could not deliver in the form it
asked.** The brief says to wrap every run in a 1,200 s timeout. The job command is **built by the
harness** (`imprinter/agent/api.py:555-563`), so a researcher driving `imprint propose` / `imprint
run` cannot inject a `timeout` wrapper into it. What does the same job is the queue's own
watchdog: `runqueue` kills and requeues any job whose `train.jsonl` has not been written for
`--stall-s`, default **900 s** (`imprinter/queue/runqueue.py:79-88, 129-130`). That is *stricter*
than a 1,200 s wall clock for the failure the brief describes — a run at 100% CPU and 0% GPU writes
nothing — and it is what the harness actually offers. The one thing it does not catch is a run that
is genuinely slow rather than hung, so **completion is verified from the data instead**: every
run's last step is checked against 4,000 below, and short runs are dropped and counted.

### The measured wall clock is 6 minutes a run, not 4.7 — budget from this figure

`STAGE-MINUS-1.md` and the brief both put a run at **4.7 minutes**, and the 1.9-hour wait budget for
twenty runs was computed from it (20 × 4.7 = 94 min, with headroom to 114). **The family did not
finish inside it:** the first blocking wait returned **exit 2, timed out, with one run still
outstanding**, at nineteen runs complete. Nineteen runs in 114 minutes is **about 6.0 minutes a
run — 28% over the planning figure.**

**Budget future rounds on this corpus from 6 minutes, not 4.7.** The 4.7 came from a single
operator probe; this is nineteen runs on one card at the pinned schedule, which is the better
estimate. The error is not large enough to change any design decision, but it mis-sizes every wait
and every budget estimate in the same direction, and a wait that times out costs a round-trip and
invites exactly the "is it dead or just slow?" confusion the rules warn about. *(Recorded at the
operator's request.)*

### The brief asked for seeds the campaign does not allow

**The brief says "then add seeds where unclear". The pinned terms allow this campaign seeds
`[0, 1, 2, 3, 4]` and family 1 used all five.** So the remedy the brief names for an ambiguous
result is not available inside the pinned campaign — the only other seeds in the round are
`[5, 6, 7, 8, 9]`, which belong to `cifar-position-confirm`, a `single_family` campaign that
accepts one family ever and is for confirmation rather than for topping up a search.

This is a brief contradicting its own campaign. It is **not** a reason to stop: `COMMON.md` says to
block only on a contradiction with the pinned terms over schedule, floor, budget, corpus,
statistics or test-record policy, and this is none of those — it is the brief promising a remedy the
pins withhold. **The consequence for reading this round: if a contrast comes back ambiguous — a
mean smaller than its own MDE — it is reported as unresolvable at five seeds, with the seed cap
named as the reason, and no further runs are bought.** Written down rather than worked around
quietly, at the operator's request; the operator has acknowledged the brief as the error.

### The confirmation stage is declined, deliberately, and this is the reasoning

**No Stage 7 confirmation was run, and the decision is on substance rather than on cost.** The
confirmation standard in this project means fresh seeds *and* the held-out test split, and it exists
to certify that a configuration genuinely improves the model. **What this round delivers is a
convergence-speed finding and a redundancy check between two deliveries of the same
information.** Neither is the kind of claim that standard exists to certify: the first is explicitly
a lower bound at a budget schedule and is *about* the schedule, so confirming it on fresh seeds
would re-measure the same schedule-conditional quantity to no greater authority; the second is an
equivalence, and a confirmation campaign cannot certify a null any better than a search can — it
would move the same MDE problem onto five different seeds.

So the twenty runs a confirmation would cost were spent on neither, and the round closes
`improved=false`. Agreed with the operator, who was not asking for the confirmation either. The
card went instead to a chorale noise floor resting on four seeds with one seed carrying it, which
was the better use.

---

## Family 2 — the capacity control for `abs_grid`

Accepted as family **`3efa12be0c28`**: **5 new runs, 10 reused**, 0.4 estimated GPU-hours.
`abs_grid` and `base` are the *same runs* as family 1 — same arm ids, same five seeds, same
schedule, reused by the harness rather than retrained — which is what the rule "same family, same
seeds, same budget, corrected together" requires of a control. Queueing it also confirmed that all
ten of those runs reached step **4,000** exactly.

**Why it is here at all, and why I had it ranked wrong.** I ranked this below two other claims on
the card and told the operator so; the operator agreed on priority and overruled me on substance,
correctly. `abs_grid` carries **24,576 trainable parameters** (two 32-row tables, 2 × 32 × 384,
0.17% of the model) where every other arm in the round carries **zero**. Without a capacity twin,
`abs_grid − base` does not separate "the row and column information helped" from "24,576 more
parameters helped" — so the contrast is not blunt, it is **uninterpretable**, and the honest choice
without this family would have been to strike it from the write-up rather than report it. Thirty
card-minutes to keep a comparison reportable is good value.

**The control, and what was verified about it before it was proposed.** `abs_grid_shuf`
(`arm_id ce013baa16797ae6`, `imprint validate` exit 0, no findings, `tools/already_run.py` clean
against every other arm on disk) carries the same two 32-row zero-init tables with each field's
values permuted among the record's 1,024 token positions by the built-in `shuffled_field`. Checked
directly on a 32×32 raster record rather than assumed:

* each of the 32 values still appears exactly **32 times** per image — the marginal is preserved
  exactly, which a with-replacement draw would not do;
* both tables take the **same shuffle seed**, so within a record they share one permutation: the
  (row, col) pair at a token is still one of the 1,024 real grid cells, merely the wrong one, and
  **all 1,024 cells are used exactly once**;
* **zero of the 1,024 tokens keeps its true cell**;
* 32 distinct values in each table, so the table stays 32 rows wide and the parameter count is
  matched.

So the one thing destroyed is the **alignment between a token and its cell**, which is exactly what
the real arm delivers — a one-thing-at-a-time control rather than one that also disturbs the
absence pattern or the joint distribution of the two coordinates. Hand-written controls in this
project have twice permuted the absence pattern as well and then claimed more than they could
support; this uses the built-in, which does not.

**Its honest limitation.** The shuffle is drawn **once at extraction and cached**, so all five
training seeds see the *same* permutation. This is one draw of a random key, not five, and a
different draw could come out differently. That is how every shuffled arm in this project is built,
so it is a shared limitation rather than a new one, but it means the control's own spread
understates the uncertainty over *which* permutation was drawn.

**Scored against the arm it controls for, not against the baseline.** `abs_grid vs abs_grid_shuf` is
the contrast that carries the claim, because both arms keep `base`'s 16 geometric `seq` planes and
the shared baseline cancels only in the arm-against-arm reading. A control read against the baseline
instead can **invert its sign** where the arm keeps a real coordinate — protein's shuffled stack
reads −0.27094 against the baseline and **+0.04822** against the arm it controls for, which is the
cost it actually is. `abs_grid_shuf vs base` is declared second, to say what the two emptied tables
are worth on their own; prior rounds do not predict its sign (a small resolved cost on chorales at
eight routes, a large one on protein, null on DNA language modelling).

**Predicate, verbatim:**

    mean('abs_grid vs abs_grid_shuf') < 0 and q('abs_grid vs abs_grid_shuf') < 0.05

**This family bears on neither of the round's two deliverables** — `none − base` has no capacity
difference in it at all, and `rot_axial − abs_grid` is arm-against-arm. It exists so that any
statement of the form "the row and column coordinate is worth X" is reportable.

---

## Results

### Family 1, complete: 20 of 20 runs at step 4,000, none dropped

Blocking wait exit **0**, status `complete`. Every run's last step is **4,000**, confirmed per run
and not inferred from the exit code. Nothing short, nothing dropped.

| arm | mean val nats/token | seed sd | trainable imprinter params |
|---|---|---|---|
| `none` | **1.41982** | 0.00983 | 0 |
| `base` | 1.00167 | 0.00089 | 0 |
| `abs_grid` | **0.98966** | 0.00140 | 24,576 |
| `rot_axial` | 0.99399 | 0.00147 | 0 |

Every contrast below is `a − b`, read at the final step, five paired seeds, BH-corrected within the
family. **"Own MDE" is recomputed from that contrast's own paired differences**; the harness quotes
0.00192 for all four from the pinned floor.

| contrast | mean | paired sd | t | q | own MDE | pinned MDE | mean/own MDE | seeds agreeing |
|---|---|---|---|---|---|---|---|---|
| `none − base` | **+0.41815** | 0.01000 | +93.5 | 3.1e-07 | **0.01241** | 0.00192 | **33.7x** | 5/5 |
| `rot_axial − abs_grid` | **+0.00433** | 0.00100 | +9.7 | 6.3e-04 | **0.00124** | 0.00192 | **3.5x** | 5/5 |
| `abs_grid − base` | −0.01201 | 0.00164 | −16.4 | 1.3e-04 | 0.00203 | 0.00192 | 5.9x | 5/5 |
| `rot_axial − base` | −0.00768 | 0.00110 | −15.6 | 1.3e-04 | 0.00137 | 0.00192 | 5.6x | 5/5 |

**Pre-registered predicate verdict: FALSE.** The first two clauses hold — `none` is worse than
`base` and it resolves — and the equivalence clause fails: +0.00433 is outside ±0.00193.

### Deliverable 1 — NoPE versus 1-D rotary on a causal pixel model

**Removing the position coordinate costs 0.41815 nats/token**, from 1.00167 to 1.41982: 42% worse
in nats, about 52% worse in perplexity. 5/5 seeds, t +93.5, q 3e-07, and **33.7 times** what this
contrast can resolve. It is far larger than the 0.3 the 200-step smoke suggested.

**This is a convergence-speed result and it is NOT ViT's Table 8.** ViT is a bidirectional encoder
where removing position makes the model permutation-invariant over patches; this is a causal LM that
recovers position from the attention mask. What the number says is that an explicit position signal
gets a causal pixel model to a given loss **much faster**, not that position is otherwise
unavailable to it.

**And the trajectory proves the convergence-speed reading rather than merely asserting it.** The
gap by step, from the seed-mean curves:

    step    100      500     1000     2000     3000     4000
    gap  +0.108   +0.424   +0.436   +0.442   +0.433   +0.418

**The gap peaked around step 2,000 at +0.442 and has been falling since.** `none`'s last-third slope
is **−0.0247** nats per 1,000 steps against `base`'s **−0.0085** — it is descending **2.9 times
faster** at the end of the schedule. That is the NoPE slow-start signature closing, exactly as the
NoPE literature describes, measured here rather than argued.

### Deliverable 2 — the two 2-D deliveries are NOT equivalent at 4,000 steps

**`rot_axial` is worse than `abs_grid` by 0.00433 nats**, 3.5x its own MDE, 5/5 seeds, t +9.7,
q 6e-04. So the brief's "most useful outcome" — the two deliveries interchangeable — **did not
happen**, and the round's pre-registered test came out false.

**Three things must be said with that number, and the first was written before I read it.**

**1. The plane budget, not a published near-tie failing to reproduce.** `rot_axial` gets **one**
oscillation per axis. RoPE-ViT's own text: *"the number of frequencies is halved to cover both
(x, y) dimensions with d_head"* — at `head_dim = 96` that is **about 24 planes per axis with a
geometric spectrum**, against this arm's one at a single period. About **twenty-four-fold short**,
and one oscillation cannot sharply express "directly above" (the same result appears in ranging as
phase unwrapping: a single frequency pins a distance only to within one wavelength). **This round
has not tested the paper's configuration and does not bear on its native-resolution near-tie.**

**2. The difference is CLOSING, so the non-equivalence is itself schedule-conditional.** The gap by
step:

    step      0      100      500     1000     2000     3000     4000
    gap  +0.0002  -0.0078  +0.0061  +0.0070  +0.0083  +0.0051  +0.0043

Not monotone: `rot_axial` was **ahead** at step 100, fell behind, peaked at +0.0083 near step 2,000,
and has roughly **halved over the last 2,000 steps**. Its last-third slope is −0.0099 against
`abs_grid`'s −0.0087. Linear extrapolation is not a forecast and slopes decay, but the direction is
unambiguous and measured: **whether these two deliveries are equal at convergence is unresolved by
this round, and the schedule bias runs against the rotary arm.**

**3. The rotary arm starts in a hole and the embedding arm does not — confirmed on this data.** At
step 0, `abs_grid` is **bit-identical to `base` in all five seeds to six decimals** (zero-init
embed), while `rot_axial` differs from step 0 onward. `RULES.md` says a rotary arm therefore has to
climb out of a hole and **a truncated screen is biased against it**. This read is truncated. So two
independent biases — the plane budget and the rotary cold start — both run in the direction of the
result, which is why I will not call it a property of the two deliveries.

**What it does establish.** At this schedule, with one plane per axis, the two deliveries are
**distinguishable**, and the lookup tables win. That is a real, reportable, previously unmeasured
statement about *this* configuration.

### The side of the ladder: does a 2-D coordinate add anything over the 1-D one?

Yes, and both ways of delivering it beat 1-D position alone: `abs_grid − base` = **−0.01201**
(5.9x its own MDE) and `rot_axial − base` = **−0.00768** (5.6x). So row and column carry something
the token index does not give the model cheaply, which is what makes the redundancy check worth
running at all. **`abs_grid − base` carries the capacity confound** until family 2 lands —
`abs_grid` is the one arm with trainable weights — and is written up there, not here.

### "Lower bound" is per-contrast, not per-schedule, and the brief's blanket framing is wrong here

The brief says to pre-register every number as a **schedule-conditional lower bound**. That is right
for a coordinate that is worth nothing early and everything late, which is the rule it cites. **It
is the wrong direction for this round's two headline numbers**, and this family's own trajectories
say so. Taking each contrast's gap from step 2,000 to 4,000:

| contrast | 4,000-step value | with more training | so the number is |
|---|---|---|---|
| `none − base` | +0.41815 | shrinking (peaked +0.442 near 2,000) | an **UPPER** bound on the converged gap |
| `rot_axial − abs_grid` | +0.00433 | shrinking (was +0.0083 at 2,000) | an **UPPER** bound on the converged difference |
| `abs_grid − base` | −0.01201 | flat since 2,000 (`still_moving` false; slopes −0.0087 vs −0.0085) | approximately converged |
| `rot_axial − base` | −0.00768 | still growing (−0.0028 at 1,000, −0.0038 at 2,000, −0.0077 at 4,000) | a **LOWER** bound on the converged benefit |

**One round, one schedule, three different directions.** The sign of the schedule bias is a property
of each contrast's trajectory — and in particular, an arm that *removes* something has its deficit
largest early, so reading it early **overstates** the effect. Both of this round's headlines are
that shape. Carried to Stage 8 as a correction.

### Results — family 2

*(filled in when the control returned — see below.)*

---

## Lessons for the primer

Proposed additions and **corrections** to `RULES.md`, `MEASURED.md` and `GUESSES.md`. I propose; the
operator folds in. Five, of which four are corrections.

### 1. CORRECTION — "schedule-conditional lower bound" is a property of the CONTRAST, not of the schedule

**Claim.** On a descending corpus read before convergence, whether a number is a lower or an upper
bound on its converged value depends on **which way that contrast's gap is moving**, and it must be
determined per contrast from the trajectory rather than declared once for the round. In particular,
**an arm that REMOVES a coordinate has its deficit largest EARLY**, so reading it early
**overstates** the effect — the opposite of the familiar case.

**The measurement.** This round's brief pre-registered every number as a schedule-conditional
*lower* bound, citing the rule about coordinates worth nothing early and everything late. Four
contrasts from one family at one schedule went three different ways:

* `none − base` **+0.41815**, peaked at +0.442 near step 2,000 and falling; `none`'s last-third
  slope −0.0247 against `base`'s −0.0085, 2.9x faster. **Upper** bound.
* `rot_axial − abs_grid` **+0.00433**, was +0.0083 at step 2,000 — roughly halved in 2,000 steps.
  **Upper** bound.
* `abs_grid − base` **−0.01201**, flat since step 2,000, slopes −0.0087 against −0.0085,
  `still_moving` false. **Approximately converged.**
* `rot_axial − base` **−0.00768**, growing (−0.0028 at 1,000, −0.0038 at 2,000). **Lower** bound.

**How far it generalises.** The mechanism is general and the arithmetic is trivial once stated: a
blanket direction cannot be right for a family containing both an arm that adds a coordinate and an
arm that removes one, because their gaps close from opposite sides. The harness already computes
what is needed — `slope_a`, `slope_b` and `still_moving` are in every row of the report — so this
is a reading rule, not new code. One round, one corpus; the argument does not depend on the corpus.

### 2. CORRECTION — the family MDE can be 6x optimistic, and a LOW arm is the failure mode

**Claim.** The pinned floor is measured on the **baseline**, so it describes the baseline's noise
regime. An arm that **removes** the baseline's coordinate is in a different regime, and the family
MDE derived from the pinned floor can be wrong by a large factor **in the optimistic direction**.
`below_resolution` is computed from that figure, so it can read `false` for an effect the contrast
cannot actually resolve.

**The measurement.** `none`'s seed sd is **0.00983** against `base`'s **0.00089** — **eleven times**
the spread. So `none − base`'s own paired MDE is **0.01241** where the harness quotes **0.00192** for
every contrast in the family: **6.4x optimistic**. It changed no verdict here, because the effect is
0.418 and resolves 33.7x over either way. It would have mattered for anything under about 0.012.
The same family's well-behaved contrasts went the other way — `rot_axial − abs_grid`'s own MDE is
**0.00124**, only 0.64x the pin, because two arms in the same noise regime pair tightly.

**How far it generalises.** This sharpens the existing rule that the floor is an entry threshold
only, by naming *when* it fails and in which direction: **whenever an arm's own seed spread differs
materially from the baseline's**, which is systematic rather than accidental for removal arms. The
existing primer language ("recompute every MDE per contrast") is right; what was missing is that
the failure is predictable from the arm's design, so a family containing a removal arm should expect
it rather than discover it.

### 3. CORRECTION — the accept report's `imprinter_params` is 0 for far more than "rotary only"

**Claim.** `RULES.md` says the family report's parameter audit "counts rotary parameters only". That
understates it. `_arm_costs` (`imprinter/agent/api.py:160-169`) counts
`planes * width * (1 + presence)` for rotary coordinates **where `spectrum == "ladder"` AND
`learned` is true**, and nothing else. So it reports **0** for a learned embedding table, for a
learned non-ladder rotary, and for `qk_sum`, `value_sum` and `logit_bias` alike. It is not a
rotary-only count; it is a **learned-ladder-rotary-only** count.

**The measurement.** `abs_grid`'s accept report says `imprinter_params: 0`. The built model says
**24,576** (two 32-row tables, 2 × 32 × 384, 0.17% of 14,168,832). Every other arm in the round
reads 0 in both places and is genuinely 0 — which is exactly what makes the defect easy to miss:
four of five arms agree.

**How far it generalises.** It is a property of the function, not of a corpus. The practical form of
the rule: **never read an arm's capacity from the accept report; build the model and read
`model.imprint.report()`**, which returns `embed_params`, `rotary_params`, `qk_sum_params`,
`value_sum_params` and the rest separately and was correct for every arm here. Worth promoting from
a caveat to a refusal: `_arm_costs` could call the same report, or return `None` rather than `0`
where it cannot count.

### 4. CORRECTION — `won` counts IMPROVEMENTS, so a removal arm reads 0/n and looks like total disagreement

**Claim.** The report's `won` field counts seeds where the arm came out **better**. For an arm
designed to be **worse**, perfect agreement across seeds reads as **`won: 0`**.

**The measurement.** `none − base` and `rot_axial − abs_grid` both report `won: 0` out of 5 while
**all five seeds agree with the mean's sign** (per-seed differences +0.411, +0.424, +0.404, +0.427,
+0.424 for the first). Anyone reading that row for a removal arm sees a number that looks like
noise and is in fact unanimity.

**How far it generalises.** This project had never run a LOW arm before, which is why the asymmetry
has not bitten. The brief warned about the sign convention in the *contrast* and in the *predicate*,
and both of those I got right — the trap that remained was in the **report's own field**, downstream
of everything the brief could pin. Proposed fix, in preference order: report "seeds agreeing with
the mean's sign" as well as `won`, or document the asymmetry beside the field. A round that reports
an arm expected to be worse should quote the per-seed differences rather than `won`.

### 5. METHOD — check a brief's named remedy against `seeds_available` before the first family

**Claim.** When a brief says "then add seeds where unclear", that remedy exists only if the pinned
campaign has unused seeds. Check it at Stage 0, not when a result comes back ambiguous.

**The measurement.** This brief named that remedy and the pinned terms allow the search campaign
`[0,1,2,3,4]`; family 1 used all five, so there were no seeds to add. The other five belong to the
confirmation campaign, which is `single_family` and is not a top-up mechanism. Found before the
first family, which cost nothing; found afterwards it would have meant either an unresolvable
result discovered late or a researcher reaching for the confirmation campaign's seeds, which would
have spent the round's one confirmation on a search.

**How far it generalises.** Entirely mechanical and worth a line in the Stage 0 checklist beside
reading `IDEAS.md`: **the brief's contingency plans are claims about the pins and should be verified
against them like any other.** It is also not a blocking contradiction under the current rule —
schedule, floor, budget, corpus, statistics, test records — which is correct; it is a thing to
record and route around, which is what happened.

### Confirmations only — no change proposed

Three primer claims were tested here as advance predictions and held, so they need no edit, but the
confirmations are worth recording because two are on a new corpus and one is on a new route pairing:

* **A binned embedding over N distinct integers with N bins is a lookup table whatever the values
  are labelled.** Confirmed on `cifar32` by computing both index vectors over 4,096 real pack
  tokens: `row` with `bins=32, lo=0, hi=32` and `rown` (= row·8) with `bins=32, lo=0, hi=256` give
  **identical bins for all 32 rows**. The `abs_norm` arm was excluded on that basis. Second corpus
  for a rule that previously rested on one.
* **`EMBED` is zero-initialised and bit-identical to its baseline at step 0; a fixed rotary plane
  is not.** Confirmed to six decimals across all five seeds: `abs_grid` matches `base` exactly at
  step 0, `rot_axial` does not. The consequence — a truncated read is biased against the rotary arm
  — is live in this round's deliverable 2 and is the reason its result is not reported as a property
  of the two deliveries.
* **A rotary coordinate with `learned=False` costs zero trainable parameters.** Built models put
  `none`, `base` and `rot_axial` at exactly 14,168,832 each, so `rot_axial`'s two extra rotated
  planes are free. This is why no shuffled twin is run for them: there is no capacity to empty, and
  a shuffled fixed plane is a damaged baseline rather than a capacity-matched control.

One corpus fact that is **not** a primer lesson, recorded in the family 1 section instead because it
is about `cifar32` and not about method: **a run on this corpus and schedule takes about 6.0
minutes, not the 4.7 the Stage −1 probe reported** — a 28% planning error that overran this round's
wait budget.
