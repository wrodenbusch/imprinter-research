# Results by domain

One row per round, grouped by corpus. **Perplexity percent is a reduction**: positive is better.
`improved` is the round's verdict against the confirmation standard: fresh seeds *and* the held-out
test split.

## Python source (`py`) — 1 round

| round | improved | nats | ppl % | what it did |
|---|---|---|---|---|
| m1 | false | — | — | Reproduced topos's AST-depth result through the harness: −0.0069 nats/token against topos's −0.0076. |

`improved=false` is expected: the round's purpose was reproduction. This domain has no imprinting
result of its own yet.

## Music, four-part chorales (`jsb16`) — 2 confirmed rounds

| round | improved | nats | ppl % | what it did |
|---|---|---|---|---|
| r3 | false | — | — | A search-split separation that did not hold on fresh seeds and the test split. |
| r4 | **true** | −0.0392 | +3.84 | Beat through the query side (QK_SUM) against position only. |
| r5 | **true** | −0.0457 | +4.47 | Three new delivery routes. A 16-parameter query temperature matches a full embedding table to 0.000009 nats. |

Chorales' confirmed effects are about **4%**. Chorale paired spreads at the read point are
0.005–0.018, so the effects sit at about 3x the floor, and round 5's differences *between* routes
(+0.002 to +0.006, sd 0.006–0.009) are unresolved.

## Proteins, CATH 4.2 inverse folding (`cath42`) — 3 rounds

| round | improved | nats | ppl % | what it did |
|---|---|---|---|---|
| r1-2 | **true** | −0.2256 | **+20.20** | Whole-structure per-residue descriptor against the torsion angles a protein model already has, CATH test split. **The project's largest confirmed effect.** |
| r3 | **true** | −0.0103 | +1.02 | `win_prev` against dihedral, test split, 5/5 seeds. |
| r4 | **true** | — | ~7 (fine-tuned) | Fine-tuned and frozen-backbone regimes. |

**Regime scaling.** The same coordinate is worth ~20% perplexity from scratch and ~7% fine-tuned.
On a frozen backbone it is **≈0** (−0.0004 on two seeds, against −0.0001 for its shuffled control),
which largely measures that a frozen stack cannot read a new input vector at all. So this is two
points, not three.

**bf16 position-angle trap.** A zero-scale arm scored 0.062 nats *better* than its baseline; zero
should be zero, and the gap was a precision artefact in the position angle.

Rounds r1-2, r3 and r4 each also carried chorale arms, so per-domain attribution is weaker than the
table implies.

## DNA (`dna_coding`, `dna_intergenomic`, `dna_both`) — 3 rounds

| round | improved | nats | ppl % | what it did |
|---|---|---|---|---|
| r6 | **true** | −0.00235 | +0.235 | Period-3 codon rotation. 5/5 seeds, q=0.003, beat its shuffled twin and the embedding route. The route rule predicted this in advance. |
| r7 | false | — | — | The same coordinate on classification. A **meaningless period-7 rotation matched the codon period** (+2.22 points against +2.19). |
| r12 | false | — | — | The field's codon tokenisation is **+1.2915 nats/record worse** (q=2.9e-05, 5/5 fresh seeds); the helix combination is +0.0017, interval spanning zero. |

**The measurable domain.** Floor 0.0006 nats/base from five seeds; effects run 3 to 13 times it.
The meaningless period helps on classification and not on language modelling, so the task decides
whether a mechanism claim holds.

**Codon tokenisation.** Triplet tokenisation does not replace the rotation on unaligned excerpts at
this budget. Aligned coding sequences and pretrained codon models were not measured, and
biological-frame causation is not established: the non-coding control in round 6 did not separate.

**Determinism differs by corpus and arm.** Across 48 from-scratch retrains, within-seed spread was
**0.166 millinats/base for period-3, 0.044 for codons and 0.341 for period-7**. On the robot corpus
the same seed and card give bit-identical runs. Copying one floor across an arm and its control
hides a real difference between them.

### Every arm of rounds 6 and 12

Each arm read at its own best validation milestone and paired against the baseline sharing its
rotary base and corpus (`tools/reread_contrasts.py`).

**Round 6 search** (coding DNA, 2,500 steps, 5 seeds, baseline 1.28998, floor 0.00059):

| arm | delta | paired sd | t |
|---|---|---|---|
| codon_rot + period35 | **−0.00281** | 0.00021 | −30.1 |
| codon_rot | **−0.00247** | 0.00040 | −13.6 |
| codon_rot + codon_emb | **−0.00241** | 0.00030 | −18.2 |
| codon_double | **−0.00200** | 0.00047 | −9.5 |
| period35 | **−0.00075** | 0.00051 | −3.3 |
| period7 | −0.00010 | 0.00047 | −0.5 |
| codon_emb | −0.00002 | 0.00038 | −0.1 |
| codon_q / codon_qk / codon_v | −0.00016 to +0.00017 | — | all \|t\| < 1.2 |
| all nine shuffled controls | −0.00020 to +0.00023 | — | all \|t\| < 1.8 |

**Round 6 confirmation** (fresh seeds, held-out test, baseline 1.29027, floor 0.00074): codon_rot
−0.00248 (t −10.1), codon_double −0.00210 (t −8.9), period35 −0.00096 (t −6.1), period7 −0.00038
(t −2.2), every shuffled control between −0.00033 and +0.00007.

**Round 12 confirmation**, coding leg (baseline 1.28865, floor 0.00056): codon_rot −0.00204
(t −6.7), period7_rot −0.00024 (t −0.9), codon_rot_shuffled +0.00021 (t +1.1). Intergenomic leg
(baseline 3.88110, floor 0.00132): all null — period5_codon_rot −0.00005, helix_rot +0.00003,
helix_rot_shuffled +0.00025.

**Period 3 replicates three times**: −0.00247, −0.00248, −0.00204, each three to four times its own
floor.

**On DNA language modelling, one of five routes works.** The same index mod 3, delivered five ways:
rotary −0.00247, embedding −0.00002, q-sum −0.00016, qk-sum +0.00005, v-sum +0.00017. This is the
same index, not the same information: the excerpts have no known frame, so the table's label is
arbitrary with respect to the codon frame while the rotary plane carries only relative phase. It
compares relative with absolute position; the same-information route test is the radio section.

**Period 7 is null and uninformative.** Its three readings, −0.00010, −0.00038 and −0.00024, are
each inside their own floor. The baseline's fastest geometric plane has period 6.283, so a period-7
plane sits only 11% above frequency content the model already has: a null there cannot distinguish
*useless* from *redundant*. Periods 2–5 are novel frequency content; 6 and 12 are near-duplicates;
7 is marginal.

### Period curve over training (`dna-period-curve`, 6,000 steps)

Paired effect against the baseline, three seeds, by read point:

| arm | step 1,500 | 2,500 | 4,500 | 6,000 |
|---|---|---|---|---|
| `p3` | −0.00224 | **−0.00244** | −0.00157 | −0.00172 |
| `p3_5` | −0.00140 | **−0.00116** | −0.00024 | **+0.00060** |
| `p2` | −0.00087 | −0.00050 | −0.00056 | −0.00010 |
| `p5` | −0.00106 | −0.00003 | −0.00011 | +0.00050 |
| `p7` | −0.00052 | +0.00046 | −0.00038 | +0.00002 |

At step 2,500, `p3` reproduces round 6 (−0.00244 against −0.00247). Then both effects decay: `p3`
keeps about 70% of its peak, and **period 3.5 keeps none of it and reverses sign**.

- **Period 3.5 is transient.** Within each run (seed, data order and card fixed, only the read point
  moving), `p3_5` loses +0.00176 of its advantage between steps 2,500 and 6,000: paired sd 0.00030,
  t +10.0, all three seeds within 25%, against an MDE of 0.00075. Its interval at the best milestone,
  [−0.00057, +0.00116], excludes round 6's −0.00075 and −0.00096; at step 6,000, [+0.00046,
  +0.00074]. This does not show period 3.5 is zero; it shows its effect at 2,500 steps is gone by
  6,000.
- **Period 3's converged magnitude is unresolved.** `p3`'s 95% interval at three seeds is
  [−0.00254, −0.00089] and contains −0.00247. The within-run loss of advantage is +0.00072 in all
  three seeds, below its MDE of 0.00084. Five seeds would halve that MDE.
- **A relative-phase plane appears to speed learning more than it improves the converged model.**
  Suggestive only: step 2,500 of a 6,000-step cosine decay is not a 2,500-step run, so this compares
  read points, not schedules.
- **Period 3 is not shown to be a sharp spike.** Only `p3` resolves at three seeds (t −7.59,
  q 0.046); the other arms are below an MDE of 0.0007–0.0014, so they are unresolved, not zero.
  Against `p2`, its geometry-matched twin (parity rather than codon phase, equally novel, equally
  parameter-free), `p3 − p2` is −0.00153 at q 0.0582. Two of three `p2` runs peak at their final
  milestone where the baseline never does, which biases `p2` to look worse.
- **3.5 and 7 induce the same partition of lags** (3.5 is the second harmonic of 1/7), so their
  difference reflects angular rate or redundancy, not lag-mod-7 information. A `p2_5` against `p5`
  pair shares a partition (lag mod 5) with both periods novel, and separates those explanations.

## Radio, synthetic IQ (`rf/*`) — 8 confirmed rounds

Synthetic, so the true value of every physical quantity is known per sample and a coordinate can be
compared with the identical number delivered another way. Packs regenerate from
`campaigns/rf/make_*_pack.py`. Every row is a confirmation: fresh seeds, held-out test split, the
search's own predicate. Millinats per sample, negative better.

| round | question | result |
|---|---|---|
| r1 | symbol timing: relative (rotary plane at the symbol period) and absolute (position within the symbol, as a table) | **both real**: table vs shuffled twin −45.4; period-8 plane vs period-7 plane −5.2. At 4x training both persist and shrink (−26, −3.9; validation, 5 seeds). |
| r2 | the same table from an estimate computed from the model's own prefix | **null** (−0.1): such an estimate carries no information the model lacks. |
| r2b | the table from a preamble estimate the model never sees (71% exact) | **confirmed**: −19.0 vs its shuffle; keeps 52% of the true phase's −37.1; beats the free period-8 plane by 11.3. |
| r3 | carrier frequency offset as one rotary plane over the accumulated phase, vs the offset as a 21-row table | **confirmed**: rotation vs table −8.2 (10/10); vs the same ramp at another record's offset −23.3. In one 5-seed validation run at 4x training, the gap widens to −16.6 because the table's own gain shrinks. |
| r4, r4b | OFDM grid (8 symbols x 32 subcarriers) at 2,500 steps | **inconclusive**: training stalls at random on this grid and the stalls dominate the comparison. |
| r4c | the same arms at 10,000 steps | **confirmed**: both halves vs all-shuffled −32.3 (10/10). Tables alone −16.6, axial rotary alone −0.9 (null); rotary adds ~16 only when the tables are real. |
| r5 | antenna array (8-element ULA): steering phase as one rotary plane vs element + angle tables | **confirmed**: rotation vs tables −14.5 (9/10); vs another record's angle −40.1. |
| fullres | r3 and r5 with tables at full resolution (201 offset rows, 121 one-degree angle rows), so both routes carry identical information | **confirmed**: rotation vs table −7.4 for carrier offset (10/10, q 0.002) and −14.7 for steering (10/10, q 5e-5). Finer tables add nothing over r3/r5's coarse ones (−0.2, −0.4; null). |
| phase | the per-sample phase the rotation computes (offset or steering x position), added as a 256-bin table instead | **confirmed equal or better**: vs position alone, carrier offset −26.1 as a table and −22.7 as rotation (table ahead by 3.5, 8/10, q 0.011); steering −41.1 and −41.5 (tied). The record's value as a full-resolution table gains −15.3 and −26.7 on the same seeds. |
| derot | the known carrier offset removed from the signal before tokenising | **reference**: −63 vs position alone on the rotating signal; rotation then adds nothing (+0.5, null). Per-sample phase recovers about 40% of the gap. |

Where the structure is a phase that grows along the sequence (carrier offset across time, steering
across elements), the model gains most when it is handed that per-sample phase; a rotary plane and
an added table deliver it about equally well, and both beat the record's value as a table.
Where it is absolute (position within a symbol, pilot positions on a grid), the table carries it,
and on the grid the relative half is worth something only once the absolute half is present. Every
arm was still improving at its last step: these are comparisons at a fixed budget, not asymptotes.

## Robot manipulation, LIBERO (`libero_spatial`) — 3 rounds

| round | improved | nats | ppl % | what it did |
|---|---|---|---|---|
| r8 | false | — | — | Three coordinates as learned tables. **All three made it worse**: +0.0123, +0.0242, +0.0325 nats. |
| r9 | false | — | — | Whether 2-D patch position is actually two-dimensional. Nothing separated; smallest q 0.38. |
| r11 | — | −0.027 | | The same three coordinates as rotations. **Not separable**: CI −0.144 to +0.089, p=0.55. |

**This corpus cannot resolve its own effects.** Floor 0.020 nats paired: a detection limit of 0.023
at five seeds against effects of 0.0065 to 0.033, and ~0.09 at the schedule r11 ran. A 0.0065
effect would need roughly 190 seeds. One finding: absolute coordinates as tables hurt.

## Images

Not run as a round. ViT's own ablation scored 1-D raster order **0.6421** against 2-D row+column
**0.6400**, single numbers with no seeds, both as tables. The pixel-level capacity control in the
README is the image result here.

## Floors

The floor is the median seed spread per domain, scaled to a paired difference, from **469 arms with
at least four seeds**:

| domain | arms | mean loss | floor (best milestone) | floor (window mean) |
|---|---|---|---|---|
| DNA | 55 | 1.2899 | **0.00062** | 0.00046 |
| Music (chorales) | 295 | 0.5724 | **0.00994** | 0.01434 |
| Proteins (CATH) | 102 | 2.3439 | **0.00417** | 0.01112 |
| Python source | 2 | 0.3420 | **0.00245** | 0.00311 |
| Robot (LIBERO) | 15 | 3.5063 | **0.02031** | 0.02330 |

An independent per-arm computation (`tools/measure_floor.py`) agrees: chorales 0.0100 across 158
arms, protein 0.0047 across 23, Python 0.00245, and the DNA 6,000-step baseline to the digit
(1.28538, seed sd 0.00021, floor 0.00030).

**Every confirmed result clears its own floor**: protein's 0.2256 is 20–54x; chorales' 0.039–0.046
is 2.7–4.6x; DNA's 0.00235 is 3.8x. Only the robot corpus fails, which is why it resolved so little.

The protein campaigns pin a floor of 0.002338, about half the measured 0.0047. One protein contrast
falls in that band and was significant (`protein-cath42-codex`, +0.00316 at q 0.0188); it should be
read as unresolved.

## How the confirmed models are read

**There is no plateau.** Chorale and protein runs reach their best validation loss in the first
fifth of training and then overfit; DNA and Python are still descending when the anneal ends.

| campaign | best milestone | of | final minus best |
|---|---|---|---|
| chorale-r5-routes-confirm | step 400 | 2,500 | **+0.74 nats worse** |
| protein-r4-confirm | step 300 | 2,000 | **+0.87 nats worse** |

So about 85% of chorale compute and 70–85% of protein compute trains a model nobody reads; those
models are read at 97–98% of peak learning rate. A short anneal ending near the observed minimum
would make those runs 4–6x cheaper.

**Read by trajectory shape**: overfitting traces at the best-validation checkpoint, descending
traces at the final step. Averaging over a window instead fails because the window slopes: it erases
the chorale embed result (−0.040 → +0.002) and inflates protein r3 sixteenfold (−0.010 → −0.163).

**Evaluation is not sampled.** `ImprintedPack.eval_batches` takes the first n records of the split
in order. With episode-contiguous splits, a small `eval_records` is one task, not an estimate of the
split: on the robot corpus, step-0 loss reads 7.65, 5.76 and 5.27 at 256, 1,024 and 4,096 records.

**Gains are not recalibration.** Every confirmed gain co-moves with accuracy: the fine-tuned 7%
moves it +1.7 points, protein's 20% +5.9, DNA's codon rotation +0.15.

### Schedules

From 2,643 runs: where the best validation milestone falls as a fraction of the schedule.

| corpus | runs | median best | p90 | shape | run at | recommended |
|---|---|---|---|---|---|---|
| chorales | 1,640 | 25% | 42% | overfit (1,638/1,640) | 2,500 | **1,200** |
| protein | 596 | 22% | 36% | overfit (571/596) | 2,000 | **800** |
| robot | 98 | 63% | 72% | overfit (98/98) | 12,000 | **5,100** |
| DNA | 299 | **100%** | 100% | **descending (299/299)** | 2,500 | **6,000, measured** |
| Python | 10 | **100%** | 100% | **descending (10/10)** | 11,200 | longer; needs a probe |

For DNA a 10,000-step probe turns over at about 5,250 and the six-thousand-step baseline peaks at
4,500–5,500.

## Capacity: an empty coordinate is never free

### Chorales, eight routes

`chorale-r5-routes-confirm`: fresh seeds 5-9, held-out test split, read at the best validation
milestone. Each route carries a shuffled twin: same coordinate, same table, values permuted among
the record's token positions.

| route | real vs baseline | **empty table** vs baseline | real − empty |
|---|---|---|---|
| `centred_value` | −0.04169 | +0.00096 | −0.04265 |
| `embed` | −0.04131 | **+0.01098** (t +3.15) | **−0.05229** (t −30.9, MDE 0.0047) |
| `fourier_diagonal` | −0.04016 | +0.00297 | −0.04313 |
| `subbeat_value` | −0.03644 | +0.00172 | −0.03816 |
| `tuned_temperature` | −0.03595 | +0.00258 | −0.03853 |
| `value` | −0.03512 | +0.00415 | −0.03927 |
| `feature_q` | −0.03201 | +0.00462 | −0.03663 |
| `residual` | −0.02713 | +0.00600 | −0.03313 |

All eight empty tables are slightly *worse* than the bare baseline, and the embedding route's
+0.01098 resolves. The confirmed chorale result is entirely the beat.

`stack` (beat plus a second coordinate) scores −0.03919 and its twin −0.03992. `stack_shuf`
shuffles only the second coordinate, so the beat survives in the twin: **a shuffled arm controls
only for the coordinate it shuffles.**

`shuffled_field` permutes a field's values among the record's present token positions
(`imprinter/extract/fields.py`, seeded per record). It is not a relabelling of the alphabet. On a
near-uniform cycling sequence like `beat`, that destroys the periodicity and leaves only the
marginal, so it is a random-key table of matched width.

### Protein, where the cost is large

`protein-cath42-confirm` ran a nine-coordinate shuffled stack: `dihedral` real, plus nine
descriptors each computed exactly and then permuted across residues within the record, one
permutation per record (`campaigns/protein-r3-codex/components/env_shuf.py`). Baseline 2.84056
nats, 5 seeds, floor 0.00070:

| arm | vs baseline | paired sd | t |
|---|---|---|---|
| full real stack (10 coordinates) | −0.54862 | 0.00246 | −497.9 |
| `dihedral` + `hse` | −0.38454 | 0.00326 | −263.5 |
| `dihedral` alone | −0.31916 | 0.00315 | −226.9 |
| `dihedral` + **nine shuffled** | −0.27094 | 0.00930 | −65.2 |

| contrast | value | paired sd | t | MDE |
|---|---|---|---|---|
| nine **empty** coordinates, added to `dihedral` | **+0.04822** | 0.01172 | **+9.20** | 0.01455 |
| nine **real** coordinates, added over the empty ones | **−0.25758** | 0.01166 | −49.4 | 0.01447 |

Nine emptied coordinates make the model worse by 0.048 nats, more than the entire confirmed chorale
effect. Filled with real values they buy 0.258. Read against the baseline rather than against
`dihedral`, the same shuffled arm looks like a large gain: **a control must be read against the arm
it controls for.**

### Across corpora

| corpus | what an emptied coordinate is worth |
|---|---|
| protein | **+0.048**, a resolved cost, t +9.2 |
| chorales | **+0.001 to +0.011** at eight routes, one resolved at t +3.15 |
| DNA | −0.0002 to +0.0002: null, with three-row tables at 0.008% of the model |

On no corpus does a coordinate table buy anything by being there. None of the confirmed effects is
capacity. Python has had no capacity control.

## Model size and data size

**Eight times the parameters, on chorales.** Same schedule (1,200 steps, 1,200 decay):

| model | parameters | baseline nats | 5-seed sd | floor |
|---|---|---|---|---|
| `s192` | 1.77M | 0.58741 | 0.02111 | 0.02986 |
| `s384` | 14.2M | 0.57217 | 0.00645 | 0.01086 (median per-arm floor over seven arms) |

Eight times the parameters buys 0.01523 nats, **not resolved** (standard error 0.00987, 95% interval
roughly −0.008 to +0.038). The beat coordinate is worth 0.04131, resolved at t −12.8. The corpus is
229 training records, so the model is data-limited at every size and model size cannot test whether
a larger model would infer the beat. The 1.77M model runs in 52–80 seconds against 3.9 minutes,
within 0.015 nats.

**Data and schedule move the DNA baseline by the same amount.** Five-seed baselines, same corpus and
evaluation split:

| | records | schedule | baseline |
|---|---|---|---|
| `t337` | 337 | 400 | 1.32575 |
| `fullat400` | 33,750 | 400 | 1.30391 |
| `full` | 33,750 | 8,000 | 1.28541 |

100x more data buys 0.0218 nats at a fixed schedule; the schedule buys 0.0185 at fixed data. A data
ladder forces the schedule to vary with it, so it needs a matched-schedule control per rung. The
coordinate effect itself swings 1.8x with the read point (−0.00136 at step 500, −0.00244 at 2,500,
−0.00172 at 6,000).

**One model geometry per corpus.** Chorales and DNA ran only at 384 / 4 / 8 (width / layers /
heads); Python and protein only at 256 / 2 / 6.

## Open questions

* **Effect size may track corpus size rather than domain.** Protein from scratch 20%, fine-tuned
  7%, chorales 4%, Python <1%, DNA 0.2%. That ordering follows how much data the model has, which
  would make much of it a learnability result in a data-starved 14M model. A scale sweep would
  settle it.
* **Perplexity percent is not comparable across domains.** DNA's whole headroom below order-0
  entropy is 92 millinats, so 0.2% there and 4% on chorales are different kinds of number.
* **Same-seed reruns** disagree between DNA and the robot corpus, and the cost of deterministic
  kernels is unmeasured.
* **Python source** needs a second round and a capacity control.
