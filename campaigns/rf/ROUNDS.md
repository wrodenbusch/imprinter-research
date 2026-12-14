# RF IQ: a programme of rounds (designed 2026-12-07, all rounds but R6 run)

Status 2026-12-13, every result below on fresh seeds and the test split unless marked:
- R1 symbol timing: CONFIRMED. Absolute phase table and period-matched rotary plane both help;
  at 4x training (rf-long-r1, validation) both persist, both shrink.
- R2: False by construction (estimator saw only the model's prefix). R2b (preamble estimate the
  model never sees, 71% exact): CONFIRMED, keeps ~half the true phase's gain.
- R3 carrier offset: CONFIRMED, rotation beats the offset as a 21-row table; in one 4x-training
  validation run (rf-long-r3) the gap widens because the table's gain shrinks.
- R4 OFDM grid: R4 and R4b inconclusive at 2,500 steps (training stalls); R4c at 10,000 steps
  CONFIRMED: axial rotary is null alone and worth ~16 only with the absolute row/column tables.
- R5 antenna array: CONFIRMED, steering phase as a rotation beats the same information added as
  element + angle tables (25 five-degree rows).
- Full resolution (rf-fullres-cfo, rf-fullres-array): CONFIRMED. With tables at one row per value
  (201 offsets, 121 angles), so both routes carry identical information, rotation still wins:
  -7.4 millinats/sample (10/10) and -14.7 (10/10). Finer tables add nothing over the coarse ones.
- Per-sample phase (rf-phase-cfo, rf-phase-array): the phase the rotation computes, added as a
  256-bin table, matches the rotation for steering (-41.1 vs -41.5 against position alone) and
  edges it for carrier offset (-26.1 vs -22.7, 8/10). The rotation's lead over the value table is
  the per-sample phase it computes.
- Derotation reference (rf-derot): removing the known offset before tokenising is worth -63;
  per-sample phase recovers about 40% of that, and rotation adds nothing on derotated data.
- R6 not started (needs a released pretrained spectrum model with a usable licence).
Each campaign's notes.md holds its tables and reading.

## Why RF

The field tokenizes RF and inherits whatever position encoding the backbone shipped with
(RFShape: patch index; Large Spectrum Models: RoPE "as defined in their respective base models").
Physical coordinates have been imprinted about twice (UWB antenna position and time difference,
arXiv:2507.03523; channel configuration as extra tokens), both additively, and nobody has compared
routes. Caveat: the literature index is arXiv-only and much RF ML is IEEE-only, so "nothing found"
is weak.

The property that makes RF worth a programme rather than a round: **we generate the signal, so
every coordinate is known exactly**, and several RF coordinates are *physically* rotations
(carrier offset rotates IQ by 2*pi*f*n; a plane wave across an array is a per-element phase).
That is the one domain where "rotary" is not a metaphor.

## A correction to how the DNA route result reads (changes round 1)

dna-r6 `codon_rot` extracts `seq` (the token index) at period 3, not the reading frame; its own
`why` says "frame-invariant by construction". Rotary attention sees only angle differences, so a
per-record frame offset cancels: the rotary arm carries *relative* phase only ("3 apart"), and
`codon_emb` (a table over `phase3`) was the only arm carrying *absolute* frame. So "rotary beats
table ~10x" is "relative beats absolute on this corpus", not "same information, two routes".
docs/RESULTS.md and the research README should say this; separate edit, not part of this design.

## Shared infrastructure (built once, before round 1)

`imprinter_extensions.rf`: a synthetic generator and pack format.

- Bits -> {BPSK, QPSK, 8PSK, 16QAM} -> upsample by `sps` -> root-raised-cosine (rolloff 0.35)
  -> channel: random integer timing offset tau in [0, sps), random carrier phase, AWGN at a
  per-record SNR, optional CFO. Every parameter is written into the pack as a field.
- Tokens: I and Q each uniformly quantized to 16 levels after per-record power normalisation,
  one token per complex sample, vocab 256 (+EOT). Next-token loss in nats/sample, as on DNA.
  **This choice binds every later round; decide it once.** Alternative considered: continuous
  input via the existing `continuous_dim` path, rejected because there would be no next-token
  target and the loss would not be comparable to any earlier round.
- Integer tau in round 1 deliberately: the absolute phase then has exactly `sps` values, so an
  `sps`-row table is all the information there is (the argument that made the DNA table fair).
- Fields: `sym_phase` = (n + tau) mod sps, `snr_db`, `cfo`, `mod`, `tau`.
- Floor: measured from 5 seeds of the baseline before the family is registered, never declared.

## Round 1: does one coordinate split into a relative half and an absolute half?

sps = 8. Arms (all with the standard 16-plane `seq` rotary):

| arm | what | carries |
|---|---|---|
| `seq` | baseline | - |
| `p8_rot` | 1 rotary plane, period 8, on token index | relative symbol phase only |
| `phase_emb` | 8-row table on `sym_phase` | absolute phase (centre vs transition) |
| `phase_emb_shuf` | `phase_emb` values permuted within record | capacity twin of `phase_emb` |
| `p7_rot` | 1 plane, period 7, on index | matched-cost meaningless period |
| `both` | `p8_rot` + `phase_emb` | stacking |

Pre-registered predictions: `p8_rot` < `p7_rot` (relative is real); `phase_emb` < `phase_emb_shuf`
(absolute is real, **unlike DNA**, because sample statistics really differ across the symbol);
`both` < either alone (the halves are complementary). Each read against its own control. 10 seeds
(the period-2 miss at q=0.058 with 5 seeds is the lesson), validation in search, test in confirm.

Extra measurement, no arm: loss by `sym_phase`. If `phase_emb`'s gain concentrates at transitions,
that is the mechanism.

## Round 2: does the gain survive an estimated coordinate? (gated on round 1's `phase_emb`)

Real receivers do not know tau; they estimate it (Oerder-Meyr / Gardner). Same pack, SNR swept
0-20 dB. Arms: `phase_emb` with true phase; with estimated phase (`at_inference.estimator`, the
contract the harness already checks); with estimated phase in training too. Question: at what SNR
does an estimated coordinate stop helping or start hurting? This is the deployability answer and
the harness's train/inference contract exists for exactly this.

## Round 3: a coordinate that is literally a rotation (independent; can run alongside 1)

CFO rotates the constellation by 2*pi*f*n. Imprint it as one rotary plane whose rate is the
record's own CFO (a per-record frequency rather than a fixed period), against CFO as an embed
scalar, against a shuffled-CFO twin. Plus SNR as an absolute address (embed only; it has no
relational form). Needs one harness addition: a rotary plane whose frequency comes from a field.
Prediction: the rotary-at-CFO arm wins by the largest margin of the programme, because the
model's own geometry then matches the physics.

## Round 4: grid structure done properly (OFDM; independent)

OFDM gives a real 2-D grid: subcarrier x OFDM symbol, with a cyclic prefix period. This is the
image round's question (axial rotary vs row/column tables) without its flaw: cifar's `rot_axial`
had one plane per axis against the paper's ~24. Provision rotary to match before the run.

## Round 5: the UWB comparison (after 3; synthetic now, published-baseline later)

A plane wave across an antenna array: element phase difference = 2*pi*d*sin(theta)/lambda. The UWB
paper ADDED both antenna position and time difference. Our route rule says the difference belongs
in a rotation. Synthetic array first; comparison against their numbers needs their dataset.

## Round 6: frozen vs fine-tuned vs scratch (last)

Protein gave ~20% scratch, ~7% fine-tuned, ~0% frozen: the project's widest spread. Repeat it on
a pretrained spectrum model if one with released weights fits (check licences first), splicing
the round-1 winner. Tests whether "how much of the model can reorganise" generalises.

## Also worth one round, lower priority

- Modulation classification on the same pack (the field's benchmark). DNA showed the task can
  flip a mechanism claim (period 7 matched period 3 on classification), so check before claiming.
- Fractional tau: absolute phase becomes continuous; does a table over bins still win?

## Order and cards

Infrastructure -> R1 (card 5) and R3 (card 6) in parallel -> R2 if R1's absolute half is real;
R4 -> R5 -> R6. One run per card, cards 5 and 6 only.
