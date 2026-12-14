# RF round 2b (search): a preamble timing estimate keeps about half the true phase's gain

Family 26f3d7e6cdde, seeds 10-19, validation only, pack rf/sym8pre (SNR 0-20 dB; estimator
Oerder-Meyr over a 512-sample unquantised preamble the model never sees, held-out exact accuracy
0.7125). Predicate **True**. Finished 2026-12-10T07:58Z on card 0. Millinats per sample, negative
better:

| contrast | mean | t | won | q |
|---|---|---|---|---|
| phase_pre vs phase_pre_shuf (the predicate) | -16.03 | -31.5 | 10/10 | 3e-10 |
| phase_true vs phase_pre | -17.87 | -61.3 | 10/10 | 1e-12 |
| phase_pre vs p8_rot | -9.85 | -22.5 | 10/10 | 4e-9 |
| phase_true vs seq | -34.01 | -97.2 | 10/10 | 5e-14 |
| phase_pre vs seq | -16.14 | -60.0 | 10/10 | 1e-12 |
| phase_pre_shuf vs seq | -0.11 | -0.3 | 5/10 | 0.75 |
| p8_rot vs seq | -6.29 | -26.5 | 10/10 | 1e-9 |

All rows still_moving (selected at the final step, 2500).

## Reading

1. **Round 2's failure was the design, not the idea.** An estimator that sees information the
   model lacks keeps 16.1 of the true phase's 34.0 millinats (47%) at 71% exact accuracy; round
   2's prefix-only estimator kept 0.
2. **The estimate beats the free relative plane by 9.9.** p8_rot (one rotary plane at the
   symbol period, no estimate) is worth 6.3 here; the absolute estimate is worth 2.6x that. So
   for symbol timing, an imperfect absolute coordinate from a receiver front end is worth more
   than the relative structure a rotation gives for free.
3. The shuffle twin is exactly null (-0.1, 5/10): the gain is the information, not the table's
   capacity.
4. True phase replicates again: 34.0 here, 35.4 in round 2 (same SNR range), 43 in round 1 (5-20 dB).

## Pending

- Pre-registered secondary: per-record loss by SNR, to find where the estimate stops paying
  (accuracy runs from ~33% at 0-4 dB to ~98% at 15-20 dB). Not yet run; needs the best
  checkpoints evaluated per record.
- Confirmation: family 64e54fe71c2e in rf-r2b-confirm (seeds 20-29, test split), queued on card 0
  2026-12-10T08:01Z. Built by campaigns/rf/make_confirm.py.

## Confirmation: CONFIRMED (family 64e54fe71c2e, seeds 20-29, test split)

Predicate True. Finished 2026-12-10T13:39Z on card 0.

| contrast | mean | t | won | q |
|---|---|---|---|---|
| phase_pre vs phase_pre_shuf | -18.97 | -24.5 | 10/10 | 4e-9 |
| phase_true vs phase_pre | -17.86 | -50.6 | 10/10 | 8e-12 |
| phase_pre vs p8_rot | -11.34 | -21.9 | 10/10 | 6e-9 |
| phase_true vs seq | -37.14 | -69.2 | 10/10 | 1e-12 |
| phase_pre vs seq | -19.27 | -23.5 | 10/10 | 4e-9 |
| phase_pre_shuf vs seq | -0.30 | -0.6 | 5/10 | 0.59 |
| p8_rot vs seq | -7.93 | -19.0 | 10/10 | 2e-8 |

The estimate keeps 52% of the true phase's gain on test (47% in search); still beats the free
relative plane; shuffle twin null. Per-SNR breakdown still not run.
