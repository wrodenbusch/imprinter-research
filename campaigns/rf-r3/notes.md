# RF round 3 (search): a carrier offset delivered as a rotation beats the same offset as a table

Family 632609a3bb0e, seeds 10-19, validation only. Predicate **True**. Millinats per sample,
negative better (baseline `seq` ~2.98 nats/sample):

| contrast | mean | t | won | q |
|---|---|---|---|---|
| cfo_rot vs cfo_rot_wrong (rotation vs other record's ramp) | **-21.98** | -22.3 | 10/10 | 1e-8 |
| cfo_rot vs cfo_emb (rotation vs absolute table, same information) | **-6.37** | -7.0 | 10/10 | 7e-5 |
| cfo_emb vs cfo_emb_wrong | -15.91 | -14.4 | 10/10 | 3e-7 |
| snr_emb vs snr_emb_wrong | -13.13 | -11.9 | 10/10 | 1e-6 |
| cfo_rot vs seq | -22.00 | -20.1 | 10/10 | |
| cfo_rot_wrong vs seq | -0.02 | -0.1 | 4/10 | 0.96 |
| cfo_emb vs seq | -15.63 | -22.3 | 10/10 | |
| snr_emb vs seq | -12.96 | -10.6 | 10/10 | |

## Reading

1. **When the coordinate IS a rotation, the rotary site beats the table carrying the same
   number** by ~40% (22 vs 16 millinats). One plane at period 64 over the accumulated offset phase
   rotates every query/key pair by the physical constellation rotation between the two samples.
2. **Both twins are exactly null** (rotation at the wrong offset -0.02; table at the wrong offset
   +0.28): the gains are alignment, not capacity or geometry.
3. SNR, an address with no relational form, is worth 13 millinats as a table -- per-record
   side information the model cannot fully read off 256 noisy samples.

## Caveats

- still_moving on every row (best checkpoint at the last eval in ~90% of runs).
- Synthetic; CFO uniform in +-0.01 cycles/sample; one carrier-phase convention.
- Runs took 15-22 min against round 1's ~7 (same geometry); not investigated.
- Confirmation: rf-r3-confirm family beb4fa00c88f (seeds 20-29, test split), started 14:5x UTC Dec 8.

## Confirmation: CONFIRMED (family beb4fa00c88f, seeds 20-29, test split)

Predicate True. cfo_rot vs cfo_rot_wrong -23.31 (t -41.9, 10/10); cfo_rot vs cfo_emb **-8.16**
(t -8.7, 10/10, q 2e-5); cfo_emb vs wrong -14.90; snr_emb vs wrong -10.85; cfo_rot_wrong vs seq
+0.05 (null). Still moving on every row. Finished 04:02 UTC Dec 9.
