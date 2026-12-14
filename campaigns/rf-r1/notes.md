# RF round 1 (search): symbol timing splits into a relative and an absolute half

Family 20c2071638eb, seeds 10-19, validation split only. Predicate **True**. Paired against the
named control, millinats per sample, negative better (baseline `seq` ~2.93 nats/sample):

| contrast | mean | sd | t | won |
|---|---|---|---|---|
| p8_rot vs p7_rot (relative half, vs extra-plane control) | -5.17 | 1.33 | -12.3 | 10/10 |
| phase_emb vs phase_emb_shuf (absolute half, vs its twin) | **-43.12** | 2.14 | -63.7 | 10/10 |
| both vs phase_emb | +0.13 | 0.94 | +0.4 | 5/10 |
| both vs p8_rot | -34.86 | 1.08 | -102 | 10/10 |
| p8_rot vs seq | -8.01 | 1.38 | -18.4 | 10/10 |
| phase_emb vs seq | -43.00 | 1.72 | -79.2 | 10/10 |
| phase_emb_shuf vs seq | +0.11 | 1.10 | +0.3 | 5/10 |
| p7_rot vs seq | -2.85 | 1.36 | -6.6 | 10/10 |

## Reading

1. **Both halves are real, and the absolute half is ~8x the relative half.** The reverse of DNA,
   where the absolute table was null (frame arbitrary per excerpt, centre/edge statistics flat).
   Here samples at a symbol centre and at a transition differ (0.06 nats of marginal information
   on the pack), and the table carries that.
2. **The relative half is subsumed by the absolute half.** `both` = `phase_emb` (+0.13, t +0.4):
   knowing each sample's absolute phase implies every pair's relative phase, so the rotary plane
   adds nothing once the table is present. Not complementary, as the design had guessed.
3. **The capacity twin is exactly null** (+0.11, t +0.3): the 8x384 table buys nothing without
   alignment. The 43 millinats are information, not parameters.
4. **The extra-plane effect replicates** (p7 vs seq -2.85, 10/10; calibration -3.08, 5/5). Of
   p8_rot's 8.0 against seq, ~2.9 is "one more fast plane" and ~5.2 is matching the symbol period.

## Caveats

- **Every arm was still improving at step 2,500** (`still_moving` on every row; best milestone is
  the last for nearly every run). The absolute effect could shrink with longer training if the
  model learns to lock timing from the signal itself. Not tested.
- Synthetic, integer timing offsets, one pulse shape (raised cosine 0.35), 8 samples/symbol,
  SNR 5-20 dB. The pre-registered mechanism check (loss by symbol phase, and by position in
  record) has not been run yet.
- Validation only; confirmation is rf-r1-confirm (seeds 20-29, test split), not yet run.

Ops note: the chain script's `imprint wait` did not return after the family completed, while a
second `imprint wait` on the same family did; round 3 was started by hand at 17:07 UTC. Cause
not investigated.

## Confirmation: CONFIRMED (family 95c372faf43b, seeds 20-29, test split)

Predicate True. phase_emb vs shuf **-45.41** (t -85.4, 10/10); p8_rot vs p7_rot **-5.20** (t -6.3,
10/10, q 2e-4); both vs phase_emb -0.25 (t -0.9, subsumed again); phase_emb_shuf vs seq +0.05
(null); p7_rot vs seq -2.12 (extra-plane effect, third replication). Still moving on every row.
Finished 15:11 UTC Dec 9.
