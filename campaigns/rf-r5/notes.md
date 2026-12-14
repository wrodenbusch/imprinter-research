# RF round 5 (search): across an antenna array, steering phase as a rotation beats it added in

Family 9f71d8eaf97a, seeds 10-19, validation, pack rf/ula8 (8-element half-wavelength ULA,
theta in [-60, 60] deg, SNR 0-20 dB). Predicate **True**. Finished 2026-12-10T14:46Z on card 6.

| contrast | mean | t | won | q |
|---|---|---|---|---|
| steer_rot vs steer_rot_wrong | -40.68 | -12.3 | 10/10 | 2e-6 |
| steer_rot vs steer_add | -16.01 | -6.4 | 10/10 | 2e-4 |
| steer_add vs steer_add_wrong | -11.91 | -10.1 | 10/10 | 7e-6 |
| steer_add_wrong vs elem_emb | +1.12 | +0.7 | 5/10 | 0.50 |
| steer_rot vs seq | -44.42 | -16.3 | 10/10 | 4e-7 |
| steer_rot_wrong vs seq | -3.74 | -1.7 | 7/10 | 0.13 |
| steer_add vs seq | -28.40 | -12.6 | 10/10 | 2e-6 |
| elem_emb vs seq | -17.61 | -7.5 | 10/10 | 6e-5 |

All rows still_moving.

## Reading

1. **Round 3's result moved from time to space.** One rotary plane over the accumulated steering
   phase (attention between elements m, m' rotated by (m - m') pi sin theta) is worth 44 over
   seq; the same information added as element + angle tables (the UWB paper's route,
   arXiv:2507.03523) is worth 28. Rotation wins by 16, 10/10.
2. Twins: the rotation at another record's angle is near null (-3.7, q 0.13). The angle table's
   own information is worth 11.9 over its twin; the twin adds nothing over the element table
   alone (+1.1).
3. Antenna position alone (elem_emb) is worth 17.6: the element index is not trivially
   recoverable from the raster position under seq at this training length, even though it is
   index mod 8.

Confirmation: rf-r5-confirm family 1ab7085a9716 (seeds 20-29, test split), card 0, started
2026-12-10T20:35Z.

## Confirmation: CONFIRMED (family 1ab7085a9716, seeds 20-29, test split)

Predicate True. Finished 2026-12-11T03:24Z on card 0.

| contrast | mean | t | won | q |
|---|---|---|---|---|
| steer_rot vs steer_rot_wrong | -40.11 | -28.7 | 10/10 | 1e-9 |
| steer_rot vs steer_add | -14.50 | -5.6 | 9/10 | 4e-4 |
| steer_add vs steer_add_wrong | -13.89 | -6.9 | 10/10 | 1e-4 |
| steer_add_wrong vs elem_emb | -0.79 | -0.4 | 5/10 | 0.7 |
| steer_rot vs seq | -43.63 | -31.2 | 10/10 | 1e-9 |
| steer_rot_wrong vs seq | -3.53 | -1.9 | 7/10 | 0.1 |
| steer_add vs seq | -29.13 | -10.8 | 10/10 | 5e-6 |
| elem_emb vs seq | -14.45 | -7.1 | 10/10 | 1e-4 |

Replicates the search within ~1.5 millinats on every row.
