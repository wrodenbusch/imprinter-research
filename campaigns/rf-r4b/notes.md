# RF round 4b (controls for round 4's `both`): relative and absolute grid position are complementary

Family 78842c073d1a, seeds 10-19, validation, pack rf/ofdm8x32. Predicate **True**. Finished
2026-12-10T23:58Z on card 1. Millinats per sample:

| contrast | mean | t | won | q |
|---|---|---|---|---|
| both vs both_shuf (the predicate) | -77.67 | -5.5 | 10/10 | 6e-4 |
| axial_gshuf vs both_shuf | -37.56 | -3.2 | 9/10 | 0.014 |
| gshuf_axial vs both_shuf | -24.42 | -1.9 | 7/10 | 0.092 |
| both vs axial_gshuf | -40.11 | -9.1 | 10/10 | 2e-5 |
| both vs gshuf_axial | -53.25 | -9.8 | 10/10 | 2e-5 |

Per-seed best validation: both 3.660-3.693 (identical to round 4's both: same seeds, deterministic);
axial_gshuf 3.706-3.729; gshuf_axial 3.709-3.777; both_shuf 3.719-3.827, stuck on seeds 12 and 15.

## Reading

1. **The joint gain is not capacity.** With every coordinate shuffled, the same machinery lands
   where round 4's single halves did (~3.72-3.75 when it finds the structure, ~3.82 when stuck).
   The -78 mean is inflated by two stuck shuffle seeds; against its unstuck seeds the real gain
   is ~45, still 10/10.
2. **Superadditive.** Either half real with the other shuffled sits at ~3.72, no better than a
   single half in round 4; only both real together reaches 3.68. Relative offsets (rotary on t
   and f) and absolute grid positions (pilots and guards sit at fixed rows/columns) each need
   the other to pay. This is the image round's question answered for a grid that actually has
   both kinds of structure, with each axis properly provisioned (16 planes).
3. Mixed arms mostly cure the stuck-training problem (axial real: 0/10 stuck).

Confirmation: rf-r4b-confirm family 56a2d878bab8 (seeds 20-29, test split), card 1, started
2026-12-10T23:59Z.

## Confirmation: NOT CONFIRMED (family 56a2d878bab8, seeds 20-29, test split)

Predicate **False**. Finished 2026-12-11T04:41Z on card 1.

| contrast | mean | t | won | q |
|---|---|---|---|---|
| both vs both_shuf | -23.03 | -2.6 | 8/10 | 0.08 |
| axial_gshuf vs both_shuf | -10.56 | -1.9 | 8/10 | 0.2 |
| gshuf_axial vs both_shuf | -0.59 | -0.1 | 5/10 | 0.9 |
| both vs axial_gshuf | -12.47 | -1.1 | 7/10 | 0.4 |
| both vs gshuf_axial | -22.43 | -3.9 | 9/10 | 0.02 |

Per-seed best validation: both reaches the ~3.68-3.70 level on 6/10 seeds (20-23, 27, 29) and
lands at 3.71-3.76 on the other four; both_shuf 3.714-3.760 with no stuck seeds this time.

So the search's "both always reaches 3.68" was luck of seeds 10-19: `both` is bimodal too, just
less often stuck. The direction holds (8/10, -23) but at 2500 steps training instability, not the
coordinates, decides most of the variance on this grid. The superadditivity claim in Reading 2
above is withdrawn pending a design that removes the bimodality (longer training, or a schedule
that does not stall), not re-asserted.
