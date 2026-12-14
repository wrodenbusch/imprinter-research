# RF round 4c (search, 10,000 steps): each half of the grid position adds on top of the other

Family eacbdabd520e, seeds 30-39, validation, round 4b's specs at 10,000 steps, run across cards
0/1/5/6. Predicate **True**. Finished 2026-12-11T08:20Z.

| contrast | mean | t | won | q |
|---|---|---|---|---|
| both vs both_shuf (the predicate) | -67.90 | -3.6 | 10/10 | 0.01 |
| axial_gshuf vs both_shuf | -34.67 | -1.8 | 6/10 | 0.10 |
| gshuf_axial vs both_shuf | -50.43 | -2.8 | 10/10 | 0.03 |
| both vs axial_gshuf | -33.24 | -6.7 | 10/10 | 3e-4 |
| both vs gshuf_axial | -17.48 | -6.6 | 10/10 | 3e-4 |

Best validation per seed: both 3.571-3.591 (tight); axial_gshuf 3.595-3.634; gshuf_axial
3.576-3.604; both_shuf 3.599-3.754, still stuck at 10,000 steps on seeds 30 and 38 (3.75) and
partly 39 (3.66).

## Reading

1. **Longer training did not cure the stall for the all-shuffled arm**, but every arm with any
   real coordinate trained cleanly. The predicate's -68 is inflated by the stuck control seeds;
   against its unstuck seeds the gap is ~25-35.
2. **The clean evidence is the two "add the other half" rows**, which involve no stuck runs:
   real tables on top of real rotary are worth 33 (10/10, t -6.7); real rotary on top of real
   tables is worth 17.5 (10/10, t -6.6). Each kind of grid position adds information the other
   does not carry.
3. Superadditivity (round 4b's withdrawn claim) is still not established: it rests on the
   all-shuffled arm, which stalls.

Confirmation: rf-r4c-confirm family 1cbcc9f23a8c (seeds 40-49, test split), cards 0/1/5/6,
started 2026-12-11T08:21Z.

## Confirmation: CONFIRMED (family 1cbcc9f23a8c, seeds 40-49, test split, 10,000 steps)

Predicate True. Finished 2026-12-11T13:48Z. No stuck runs in any arm on these seeds.

| contrast | mean | t | won | q |
|---|---|---|---|---|
| both vs both_shuf | -32.30 | -7.1 | 10/10 | 1e-4 |
| axial_gshuf vs both_shuf | -0.89 | -0.2 | 4/10 | 0.9 |
| gshuf_axial vs both_shuf | -16.62 | -2.7 | 9/10 | 0.03 |
| both vs axial_gshuf | -31.41 | -10.3 | 10/10 | 1e-5 |
| both vs gshuf_axial | -15.68 | -3.1 | 9/10 | 0.02 |

With a clean control the decomposition reads directly: the tables alone are worth ~17, the axial
rotary alone ~1 (null), both together ~32. The rotary half is worth ~16 only when the absolute
half is real: on this grid relative position pays only once absolute position is supplied.
Superadditive (32 > 17 + 1), now on a clean control; the round 4b claim is restored in this form.
