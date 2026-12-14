# RF longer-training check of round 1 (10,000 steps, 4x the search): both effects survive, the absolute one shrinks

Family 64db7927f1df, seeds 30-34, validation, pack rf/sym8 (round 1's). Predicate **True**.
Finished 2026-12-10T07:21Z on card 6. Millinats per sample at best validation (= step 10000):

| contrast | mean | t | won | q |
|---|---|---|---|---|
| phase_emb vs phase_emb_shuf | -26.29 | -18.4 | 5/5 | 1e-4 |
| p8_rot vs p7_rot | -3.89 | -3.5 | 5/5 | 0.026 |

The gap over training (seed means, millinats):

| step | phase_emb vs shuf | p8_rot vs p7_rot |
|---|---|---|
| 2500 | -40 | -8 |
| 5000 | -33 | -6 |
| 10000 | -26 | -4 |

## Reading

1. Both of round 1's effects are still present at 4x the training, 5/5 seeds each.
2. Both shrink: the absolute symbol-phase table loses about a third of its edge from 2500 to
   10000 steps, the relative plane about half. The model learns part of what the coordinate
   gives it, slowly. Every arm was still improving at 10000, so the asymptote is not measured;
   on this trend the gap is not closing fast (roughly -7 millinats per doubling of steps).
3. Practical reading: the coordinate is worth a lot of training. phase_emb at 2500 steps
   (2.911) is about where the shuffle arm is at ~6500 steps.
