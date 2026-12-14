# RF round 4 (search): OFDM grid -- neither half separates alone; the two together are worth ~45

Family cae65231a4ee, seeds 10-19, validation, pack rf/ofdm8x32. Predicate **False** (the grid
table half fails). Finished 2026-12-10T09:02Z on card 1. Millinats per sample:

| contrast | mean | t | won | q |
|---|---|---|---|---|
| axial vs axial_shuf | -9.00 | -3.3 | 9/10 | 0.026 |
| grid_emb vs grid_emb_shuf | -9.78 | -0.8 | 5/10 | 0.45 |
| axial vs grid_emb | -4.12 | -0.9 | 5/10 | 0.45 |
| both vs axial | -42.67 | -9.3 | 10/10 | 3e-5 |
| both vs grid_emb | -46.80 | -9.4 | 10/10 | 3e-5 |
| axial vs seq | -27.46 | -1.7 | 7/10 | 0.29 |
| grid_emb vs seq | -23.33 | -1.5 | 6/10 | 0.33 |
| axial_shuf vs seq | -18.46 | -1.1 | 4/10 | 0.40 |
| grid_emb_shuf vs seq | -13.55 | -1.1 | 7/10 | 0.40 |

## Reading

1. **Bimodal training, not noisy effects.** Validation curves split: a run either finds the
   grid structure around steps 900-1500 and ends near 3.71-3.74, or stays stuck near 3.83-3.84.
   seq gets stuck on 3/10 seeds (13, 15, 10 partly), grid_emb_shuf on 1/10 (15). The single-half
   contrasts are dominated by which runs got stuck, hence the huge sds.
2. Among runs that found the structure, axial, grid_emb and their shuffles all end at about the
   same level (3.70-3.74): one half alone adds little beyond seq once the structure is found.
   It mainly makes finding it more reliable (axial: 0/10 stuck).
3. **both is in a different place**: every seed 3.66-3.69, ~43 below either half, 10/10. But
   both has no capacity twin in this round (both_shuf was not declared), and it carries twice
   the extra machinery of either half. So this is NOT yet evidence that relative + absolute
   are complementary; it may be capacity.

## Follow-up needed (not run)

A both_shuf twin (both axes, rotary and tables, each within-record shuffled), plus the two mixed
arms (axial + grid_emb_shuf, axial_shuf + grid_emb) to tell which half carries the joint gain.
No confirmation (predicate False).

Follow-up running: campaign rf-r4b family 78842c073d1a (both, both_shuf, axial_gshuf,
gshuf_axial; seeds 10-19), card 1, started 2026-12-10T20:35Z. User-approved.
