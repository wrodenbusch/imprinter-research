# rf-phase-cfo: carrier offset, rotation vs the same per-sample phase added as a table

Family `94029d5474a3`, confirmation standard: fresh seeds 50-59, test split read at best
validation, 2,500 steps. Predicate `mean('cfo_rot vs phase_emb') < 0 and q < 0.05`: **False**
(the contrast separated in the other direction).

`rf-fullres-cfo` compared the rotation with a table of the record's offset value. The rotation
reads something that table does not: the per-sample accumulated phase (offset x position). Here
`phase_emb` is an additive EMBED table over that same per-sample phase (`cfo_turn`, 256 bins on
one turn), so both routes now carry identical per-sample information.

| contrast | mean (nats/sample) | t | won | q |
|---|---|---|---|---|
| cfo_rot vs phase_emb | **+0.00347** | +3.19 | 2/10 | 0.011 |
| phase_emb vs its other-record twin | −0.02704 | −31.02 | 10/10 | 7.4e-10 |
| cfo_rot vs seq | −0.02265 | −21.74 | 10/10 | 5.8e-09 |
| phase_emb vs seq | −0.02613 | −25.32 | 10/10 | 2.3e-09 |

The added per-sample phase table beats the rotation by 3.5 millinats/sample (8 of 10 seeds).
The rotation's advantage over the offset-value table (`rf-fullres-cfo`, −7.4) is therefore an
input effect: what helps is the per-sample phase, and rotation is one way to compute it. Given
that phase directly, an additive table does at least as well.

Arm means (test nats/sample): seq 2.99063, phase_emb_wrong 2.99154, cfo_rot 2.96798,
phase_emb 2.96450.
