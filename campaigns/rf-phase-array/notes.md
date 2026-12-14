# rf-phase-array: antenna steering, rotation vs the same per-sample phase added as a table

Family `b20352b7fb84`, confirmation standard: fresh seeds 50-59, test split read at best
validation, 2,500 steps. Predicate `mean('steer_rot vs phase_emb') < 0 and q < 0.05`: **False**
(not separable).

`phase_emb` is an additive EMBED table over the per-sample steering phase (`array_turn`, 256 bins
on one turn), the same quantity the rotary plane rotates by.

| contrast | mean (nats/sample) | t | won | q |
|---|---|---|---|---|
| steer_rot vs phase_emb | −0.00040 | −0.24 | 6/10 | 0.81 |
| phase_emb vs its other-record twin | −0.03210 | −19.78 | 10/10 | 2.8e-08 |
| steer_rot vs seq | −0.04148 | −18.06 | 10/10 | 3.0e-08 |
| phase_emb vs seq | −0.04108 | −19.06 | 10/10 | 2.8e-08 |

Rotation and an added per-sample phase table are indistinguishable here (both ≈ −41 millinats
over position alone). With `rf-fullres-array` (rotation beats the 121-row angle table by −14.7),
the gap there was what the model was given, per-sample phase vs the record's angle, not the route.
