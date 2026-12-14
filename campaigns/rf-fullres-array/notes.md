# rf-fullres-array: steering phase, rotation vs full-resolution tables

Family `97315d3260b7`, confirmation standard: fresh seeds 50-59, test split read at best
validation, 2,500 steps. Predicate `mean('steer_rot vs steer_add121') < 0 and q < 0.05`: **True**.

Round 5's angle table used 25 five-degree rows over 121 whole-degree angles, while the rotary arm
reads the exact accumulated steering phase. Here `steer_add121` has the element table plus one
angle row per degree, so both routes carry identical information.

| contrast | mean (nats/sample) | t | won | q |
|---|---|---|---|---|
| steer_rot vs steer_add121 | **−0.01474** | −7.95 | 10/10 | 4.7e-05 |
| steer_add121 vs its other-record twin | −0.01500 | −9.79 | 10/10 | 1.7e-05 |
| steer_add121 vs steer_add (25 rows) | −0.00037 | −0.22 | 6/10 | 0.83 |
| steer_rot vs steer_add (25 rows) | −0.01512 | −7.26 | 10/10 | 6.3e-05 |

The rotation beats the same angle as tables at identical resolution by 14.7 millinats/sample;
finer angle rows are worth nothing measurable. Round 5's −14.5 was a route effect.
