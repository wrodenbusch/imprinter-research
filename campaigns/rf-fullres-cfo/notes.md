# rf-fullres-cfo: carrier offset, rotation vs a full-resolution table

Family `c72f53484ebf`, confirmation standard: fresh seeds 50-59, test split read at best
validation, 2,500 steps. Predicate `mean('cfo_rot vs cfo_emb201') < 0 and q < 0.05`: **True**.

Round 3's table binned the offset (`cfo_q`, 201 integer values of 1e-4 cycles/sample) into 21 rows,
while the rotary arm reads the exact accumulated phase. Here `cfo_emb201` has one row per value,
so both routes carry identical information.

| contrast | mean (nats/sample) | t | won | q |
|---|---|---|---|---|
| cfo_rot vs cfo_emb201 | **−0.00737** | −4.54 | 10/10 | 0.0019 |
| cfo_emb201 vs its other-record twin | −0.01653 | −23.81 | 10/10 | 7.8e-09 |
| cfo_emb201 vs cfo_emb (21 rows) | −0.00019 | −0.16 | 4/10 | 0.88 |
| cfo_rot vs cfo_emb (21 rows) | −0.00755 | −6.41 | 9/10 | 0.00025 |

The rotation beats the same offset as a table at identical resolution by 7.4 millinats/sample;
table resolution beyond 21 rows is worth nothing measurable. Round 3's −8.2 was a route effect.
