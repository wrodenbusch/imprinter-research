# RF longer-training check of round 3 (10,000 steps): the rotation's lead over the table doubles

Family 687fa3e5a20d, seeds 30-34, validation, round 3's pack and arms. Predicate **True**.
Finished 2026-12-10T11:21Z on card 5. At best validation (step 10000):

| contrast | mean | t | won | q |
|---|---|---|---|---|
| cfo_rot vs cfo_rot_wrong | -29.77 | -38.8 | 5/5 | 3e-6 |
| cfo_rot vs cfo_emb | -16.71 | -55.1 | 5/5 | 1e-6 |

Gaps over training (seed means, millinats; cfo_emb vs wrong is derived, not a declared contrast):

| step | rot vs wrong | rot vs table | table vs wrong |
|---|---|---|---|
| 2500 | -26.2 | -8.5 | -17.7 |
| 5000 | -30.2 | -13.5 | -16.7 |
| 10000 | -29.8 | -16.6 | -13.1 |

## Reading

1. **Opposite of round 1's absolute coordinate.** The rotation's gain holds (~30) while the table
   carrying the same offset loses a quarter of its gain, so rotation-vs-table roughly doubles
   (-8.5 to -16.6). A model can slowly learn to use a per-record number given in a table; it
   does not catch up with being handed the offset as the rotation it physically is.
2. Every arm still improving at 10000; asymptote unmeasured.
