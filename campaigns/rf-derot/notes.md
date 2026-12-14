# rf-derot: reference, the known offset removed from the signal before tokenising

Family `602671a9eeaa`, confirmation standard: fresh seeds 50-59, test split read at best
validation, 2,500 steps. Predicate `q('cfo_rot vs seq') >= 0.05`: **True**.

Pack `cfo8derot` is `cfo8` regenerated with `--derotate`: every record multiplied by
exp(−2πi·cfo·k) before normalising and quantising. Same seed, same draws, same labels; tokens are
identical wherever the offset is zero.

| contrast | mean (nats/sample) | t | won | q |
|---|---|---|---|---|
| cfo_rot vs seq (derotated pack) | +0.00048 | +1.67 | 3/10 | 0.13 |

With the offset removed, the offset rotation has nothing left to explain.

By seed, outside the harness (test nats/sample at best validation; different token streams,
same records and labels):

| derotated seq vs (cfo8 arm) | mean | t | won |
|---|---|---|---|
| seq | −0.06317 | −51.2 | 10/10 |
| cfo_rot | −0.04052 | −33.8 | 10/10 |
| phase_emb | −0.03705 | −31.7 | 10/10 |

Correcting the signal before tokenising is worth about 63 millinats/sample; giving the model the
phase recovers about 26 of them (roughly 40%). The rest is plausibly quantisation: once the
rotating signal is tokenised, the per-sample phase cannot undo the rounding.
