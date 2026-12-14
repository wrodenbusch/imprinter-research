# RF round 2 (search): an estimated symbol phase is worth nothing; the true one is worth 35

Family 58760fa73d1a, seeds 10-19, validation only, pack rf/sym8est (SNR 0-20 dB). Predicate
**False**. Millinats per sample, negative better (baseline `seq` ~3.34 nats/sample):

| contrast | mean | t | won | q |
|---|---|---|---|---|
| phase_est vs phase_est_shuf (the predicate) | -0.12 | -0.2 | 6/10 | 0.86 |
| phase_true vs phase_est | -35.53 | -45.6 | 10/10 | 2e-11 |
| phase_est vs p8_rot | +5.75 | +12.5 | 0/10 | 9e-7 |
| phase_true vs seq | -35.41 | -65.2 | 10/10 | |
| phase_est vs seq | +0.12 | +0.2 | 4/10 | 0.86 |
| phase_est_shuf vs seq | +0.24 | +0.7 | 4/10 | 0.70 |
| p8_rot vs seq | -5.63 | -13.7 | 10/10 | |

## Reading

1. **The estimate is worth exactly nothing** -- not a degraded fraction of the true phase's 35
   millinats, but zero, and the free relative plane (p8_rot) beats it by 5.8.
2. **In hindsight, by construction.** The estimator (causal Oerder-Meyr on dequantised tokens)
   is a deterministic function of the tokens the model has already seen. It adds no information
   the model lacks; at best it saves computation, and at this scale the model evidently does not
   need that help. The true phase helps because it is NOT recoverable from the noisy prefix.
   The design question was mis-posed: "does an estimated coordinate survive" is only a real
   question when the estimator sees something the model does not (unquantised samples, a
   preamble or pilot, a higher sample rate, another antenna).
3. Round 1's true-phase gain replicates on a noisier pack (35 millinats at 0-20 dB vs 43 at
   5-20 dB), as does the relative plane (5.6 vs 5.2 beyond-control in round 1; 5.6 vs seq here).

## Consequence for the harness

The train/inference contract (ESTIMATED needs a measured accuracy) did not catch this, and could
not: 42% accuracy is not the problem. A coordinate computed from the predicted stream's own
prefix is an information-free coordinate regardless of accuracy. Worth a validator note: an
estimator whose inputs are a subset of the model's context can only save compute.

No confirmation (predicate False). Per-SNR breakdown not run: the overall effect is zero.
