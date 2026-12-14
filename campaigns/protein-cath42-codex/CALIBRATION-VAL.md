# Calibration, validation only (what the search may know)

The calibration campaign (`protein-cath42-calib`, family 6d2adce9d473, seeds 0-4) trained four
arms under the same model and schedule as search. Below are **validation** figures only:
`val_nats_tok` at each seed's best-validation step, mean over 5 seeds, and the paired
difference against `seq`. Search decides on validation; the test split is for confirmation.

| arm | coordinates | val nats/token (sd) | vs seq (paired sd) |
|---|---|---|---|
| seq | residue index (16 rotary planes) | 2.8411 (0.0011) | - |
| dihedral | + phi, psi (rotary, harmonics 1, 2) | 2.5222 (0.0016) | -0.3188 (0.0011) |
| dist-only | + pairwise C-alpha distance bias (32 x 1 A, key_offset 1) | 2.7393 (0.0065) | -0.1017 (0.0071) |
| ingraham-features | + distance bias + phi, psi as a 24 x 24 binned embedding | 2.5133 (0.0039) | -0.3278 (0.0044) |

`ingraham-features` vs `dihedral`: -0.0089 (sd 0.0042). The two arms differ in two ways (the
distance bias is added, and the torsions are embedded rather than rotated), so this does not
isolate either change.

The harness reproduced morphe's protein_v3 dihedral result through this pipeline (the
calibration gate passed). Measured cost: a rotary run is about 0.43 GPU-hours; a run with the
distance bias about 1.36 (the campaign charges 1.90 per distance-bias run; see TIMING.md).
