# CANCELLED 2026-10-30 — do not run. The question was already answered.

This round was built, validated and briefed in an afternoon, and its own gate review returned
**DO NOT RUN AS WRITTEN** for the best possible reason: the thing it set out to measure had been
measured, on this corpus, at the confirmation standard, by `chorale-r5-routes-confirm`.

The files are kept rather than deleted because the specs and the brief are the evidence for how
the mistake was made, and because the generator (`../make_scale_sweep.py`) still reads
`specs/base.json` as the chorale baseline it varies.

## The mistake, in one sentence

I believed `shuffled_field` permutes a coordinate's **alphabet** — relabelling which value means
which beat, which would leave the periodicity intact and so would *not* be a capacity control. It
does not. It permutes the values **among the record's present token positions**
(`imprinter/extract/fields.py:70-74`: `out[idx] = v2[rng.permutation(idx)]`, seeded per record).
On a near-uniform cycling quantity that destroys the periodicity *and* the within-step agreement
and leaves only the marginal — so it **already is** a matched-width table with a random key, which
is exactly what this round defined `beat_rand` to be. The only difference is that
`shuffled_field` samples without replacement and therefore preserves the marginal exactly.

`docs/RULES.md` had said so all along: *"Answers: is it the information, or the parameters and the
extra capacity?"* The claim went into `docs/GUESSES.md` and `docs/MEASURED.md` as well, where it
is now retracted in place.

**The lesson, which is cheap to state and was not cheap to learn: read a control's source before
claiming the control does not exist.** The primers disagreed with each other and I believed the
half I had just written.

## The answer, which is stronger than this round would have been

`chorale-r5-routes-confirm`, family `b09dd996d522`, fresh seeds 5-9, the **held-out test split**,
read at the best validation milestone. Eight routes, each with its own matched-width empty table:

| route | real vs baseline | empty table vs baseline |
|---|---|---|
| `centred_value` | −0.04169 | +0.00096 |
| `embed` | −0.04131 | **+0.01098** (t +3.15) |
| `fourier_diagonal` | −0.04016 | +0.00297 |
| `subbeat_value` | −0.03644 | +0.00172 |
| `tuned_temperature` | −0.03595 | +0.00258 |
| `value` | −0.03512 | +0.00415 |
| `feature_q` | −0.03201 | +0.00462 |
| `residual` | −0.02713 | +0.00600 |

Every empty table is on the wrong side of zero: a small **cost**, not a small benefit. Arm against
arm, `embed − embed_shuf` is **−0.05229 at t −30.9** with an MDE of 0.0047 — and that contrast was
**pre-registered in the family record and never written up**. Full write-up in `docs/RESULTS.md`,
"The empty table is worth nothing on the chorales, at eight routes".

## What was kept

Three things outlive the round:

1. **The `of` parameter on `constant` and `random_value`.** The gate built this round's seven-arm
   family and ran `Family.validate`, which refuses any CONTROL coordinate that does not name the
   coordinate it controls for. Neither extractor had an `of` parameter, so **`constant` — the
   documented floor of the control ladder in `COMMON.md` — could never be in any family at all**,
   and had not been, for as long as that guard has existed. Fixed, with a test.
2. **`tools/reread_contrasts.py`**, which produced the table above and, earlier the same day, four
   findings from round 6. Both results came from campaigns that scored a small fraction of the
   contrasts they ran.
3. **`random_value` itself**, demoted. Its docstring now says to reach for `shuffled_field` first
   and names the one case it still serves: a non-field coordinate on a fields-layout corpus, where
   `shuffled` is node-level and silently no-ops.

## What is still open

**Protein and Python have never had a capacity control of any kind.** DNA has only three-row
tables — 0.008% of the model — so its evidence is thin rather than conclusive. The GUESS is dead on
chorales and alive elsewhere; see the `capacity-only-twin` queue entry, which now scopes to those
two corpora and says to use `shuffled_field` rather than new code.
