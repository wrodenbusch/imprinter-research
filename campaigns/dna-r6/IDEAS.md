# Operator's ideas — round six, DNA

Stage 0 of `docs/AUTORESEARCH-PROTOCOL.md`: **every idea below needs a verdict line in
`notes.md`** reading `tested`, `rejected` or `deferred`, with a reason. These are the operator's
questions, not a ranking, and a reasoned `rejected` is a perfectly good answer — three of round
four's most useful findings came from an agent explaining why a proposed arm could not work.
Nothing here is enforced by the harness.

---

## I1. Does the route rule predict, or only describe?

The primer says *rotation for relations, embedding for absolutes*. Everything supporting that
sentence was measured **after** the fact. This corpus makes it predict: the reading frame is
arbitrary per sequence (measured — GC by position mod 3 is 53.85 / 53.89 / 54.01), so the rule
says `codon_rot` beats `codon_emb` here, which is the reverse of the chorales.

**Do not treat this as settled before you measure it.** The counter-argument is strong: a
transformer can *bind* to a tag that is arbitrary across sequences but stable within one. After
ten or twenty bases the codon statistics identify the frame, and from there three embedding rows
are a usable within-sequence coordinate. A Markov model cannot bind; a transformer can. So the
two routes are two live hypotheses and the interesting outcome is whichever one happens.

If `codon_emb` *does* work, the thing worth reporting is not the number but the mechanism: show
that it needs context to work, e.g. by measuring per-position loss over the first 30 bases of
each sequence and asking whether the embed arm's advantage grows with position while the
rotation's is flat from the start. **That measurement would be the round's best result**, because
it would be direct evidence of binding rather than an inference about it.

## I2. Is the standard baseline wrong for short sequences, and by how much?

Only 7 of the 16 geometric planes at base 10000 complete a rotation inside 200 bases and 6 turn
less than one radian across the entire sequence. `seq40` is the corpus-matched alternative.

Two separate questions, and please keep them separate:

* **Is `seq40` a better baseline on this corpus?** If it is, every imprint arm must be read
  against it, and an effect measured against `seq` may be the imprint compensating for a
  mis-sized position encoding rather than adding anything.
* **Does the answer generalise?** Round four found the same mis-sizing on the chorales. If base
  sizing matters this much, "audit the baseline's spectrum against the data's length" is a primer
  rule and not a quirk of two corpora. That is a Stage 8 lesson.

## I3. The specificity control is the data — use it, and read it carefully

Run whatever works on coding against the intergenomic pack. Codon phase should pay on the first
and do nothing on the second.

**Do not read the control as "harder corpus versus easier corpus".** Measured: intergenomic has
*more* total headroom (53 millinats of 6-mer structure against coding's 46) and stronger
nearest-neighbour structure (30.5 millinats at lag 1 against 25.9). What it lacks is the comb —
mutual information at lag 3 is 1.4 millinats against coding's 6.1, and at lags 6/9/12 it is flat.
So the control isolates *periodicity*, which is exactly what we want, but a difference in
absolute loss between the two packs means nothing.

## I4. Is the comb at 3 the same thing as the comb at 21?

Period 3 is codon structure. ~10.5 bases is the helical twist, and 21 is two exact turns. The
measured comb shows 3.4 millinats at lag 21 — real, but lower than lag 3's 6.1 and possibly just
the period-3 comb showing through (21 is a multiple of 3). **Before claiming a helical effect,
show that lag 21 carries something lag 3 does not.** Candidate: compare lag 21 against lags 20 and
22, neither of which is a multiple of 3; if 21 is not special among its neighbours, the helix is
not visible in this data and `helix_rot`/`helix_emb` are measuring nothing.

## I5. Can the combination beat the better single route?

Stage 6b. `codon_both` ships as a starting point, and if `codon_rot` and `codon_emb` both pay
there is a real question about whether they carry the *same* information through two doors or
different information. Compare the stack against the **better single arm**, never against the
baseline — a stack beating the baseline attributes nothing.

Worth trying beyond the shipped arm: codon phase through the new routes (`QK_SUM` query side was
the chorales' best new finding, `VALUE_SUM` has never been measured against anything). This round
and round five are running simultaneously, so if a route shows itself there it is worth one arm
here.

## I6. The control that would falsify the frame measurement

Re-randomise the phase labelling per sequence — `(index + r) % 3` with `r` drawn per record — and
run the embed arm on it.

The measurement says the frames are *already* arbitrary, so this arm should be statistically
indistinguishable from `codon_emb`. **That makes it a check on the measurement rather than a new
experiment**, and it is worth one arm precisely because the whole prediction in I1 rests on that
one GC table. If the re-randomised arm is *worse* than `codon_emb`, then the frames are partly
aligned after all, the GC table missed it, and I1's prediction needs rewriting.

## I7. What is the headroom, really?

I measured 46 millinats of 6-mer structure in coding and wrote the brief around it. **The probe
then found the model passes that in about 100 steps** and keeps going, so the 6-mer figure is a
floor on what the model finds, not a ceiling. Establish the real number: converged baseline loss
against the order-0 entropy of 1.3825, and how much the five seeds disagree.

**This is the gate for the whole round.** If the five-seed spread on the baseline is larger than
the effect a codon imprint could plausibly produce, say so in `notes.md` and change the design —
more seeds, a longer schedule, a larger evaluation set — rather than running the arms and
reporting a null. A null that the design could never have avoided is not a result.

## I8. Classification, not just next-token loss

This dataset exists for a **classification** benchmark: coding versus intergenomic. The harness
measures language-modelling loss, so this round is next-token loss only — which is a fair test of
imprinting and not what the dataset is for.

Say what it would take. Specifically: does a codon-phase imprint help a classifier more than it
helps a language model? There is a reason to think it might — the discriminative signal *is* the
periodicity, where for next-token loss the periodicity is one small part of a mostly-local
prediction problem. **Do not build it in this round**; write down what the harness would need, and
flag the leakage trap: a GC-content coordinate would encode the label almost perfectly and produce
a spectacular, meaningless classification result.

## I9. Anything you learned about imprinting in general

Stage 8, and not optional. This round is the first where the primer's rule makes a falsifiable
prediction before the runs, and the first corpus imprinter builds itself from a pinned public DOI.
Both belong in the lessons whichever way the numbers go — including "the rule failed to predict",
if that is what happens.
