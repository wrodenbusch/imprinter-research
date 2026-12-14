# Ideas for this campaign

**I1 is the operator's own argument and the reason this campaign exists.** Everything else
supports or attacks it.

Each idea needs a line in `notes.md`: `I<n> tested: <family id and number>`,
`I<n> rejected: <why>` or `I<n> deferred: <what it would cost>`. **A reasoned rejection counts
as fully as a test.** `imprint space` reports which are still open.

Read first: `docs/ROUTES.md` (five routes now, and the `POS_SHIFT` section is about this
campaign), then `docs/AUTORESEARCH-PROTOCOL.md`.

---

## I1 — can a coordinate pay with NO fine-tuning, if it speaks a language the model knows?

**The question.** Everything this project has measured says a coordinate is worth roughly what
the model is allowed to reorganise around it:

| regime | the structure coordinate is worth |
|---|---|
| frozen pretrained | **-0.008** — slightly *worse* than nothing |
| fine-tuned pretrained | **0.071**, confirmed on test |
| trained from scratch | **0.226**, confirmed on test |

And round three's CPU measurement sharpened it: the pretrained model's predictions leave about as
much structural information unused as a from-scratch model's do, but it *realises* about half of
what a fixed scorer can find where a from-scratch model realises about twice. **The binding
constraint on a pretrained backbone is absorption, not information.**

So the default conclusion is "coordinates need fine-tuning", and this campaign exists because
there is exactly one mechanism that could escape it.

**Why the frozen case failed, and why that reason is route-specific.** EMBED, LOGIT_BIAS and
QK_SUM all hand the model a quantity it was never trained to read. `W_q(x + e)` lands wherever
it lands; the model must *learn a reading* of `e`, and learning needs weight updates. That fully
explains -0.008 — and it is an argument about those routes, not about attention.

**A rotation is different in kind.** ProGen2's heads were pretrained to use position-induced
angle differences in `q·k`; "closer in angle, attend more" is machinery the frozen weights
already implement. So don't add a new input — **move the token along the position line the model
already reads.** `Site.POS_SHIFT` makes the angle `(t + λ·c_t) · inv_freq`, so the relative angle
between two residues becomes `(t_i − t_j) + λ(c_i − c_j)` and the model perceives the pair as
nearer or further than their chain separation. Nothing new has to be read.

**It trains one scalar, or none.** That is what makes a frozen result here interpretable rather
than an adapter in disguise. With `learned=True` the only parameter is λ; with `learned=False`
the arm trains *nothing at all*, so any gain is pretrained weights using a fact they were never
given. One number cannot overfit 18,000 structures. The published frozen-backbone designs train
5–22M adapter parameters (LM-Design, arXiv:2302.01649) and answer a different question.

**What either outcome buys.** A gain with nothing trained means structure conditioning needs no
fine-tuning — the only regime where the chunk-cache work (`docs/SPLICE-DESIGN.md`) has a
customer. A null closes the no-fine-tuning path with a real number, on the one route whose
mechanism predicted it should work, instead of on the route that provably could not.

## I2 — the scale is the whole experiment, and the model is more fragile than anyone thought

**Measured before this campaign shipped, and it changed the design twice.** At step 0, nothing
trained:

    frozen, untouched                     2.4238 val nats, accuracy 0.248
    + burial shift at scale 0.5           2.9090 val nats, accuracy 0.093   (chance is 0.05)

Burial runs 0–40 with spread 5.7, so scale 0.5 injects about ±3 residues of per-residue jitter —
and **±3 residues destroys the model.** A pretrained model's position angles are load-bearing in
a way nothing here had tested.

So the supplied arms are: a learned λ **starting at 0** (bit-identical to the baseline, so λ can
only move if moving helps), and fixed λ of 0.01 and 0.05 implying sub-residue displacement.

Your job is to find the shape of that curve. Is there *any* λ that helps? Where does harm begin?
Is the useful region so narrow that it is indistinguishable from zero — which would be a clean
null — or is there a genuine optimum? **Centre the coordinate before scaling** if you sweep: a
constant shift changes no relative angle, so only the spread matters, and subtracting the mean
makes the clamp behave.

## I3 — which coordinate, given a shift carries only one dimension

A per-token shift is one number per token, so it can express *one* dimension of structure and
**not** arbitrary pairwise closeness. Two residues get the same effective separation as any other
pair with the same shift difference. Genuinely pairwise structure wants LOGIT_BIAS or QK_SUM.

The supplied arms use **burial** because round three measured it as the most informative cheap
channel (residual information 0.048 standalone, 0.021 after the pretrained prior) and because its
differences read as "similar depth in the fold". But burial is not obviously the right choice:
what you want is a scalar whose *differences* mean "these two residues belong together". A
coordinate along the protein's principal axis, or position within a secondary-structure element
(`sse_off` is in the pack), may be better. Argue for one and test it.

## I4 — attack it: is this just position noise acting as a regulariser?

The honest alternative explanation for any small gain. Jittering positions is a perturbation, and
perturbations sometimes help for reasons that have nothing to do with the information carried.

The control is `shuffled_field`: the same coordinate's values permuted among the present rows,
identical absence pattern. **If a shuffled burial shift helps as much as the real one, the result
is noise injection and not structure.** This control is not optional here — it is the difference
between a finding and an artefact, and this campaign is more exposed to it than any other in the
project because the mechanism is literally "move things around a bit".

## I5 — the fix that just landed, and what it implies for everything measured here

While building this campaign, a bug surfaced: ProGen2's position angles were computed by
`torch.einsum`, which autocast runs in bfloat16, so **the angles carried errors up to 1.64
radians** — a quarter turn. Computing them in float32 moved a frozen model from 2.486 to 2.424
with nothing trained.

Two consequences you should chase, because they are cheap and they bear on the whole project:

1. **Did the structure coordinate partly pay for broken position?** Every pretrained protein
   result was measured against a degraded baseline. Both arms of a contrast carried the same bug,
   so the contrasts stand — but if a coordinate was compensating, its gain should *shrink* now.
   One family on the fine-tuned backbone would tell us, and the confirmed 0.071 is at stake.
2. **How much precision do the angles actually need?** You now know a quarter-turn error costs
   0.062 nats. That is a sensitivity curve worth one cheap family, and it is directly relevant to
   I2: both questions are "how much can you perturb a pretrained model's position before it
   breaks", approached from opposite sides.

## I6 — the moonshot: what else is the model already fluent in?

I1's whole argument generalises beyond position. The route works (if it works) because it reuses
machinery the pretrained weights already have. **What else did pretraining install that a
coordinate could speak through?**

Candidates nobody here has thought about properly: the attention *temperature*; the residual
stream's scale, which LayerNorm's learned gain already modulates; the token embedding's own
direction space, where a coordinate could move a token toward a residue type it resembles rather
than adding an orthogonal vector. One moonshot this round. Say what pretrained machinery it
reuses and why the frozen weights would already know how to read it.

## I7 — combine what works; find the best stack for this dataset (operator, added mid-campaign)

**Requested by the operator, and the measurement says it is needed.** Across round four's three
campaigns: of 18 distinct protein arms **17 carried exactly one coordinate and none carried
two**; of 39 chorale arms, 35 carried position plus one thing. Every campaign asked "which
single mechanism helps" and none asked **"what is the best we can do on this dataset"**.

That is a gap I created: the protocol's "differ in exactly one thing" rule is right for
attributing a cause and it crowded out the combination question. Stage 6b now exists for it.

**What to do.** Take every coordinate that cleared its screen, each through the route that suited
it, and run them **all at once**. Compare against the **best single arm**, not the bare baseline
— beating the baseline is already known.

**Why the answer is not obvious.** On the chorales, beat through the embedding and beat through
rotary each helped, and **together they were no better than the embedding alone**: the same
information arriving twice. So the live hypothesis is that gains OVERLAP, and all three outcomes
teach something — the stack wins (the coordinates carry different information, and that is this
dataset's real headroom), ties (one mechanism already captures the rest), or loses (capacity or
optimisation interference, and the best configuration is deliberately minimal).

**Be precise about what a stack can and cannot claim.** It differs from the best single in
several things at once, so it attributes nothing. Its hypothesis must be about the configuration
as a unit — "this is the best configuration found" — and must not imply any member is
responsible. If the stack wins, a **drop test** (remove one member at a time) is the
one-thing-at-a-time contrast that does attribute, at one arm per member.

**On this corpus specifically:** with a frozen backbone the stack question is sharper, because each member still trains at most one scalar. If several sub-residue shifts on different quantities each help slightly, their sum may be the only thing that clears the floor -- and a stack of zero-parameter arms is still a zero-parameter arm, which is what makes a frozen result interpretable at all.

---

## Not ideas: constraints

- **Card 5 only**, one card. Never card 7, never a card running another project's job.
- The backbone is **ProGen2 frozen** (`progen2_frozen`): only the imprint trains, and for the
  `pos_shift` arms that is one scalar or none. `nostruct` trains nothing at all, so it is a
  genuine zero-parameter reference.
- **Screens are truncated to 700 of 2000 steps**, lr schedule unchanged, so a screen is a
  bit-identical prefix of a full run.
- **`hours_per_run` is declared at 0.75 and is a guess, not a measurement.** Measure it in your
  first family and say so in `notes.md`; round three's protein campaign declared 0.75 against a
  measured 1.47 and overran its budget silently.
- **`campaign.json` is pinned** in the run root; the harness refuses to propose or run if it
  changes, naming the changed setting. Need different terms? Say so in `notes.md` and ask.
- **Edit the campaign's own `components/`, never `/home/will/imprinter-m1`.** The library there
  is shared with two other live campaigns, and a change to it lands under their runs too. If the
  harness refuses something you need, say so in `notes.md` and ask rather than patching it —
  this round already had one agent (correctly, and with tests) implement a missing feature in the
  shared tree because a supplied arm needed it, and that is a provenance problem even when the
  code is right.
- **Stage 8 is not optional.** End with `## Lessons for the primer` in `notes.md`. This campaign
  is the first to measure `Site.POS_SHIFT` at all, and its section in `docs/ROUTES.md` is written
  from algebra. Corrections are the most valuable thing you can produce.
