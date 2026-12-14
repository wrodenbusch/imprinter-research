# Ideas for this campaign

**I1 is the lead question and the reason this campaign exists.** The rest are real ideas, not
filler, and each needs a written verdict.

Each idea needs a line in `notes.md`: `I<n> tested: <family id and number>`,
`I<n> rejected: <why>` or `I<n> deferred: <what it would cost>`. **A reasoned rejection counts
as fully as a test.** `imprint space` tells you which are still open.

These are **not the whole campaign.** Roughly half the budget should go on ideas nobody here has
had yet; stage 4 of the protocol is how you get them. A chorale run costs **three minutes**, so
a bad idea is the cheapest thing in this project — screen widely.

Read first: `docs/ROUTES.md`, then `docs/AUTORESEARCH-PROTOCOL.md`.

**You are standing on a finished grid.** Round three measured `beat`, `step`, `voice` and
`steps-to-end` against `pos` through all three old routes at five seeds. Do not re-measure it;
read it in `ROUTES.md` and build on it.

---

## I1 — the first measurement of the fourth route

`Site.QK_SUM` adds a learned vector to the query and/or key after the rotation. It was built
yesterday and **nothing has measured it.** You are the first, and this corpus was chosen for the
job because a run costs three minutes here and half an hour on the proteins, and because `beat`
already has a five-seed number through the other two routes to compare against.

The algebra. Expanding the attention logit:

    (q + a_i) . (k + a_j)  =  q.k  +  q.a_j  +  a_i.k  +  a_i.a_j

- `q.k` — the content term.
- `q.a_j` — **content-dependent**: the query decides how much it cares about the key's
  coordinate. A scalar added after `q.k` provably cannot express this. It is Shaw et al.'s
  mechanism (arXiv:1803.02155) and therefore Music Transformer's, on this exact dataset.
- `a_i.k` — the mirror term.
- `a_i.a_j` — a scalar from the two coordinates alone, which is what `Site.LOGIT_BIAS` computes.

`to_q` and `to_k` decide which terms exist, so the supplied arms are `beat` through the new route
three ways — both sides, key only, query only — beside `pos` and the measured embed arm.

**What settles something.** TUPE (arXiv:2006.15595) says both cross terms are noise and only
`a_i.a_j` earns its place; Transformer-XL (arXiv:1901.02860) parameterises all four. Four runs
on this corpus decides it, and nobody has.

**Known numbers to beat.** Against `pos`: beat through embed **-0.044**, through rotary
**-0.032**, as a pair bias on the logit **-0.015**, all at five seeds. If the new route lands
near the bias number it is the bias route at 8% of the cost; if it lands near embed it is doing
something the bias route cannot.

**Measured cost:** 89.5 ms a step against the baseline's 83 — eight per cent, not the bias
route's eleven times. Confirm that on your own arms and say if it is wrong.

## I2 — a sinusoidal coordinate, which is the route's natural form

The one thing `QK_SUM` lacks that rotary has for free is **translation invariance**: `a_i.a_j`
depends on the pair `(i, j)`, not on `i - j`, so a learned table does not generalise across
distances.

**Unless the coordinate is a sinusoid.** The dot product of two sinusoidal position vectors
depends only on their offset — the classical observation about the original Transformer's
encoding. So a *fixed sinusoidal* `a_i` through this route gives a genuinely relative positional
term, at full kernel speed, with no learned table to memorise.

That is buildable without a harness change: `@api.injection(hook="qk_sum")` in your own
component file. It is the arm I would most want to see after I1, and it connects to the faithful
sinusoid question this corpus already has open from the Music Transformer comparison.

## I3 — does the new route reach what beat's embed edge represents?

Round three found something precise: beat helps through embed **and** rotary, the two together
are **no better than embed alone**, and embed's 0.012 edge is the part rotary cannot express —
*which* beat the query is on, as opposed to how far apart two beats are.

`QK_SUM` can carry both in principle: `a_i.a_j` is relational, and `q.a_j` lets the query read
the key's absolute phase through its own content. So: does the new route alone match embed, or
does it land at rotary's number? And is `embed + qk_sum` additive where `embed + rotary` was not?

A clean answer here would tell us what the four terms actually buy, which no paper in the corpus
states for a non-position coordinate.

## I4 — is 16 rows the right table, or is beat two coordinates?

The grid says sub-beat (4 rows) is worth **-0.044** and full beat-in-bar (16 rows) **-0.044** —
the same, within noise, from a quarter of the parameters. And quarter-in-bar (4 rows, the other
factorisation) is worth only -0.005.

So most of beat's value is in *where in the quarter-note* you are, not *which quarter of the
bar*. That is a decomposition, and it suggests the coordinate to feed any route is the narrow
one. Worth one family: does the narrow coordinate do as well through the new route too, and does
a factored 4x4 beat beat a joint 16?

## I5 — attack the premise: can the model already infer beat?

The whole grid rests on "beat is not readable off `pos`". That is inferred from beat helping,
not shown directly. If it were readable, the gain would be something else — a better
conditioning path, an easier optimisation — and the project's central claim about this corpus
would be about optimisation rather than information.

Cheap tests: `imprint lookup` on beat (CPU, no model) says how much beat predicts alone. Does a
*deeper* or *wider* position-only model close the gap without beat? Does beat still help when
`pos` is given more planes? A null here is as valuable as anything else in the campaign.

## I6 — the moonshot: a fifth route

`docs/ROUTES.md` ends with directions nobody has costed: multiplicative gating of attention
scores rather than additive; the coordinate choosing among several q/k projections; a coordinate
added to the **values** rather than the keys, so it changes what is retrieved rather than who
attends; modulating LayerNorm's gain. The fourth route came from someone asking "what if you
added instead of rotating?" once, in passing — that is the whole generator.

One moonshot this round. Generate your own rather than taking one from the list, say what it
would let the model represent that none of the four can, and if it needs a harness change, say
what the hook would look like rather than working around it.

## I7 — rotary is not one thing: sweep its own knobs (operator, added mid-campaign)

**Requested by the operator.** The grid treats "rotary" as a single route, and it is not. One
`RotaryAllocation` exposes nine things nobody here has varied, and `pos` is one arbitrary point
in that space: 16 planes, geometric spectrum, base 10000, fixed (not learned), no presence term,
every layer, every head. There is no measurement anywhere in this project saying any of those is
the right setting — they were copied from the project this harness reproduces.

The knobs, with what each would mean on this corpus:

| knob | what varying it asks |
|---|---|
| `planes` | 16 is a guess. Partial-rotary work (arXiv:2603.11611) finds ~10% of dimensions matches full RoPE. Does `pos` need 16, or does 4 do as well — and if so, **the spare planes are free for beat** at no cost. |
| `spectrum` | `geometric` spreads periods from 6.28 up to ~35k tokens. `ladder` learns the step per plane. `period` / `harmonic` put a plane at an exact cycle. Round three found a harmonic at the bar's period worth -0.032 while geometric step was worth **+0.011** — the spectrum mattered more than the route. |
| `base` | 10000 sets the frequency spread. The whole NTK/YaRN literature is about changing it. A chorale is 640 steps, not 35,000 tokens: **most of `pos`'s planes are tuned for distances this corpus does not contain.** A smaller base packs the spectrum into the range that exists. This is the variation I would try first. |
| `learned` | `pos` is fixed. Letting the frequencies train was tried once as a moonshot (ladder, 8 planes) and was worth +0.013 — but on *extra* planes, not on position's own. Does a learned spectrum beat a fixed one when it replaces rather than adds? |
| `presence` | A learned angle added wherever the value is present. Untouched here, and this corpus has no absent values, so it is a near-free extra parameter — which makes it a good null control: if it helps, something is wrong with the comparison. |
| `layers` | A plan string, one character per layer: `'110000'` rotates in the first two only. **Completely untested in this project.** Position early and metre late, or the reverse, is a real hypothesis about where in the stack each is used. |
| `heads` | A head range. Half the heads carrying sequence and half carrying metre is how EliteKV (arXiv:2503.01586) describes what heads do anyway — each has an intrinsic frequency preference. **Also completely untested.** |
| `offset_on` | A learned constant added where a boolean coordinate is true. One arm in the whole project ever used it. |
| `decay` | Weight-decaying the step tables. Known to be the wrong setting; a cheap confirmation. |

**How to spend this without burning the budget.** Do not sweep nine knobs one at a time — that
is the increment trap stage 4 warns about. Pick the three where the *mechanism* says something
should change: `base` (the frequency range does not match the corpus length), `planes` (is 16
load-bearing, and are the rest free), and `layers` or `heads` (nothing is known at all).
A run is three minutes; a nine-arm two-seed family is under an hour.

**Why this matters beyond this corpus.** If `pos` turns out to be a badly-chosen baseline — too
many planes, a frequency range tuned for a context 50x longer than the data — then **every
number in the grid is measured against the wrong reference**, including the ones this campaign
is built on. That is the most valuable thing you could find, and it is worth checking before you
spend the rest of the budget comparing coordinates against it.

## I8 — a computable marker: cheap on a CPU, expensive for a network (operator, added mid-campaign)

**Requested by the operator, and it is the sharpest version of this project's whole premise.**

Everything else in this file asks *which route* carries a coordinate. This asks *what kind of
coordinate is worth carrying at all*, and gives a principled answer: **something the data
determines, that a CPU computes in microseconds, and that a fixed-depth transformer provably
cannot compute at all.**

The theory is settled and in the corpus. A transformer with log precision can be simulated by a
**constant-depth** threshold circuit (arXiv:2207.00729, arXiv:2106.16213, arXiv:2308.03212). A
constant-depth circuit cannot do an unbounded number of sequential steps. So the whole class of
quantities requiring **iteration** — propagation, closure, exact counting over long spans,
canonicalisation under a group — is outside what the network can derive at any width, however
much data you give it. Meanwhile `numpy` does it in a loop.

That is a much stronger justification than "the model probably cannot infer this". It is a
reason the coordinate *must* help if it is relevant at all — and if it does not help, that is a
far more interesting null than another redundant coordinate coming back at zero.

**Candidates on this corpus, roughly in order of how much I would want to see them.**

1. **The harmony.** The pitch-class set of the notes sounding now, canonicalised under
   transposition — root and chord quality, or a set-class index. On a CPU: sort four numbers
   mod 12 and look up a table. In-network: exact modular arithmetic across four token positions,
   then a canonical form under a group action. This is the thing a chorale *is about* and the
   model has never been told it.
2. **Counterpoint legality.** Is there a parallel fifth or octave between any pair of voices
   between the previous step and this one? Six pairs, two steps, exact intervals mod 12 — a rule
   Bach obeys, cheap to check, and a conjunction of exact comparisons is exactly what a
   threshold circuit of fixed depth does badly.
3. **Something genuinely iterative.** Cumulative count of accidentals so far; whether the piece
   has modulated (a running key estimate, which is a sequential filter); the number of distinct
   pitch classes used so far. These are the clean theory cases: no fixed-depth circuit computes
   a running aggregate over an unbounded prefix.
4. **Distance to the next phrase boundary**, if you can compute one. Unlike `steps-to-end` —
   which round three found worthless — a *phrase* boundary is musically real.

**The trap, and the harness check that catches it.** This corpus is step-major, four voices per
step, so a chord computed from *all four voices at the current step* includes the note being
predicted. That is a leak, and `imprint propose` will refuse it (`LOOKAHEAD`) — but design
around it from the start: use **the previous complete step's harmony**, or only the voices
already emitted at this step. The `shift` parameter on the `field` extractor is how the existing
coordinates handle exactly this.

**Screen it for free before spending a single GPU-second.** `imprint lookup` is CPU-only and
scores how much a coordinate predicts on its own. A marker a lookup table cannot use is almost
never one a model will — and here that screen is not just cheap, it is the *right* instrument,
because the claim is precisely that the information is real and the network cannot get it.

**Then the experiment that makes it a finding.** Pair every marker with its `shuffled_field`
twin, so the claim is about the marker's *values* and not about its presence. If a marker helps
and its shuffled twin does not, you have found a quantity the model needed and could not
compute. **That is the result this project exists to produce,** and nothing in nine families so
far has been one.

## I9 — combine what works; find the best stack for this dataset (operator, added mid-campaign)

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

**On this corpus specifically:** you have beat/sub-beat through four routes, the metrical-phase findings, and the QK_SUM results. Stack the winners across DIFFERENT coordinates (beat phase + step + whatever the bias route contributed), not the same coordinate through several routes -- you have already shown that second kind overlaps.

---

## Not ideas: constraints

- **Card 4 only**, one card. Never card 7, never a card running another project's job.
- **Screens are truncated to 1200 of 2500 steps.** Best validation lands at step 300–500 for
  every `pos` arm. The learning-rate schedule is unchanged, so a screen is a bit-identical
  **prefix** of a full run.
- **20 hours at 0.045 h a run is about 440 runs.** This is the cheap corpus; the constraint on
  you is ideas, not compute. A bias-route arm still costs 0.5 h, so budget those separately.
- **An arm with no coordinates is POSITION-FREE, not a baseline.** Measuring against it is how
  this corpus produced a 0.203-nat result that was mostly a position-free model acquiring
  position. `pos` is the baseline.
- **`campaign.json` is pinned** in the run root; the harness refuses to propose or run if it
  changes, naming the changed setting. Need different terms? Say so in `notes.md` and ask.
- **Put each component function in its own file.** Appending to a file a family has already
  pinned changes its hash and silently retrains the arms; round three lost half an hour to this
  and wrote it down, which is why you are not losing it too.
- **Beware an unbinned integer lookup over a float field.** NaN means absent, and the index is
  computed before the mask; it used to crash with a misleading CUDA assert. Fixed, but bin your
  float coordinates anyway — and if you work around something, write down why.
- **Stage 8 is not optional.** End with `## Lessons for the primer` in `notes.md`. The `QK_SUM`
  section of `docs/ROUTES.md` is written from algebra and three papers; after this campaign it
  should be written from your numbers. Corrections are the most valuable thing you can produce.
