# Ideas for this campaign

Agreed with the operator before the campaign started. **I1 is the lead question** — the one the
supplied reference arms are built around. The rest are real ideas, not filler, and each needs a
written verdict.

Each idea needs a line in `notes.md`: `I<n> tested: <family id and number>`,
`I<n> rejected: <why>` or `I<n> deferred: <what it would cost>`. **A reasoned rejection counts
as fully as a test** — nobody here is confident these are right, and an argument that one of
them is wrong is worth more than a dutiful screen. `imprint space` tells you which are still
open.

These are **not the whole campaign.** Roughly half the budget should go on ideas nobody here has
had yet; the generators at stage 4 of the protocol are how you get them.

Read first: `docs/ROUTES.md` — what each way into the model is for, what has been measured about
each, and why the four routes the harness now has are still not a list of the possible.
Then `docs/AUTORESEARCH-PROTOCOL.md`.

---

## I1 — helix periodicity as a phase on one rotary plane

**The lead question.** It is a direct transfer of the one thing that worked on the other corpus,
and the supplied arms `helix`, `helix_strand` and `dihedral_helix` are it.

On the chorales, a full route-by-coordinate grid at five seeds found that what helps is **not**
absolute position — a 2,560-row index table was the worst arm in the campaign, **+0.089**, worse
than no coordinate at all — and **not** relative distance, which the model already had. It was
**metrical phase**: where in the bar you are, a value every bar shares. A rotary plane at exactly
the bar's period turns "same position in the bar" into an angle difference of zero, and that was
worth **-0.032 at 5/5 seeds**, with its shuffled twin worth nothing.

A protein has an exact structural analogue, and it is chemically load-bearing rather than a
numerical coincidence. **An α-helix turns once every 3.6 residues**, so residues `i` and
`i + 3.6k` face the same side — which is what makes a helix amphipathic, one face hydrophobic
into the core and the other out to solvent. A β-strand alternates sides every 2.

And the model cannot read it off its own position planes. ProGen2's sequence rotary is geometric
with base 10000 over 16 planes, so its **fastest** plane has period 2π ≈ 6.28 residues: a
3.6-residue cycle is not merely absent from that spectrum, it is shorter than anything in it.
`learned=False` on the supplied arms is deliberate — a learned step would let the optimiser
slide the period off 3.6 and the arm would stop testing the structural claim.

**Controls this needs.** The phase is a pure function of the residue index, so it adds no
information the model could not in principle derive — exactly as beat-in-bar was a pure function
of position and still helped. So the interesting comparisons are: against `nostruct`; against a
plane at a *structurally meaningless* period (say 5.0) to show 3.6 is not just "any fast plane";
and on top of `dihedral`, to ask whether it is the same information the torsions already carry.

## I2 — the same information through rotary instead of through a bin table

The structure reference on this corpus is `dihedral`: phi and psi, the residue's two backbone
torsion angles, fed through a 24×24 learned embedding table. **They are angles.** A rotation by
the angle is the representation the quantity already has, and ProGen2-small leaves 16 rotary
planes free per head (it rotates 32 of each head's 64 channels on sequence position), so no
architectural change is needed. `specs/dihedral_rot.json` is supplied: same extractor, same
backbone, same schedule, two of the free planes, harmonics (1, 2).

Four protein campaigns and 66 experiments went through the embedding without once trying this.
That was not a judgement anyone made; it was the supplied reference arms anchoring every
proposal.

**What it would mean either way.** If rotary wins, the 0.071-nat fine-tuned result was partly a
representation artefact and the fix is a route change. If it loses, we learn that a pretrained
model's spare planes are not usable by a new coordinate — worth knowing, because the serving
literature assumes they are.

## I3 — split the descriptor by what each route is for

`docs/ROUTES.md` ends with a sharp rule from the chorale grid: the useful part of a coordinate
splits into an **absolute** piece only `embed` can carry and a **relational or periodic** piece
`rotary` gets for free, and forcing both through one route wastes one of them. There, embed and
rotary carrying the same coordinate were *no better together than embed alone*.

The protein descriptor mixes the two kinds and sends everything through one route. Torsion angles
are per-residue and absolute. Pairwise Cα distance is relational. Burial and exposure are
absolute scalars. Route each by kind, against the current arm that routes everything through the
MLP — same information, same backbone, the routing as the only difference.

## I4 — does rotary reach a *frozen* backbone where the embedding cannot?

A measured fact from the fine-tuning work: a frozen pretrained stack barely responds to an extra
input vector — at most 0.005 nats at any learning rate tried — and the published adapter designs
(LM-Design, arXiv:2302.01649) put their trained module *after* the last layer instead. The
standing explanation is that the model was never trained to read an extra input at the embedding.

But rotary enters **inside attention**, at every layer, not through the embedding. If the
bottleneck is the embedding rather than the frozen weights, a rotary coordinate on the free
planes might reach a frozen model where an embedding cannot.

**Worth a cheap screen even though it probably fails:** if it works, structure conditioning needs
no fine-tuning at all, which changes what the harness is for. Two seeds, truncated, one arm.

## I5 — the fourth route: add a vector to q and k rather than rotating them — **BUILT, untested**

This was going to be a thought experiment. The operator chose to build it, so it is now
`Site.QK_SUM` with a `QkSumAllocation`, and **nothing has measured it.** You are the first.

The algebra, which is why it exists. Expanding the attention logit:

    (q + a_i) . (k + a_j)  =  q.k  +  q.a_j  +  a_i.k  +  a_i.a_j

- `q.k` — the content term we already have.
- `q.a_j` — **content-dependent**: the query decides how much it cares about the key's
  coordinate. A scalar added after `q.k` provably cannot express this. It is Shaw et al.'s
  mechanism (arXiv:1803.02155) and therefore Music Transformer's.
- `a_i.k` — the mirror term.
- `a_i.a_j` — a scalar from the two coordinates alone, which is exactly what `Site.LOGIT_BIAS`
  computes. **So this route contains the bias route** — and unlike it, **keeps the fast attention
  kernel**, because the coordinate folds into q and k instead of an N×N logit matrix. The bias
  route costs 703 ms a step against 61.

`to_q` and `to_k` select which side is written, so *which of the four terms exist* is an arm
rather than an opinion. TUPE (arXiv:2006.15595) claims both cross terms are noise and only
`a_i.a_j` earns its place; Transformer-XL (arXiv:1901.02860) parameterises all four. You can
settle it here, on this data, for about three runs.

Two cautions, both in `docs/ROUTES.md`. The route is **not norm-preserving**, unlike a rotation,
so it can change how much attention a position attracts in total — new capacity (an attention
sink as a function of a coordinate) and a new failure mode, since large rows swamp the content
term. And it is **not translation-invariant** — `a_i.a_j` depends on the pair, not the difference
— **unless the coordinate is a sinusoid**, whose dot product depends only on the offset. That
makes a sinusoidal coordinate the natural first arm for this route rather than an afterthought.

Tables are zero-initialised, so an arm starts bit-identical to its baseline.

## I6 — are the free planes actually free?

A premise under I1, I2 and I4, worth attacking directly rather than assuming. EliteKV
(arXiv:2503.01586) finds each attention head has an intrinsic frequency preference;
partial-rotary work finds ~10% of dimensions matches full RoPE (arXiv:2603.11611). Both say
spare capacity exists. Neither says an **untrained** plane is as usable as a trained one —
ProGen2's upper 32 channels were trained carrying no position at all, and the weights reading
them may be doing something else entirely.

Cheap checks before trusting the premise: does a **shuffled** coordinate on the free planes hurt
more than nothing (the planes are load-bearing) or not at all (they are free)? Does a learned
spectrum beat a fixed geometric one there? Does taking planes from position's own 32 beat using
the free ones?

## I7 — rotary is not one thing: sweep its own knobs (operator, added mid-campaign)

**Requested by the operator.** I1, I2 and I4 all say "put it on the free planes" as if that were
one choice. It is nine. A `RotaryAllocation` exposes `planes`, `spectrum`, `base`, `learned`,
`presence`, `layers`, `heads`, `offset_on` and `decay`, and the supplied arms pick one arbitrary
point in that space. Nothing in this project measures whether any of those settings is right.

This matters more here than on the other corpus, because the backbone is **pretrained** and its
rotary layout is a fact you are working around rather than choosing:

**ProGen2-small rotates the first 32 of each 64-channel head on sequence position and leaves 16
planes free.** So:

| knob | what varying it asks, specifically here |
|---|---|
| `planes` | How many of the 16 free planes does a coordinate need? One per channel of the value is the supplied guess. More planes is more frequencies, not more information. |
| **steal position's planes** | Partial-rotary work finds ~10% of dimensions matches full RoPE (arXiv:2603.11611), and EliteKV (arXiv:2503.01586) finds each head has an intrinsic frequency preference and the rest can be linearised. **If ProGen2 does not need all 32, taking some for structure may beat using the untrained 16** — a trained plane and an untrained one are not equivalent, which is exactly I6's doubt. This is the variation with the biggest upside and nobody has tried it. |
| `spectrum` | `harmonic` at the torsion's own period, `period` for a single exact cycle, `geometric` for a spread, `ladder` for learned steps. On the other corpus the spectrum mattered **more than the route**: a harmonic at the right period was worth -0.032 while a geometric step on the same coordinate was worth +0.011. Getting the spectrum wrong will look like "rotary does not work here". |
| `base` | The frequency spread. Proteins in this pack are 500 residues; base 10000 spreads periods up to ~35,000. Most of a geometric spectrum is tuned for distances this data does not contain. |
| `learned` | The supplied helix arm is `learned=False` on purpose, to pin the period at 3.6 and keep the structural claim testable. The companion arm is the learned one: **does the optimiser move it off 3.6, and where to?** That answer is interesting whichever way it goes, and it is one run. |
| `layers` | A plan string, one character per layer. **Untested anywhere in this project.** Structure is plausibly a late-layer concept and sequence position an early one; in a 12-layer pretrained model that is a real hypothesis with a cheap test. |
| `heads` | A head range. Giving structure its own heads and leaving the rest untouched is the gentlest possible intervention on a pretrained model, and may be why a frozen backbone resists an embedding (I4). |
| `presence` / `offset_on` | A learned angle where a value is present, or where a boolean mask is true. One arm in this project's history ever used the latter. |

**How to spend it.** Not one knob at a time — that is the increment trap. The three where the
mechanism predicts something: **stealing position's planes** (a trained plane versus an
untrained one, which settles I6 as a side effect), **spectrum** (the other corpus says it
dominates the route), and **layers or heads** (nothing is known). A truncated screen is half an
hour, so a six-arm two-seed family is six hours — a third of the budget. Pick three arms, not
six, and say which you dropped.

**The honest risk.** If the free planes turn out to be unusable and position's own planes turn
out to be load-bearing, then the rotary route is not available on this backbone at all, and I1,
I2 and I4 all collapse together. **Find that out early and cheaply**, before the budget is in it.

## I8 — a computable marker: cheap on a CPU, expensive for a network (operator, added mid-campaign)

**Requested by the operator, and it is the sharpest version of this project's whole premise.**

Every other idea here asks *which route* carries a coordinate. This asks *what kind of
coordinate is worth carrying at all*, and gives a principled answer: **something the structure
determines, that a CPU computes in microseconds, and that a fixed-depth transformer provably
cannot compute.**

The theory is settled and in the paper corpus. A log-precision transformer can be simulated by a
**constant-depth** threshold circuit (arXiv:2207.00729, arXiv:2106.16213, arXiv:2308.03212), and
a constant-depth circuit cannot perform an unbounded number of sequential steps. So anything
requiring **iteration** — propagation to a fixed point, transitive closure, shortest paths,
surface integrals over a neighbourhood, exact counting over long spans — is outside what the
network can derive at any width. `scipy` does it in a loop.

That is a far stronger argument than "the model probably cannot infer this", and it makes the
null informative too: a marker that is genuinely uncomputable-in-network and *still* does not
help tells you the information is not useful, which is a real finding rather than another
redundant coordinate coming back at zero.

**Candidates on this corpus, in the order I would spend the budget.**

1. **Shortest-path distance in the residue contact graph.** Build the graph (an edge where two
   Cα atoms are within 8 Å), run BFS. This is **the exact mechanism Graphormer wins with** — in
   its own words "a learnable scalar indexed by (v_i, v_j), shared across all layers", indexed by
   shortest-path distance — and BFS is iterative by definition, so a fixed-depth network cannot
   compute it from coordinates no matter how good the coordinates are. Note the route this wants
   is the **logit bias** or **QK_SUM** (it is a pairwise quantity), not the embedding; the
   project's three near-null bias results were all redundant coordinates, and this is the first
   non-redundant one anyone has proposed.
2. **Contact order** — the mean sequence separation of a residue's spatial contacts. One scalar
   per residue, trivially cheap on a CPU, and it encodes whether a residue sits in a local
   hairpin or a long-range tertiary contact. A per-residue quantity, so the embedding route.
3. **Solvent-accessible surface area** (Shrake–Rupley): a numerical integral over a neighbour
   sphere. Cheap on a CPU, genuinely a many-step computation. Related to the `burial` channel
   already in the pack — **check what `burial` and `hse` already give you before duplicating
   them**, because a marker that restates an existing channel is exactly the null this project
   keeps producing.
4. **Secondary structure by DSSP** — hydrogen-bond energies from four atoms' geometry, then
   pattern-matching over the H-bond graph. A real algorithm, microseconds on a CPU. And it
   connects directly to I1: if the 3.6-residue helix phase helps, the obvious question is
   whether an explicit *helix / strand / coil* label helps more or less, and whether the phase
   is just a worse way of saying the same thing.

**Leakage: this corpus is the safe case, but check anyway.** The task is inverse folding —
predict the sequence from the structure — so structure-derived quantities are legitimate inputs
rather than leaks. But the campaign carries a **leak canary** that compares any agent-written
coordinate's held-out lookup gain against the dihedral reference, and it will refuse a
coordinate that predicts the next residue too well. If it fires, you have accidentally derived
something sequence-dependent; read the message rather than working around it.

**Screen for free before spending a GPU-second.** `imprint lookup` is CPU-only and scores how
much a coordinate predicts alone. For this class it is not merely a cheap filter, it is the
*right* instrument: the claim is that the information is real and the network cannot get it, so
a CPU table using it and a network failing to derive it is the whole hypothesis.

**What makes it a finding.** Pair every marker with its `shuffled_field` twin, so the claim is
about the marker's values and not its presence. A marker that helps while its shuffled twin does
not is a quantity the model needed and could not compute — **the result this project exists to
produce**, and not one it has yet.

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

**On this corpus specifically: you have run 17 one-coordinate arms and zero combinations.** The obvious stack is the structure reference through the embedding MLP, plus helix phase on rotary planes, plus a pairwise relation on the bias or QK_SUM route -- three different kinds of information through three routes each suited to it. That is the arm that answers 'how good can inverse folding get here', and nothing in the campaign has asked it.

---

## Not ideas: constraints

- **Card 6 only**, one card. Never card 7, and never a card running another project's job.
- **Screens are truncated to 700 steps.** Best validation landed at step 350–450 of 2000 in all
  five of round three's runs, and the 1,550 steps after it cost 1.1 of each run's 1.43 hours.
  The learning-rate schedule is unchanged, so a screening run is a bit-identical **prefix** of a
  full run rather than a differently-scheduled model.
- **20 hours**, which at 0.50 h a run is 40 runs: about four three-arm, three-seed screens. The
  confirmation is a separate campaign at full length, and costs 1.45 h a run there.
- **`campaign.json` is pinned** in the run root and the harness refuses to propose or run if it
  changes, naming the changed setting. If you need different terms, say so in `notes.md` and
  ask. Two round-three agents edited their own; one cut its budget by three quarters.
- **Stage 8 is not optional.** End with `## Lessons for the primer` in `notes.md`: what this
  campaign taught that would change how the next agent proposes on data it has never seen.
  Corrections to `docs/ROUTES.md` are the most valuable thing you can produce, and the QK_SUM
  section of it is written from algebra alone — you will have the first measurements.
