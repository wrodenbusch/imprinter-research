# Ideas for this campaign

**I1 is the campaign.** The rest are the questions the operator and I raised while designing it.
Each needs a written verdict in `notes.md` — `I<n> tested:`, `I<n> rejected:` or
`I<n> deferred:` — and a reasoned rejection counts as fully as a test. `imprint space` reports
which are still open.

These are **not the whole campaign**: a run is three minutes here, so roughly half the budget
should go on ideas nobody has had yet. Stage 4 of the protocol is how you get them.

---

## I1 — measure the three unmeasured routes, carrying beat

The supplied arms. Beat through `VALUE_SUM`, `QK_SCALE` (temperature form) and `RESIDUAL_GATE`,
against the `pos` baseline and against the measured embedding arm at -0.044.

**What makes this readable immediately:** the references are already confirmed on fresh seeds and
the test split, and all three new arms start at *exactly* the baseline's step-0 loss. So any
difference is the mechanism, not the signal and not the initialisation.

**Sweep each route on its own factor range** — the gate is ~10x stronger than the scale at equal
factors. Report the induced effect size, not just the factor you chose.

## I2 — the gate form of `QK_SCALE`, which is a different mechanism

`to_q` alone is a temperature: it preserves the *ordering* of a token's attention and changes its
entropy. `to_q` and `to_k` together is an exact rank-1 **multiplicative gate** on the logits —
verified against a directly computed gate to one part in ten million.

Those are different claims about what beat needs. If metrical phase works by making a token
attend more sharply, the temperature should carry it; if it works by selectively amplifying
particular relations, the gate should. **Run both and say which.** And note the limit: rank-1
cannot mask an individual pair, so a null on the gate form does not retire multiplicative gating.

## I3 — does the value route beat the others, and would that mean something?

`VALUE_SUM` is the one route that changes **what is retrieved** rather than who attends. If beat
works through it, metrical phase is being used as *content* — a fact about the note — rather than
as a *relation*. That would be a different story about why beat matters than the one currently in
the primer, which frames it as phase the model cannot read off its position planes.

Worth pairing with the shuffled control specifically here: a vector added to every value could
plausibly help as a bias term regardless of its values.

## I4 — do the gains add, or overlap? (stage 6b)

Round three found that beat through the embedding and beat through a rotation were each worth
something and **together were no better than the embedding alone** — the same information
arriving twice. So the live hypothesis is overlap.

Take whichever new routes clear a screen and stack them with the embedding arm, comparing against
the **best single arm** rather than the baseline. All three outcomes teach something: the stack
wins (the routes carry different information, and that is this corpus's real headroom), ties (one
mechanism already captures the rest), or loses (capacity or optimisation interference).

A stack attributes nothing — say so in the hypothesis — and a drop test afterwards is the
one-thing-at-a-time contrast that does.

## I5 — is beat the right carrier, or does the route choice depend on the signal?

Everything above uses beat because beat is proven. But a route might suit a *different kind* of
coordinate. Sub-beat is worth as much as beat from a quarter of the parameters; the absolute
index was the worst arm this project has run (+0.089); voice is fully redundant.

If a new route wins on beat, does it also win on sub-beat? If it loses on beat, does it lose on
everything? **One route-by-coordinate cell outside beat is worth more than a third factor sweep
inside it** — and it is the only way to tell "this route is weak" from "this route suits a
different signal".

## I6 — the moonshot: what is still not expressible?

Three routes were added for this campaign and one request could not be built: **a hypernetwork**,
where the coordinate generates weights applied to the *representation*. It has no route because
**every hook receives the coordinate and the sequence length, and none receives the hidden
state** — so a component can compute any function *of the coordinate*, never a function *of the
activations*.

That is the sharpest remaining gap in the five-route set. If you want it, say what the hook would
look like and what it would let a coordinate express that none of the five can. Also still
untested: modulating the normalisation gain, letting a coordinate choose among several
projections, and giving a coordinate its own tokens or its own attention heads.

One moonshot this round. Generate your own rather than taking one from this list.

---

## Not ideas: constraints

- **Card 4 only.** Never card 7, never a card running another project's job.
- **20 hours is 444 runs here.** Your constraint is ideas, not compute. A bias-route arm still
  costs 0.5 h; budget those separately.
- **One blocking wait per family, never a status loop.** See the brief.
- **`campaign.json` is pinned**; the harness refuses on a change and names it.
- **Never edit `/home/will/imprinter-m1`** — it is shared. Ask instead.
- **Stage 8 is not optional.** Three of the five routes have primer sections written from algebra
  alone. You will have the first measurements, and corrections are the most valuable thing you
  can produce.
