# CANCELLED 2026-10-30 — this campaign already exists on disk, twice, at ten seeds

Its own gate review found that the campaign proposed here **is round 6's campaign**: same corpus
bytes, same geometry, same `2500/2500` schedule with full decay to 8e-5, same seeds, same site,
same allocation. Not similar — the same experiment.

## Why the duplication was invisible to me

The arms differ in the extractor's *name* and not in what the model computes.

| | round 6 (`dna-r6/specs/8c3fd6a774bd1b1e.json`) | this round (`specs/s2500_p3_5.json`) |
|---|---|---|
| extractor | `field{"name": "phase21", "shift": 0}` | `seq{}` |
| allocation | period 3.5, 1 plane, `spectrum=period`, `learned=False` | identical |
| schedule | `max_iters 2500, lr_decay_iters 2500, min_lr 8e-5` | identical |

`phase21.npy` is exactly the **record-local token index mod 21** — verified over all 10,000,000
tokens against `tok_off.npy`. The rotary site computes the angle as `value * 2*pi/period` and
nothing else enters (`imprinter/sites/rotary.py`: `spectrum == "period"` gives
`lad = [2*pi/a.period]`, then `ang = val * self.step`). And **21 / 3.5 = 6**, an integer, so

    cos(2*pi*(i mod 21)/3.5)  ==  cos(2*pi*i/3.5)

Round 6's own spec said so in its `why` field: *"21/P is integer, so phase21 wraps without
changing the angle."* A string comparison sees two arms. The model sees one.

## The worse half, which is the part worth remembering

**This brief quoted the answer in its own motivation section as the thing it was about to
measure.** Lines 9–10 cite round 6's −0.00075 for period 3.5 — the very number ten seeds on disk
already give. Writing the answer down as motivation and then proposing to measure it is not
prevented by care, because by then the author is convinced the arm is new.

`tools/already_run.py` now exists for exactly this. Pointed at this spec it reports the four
matching arms in under a second, with round 6's extractor printed beside mine. **Run it before
building a round, not after.**

## The answer, from disk, no new runs

Period 3.5 against its own baseline, each leg at its own schedule with its own full decay:

| leg | effect | paired sd | t | n |
|---|---|---|---|---|
| round 6 search, 2500/2500 | **−0.00092** | 0.00038 | **−5.48** | 5 |
| round 6 confirm, 2500/2500 | −0.00077 | 0.00094 | −1.83 | 5 |
| `dna-period-curve`, 6000/6000 | +0.00029 | 0.00035 | +1.46 | 3 |

And the cross-schedule difference this round was built to measure:

| comparison | difference | se | t |
|---|---|---|---|
| round 6 **search** minus 6,000-step | **−0.00122** | 0.00026 | **−4.64** |
| round 6 **confirm** minus 6,000-step | −0.00106 | 0.00047 | −2.28 |

**So period 3.5's effect is schedule-dependent, and it is now confirmed by two independent routes
rather than one.** The within-run route (same run read at two steps, t +10.0) and this
between-schedule route (two campaigns at their own anneals, t −4.64 on the search leg) agree in
sign and magnitude. The confirm leg agrees in sign and is weaker, because its own paired spread is
0.00094 — more than twice the search leg's.

## What was kept

`tools/already_run.py`, and the files here as the record of how the mistake was made. The specs and
campaigns are left in place, marked cancelled, because deleting them would delete the evidence.
