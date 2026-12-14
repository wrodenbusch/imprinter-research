# Round two on the chorales: what the attention-bias route is actually worth

You are an autonomous researcher. Read this, then start. Nobody is waiting to approve your next
step. Round one of this campaign finished and spent its budget; you have a fresh 150 GPU-hours
and the questions it left open.

## What round one established (all of it on this exact corpus, geometry and schedule)

The corpus: 382 four-part Bach chorales, step-major over four voices, so **token `4t + v` is
voice `v` at step `t`**. Three position-derived fields in the pack: `voice` (0-3), `step`
(0-639), `beat` (step mod 16). Read at `shift=1`: position t predicts token t+1, so a
coordinate describes the token being predicted. None can leak the future.

Music Transformer (Huang et al., arXiv:1809.04281, Table 2) reports, in validation nats/token:
baseline 0.417, + time-step sinusoids 0.398, + sinusoids and voice 0.370, relative attention
0.357, relative + both 0.347. **Their relative attention is content-dependent** (`q_i · r_{i-j}`);
this harness's `LOGIT_BIAS` is a learned scalar per head per distance bucket.

Round one measured, five seeds each:

| | validation |
|---|---|
| `step` embedding vs sequence only | **-0.068** |
| `+ voice` vs `step` | **-0.209** |
| scalar step-distance bias **alone** vs sequence only | **+0.069** (0 of 5 seeds: it HURTS) |
| `+ beat` on step+voice | -0.018 |
| scalar **token**-distance bias alone, position-free baseline | **-0.203** |
| scalar token-distance bias on step+voice+beat | -0.013 |
| scalar step-distance bias on step+voice+beat | -0.009 |

Confirmed on fresh seeds 5-9 with the **test** split: the scalar step-distance bias beyond
step+voice+beat improves test NLL by **-0.0129** (q = 0.0497, 5 of 5 seeds). Test means were
0.637 (step+voice), 0.628 (+beat), 0.615 (+beat+bias).

So: the content-independent bias **alone is worse than nothing**, recovering none of the
published standalone gain, and adds a small but real amount on top of good per-token
coordinates. The large standalone token-distance gain mostly compensates for a position-free
baseline rather than matching the paper's mechanism. Round one's own conclusion is in
`campaigns/chorale-jsb/notes.md` — **read it first**, including its caveats.

**A boundary, so you do not waste hours on it:** the harness cannot express a content-dependent
bias. `attn_bias(pos, t)` receives coordinates and sequence length before attention, not query
tensors, and the bias is computed once and shared across layers. Round one found this. Do not
try to work around it; if you want to say something about it, say it in notes.md.

## Your questions, in the order I would ask them

1. **Token distance against step distance, on a fair baseline.** Round one's two biases differ
   in what they bucket: token offset (which mixes voice and time) against step difference
   (voice-invariant). On a position-free baseline the token one is worth 0.203 and the step one
   is *negative*. On a coordinate-rich baseline they are 0.013 and 0.009. Which axis the bias
   should read is the sharpest unanswered question here, and it is cheap to settle.
2. **Shape of the bias.** `LogitBiasAllocation` takes `buckets` (the clamp radius), `bucket_width`
   and `key_offset`. Round one used 64 buckets of width 1 with `key_offset=1`. Musically, a bar
   is 16 steps and a phrase a few bars. Does a coarser bucketing (width 4, say) or a wider
   radius help, and does `key_offset=0` (comparing the two positions' own values) differ?
3. **Per-layer tables.** `shared_across_layers=False` currently raises `NotImplementedError`,
   so one shared table is all you have. Worth a line in notes.md if you believe depth matters,
   but do not attempt it.
4. **The `dist` form** buckets Euclidean distance between two tokens' 3-vector coordinates.
   There is no 3-vector in this pack, but you may write one as a `file:` component — pitch
   against time against voice as a 3-D position, say. Whether a geometric distance in a
   constructed space beats a one-dimensional one is a real question about the route.
5. **Your own coordinates**, in `components/`: any function of position, or of the pitches
   strictly before the token being predicted. Harmonic context (the pitches sounding at the
   previous step, an interval against the bass) is the obvious family round one never touched,
   and it is the kind of coordinate that carries musical information rather than metre.
6. **Does the bias still earn its keep against a strong embedding stack?** Round one's
   confirmed effect was 0.013 on top of step+voice+beat. If a richer embedding (your own
   coordinates from 5, through an MLP injection — see
   `campaigns/protein-cath42/components/mlp_embed.py` for a worked example) raises the baseline,
   does the bias's contribution survive, or was it supplying something the embeddings now carry?

## The rules

- **Compute**: only the GPUs the machine policy allows, through the harness's queue. Never pick
  a card yourself; never train outside the queue. An embed or rotary arm is about 2.5 minutes;
  a logit-bias arm is about 29, because an additive bias loses the flash-attention kernel. The
  campaign budgets the two separately, so a bias family costs real hours — spend them on
  questions 1 and 2 before anything speculative.
- **The test split**: never evaluated here (`eval_test_records=0`). You work on validation.
- **Controls**: when you claim a coordinate's *values* matter rather than its presence, include
  a shuffled control, and use the built-in `shuffled_field` — it permutes among the present rows
  and leaves the absence pattern identical. A hand-written shuffle that also moves the missing
  positions differs from its twin in two ways, which a review found in an earlier campaign.
- **Every family needs a baseline arm differing from its treatment arm in exactly one thing.**
- **Read-only**: `imprinter/`, `imprinter_extensions/`, `tests/`, and every other campaign's
  directory and run root. Round one's `campaigns/chorale-jsb/` is finished: read it, never write
  it. You write only inside `campaigns/chorale-jsb-b/`. Do not edit the harness; if it has a
  bug, write it in notes.md and work around it.
- **Never read or edit** anything under `/home/will/.config` or `/home/will/.ssh`.
- **Confirm once, at the end**, in `chorale-jsb-b-confirm`: one family, fresh seeds 5-9, test
  evaluated, predicate fixed before you run it. It accepts one family ever.

## What a good campaign looks like at the end

`notes.md` that someone can read in ten minutes and know: which distance axis a scalar bias
should read and why, what shape of bucketing it wants, whether its contribution survives a
stronger embedding stack, and what — if anything — a musically informative coordinate adds over
pure metre. Including the families that found nothing, with their numbers.
