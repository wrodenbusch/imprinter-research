# The resolution-transfer challenge to RoPE-ViT cannot be made here. Do not build the 16×16 pack.

Written 2026-10-30 on a gate review's recommendation, which I verified and accept. The native-
resolution round still runs; this file is about the follow-on it was supposed to enable.

## The premise was false, and one line of source says so

The brief argued that rotary and absolute position differ in **two** ways — relative-vs-absolute,
and **defined-vs-undefined off-grid** — and that a normalised arm isolates the second.

**There is no second difference in this harness.** `cells_torch` ends with

    z = z.long().clamp(0, bins - 1)

(`imprinter/sites/binning.py:37`). Every value is clamped into range, so a learned 32-row table
evaluated on a 16×16 grid is **perfectly well defined**: it indexes rows 0–15 and reads the
embeddings the model learned for the top half of a 32-row image. **Off-grid absolute position is
MISALIGNED, not undefined.** The challenge arm isolates nothing.

## What the comparison would actually measure, and why arithmetic answers it

With the premise gone, the three deliveries differ in *which property survives a grid change*:

| at 16×16 | relative adjacency | absolute alignment |
|---|---|---|
| `abs_grid` | **kept** — row *k* and *k−1* are still adjacent table rows | broken: row 15 is the bottom, not the middle |
| `abs_norm` | **broken** — "above" becomes bin−2, a step never seen as adjacent | kept: bin 16 is the middle at both sizes |
| `rot_axial` | **kept by construction** — angles depend only on Δrow, Δcol | never had it |

**For a next-pixel model the information that matters is relative**: the left neighbour and the
pixel above. Absolute position matters only at borders and the row wrap, and image statistics are
translation-invariant. So the ordering at 16×16 is predictable **before any run**:

    rot_axial  ~  abs_grid  >  abs_norm

The challenge arm is the one that collapses, and the paper's APE analogue is the one that survives
— **for a reason that is a property of the task, not of the delivery.**

## And that outcome says nothing about the paper either way

RoPE-ViT's 35.4-against-55.9 is a **classification accuracy**, dominated by global layout. A
per-pixel next-token loss is blind to exactly that. So the predicted result would neither reproduce
nor refute the published claim; it would answer "does this delivery preserve adjacency under a grid
change", which is settled by arithmetic above.

## Two further problems that compound it

**`seq` is in every arm, and it would dominate the transfer effect.** At 16×16 "above" is
Δseq = −16, but the sixteen geometric `seq` planes were trained with "above" at −32. Every arm
inherits a misaligned 1-D coordinate larger than anything the 2-D arms contribute. A transfer round
would need `seq` dropped from all arms — **which also means the native round now running does NOT
establish the precondition for a transfer round.** Its value is the NoPE result and a redundancy
check, and that is all it should be reported as.

**The paper may already have run the challenge arm.** Its text never says whether the APE baseline
was *resampled* for the 96-pixel evaluation, and the DeiT-III pipeline it cites normally does. If it
was, the paper has already tested the normalised analogue and watched it collapse, and the premise
was gone before any pack existed. Settling that needs the released code
(`github.com/naver-ai/rope-vit`), not the PDF.

## If a pixel-LM transfer experiment is wanted on its own merits

It is a real and cheap question — *which deliveries preserve adjacency across a grid change* — but
it is **not** a challenge to RoPE-ViT, and it needs four things first:

1. **Check the RoPE-ViT code for APE resampling.** If the paper resampled, the framing dies there.
2. **Drop `seq` from every arm**, with `none` as the backbone and 2-D coordinates only.
3. **Give `rot_axial` several geometric planes per axis.** One period-32 plane is a single cosine of
   Δrow and cannot sharply express "directly above"; the paper uses roughly head_dim/2 per axis.
4. **Pre-register the ordering above as the NULL**, so a run is only interesting if it departs
   from it.

## Harness support, downgraded from "unverified" to "plausibly supported but untested"

`step_batches` buckets by length and `get_batch_records` pads x with EOT, y with −1 and coordinates
with ABSENT/NaN (`pack.py:240-300`); `eval_batches` takes the first n validation records in fixed
chunks (`pack.py:367-370`). So a pack whose validation split is all 16×16 and training all 32×32 is
representable under the contiguous-range splits. **The real snag is different**: validation during
training would then *be* the transfer metric, so a native read needs the test split or a second
pack — a cross-corpus family, which `_check_cross_render` (`stats/family.py:215-242`) refuses
without `scored_span`. Not a reason to avoid it; a reason the design is bigger than it looks.

## What this cost and what it bought

Two probes, five floor runs, a pack build and two gate passes — under an hour of card time. It
bought the knowledge that a 20-point published result is **not reachable from a per-pixel loss at
any seed count**, which is the kind of thing worth knowing before building a second corpus rather
than after.
