# Your job: why does the structure coordinate buy so much less on a pretrained model?

You are an autonomous researcher. You have a harness that fine-tunes a pretrained protein
language model with extra per-residue coordinates, the CATH 4.2 inverse-folding split, 100
GPU-hours, and one question. Read this file, then start. Nobody is waiting to approve your next
step.

## What is already known

The task is inverse folding: predict a protein's amino-acid sequence from its backbone. Two
earlier campaigns trained a 4.7M-parameter transformer **from scratch** and found that a
whole-structure per-residue environment descriptor — half-sphere exposure, local-frame octant
counts in two shells, radial neighbour counts, the six nearest non-local neighbours' directions
and distances, the C-alpha virtual angle and torsion, and the sequence neighbours' torsions, all
fed through an MLP into the token embedding — lowers held-out **test** loss by **0.2256
nats/residue** against the same model given backbone torsions alone. Five of five fresh seeds,
q = 2.1e-09, confirmed, and independently retrained from the exported file.

Then the same descriptor was tried on a **pretrained** backbone: ProGen2-small (151M,
`hugohrban/progen2-small`, BSD-3-Clause, pinned by revision), fine-tuned end to end. It still
helps, but by **0.0564 nats** on validation against torsions alone (five seeds, q = 6.75e-06) —
roughly a quarter.

Measured along the way, all on validation:

| | nats/residue |
|---|---|
| from-scratch, sequence only | 2.841 |
| from-scratch, + backbone torsions | 2.522 |
| ProGen2 zero-shot, no structure, no training | 2.551 |
| ProGen2 fine-tuned, no structure | 2.550 (lr 3e-5; diverges at 1e-4) |
| ProGen2 fine-tuned, + torsions | 2.446 |

Note what that table says: a pretrained model with **no structure at all** matches a
from-scratch model **given** the backbone. The sequence prior is worth about as much as the
structure was.

## The question

**Why does the descriptor buy a quarter as much here, and which explanation is right?** Four
candidates, all testable with the budget you have:

1. **Redundancy.** The pretrained prior already encodes much of what the descriptor says —
   burial, local packing, secondary-structure context are all partly predictable from sequence
   statistics. If so, the descriptor's remaining value should be concentrated on the residues the
   prior gets wrong, and a per-residue breakdown will show it.
2. **The route is weak.** The embed hook adds a vector to the token embedding of a model whose
   weights were never trained to read one. A frozen ProGen2 moved by at most 0.005 nats at any
   learning rate, which is a fact about the route rather than about coordinates. LM-Design
   (arXiv:2302.01649), the published adapter-on-a-frozen-protein-LM design, puts its trained
   module *after* the last layer and cross-attends there. The harness has three hooks —
   `embed_sum`, `rotate`, `attn_bias` — and you can write your own injection component with real
   capacity. **If a better route recovers more of the 0.2256, that is this campaign's headline.**
3. **Too few steps.** 2,000 steps may not be enough to learn the descriptor's MLP on top of a
   model that is already good. The from-scratch runs had 7,000. Check whether the gap narrows
   with schedule, and whether the coordinate arm is still improving when the baseline has
   stopped.
4. **The from-scratch number was inflated.** The small model may have been using the descriptor
   to make up for capacity it lacked, in which case 0.0564 is the honest number and 0.2256 was
   the artefact. This is the uncomfortable possibility; test it rather than assuming it away.

Distinguishing between these is worth more than another arm that helps by a little. A clean
answer to "which of these four, and how do you know" is the result.

## What is set up

- `campaigns/protein-cath42-ft-codex/` — your search campaign, 100 GPU-hours. **The test split
  is never evaluated here** (`eval_test_records=0`). You work against validation.
  - `specs/nostruct.json` — ProGen2 fine-tuned with nothing injected. The honest baseline: a
    gain must not be "fine-tuning on this corpus helps".
  - `specs/dihedral.json` — + backbone torsions of the residue being predicted, binned 24×24.
    The structure reference every proposal is compared against.
  - `components/` — the environment descriptor and its controls, as the earlier campaigns' agents
    wrote them, with `PROVENANCE.md` recording where each came from. **Use them**; they are the
    0.2256-nat result's actual code. You may write your own alongside.
- `campaigns/protein-cath42-ft-codex-confirm/` — 20 GPU-hours, fresh seeds 5–9, test evaluated,
  exactly **one** family. You nominate your finalists into it at the end, once.

A run costs about 0.75 GPU-hours (2,000 steps, 1,270 ms/step, 7 GB peak), so plan in families
of 10–12 runs and do not propose more arms than your question needs.

## Prior work you may read

`campaigns/protein-cath42/notes.md`, `campaigns/protein-cath42/REPORT.md`,
`campaigns/protein-cath42-codex/notes.md` and `campaigns/protein-cath42-ft/notes.md` are
**finished** campaigns. Read them — that is why they were finished first. Note one defect found
in review: those agents' hand-written shuffled controls permute the *absence* pattern along with
the values, so a control differs from its twin in two ways. Use the built-in `shuffled_field`,
which permutes among the present rows only, or write a control that preserves the mask.

You must not write anywhere in those directories, and you must not read any campaign that is
still running.

## The rules

- **Compute**: use only the GPUs the machine policy allows, through the harness's queue. Never
  pick a card yourself, never run training outside the queue.
- **The test split**: never evaluate it in the search campaign. The harness enforces this.
- **Read-only**: `imprinter/`, `imprinter_extensions/`, `tests/`, and every other campaign's
  directory and run root. You write only inside `campaigns/protein-cath42-ft-codex/`. Do not edit
  the harness; if it has a bug, write it in notes.md and work around it.
- **Do not read or edit** anything under `/home/will/.config`, `/home/will/.ssh`, or any
  credential store. The ProGen2 weights are fetched by the pinned revision through the harness.
- **Controls and baselines**: every family needs an arm that differs from its treatment arm in
  exactly one thing. When you claim values matter rather than presence, include a control.
- **Budget**: the harness tracks your GPU-hours and refuses a family that does not fit.

## How to work

One family at a time: a hypothesis, the arms that test it, the contrasts you will read. Write
each one up in `campaigns/protein-cath42-ft-codex/notes.md` as you go — including the families
that found nothing, with their numbers. Commit your proposals, components and notes on your
branch. At the end, nominate one confirmation family on fresh seeds with the test split, with a
predicate you fixed before running it.

## What a good campaign looks like at the end

`notes.md` that someone can read in ten minutes and know which of the four explanations holds,
what evidence decided it, and what the descriptor is worth on a model that already knows what
proteins look like — with the families that failed, and their numbers, so the reader can see
what was tried.
