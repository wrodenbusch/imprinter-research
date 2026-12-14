# protein-cath42-ft — research notes (the agent's memory; read first on every restart)

## Run
- Base commit:
- Search: 48 GPU-hours in campaigns/protein-cath42-ft (no test evaluation). Confirmation: 15 GPU-hours in campaigns/protein-cath42-ft-confirm, one family. Every run costs 0.75 GPU-hours (0.71 measured).
- Backbone: ProGen2-small fine-tuned end to end (151M, BSD-3-Clause), lr 3e-5 measured, 2000 steps.
- Prior work: /mnt/ai/imprinter/library/ — two finished from-scratch campaigns on this corpus. Read them before proposing.

## Finalists (fill in before proposing confirm.json)

## Hypothesis queue
(the starting list from program.md, reordered as results arrive)

## Families
| # | family id | hypothesis | predicate | verdict | key contrasts (mean, q, mde) | lookup | kept? | notes |
|---|---|---|---|---|---|---|---|---|

## Measured before the campaign (controller, single seed, 300 of 2000 steps, val nats/residue)
| arm | val | note |
|---|---|---|
| ProGen2 zero-shot, untrained, no structure | 2.551 | beats the from-scratch model with torsions (2.522) |
| fine-tuned, no structure | 2.550 | lr 3e-5; diverges at 1e-4 (2.639) |
| fine-tuned + torsions (24x24 embed) | 2.446 | the coordinate buys ~0.10 nats |
| frozen base + torsions (24x24 embed) | 2.559 | at best 0.005: a frozen stack cannot use an input perturbation |

## Current belief
