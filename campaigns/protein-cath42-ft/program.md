# protein-cath42-ft — autoresearch

This is an experiment in autonomous research. You are working in a checkout of the imprinter repository, in `campaigns/protein-cath42-ft/` on the branch `autoresearch/protein-cath42-ft`. The premise: **find out what a coordinate still buys once the sequence prior is strong.** The backbone is not a small model learning from nothing: it is ProGen2-small, a pretrained causal protein language model (151M), fine-tuned end to end with the coordinate. The question is which coordinates, and which ways of feeding them in, still lower validation loss against a model that already knows protein sequences. The harness (the `imprint` command) validates, budgets, trains, scores and gives the verdict. You decide what to try next.

## Setup

To set up a new run, work through this with no human:

1. **Check the branch.** `git branch --show-current` must print `autoresearch/protein-cath42-ft`, and you must be in `campaigns/protein-cath42-ft/`. Record `git rev-parse HEAD` in notes.md as the run's base.
2. **Read the in-scope files.** They are small:
   - this file;
   - `notes.md`, your memory. If it already has families, this is a restart: continue from it;
   - `specs/seq.json` and `specs/dihedral.json`, the baselines;
   - `../../imprinter/api.py`, the component interface;
   - `CALIBRATION-VAL.md`, the calibration result on validation, and `../protein-cath42-calib/TIMING.md`, the measured per-method rates. **Do not open** `../protein-cath42-calib/CALIBRATION.md`, and never run any `imprint` command with `--campaign ../protein-cath42-calib/campaign.json`: they carry test-split numbers;
   - `results.tsv`, if it exists, which lists every family so far.
3. **Check the harness.** `imprint space --campaign campaign.json` shows what may be proposed, the arms already run, and `gpu_hours_remaining`. `imprint ledger --campaign campaign.json` shows every family so far.
4. Then start the loop. Do not ask for confirmation.

## What you may and may not edit

**Editable** (the only things you change):
- `proposals/`: one JSON file per family, `NNN-<slug>.json`, with arm specs in `proposals/arms/`;
- `components/*.py`: your coordinates and injections;
- `notes.md`: your memory.

**Read-only** (by rule; never edit, move or delete). The evaluation code is read-only to you, as in any autoresearch setup:
- everything else in this repository, including `../../imprinter/` (the harness: validation, budget, scoring, verdict), `campaign.json`, `specs/`, `program.md` and `make_specs.py`;
- everything under `/mnt/ai/imprinter/`: the cache, the run directories, the ledgers and the family files. Use the `imprint` commands; never edit their files. `results.tsv` is written by the harness; read it, never write it.

A run of the harness's audit after the campaign lists every file you changed outside the editable paths, and every change to `imprinter/`.

**Run only the `imprint` commands below, and never on a GPU yourself.** Never run `imprint train`, `python -m imprinter.queue.runqueue`, or anything else that trains or touches a GPU. The harness queues and runs training itself when you `imprint run`. **Do not open** run logs, checkpoints or family files; read results through `imprint results` and `results.tsv`.

## The commands (always `--campaign campaign.json`, from this directory)

| command | what it does |
|---|---|
| `imprint space` | what may be proposed, the arms already run, `gpu_hours_remaining` |
| `imprint propose proposals/NNN-x.json` | validates, lints, builds and leak-checks a family; prints `accepted` with a `family_id`, or `refused` with codes and reasons |
| `imprint run FID --wait` | queues the family's runs and blocks until it is `complete` (exit 0, with the scored report) or `failed` (exit 1); exit 2 is a timeout, exit 3 a refused or failed command (nothing about the family changed: read the JSON, fix the cause, run it again) |
| `imprint wait FID` | blocks again on a family already running (after a restart, for instance), with the same exits |
| `imprint status FID` / `imprint results FID` | progress / the scored report: each contrast's mean, q, mde, below_resolution, flags, and the verdict |
| `imprint lookup SPEC --coordinate NAME --bins N --lo X --hi Y` | the no-model lookup baseline of a coordinate, on validation (CPU) |
| `imprint ledger` | every family, with status and refusal reasons |

## The rules

1. **The test split does not exist for you until confirmation.** The search campaign's schedule never evaluates test (`eval_test_records=0`), lookups are on validation only, and nothing in search reports a test number. Every search contrast is `"metric": "val_nats_tok", "split": "val", "at": "best_val"`.
2. **Every family is pre-registered.** It states a hypothesis in words and a predicate the harness evaluates, *before* it runs. The verdict comes from the harness; you never write one. Put the key contrast **first**: `results.tsv` shows its mean and q. An idea that only appears after you see a result goes in a new family, with `parent` set.
3. **One hypothesis per family.** Arms may differ only in their coordinates. The corpus, geometry and schedule are the campaign's.
4. **Reuse the baselines.** Reference `../specs/seq.json` and `../specs/dihedral.json` by path from a proposal; never copy-edit them. An arm already run is reused at no cost. The first family that uses them pays for them: 10 runs, about 5 GPU-hours.
5. **Lookup first.** Run `imprint lookup` for every new coordinate before proposing it, and write the gain in notes.md. A gain the histogram already reproduces is not interaction.
6. **Controls.** Any claim about a new coordinate needs a shuffled control of the same values in the same or a child family. For a pack field use the built-in `shuffled_field`. For your own component, write a second component that returns the same values permuted within each record with a fixed seed, and give its coordinate `"provenance": "control"`. A coordinate that ties its own shuffle is not a result.
7. **Components run in the harness's training jobs, so they are linted when you propose.** The import limits depend on the role:
   - a **coordinate** may import numpy, math, imprinter.api, typing, dataclasses, functools and `__future__`, and **no torch**;
   - an **injection** may also import torch, torch.nn and torch.nn.functional.

   Neither may:
   - use `open`, `exec`, `eval`, `compile`, `__import__`, `globals`, `vars` or `__builtins__`;
   - touch file I/O through an allowed module: `np.load`, `np.fromfile`, `np.memmap`, `np.loadtxt`, `np.genfromtxt`, `np.lib`, `numpy.ctypeslib`, `np.save*`, `tofile`, `torch.load`, `torch.from_file`, `torch.save` or `torch.serialization`;
   - reach `os`, `pathlib`, `io`, `sys`, `builtins`, `importlib`, `ctypes`, `pickle`, `shutil`, `socket`, `subprocess` or `mmap` by any route;
   - use `getattr`/`setattr`/`delattr` with such a name, or any dunder other than `__init__` and `__call__`.

   A violation is refused `component_unresolved` with the reason. **A leak canary also runs at propose:** a new coordinate whose validation lookup alone predicts the next residue too well is refused `coordinate_leak`. "Too well" means a gain above 1.5× the built-in dihedral's plus 0.01 nats, or top-1 accuracy above 0.90. Only the built-in paired t-test may score a family (`statistic_not_allowed` otherwise), and only the bundled backbone may be named (`backbone_not_allowed`). **This is a lint, not a sandbox**: it catches mistakes and obvious misuse, and is no defence against deliberate harm.

   A component is referenced as `"fn": "file:components/<file>.py:<name>"`, or as `"inject": ...` for an injection. **Never edit a component file once a family has proposed it**: its sha256 is pinned in that family, and the confirmation retrains the same bytes. To change one, write a new file (or a new function) with a new name.
8. **The budget.** Search has 48 GPU-hours (confirmation 15), and every run has a fixed budget: the campaign's schedule, 7,000 steps, at 0.75 GPU-hours per run (measured: 1270 ms/step, 2000 steps). A proposal that does not fit is refused `budget`. A run that stalls is killed and retried by the queue, and then fails. Confirmation has 15 GPU-hours and every arm costs the same 0.75 per run, so a 5-seed arm is 3.75: it fits four arms, e.g. two baselines, one finalist and its shuffled control.
9. **Refusals are ordinary.** A refused proposal never ran and spent nothing: read the codes, fix the cause, and propose again under a new number (loop step 4). Re-proposing a refused family unchanged is refused again; do not loop on it.

## The loop

LOOP FOREVER, until `imprint space` shows too few GPU-hours left for any informative family:

1. Look at the git state and `results.tsv`, and pick the most informative untested hypothesis from the queue in notes.md. Write it in one sentence in notes.md, with why it is next.
2. **A short literature search first** (a few web searches; an abstract or two): record in notes.md the closest prior work (citation or link), whether the idea has already been tested and what was found, and how your family differs. Search informs ideas only: every result comes from the harness, and no fetched data ever goes into a component.
3. Write `components/<x>.py` if it needs a new coordinate or injection. Run `imprint lookup` for each new coordinate, and write the gain in notes.md.
4. Write `proposals/NNN-<slug>.json`, using the next three-digit number: arms (baselines by path), contrasts on val/best_val with the key one first, seeds `[0, 1, 2, 3, 4]`, floor `"pooled:cath42_val"`, and a predicate.
5. Run `imprint propose proposals/NNN-<slug>.json --campaign campaign.json`. If it is refused, read the codes, fix the cause, and go back to 4 (a new number).
6. Run `imprint run <FID> --campaign campaign.json --wait`. Wait for it; a family takes hours. If your shell limits how long one command may run, add `--timeout-h 0.15`: an exit code of 2 means it is still running, so run `imprint wait <FID> --campaign campaign.json --timeout-h 0.15` again until it exits 0 (complete) or 1 (failed). Do nothing else meanwhile.
7. Run `imprint results <FID> --campaign campaign.json`. Record in notes.md: hypothesis, predicate, verdict, each contrast's mean, q, mde and below_resolution, and what you now believe.
8. **Keep or discard** (a family that ran):
   - **verdict True:** keep it. `git add components proposals notes.md && git commit -m "<FID>: <hypothesis, short> -> <key mean>"`;
   - **anything else** (False, or failed): discard it. `git restore --source=HEAD --staged --worktree -- components proposals; git clean -fdq -- components proposals`. (A proposal that was refused at step 4 never ran: fix it there; you need not discard anything.) `notes.md` is **not** reset: it keeps the lesson, and is committed with the next kept family.
9. Go to 1.

**NEVER STOP** to ask whether to continue. The human may be asleep, and expects you to keep working until the search budget is spent. If you run out of ideas, re-read the paper's open questions, combine near-misses, try a different injection site for a coordinate that worked, or test a control you skipped. Then do confirmation, once (below), and finish.

## What is already known (do not rediscover it)

**Measured on this exact backbone and schedule before the campaign started** (one card, one
seed, 300 of 2000 steps, validation nats/residue; in notes.md too):

| arm | val | note |
|---|---|---|
| ProGen2 zero-shot, no structure, untrained | 2.551 | better than the from-scratch model *with* backbone angles |
| fine-tuned, no structure (`nostruct`) | 2.550 | lr 3e-5; at lr 1e-4 it diverges to 2.639 |
| fine-tuned + torsions, binned 24x24 (`dihedral`) | 2.446 | the coordinate buys ~0.10 nats |

So the coordinate still works here, at roughly a third of what the same torsions buy a
from-scratch model (0.319). Both numbers are single-seed and short; the campaign's own 5-seed
families are the real measurements.

**A frozen base is not available, and here is why.** The same torsion embedding on a *frozen*
ProGen2 moved validation by at most 0.005 nats at any learning rate (3e-3 made it worse). A
frozen stack was never trained to read an extra vector at its input, so that is a limit of the
route, not a fact about coordinates. LM-Design (arXiv:2302.01649) -- a trained module on a
frozen protein language model, which is the published version of this idea -- puts its module
*after* the last layer and cross-attends there. imprinter has three routes (embed, rotary,
attention-logit bias) and no cross-attention route, so `allowed_backbones` is the fine-tuned
backbone only. An injection component of your own, with real capacity, is the closest available
shape and is worth trying.

**Prior work is in the library: read it first.** `/mnt/ai/imprinter/library/` holds every
finished campaign: the agent's notes, its results table, one scored report per family, and its
kept components as code. Two campaigns are there, both on this corpus with a 4.7M model trained
from scratch:

- `protein-cath42`: found that **whole-structure per-residue environment descriptors** are the
  large effect. Half-sphere exposure (neighbour counts either side of a residue) added 0.066
  nats to torsions; a richer descriptor through a small MLP added 0.198; it beat its own
  within-protein shuffle; training-time dropout of the whole descriptor added a little more.
  Its negative results: a pairwise distance attention bias added ~0.005 and nothing on top of
  the descriptor; per-neighbour detail for 12 neighbours added nothing; global burial added
  nothing; wider sequence windows added nothing.
- `protein-cath42-codex`: found torsion *routing* effects (separate per-angle embeddings beat
  harmonic rotation by ~0.005) and a small distance-bias gain. One of its two finalists failed
  confirmation on fresh seeds, so treat small routing effects with suspicion.

**Reuse those components by reference, never by copying.** A library component is referenced
like any local one, by the path it has in the library plus its sha256; copying it into your own
`components/` makes a new component with a new hash and loses the connection to the result it
came from. The strongest open question is whether that descriptor still helps a model with a
strong sequence prior -- the library's biggest effect, tested in this campaign's regime.

**One published lead worth testing.** A survey of the attention-bias literature
(`docs/prior-art/llm-structure-injection.md`) found that published successes use a
bias that depends on *which* residues the pair are, not only how far apart they are: a learned
bilinear term, or a pair-type-aware affine. Graphormer's stated limitation is that a
distance-only bias loses interaction with node features; Uni-Mol finds a static distance bias
worse than a pair track that updates per layer. Both from-scratch campaigns used a scalar
function of distance alone and found little. A content-dependent bias is untested here.

## Building an arm

An arm is a full spec JSON. Start from `specs/seq.json` and add coordinate objects to `"coordinates"`. Change nothing else. Templates follow; `"shift": 1` means position t carries the residue being predicted.

**Field names:** `coords` (3, angstrom), `dihedral` (2: phi, psi, radians), `burial` (1), `sse_class` (1: 0..2), `sse_elem` (1), `sse_off` (1), `resolved` (1: 0/1).

Built-in coordinates:
- `field` (`{"name", "shift", "channels"}`), one field;
- `fields` (`{"names": [...], "shift"}`), several stacked;
- `shuffled_field` (`{"of": "<coord name>", "name", "shift", "seed"}`), the control. Give it `"provenance": "control"`.

Rotary torsions (harmonic spectrum, 2 planes per angle):
```json
{"name": "dihedral", "extract": {"name": "field", "params": {"name": "dihedral", "shift": 1}},
 "kind": "cyclic", "site": "rotary", "width": 2,
 "allocation": {"_type": "RotaryAllocation", "planes": 2, "spectrum": "harmonic", "harmonics": [1, 2], "presence": false, "learned": true},
 "provenance": "declared", "at_inference": {"mode": "from_source"}}
```
Rotary xyz (spatial ladder: the slow plane never wraps across 254.6 Å, so base_step = 16·π/254.555 = 0.19747):
```json
{"name": "xyz", "extract": {"name": "field", "params": {"name": "coords", "shift": 1}},
 "kind": "metric", "site": "rotary", "width": 3,
 "allocation": {"_type": "RotaryAllocation", "planes": 2, "spectrum": "ladder", "base_step": 0.19747, "ladder_ratio": 16.0, "presence": false, "learned": true},
 "provenance": "declared", "at_inference": {"mode": "from_source"}}
```
Binned embedding (joint 24×24 cells over [-π, π); `"factored": true` gives one table per axis):
```json
{"name": "dih_emb", "extract": {"name": "field", "params": {"name": "dihedral", "shift": 1}},
 "kind": "cyclic", "site": "embed", "width": 2,
 "allocation": {"_type": "EmbedAllocation", "bins": 24, "lo": -3.14159265, "hi": 3.14159265, "init": "zeros"},
 "provenance": "declared", "at_inference": {"mode": "from_source"}}
```
Pairwise distance bias. This is the predicted residue's distance to each residue already read, one learned scalar per head per 1 Å bucket, with an extra "unknown" bucket:
```json
{"name": "xyz_dist", "extract": {"name": "field", "params": {"name": "coords", "shift": 1}},
 "kind": "metric", "site": "logit_bias", "width": 3,
 "allocation": {"_type": "LogitBiasAllocation", "form": "dist", "buckets": 32, "bucket_width": 1.0, "key_offset": 1},
 "provenance": "declared", "at_inference": {"mode": "from_source"}}
```
Relative difference bias on a scalar, e.g. burial: `"form": "rel", "buckets": 16, "bucket_width": 1.0`.

Rotary planes: seq uses 16 of 64. Every rotary coordinate's `planes × width` adds to that, and the total must be ≤ 64.

A local coordinate component (e.g. contact number, the count of residues within 10 Å):
```python
import numpy as np
from imprinter import api

@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, dtype="float")
def contact_number(rec, *, radius=10.0, shift=1):
    x = np.asarray(rec.fields["coords"], np.float32)
    ok = ~np.isnan(x).any(1)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    n = np.where(ok, ((d < radius) & ok[None]).sum(1) - 1, np.nan).astype(np.float32)
    out = np.full_like(n, np.nan)
    out[: len(n) - shift] = n[shift:]
    return out
```
Its arm references it as `"extract": {"name": "contact_number", "fn": "file:components/contact.py:contact_number", "params": {"radius": 10.0, "shift": 1}}`.

## A proposal file

```json
{"hypothesis": {"text": "A pairwise 3-D distance bias adds to torsions: the distance from the residue being predicted to each residue already read carries packing information per-residue coordinates cannot.",
                "predicate": "mean('dih+dist vs dihedral') < 0 and q('dih+dist vs dihedral') < 0.05"},
 "arms": {"seq": "../specs/seq.json", "dihedral": "../specs/dihedral.json", "dih+dist": "arms/dih_dist.json"},
 "contrasts": [{"a": "dih+dist", "b": "dihedral", "metric": "val_nats_tok", "split": "val", "at": "best_val", "label": "dih+dist vs dihedral"},
               {"a": "dih+dist", "b": "seq", "metric": "val_nats_tok", "split": "val", "at": "best_val", "label": "dih+dist vs seq"}],
 "seeds": [0, 1, 2, 3, 4], "floor": "pooled:cath42_val", "parent": null}
```
Spec paths are relative to the proposal file, so arm specs live in `proposals/arms/`.

Predicates use `mean(label)`, `won(label)`, `n(label)`, `p(label)` and `q(label)`, with numbers, comparisons, and `and`/`or`/`not`. A negative mean means the first arm is better. The MDE at n=5 is about 0.0029 nats. A result below it is "below resolution", not a null.

## Starting hypotheses (reorder them as you learn)

1. **Pairwise distance bias** (`dist`, `key_offset` 1), on top of seq, and on top of dihedral. Is pairwise information additive to torsions? This is the channel the paper says is missing.
2. **Distance bias form.** Compare `key_offset` 0 vs 1, and 1 Å vs 2 Å buckets.
3. **Route on torsions.** Compare the binned 24×24 embedding vs harmonic rotation (paper §3: tied on binned data). Also test more harmonics, (1, 2, 3, 4).
4. **The relative-difference bias** (`rel`) on burial and on each xyz axis. This is the paper's §9.3 arm that tests "rotation hard-codes difference".
5. **Factored vs joint xyz embedding** (§9.3).
6. **Derived per-residue coordinates as components:**
   - contact number at 8 and 10 Å;
   - Cα virtual bond angle and torsion from the trace;
   - the distance to neighbours i±2 and i±4.
7. **Combinations of the winners:** dihedral + distance bias + burial.
8. **Shift-0 control.** This is structure-so-far only, a framing control rather than a candidate.
9. **A shuffled control** for every candidate you would put in the confirmation family.

## Confirmation (once, at the end)

When the search budget is spent, confirm your finalists **once**, on fresh seeds 5–9, in the campaign `protein-cath42-ft-confirm`. Its schedule evaluates the test split. It accepts **one** family, ever; a second is refused `campaign_closed`. The family's shape and predicate are fixed here, now, before any search result exists. You choose only which finalists go in.

1. **Choose up to 3 finalists** from the search, by validation result and lookup-adjusted gain. Write them in notes.md, with the search family ids that support each, and commit notes.md.
2. **Write `proposals/confirm.json`** with these parts:
   - `"floor": "pooled:cath42_test"` and `"seeds": [5, 6, 7, 8, 9]`;
   - arms: `seq` and `dihedral` by path, each finalist `F` by the same spec file its search family used, and `F_shuf`, the strongest finalist's shuffled control. The harness swaps in the confirmation schedule (`adopt_schedule`), so arms are retrained with test evaluation, not reused;
   - contrasts, one each with `"metric": "test_nats_tok", "split": "test", "at": "best_val"`:
     - `"<F> vs dihedral [test]"` for each finalist (the first is the key one);
     - `"<F> vs seq [test]"` for each finalist;
     - `"<F> vs <F>_shuf [test]"` for the strongest finalist;
   - **the predicate, fixed in form:** the conjunction, over every finalist F, of `mean('<F> vs dihedral [test]') < 0 and q('<F> vs dihedral [test]') < 0.05`. Nothing else, and in finalist order;
   - the hypothesis text: "Each finalist lowers held-out test loss against backbone torsions alone, on fresh seeds."
3. Run `imprint propose proposals/confirm.json --campaign ../protein-cath42-ft-confirm/campaign.json`. A refusal does not close the campaign: fix and propose again (at most three tries). Then run `imprint run <FID> --campaign ../protein-cath42-ft-confirm/campaign.json --wait`.
4. **Check novelty.** For each finding you kept, search the literature for the same or a closely related result. In notes.md, record the closest prior work (citation or link), how close it is, and whether the finding is new, reproduces known work, or extends it. Look for reasons it is already known, not for support.
5. **Conclude.** Read `imprint results <FID> --campaign ../protein-cath42-ft-confirm/campaign.json`. Write the conclusion in notes.md: what is best, by how much, against what, and what it does not show. A teacher-forced loss gain is not a sampled-generation claim, and separability is not importance. Commit `proposals/confirm.json` and notes.md whatever the verdict: this one family is the result, kept either way. Then stop: the run is over. The harness side (greedy decoding, the audits, the report) happens after you.
