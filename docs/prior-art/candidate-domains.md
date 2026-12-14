# Candidate domains for imprinter

A running list of domains where a per-token coordinate might carry information the token
stream does not. Add to it freely. An entry becomes a campaign when it has a public dataset,
a coordinate that can be computed causally (or supplied from the source), and a question a
paired contrast can answer.

Status key: **idea** (no checks done), **scoped** (data and coordinate identified),
**campaign** (has a campaign folder), **done** (has a result).

## Already in imprinter

| domain | status | coordinate(s) | notes |
|---|---|---|---|
| Python source | done (M1) | AST depth (streaming parser) | Reproduced topos: −0.0069 nats/token vs −0.0076. |
| Proteins (CATH 4.2, inverse folding) | campaign (M2) | backbone torsions, 3-D position, pairwise distance bias, burial | Calibration reproduces morphe; autoresearch search next. |
| Chat transcripts | scoped | speaker, exchange index | Bundled as signature-only coordinates. |
| Code, structural (Kim et al. ICSE 2021) | idea, next milestone | AST paths and relations | Planned paper reproduction. |
| Graphs (Graphormer) | idea, next milestone | shortest-path distance, degree | Planned paper reproduction. |

## Candidates (from the user, 2026-10-15)

Nothing below has been checked. Datasets, licences and whether the coordinate helps are all open.

| domain | candidate coordinates | open questions |
|---|---|---|
| Weather | station or grid-cell latitude and longitude, altitude; time of day and season (cyclic); pairwise station distance (the distance bias already built) | Which public dataset (reanalysis or station records), and its licence? What is the token: a binned measurement? |
| Genetics | position within a gene; codon phase (cyclic, period 3); exon or intron; strand; 3-D contact (pairwise) | Which public genome resource, and its licence? Is the coordinate supplied from annotation (from the source) or computable from the prefix? |
| Legal documents | section and clause depth (like Python's AST depth); cross-reference links (pairwise); document type | Which public corpus? A streaming parser for the structure, as for Python? |
| Stocks and markets | time of day and week (cyclic); sector; cross-asset relations (pairwise) | **Lookahead risk is high:** any coordinate built from later prices leaks the future. The lookahead checks and leak canary must hold. Licensing of market data is often restrictive. |
| Mathematics | expression-tree depth; binder scope; proof-step index; for formal proofs (e.g. Lean), the proof state | Which public corpus (formal or informal)? Is a streaming parser feasible? |
| Robotics | joint angles and end-effector pose (metric, cyclic); time step; contact flags; for trajectory datasets, return-to-go or reward as a coordinate | Offline trajectory datasets fit today's next-token training (a trajectory is a token stream). Learning from a live simulator or robot (reinforcement learning) does not: see "Training regimes" below. Which public dataset? |

Status for each of these, with the dataset and licence found, is in the next table.

## Candidates (survey, 2026-10-15)

From [2026-10-15-domain-and-paper-survey.md](2026-10-15-domain-and-paper-survey.md), which
started from Hugging Face's task and dataset categories and has the full table (token stream,
risk, harness fit) and the ranked paper list. "Scoped" here means a public dataset and its
licence were found; a licence marked UNVERIFIED there is the uploader's tag only.

| domain | status | coordinate(s) | notes |
|---|---|---|---|
| Legal: statutes (US Code) | scoped | hierarchy depth (prefix, from the USLM XML); cross-references (pairwise) | `dreamproit/uscode`, CC0, 65,938 sections. Survey top-5 #4: the closest analogue of Python depth. |
| Legal: case law | scoped | section role; citation links | `HFforLegal/case-law` (cc-by-4.0 tag, upstream UNVERIFIED); `pile-of-law` is non-commercial. Structure may not survive in plain text. |
| Mathematics: generated problems | scoped | expression-tree depth (prefix); module id | DeepMind mathematics generator, Apache-2.0; the Hub copy is a dead loader script, so regenerate locally. |
| Mathematics: Lean 4 proofs | scoped | tactic nesting depth; proof-step index; proof state (needs Lean) | `internlm/Lean-Workbook`, `AI-MO/NuminaMath-LEAN`, Apache-2.0. Small for from-scratch training. |
| Documents: Wikipedia sections | scoped | section depth and index | `wikimedia/wikipedia`, CC-BY-SA-3.0 + GFDL. Whether heading markers survive in the text is unchecked. |
| Weather: one station | scoped | time of day and year (cyclic); variable id | `THULab/jena_weather` (apache-2.0 tag; station's own terms UNVERIFIED), Chronos-style quantised tokens. Survey top-5 #3. |
| Weather: global grid (ERA5) | scoped | latitude, longitude; pairwise distance; time of day | `TornikeO/era5-5.625deg`; ERA5 is CC-BY per Copernicus. A faithful setting needs a non-causal model. |
| Stocks and markets | idea | day of week (cyclic); ticker or sector; past-only correlation | Hub copies exist but their provenance and licences are UNVERIFIED (likely vendor scrapes). Lookahead risk as above. |
| Genetics: human genome | scoped | codon phase (cyclic, period 3), exon/intron (from annotation, look-ahead); chromosome offset | GRCh38 via `InstaDeepAI/human_reference_genome` (dead loader script) plus GENCODE; licences UNVERIFIED but believed open. A "structure given" read task, like CATH. |
| Molecules: SMILES | scoped | branch depth and ring-bond pairing (both prefix) | `hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC`, CC0 tag (PubChem public data). A Python-depth analogue with a tiny vocabulary. |
| Molecules: 3-D (QM9) | idea | pairwise 3-D distance | `yairschiff/qm9`, no licence tag; QM9 licence UNVERIFIED. |
| RNA secondary structure | idea | base-pair partner (pairwise); dot-bracket depth | `multimolecule/bprna`, AGPL-3.0 tag, which is unusual for data and unchecked upstream. |
| Music: four-part chorales | scoped | voice (S/A/T/B); time step and beat | JSB Chorales in Coconet format (GitHub, no licence file; Bach is public domain). Survey top-5 #1: reproduces Music Transformer's Table 2. |
| Music: MIDI | scoped | bar and beat position (prefix, estimated); instrument | Lakh MIDI, CC-BY 4.0 (publisher), 176,581 files. |
| Speech | scoped | frame time; word or phone index (forced alignment) | `openslr/librispeech_asr`, CC-BY-4.0. Needs a pretrained audio codec to make tokens. |
| Tabular | scoped | column id; row index; same-column pairs | `scikit-learn/adult-census-income` (cc0 tag; UCI terms UNVERIFIED). Rows are short; topos's spreadsheets already cover grids. |
| Graphs: molecules (OGB) | scoped | shortest-path distance, degree, random-walk encodings | `OGB/ogbg-molhiv`, MIT. Joins the planned Graphormer work; needs a non-causal model. |
| Robotics: offline locomotion (D4RL) | scoped | episode time step; return-to-go; joint index | D4RL datasets CC BY 4.0 (`farama-minari/D4RL`, `edbeeching/decision_transformer_gym_replay`). Survey top-5 #5: offline loss now; return needs an environment loop. |
| Robotics: manipulation (PushT) | scoped | time step; contact or phase flags if logged | `lerobot/pusht`, MIT, 206 episodes. |
| Images as pixel tokens | scoped | row and column | `ylecun/mnist` (mit tag, original terms UNVERIFIED). Coordinate is redundant with raster position unless image size varies. |

## Training regimes beyond "train a small model from scratch on next-token loss" (user, 2026-10-15)

Today imprinter trains one kind of model: a small causal next-token model from scratch (the
bundled backbone, or an outside one through the backbone component). Each regime below would
test whether imprinting still helps, and each needs harness work first.

| regime | what it would test | what imprinter lacks today |
|---|---|---|
| Fine-tuning an existing pretrained model | Do coordinates help a model that already knows the domain, or only a small one learning from nothing? | Loading pretrained weights as a backbone (harness-side; agent code may not fetch weights); hooks into that model's attention and embeddings; a schedule for fine-tuning. Licence of the base model. |
| Diffusion models (and other non-causal models, e.g. masked or encoder models) | Do coordinates help when the model sees the whole sequence at once rather than left to right? | A training objective other than next-token loss; the backbone contract refuses non-causal modes today; the lookahead and "from prefix" rules are written for left-to-right models and would need a non-causal counterpart. |
| Reinforcement learning (e.g. robotics in simulation) | Do coordinates speed up learning from reward, not just from data? | An environment loop, a reward signal and a policy-learning objective; the paired-seed statistics would carry over, but the metric would be return, not nats per token. |

## How to add one

Add a row: the domain, one or two candidate coordinates, and the open questions. When it gets
a dataset and a coordinate, move it to "scoped" and note where the data lives and under what
licence.
