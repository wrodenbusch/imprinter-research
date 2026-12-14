# Imprinter papers: a shortlist to reproduce, then let an agent beat

Date: 2026-10-14. Every number below was read from the paper's own text (arXiv / proceedings PDFs, ar5iv, OpenReview supplementary material), the official repo (GitHub API for licences) or the dataset page (HF Hub API). Citation counts are Semantic Scholar (S2) unless marked. **UNVERIFIED** marks anything that could not be checked against a primary source. "My estimate" marks compute arithmetic that is not reported anywhere.

## Summary

1. Few well-regarded imprinter papers have a with/without ablation that a ~5M-parameter model can rerun from scratch. Most ablate on top of BERT/RoBERTa plus table, web or document pretraining (TAPAS, TableFormer, MarkupLM, LayoutLMv2, SA-BERT, Uni-Mol).
2. Only two strong candidates train with next-token loss: Kim et al. (causal LM over pre-order AST nodes, ICSE 2021) and Ingraham et al. (structure-conditioned protein-sequence LM, NeurIPS 2019).
3. Graph transformers on ZINC-12k (Graphormer mechanism; SAN gives the published small-scale ablation) fit the budget and have big effects (about 2x MAE). They need an encoder mode and a regression head.
4. **Recommended first set:**
   - Kim et al.: tree-path attention bias, LM loss, py150.
   - Ingraham et al.: 3-D distance bias plus a dihedral embedding, LM loss, CATH 4.2.
   - Graphormer: shortest-path-distance bias plus a degree embedding, on ZINC-12k. The comparison target is SAN's ablation.
5. **New harness capability the set needs:**
   - a *pairwise key* for `attn_bias` (a per-pair integer from the structure, not a per-token difference);
   - an *encoder (bidirectional) mode with a pooled regression head*;
   - a *ranking metric* (mean reciprocal rank, MRR) and per-target-class loss reporting.
6. **Stretch:** TableFormer vs TAPAS (Table 5), the only published head-to-head of an `embed` imprinter against an `attn_bias` imprinter on the same data. It needs an encoder, a cell-selection head, and table pretraining or a synthetic substitute.

## Ranked table

Ablation size is the paper's own with-vs-without number. "Small-scale feasible" means: can the ablation, or a faithful analogue, run in about 40 GPU-hours on 4 × A4000 (5 seeds per arm, about 0.5–3 GPU-hours per run)?

| # | Paper | Structure | Hook | Task type | Data / HF | Ablation size | Small-scale feasible | Harness work |
|---|---|---|---|---|---|---|---|---|
| 1 | Kim et al., *Code prediction by feeding trees to transformers*, ICSE 2021 | AST (code) | attn_bias (pairwise up/down tree path); rotate depth as a built-in competitor | **next-token LM** | py150, SRI ETH download; no HF mirror of the ASTs | MRR on internal nodes 87.3→91.9; leaves 58.0→58.8 (single run) | Yes, about 1 GPU-h per epoch (my estimate) | Small: pairwise key, MRR metric, vocab cap |
| 2 | Ingraham et al., *Generative models for graph-based protein design*, NeurIPS 2019 | 3-D protein backbone | attn_bias (3-D distance) + embed (dihedral projection) | **next-token LM**, structure supplied at inference | CATH 4.2, MIT CSAIL URL (517 MB); not on HF | perplexity 6.85 full vs 7.87 distances-only vs about 17 sequence-only | Yes (tiny model; my estimate under 2 GPU-h per run) | Small–medium: loader, "structure is given" contract, k-nearest-neighbour mask |
| 3 | Graphormer (Ying et al., NeurIPS 2021) + SAN (Kreuzer et al., NeurIPS 2021) ablation | molecular graph | attn_bias (shortest-path distance) + embed (degree); SAN: embed (Laplacian eigenvectors) | encoder + regression head | ZINC-12k via PyG / benchmarking-gnns (MIT repo); HF `graphs-datasets/ZINC` is the *full* 250k set | SAN ZINC MAE 0.392 → 0.157 (full attention, ±Laplacian PE, 4 seeds); Graphormer 0.122 headline, no ZINC ablation | Yes with a shortened schedule (SAN took 17.9 h on a P100 at full length) | Medium: encoder mode, pooling regression head, graph-as-sequence input, pairwise key |
| 4 | TableFormer (Yang et al., ACL 2022) | table | attn_bias (13 categorical relations) vs TAPAS embed | encoder + cell-selection head, after table pretraining | SQA `microsoft/msr_sqa`; TabFact `wenhu/tab_fact` | SQA dev: TAPAS 57.6→29.1 as ids are removed; TableFormer 62.2→61.9 | Only a synthetic-table analogue | Large: encoder, cell head, pretraining |
| 5 | TAPAS (Herzig et al., ACL 2020) | table | embed (row, column, rank) | encoder + cell and aggregation heads, after pretraining | `microsoft/msr_sqa`, `stanfordnlp/wikitablequestions`, `Salesforce/wikisql` | −column/row: SQA SEQ 39.0→19.6, WTQ 29.0→17.3 | Only an analogue (question-answering turned into generation) | Large |
| 6 | Swin Transformer (Liu et al., ICCV 2021) | 2-D patches | attn_bias (2-D relative, table of (2M−1)²) | encoder + classification head | ImageNet-1k (not budget); CIFAR `uoft-cs/cifar10` for an analogue | ImageNet top-1: no position 80.1 → relative bias 81.3 | Only a CIFAR analogue | Medium: image input, encoder, classification head |
| 7 | RoPE-ViT (Heo et al., ECCV 2024) | 2-D patches | **rotate** (axial or mixed-frequency 2-D) | encoder + classification head | ImageNet-1k | ViT-S at 224: 80.4→80.9; tested at 96 px: 35.4→55.9 | Only a CIFAR analogue | Medium (same as Swin) |
| 8 | LayoutLMv2 (Xu et al., ACL 2021) | 2-D page layout | attn_bias (1-D, x and y relative buckets) | encoder + span head, after pretraining on 11M scanned pages | FUNSD `nielsr/funsd` (149 train forms, non-commercial); DocVQA | DocVQA val ANLS 0.7124→0.7217 (single run) | No | Large |
| 9 | MarkupLM (Li et al., ACL 2022) | HTML DOM / XPath | embed (per-level tag and subscript tables + MLP) | encoder + span head, after pretraining | WebSRC `X-LANCE/WebSRC_v1.0` (cc-by-4.0) | **none** (no without-XPath ablation) | No published target | Large |
| 10 | Uni-Mol (Zhou et al., ICLR 2023) | 3-D molecule | attn_bias (Gaussian-kernel 3-D distance, pair-type affine) | encoder + regression head, after pretraining | LMDB bundle (not HF); QM9 with positions at `yairschiff/qm9` | QM7 MAE 41.8 (3-D) vs 60.6 (shortest-path) vs 77.5 (1-D) | No (45M-param pretrained model); an unpublished small QM9 variant is possible | Medium–large |
| 11 | SA-BERT (Gu et al., CIKM 2020) | dialogue speaker | embed (speaker id) | encoder + classification head, BERT-base | Ubuntu V2 (HF loader is script-only, manual download) | Ubuntu V2 R10@1 0.781→0.786 (single run) | No (effect too small; BERT init) | Large |
| 12 | Code Transformer (Zügner et al., ICLR 2021) / TPTrans (Peng et al., NeurIPS 2021) | AST (code) | attn_bias (bucketed ancestor, sibling, shortest-path distances) | encoder-decoder + pointer network (summarisation) | CodeSearchNet `code-search-net/code_search_net` | TPTrans Python F1 31.42 (vanilla) → 36.59 (relative path) | No (wrong task type) | Large |

## Per-paper sections

### 1. Kim, Zhao, Tian, Chandra — Code Prediction by Feeding Trees to Transformers (ICSE 2021)

URLs: https://arxiv.org/abs/2003.13848 · code https://github.com/facebookresearch/code-prediction-transformer · data https://www.sri.inf.ethz.ch/py150

- **Citations:** 248 (S2).
- **Mechanism:**
  - *TravTrans:* a GPT-2-style causal LM over AST nodes in pre-order. Mixed nodes are split so internal nodes carry only a type and leaves only a value. The model has **no positional encoding at all**: early trials found it hurt.
  - *TravTrans+:* attention becomes `softmax(R ⊙ QKᵀ/√d)V`. R(a,b) encodes the up/down tree path `U^i D^j` (i steps up from a to the lowest common ancestor, j steps down to b). That R is **multiplicative**; how R's values are parameterised is UNVERIFIED.
  - *Mapping to imprinter:* `attn_bias` keyed on the pair (i, j), with i = depth(a) − depth(lca) and j = depth(b) − depth(lca). Call it "inspired by", not a replication: imprinter's bias is additive. The harness's existing rotary depth (milestone 1) and seq arms are natural competitors on the same corpus.
- **Model and headline:**
  - Model: 6 layers, 6 heads, d = 300, context 1000, vocabulary 100k.
  - Headline (Table VII, py150 leaf MRR): TravTrans 58.0, PathTrans 55.1, Deep3 43.9, Code2Seq 43.7.
  - Table V: SeqTrans (source tokens) 50.1 vs TravTrans 54.9, a comparison the authors call "not fully fair".
- **Ablation (Table X, TravTrans → TravTrans+ MRR):**

  | Prediction target | TravTrans | TravTrans+ |
  |---|---|---|
  | All leaves | 58.0 | 58.8 |
  | All internal nodes | 87.3 | 91.9 |
  | Attribute access | 60.5 | 61.2 |
  | Name | 66.6 | 67.7 |
  | Numeric constant | 63.5 | 63.5 |

  - Single runs. The authors call the leaf gain "mixed".
  - **Target the internal-node gap (+4.6 MRR)**: it is the only part of the effect likely to clear 5-seed noise.
- **Data:**
  - py150: 150k Python 2 files (100k train / 50k eval) as AST JSON, 526.6 MB.
  - No dataset licence is stated; the page says only that the source repos were MIT/BSD/Apache.
  - No HF mirror of the ASTs. `google-research-datasets/eth_py150_open` (Apache-2.0) lists file paths only.
  - Use the shipped JSON ASTs: Python 3's `ast` cannot parse Python 2.
- **Compute:**
  - (a) Full headline: 4 × V100, 11 epochs × 60 min, so about 44 V100-hours (my arithmetic). The model is about 41M fp32 parameters, about 30M of them in the embedding (my estimate from the 163 MB state dict). Fits about 40 A4000-hours with a capped vocabulary, borderline.
  - (b) Ablation at small scale: about 95M nodes per epoch (my estimate). For a 5M model, about 1 GPU-h per epoch per arm (my estimate). Feasible: 3 arms × 5 seeds × 1–2 epochs.
- **Task type:** next-token LM. No new head; needs an MRR metric (rank above 10 scores 0) and leaf vs internal-node reporting.
- **Reproduction risk:**
  - The TravTrans code is public (CC-BY-NC-4.0, archived). **TravTrans+ code is not released**: the released attention has only the causal mask.
  - No independent reproduction found.
  - Causality is safe: in pre-order every lowest common ancestor of two prefix nodes is already in the prefix.
  - At 5M parameters the vocabulary must be cut hard, because the out-of-vocabulary rate will dominate otherwise.

### 2. Ingraham, Garg, Barzilay, Jaakkola — Generative Models for Graph-Based Protein Design (NeurIPS 2019)

URLs: https://proceedings.neurips.cc/paper_files/paper/2019/file/f3a4ff4839c56a5f460c88cce3666a2b-Paper.pdf · code https://github.com/jingraham/neurips19-graph-protein-design (MIT) · data https://people.csail.mit.edu/ingraham/graph-protein-design/data/cath/chain_set.jsonl (+ `chain_set_splits.json`)

- **Citations:** OpenAlex 192. S2 was rate-limited, so the S2 count is UNVERIFIED; it is likely much higher.
- **Mechanism:**
  - The "Structured Transformer" frames inverse folding as "language modeling conditioned on an input graph".
  - The encoder attends over a k-nearest-neighbour graph built from 3-D backbone coordinates. Edge features are relative distance (RBF), direction and orientation; node features are backbone dihedrals.
  - A causal decoder emits amino acids. It sees past residues and the *whole* structure.
  - *Mapping to imprinter:*
    - `attn_bias` from pairwise Cα distance (already a supported bias source);
    - `embed` of a projected dihedral vector;
    - optionally the k-nearest-neighbour graph as an attention mask.
  - Structure is metadata supplied at inference (`FROM_SOURCE`, so `task="read"`), not something generated.
- **Model and headline:**
  - Model: 3 encoder + 3 decoder layers, hidden size 128.
  - Headline (Table 2, test perplexity short / single chain / all): 8.54 / 9.03 / 6.85.
  - Unconditional LSTM language models get about 16.06 / 16.38 / 17.13; the natural-frequency baseline is 17.83 and uniform is 20.00 (Table 1).
- **Ablation (Table 3, feature sets, perplexity short / single chain / all):**

  | Node + edge features | Short | Single chain | All |
  |---|---|---|---|
  | Dihedrals + distances + orientations | 8.54 | 9.03 | 6.85 |
  | Dihedrals + distances only | 9.11 | 9.63 | 7.87 |
  | Cα angles + distances + orientations | 9.16 | 9.37 | 7.83 |
  | Contacts + hydrogen bonds | 11.71 | 11.81 | 11.51 |

  - The structure vs no-structure gap (about 7 vs about 17) is enormous. The "distances only" row is precisely the harness's 3-D-distance `attn_bias`.
  - The unconditional baseline is an LSTM, not the same transformer, so the harness must run its own no-structure arm.
- **Data:**
  - CATH 4.2 (40% non-redundant, chains ≤ 500 residues, split by topology): 18,024 train / 608 validation / 1,120 test.
  - Not on HF (the closest is `ajiang2025/cath-4.3-backbone`, CATH 4.3 cropped to 128 residues).
  - Licence UNVERIFIED; it derives from PDB and CATH, both believed open.
- **Compute:**
  - Training time is not reported.
  - (a) Full headline: a 128-dimension, 6-layer model on 18k chains is tiny. My estimate is under 2 A4000-hours per run, so feasible.
  - (b) The ablation (4 feature arms + no-structure, × 5 seeds) at about 1–2 h each: about 20–40 GPU-hours (my estimate).
- **Task type:** next-token LM with metadata that includes structure at and after the current position.
  - The harness needs a declared look-ahead on a `FROM_SOURCE` coordinate: the structure is part of the input, not a leak.
  - The paper uses a separate encoder over the structure. A decoder-only imprinter version (structure enters only through embed and bias) is a mechanism change. That should be stated in the pre-registration.
  - Harness work: CATH loader (residues as tokens, vocabulary 20), dihedral/distance extractors, k-nearest-neighbour mask. Small–medium.
- **Reproduction risk:**
  - Official code is public (MIT, PyTorch).
  - The method is the ancestor of ProteinMPNN and of the GVP and ESM-IF lines. ESM-IF1 (ICML 2022, https://proceedings.mlr.press/v162/hsu22a/hsu22a.pdf) reports a CATH-only 1M-param model at 0.2 GPU-days, which supports the cost estimate.
  - No known controversy.

### 3. Graphormer (Ying et al., NeurIPS 2021) with SAN (Kreuzer et al., NeurIPS 2021) as the ablation anchor

URLs: https://arxiv.org/abs/2106.05234 · https://ar5iv.labs.arxiv.org/html/2106.05234 · code https://github.com/microsoft/Graphormer (MIT) · SAN https://arxiv.org/abs/2106.03893, code https://github.com/DevinKreuzer/SAN (MIT) · data https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.ZINC.html, https://github.com/graphdeeplearning/benchmarking-gnns

- **Citations:** Graphormer 1,644 (S2 NeurIPS record; a separate arXiv record has 637). SAN 856.
- **Graphormer mechanism:**
  - *Centrality* (Eq. 5): learned in- and out-degree embeddings added to node embeddings, i.e. `embed`.
  - *Spatial* (Eq. 6): a learned per-head scalar b_φ(i,j) indexed by shortest-path distance, i.e. `attn_bias` with a **pairwise key**.
  - *Edge encoding* (Eq. 7): the average of edge features along the shortest path. This is a later add-on.
- **SAN mechanism:** Laplacian eigenvector/eigenvalue pairs → small transformer → pooled, then **concatenated** to node embeddings (`embed`, learned projection).
- **Headline:**
  - Graphormer-SLIM on ZINC-12k, 489k params: test MAE **0.122 ± 0.006**, 10 seeds (Table 4).
  - PCQM4M-LSC validation MAE 0.1234 (Table 1).
- **Ablations:**
  - Graphormer's ablation (Table 5) is on **PCQM4M, not ZINC** (12 layers, 100k iterations): Laplacian PE only 0.2276 → spatial 0.1483 → + centrality 0.1427 → + edge (attention bias) 0.1304. Not in budget.
  - **SAN Figure 6 (ZINC, about 500k params, 4 seeds):**

    | Attention | Laplacian PE | ZINC MAE |
    |---|---|---|
    | Full | none | 0.392 ± 0.055 |
    | Full | node | 0.157 ± 0.006 |
    | Sparse | none | 0.267 ± 0.032 |
    | Sparse | node | 0.198 ± 0.004 |

    This is the published small-scale with/without number to reproduce. The Graphormer arms (none / degree / shortest-path bias / both) are then the harness's own ablation on the same footing.
- **Data:**
  - ZINC-12k (10k / 1k / 1k) from PyG `ZINC(subset=True)` (benchmarking-gnns split, MIT repo). Licence of the underlying ZINC15 data UNVERIFIED.
  - HF `graphs-datasets/ZINC` is the full set (220,011 / 24,445 / 5,000, licence "unknown"), **not** the subset.
- **Compute:**
  - (a) The Graphormer ZINC recipe is 400k steps at batch 256. Hardware and time are not reported (UNVERIFIED). SAN's tuned ZINC run took 17.88 h on one P100 (Appendix B.4).
  - (b) Rerunning the SAN ablation at full length is about 4 arms × 5 seeds × (~8 A4000-h; my estimate, assuming the A4000 is about 2× a P100), roughly 160 GPU-hours: **over budget**.
  - A shortened schedule (about 2 h per run) still resolves a 0.39 → 0.16 gap, but absolute MAEs will sit above the papers'. Pre-register the shortened schedule and compare *gaps*, not absolutes.
- **Task type:** graph regression, which needs:
  - (i) a bidirectional encoder mode: graphs are unordered, so a causal mask is not the paper's setting;
  - (ii) a mean-pooled regression head with an L1 loss;
  - (iii) graph-as-token-sequence input with atom-type and bond vocabularies;
  - (iv) a pairwise shortest-path key.
  - Medium work overall. (iv) is the same capability the Kim et al. tree path needs.
- **Reproduction risk:**
  - The 0.122 figure is hard to reproduce. In GitHub issue #127 (open; https://github.com/microsoft/Graphormer/issues/127), users report test MAE 0.14–0.178 with the official code.
  - In issue #35 the authors note validation MAE is "about 0.14+".
  - The repo's `zinc.sh` uses batch 64 and warmup 60k, not the paper's 256 / 40k.
  - Plan on about 0.14–0.16 from a faithful reimplementation. SAN's code ships ablation configs and `scripts/reproduce.md`.

### 4. TableFormer (Yang et al., ACL 2022)

URLs: https://arxiv.org/abs/2203.00274 · code https://github.com/google-research/tapas/blob/master/TABLEFORMER.md · SQA https://huggingface.co/datasets/microsoft/msr_sqa · TabFact https://huggingface.co/datasets/wenhu/tab_fact

- **Citations:** 162.
- **Mechanism:**
  - Score `QKᵀ/√d + b_φ(i,j)`, where φ is one of 13 relations (same row, same column, same cell, cell↔header, header↔sentence, sentence↔cell, …, others).
  - Each layer and head has 13 learned scalars, initialised to zero, added after the √d scaling.
  - TAPAS row and column embeddings are removed, and positions reset per cell.
  - Mapping: `attn_bias` keyed on a categorical pair relation. Same-row and same-column are "difference = 0" tests on row and column coordinates; the header and sentence types are a key-type lookup.
- **Headline:**
  - SQA test (Large + intermediate pretraining): 72.4, still 72.3 with rows and columns shuffled at test time. TAPAS falls 70.6 → 66.1.
  - TabFact: 81.6 vs 80.6. All results are medians of 5 runs.
- **Ablation:**
  - Table 5, SQA dev ALL, removing structure ids (rc-gp → c-gp → gp → per-cell positions):

    | Model | rc-gp | c-gp | gp | pcp |
    |---|---|---|---|---|
    | TAPAS-Base | 57.6 | 47.4 | 46.4 | 29.1 |
    | TableFormer-Base | 62.2 | 61.5 | 61.7 | 61.9 |

  - Table 7: removing the same-row relation collapses SQA from 62.1 to 32.1.
- **Data:**
  - SQA: HF script repo with a parquet conversion branch (about 3.9 MB). Licence tag ms-pl conflicts with the script's "Microsoft Research Data License".
  - TabFact: cc-by-4.0.
- **Compute:**
  - (a) Not feasible: BERT init plus TAPAS-style pretraining on 6.2M Wikipedia tables. TAPAS itself used 32 TPU v3 cores for about 3 days. TableFormer reports about +20% training time; its hardware is UNVERIFIED.
  - (b) Only a synthetic-table analogue.
- **Task type:** encoder + cell-selection head after pretraining. The row-shuffle invariance relies on bidirectional attention, so a causal mask breaks it. Large harness work.
- **Reproduction risk:**
  - Code is in the archived TAPAS repo (Apache-2.0; TABLEFORMER.md says CC-BY-SA 3.0).
  - No TableFormer checkpoints found.
  - The perturbed test sets were not released (UNVERIFIED).

### 5. TAPAS (Herzig et al., ACL 2020)

URLs: https://arxiv.org/abs/2004.02349 · https://github.com/google-research/tapas (Apache-2.0, archived) · https://huggingface.co/datasets/stanfordnlp/wikitablequestions · https://huggingface.co/datasets/Salesforce/wikisql

- **Citations:** 944.
- **Mechanism:** learned embeddings summed with the token embedding: position, segment, **column id, row id, rank id** (numeric sort order within the column) and previous-answer. This is a pure `embed` imprinter with several coordinates.
- **Headline:** WikiSQL 83.6, WTQ 48.8 (with SQA intermediate training), SQA ALL 67.2 (Tables 3–5).
- **Ablation (Table 6, dev, 200k-step pretraining):**

  | Variant | SQA SEQ | WikiSQL | WTQ |
  |---|---|---|---|
  | Full | 39.0 | 84.7 | 29.0 |
  | − column/row embeddings | 19.6 | 74.1 | 17.3 |
  | − rank embeddings | 34.4 | 84.1 | 30.7 |

- **Data:**
  - SQA (17.5k), WTQ (22k, CC-BY-SA-4.0 per the source repo; the HF tag says cc-by-4.0), WikiSQL (80k).
  - All on HF, as script repos or parquet conversions.
- **Compute:** (a) 32 TPU v3 cores × about 3 days of pretraining; not feasible. (b) Only as a new generative experiment.
- **Task type:** encoder + heads after pretraining. Large work.
- **Reproduction risk:** official code and checkpoints exist, and the paper reports medians of 5 runs. Fine-tuning is known to reproduce with released checkpoints, but that is irrelevant at 5M parameters from scratch.

### 6. Swin Transformer (Liu et al., ICCV 2021)

URLs: https://arxiv.org/abs/2103.14030 · https://github.com/microsoft/Swin-Transformer (MIT, archived)

- **Citations:** 36,487.
- **Mechanism:** `softmax(QKᵀ/√d + B)`. B is indexed per head from a learned table of size (2M−1)×(2M−1) by the (Δrow, Δcol) inside a window. This is `attn_bias` from a bucketed 2-D relative difference, a direct fit.
- **Ablation (Table 4, Swin-T):**

  | Variant | ImageNet top-1 | COCO box AP | ADE20k mIoU |
  |---|---|---|---|
  | No position | 80.1 | 49.2 | 43.8 |
  | Absolute position | 80.5 | 49.0 | 43.2 |
  | Relative bias | 81.3 | 50.5 | 46.1 |

  The COCO schedule for this ablation is UNVERIFIED.
- **Data:** ImageNet-1k, 300 epochs. Analogue: `uoft-cs/cifar10` (licence tag "unknown").
- **Compute:** (a) Not feasible (300 ImageNet epochs; GPU-hours not reported). (b) A CIFAR tiny-ViT analogue is feasible but unpublished.
- **Task type:** encoder + classification head, with image patches as input. Medium.
- **Reproduction risk:** widely reproduced. ViT's own appendix (https://arxiv.org/abs/2010.11929, Table 8) shows 1-D vs 2-D vs relative barely differ (0.640–0.643 five-shot), against 0.614 with no position. On small grids, expect "none vs some" to matter, not 1-D vs 2-D.

### 7. RoPE-ViT (Heo et al., ECCV 2024)

URLs: https://arxiv.org/abs/2403.13298 · https://github.com/naver-ai/rope-vit (README says Apache-2.0)

- **Citations:** 320.
- **Mechanism:** 2-D `rotate` from the patch (x, y) position. RoPE-Axial splits the planes between x and y. RoPE-Mixed learns per-head and per-layer frequencies for both axes, so it can handle diagonal directions. This is the only well-regarded *rotate* imprinter with a clean ablation.
- **Headline and ablation (Tables A.3–A.5, ImageNet top-1):**

  | Test resolution | APE (absolute) | RoPE-Axial | RoPE-Mixed |
  |---|---|---|---|
  | ViT-S @224 | 80.4 | 80.9 | 80.9 |
  | ViT-S @96 | 35.4 | 55.9 | 55.7 |
  | ViT-B @512 | 80.5 | 82.0 | 82.9 |

  The real signal is under a change of test resolution.
- **Data:** ImageNet-1k with the DeiT-III 400-epoch recipe. The paper has no CIFAR results.
- **Compute:** not stated. (a) Not feasible. (b) A CIFAR / Tiny-ImageNet analogue with a resolution-shift test is feasible but new.
- **Task type:** encoder + classification head. Medium (shared with Swin).
- **Causal-LM alternative:** DARL (Li et al., ICML 2024, https://arxiv.org/abs/2403.05196; 12 citations, so not "well regarded" yet).
  - Its Table 1 shows 2-D RoPE beating 1-D in a causal image model: 84.5 vs 83.5 after autoregressive pretraining, 85.1 vs 84.2 at 384 px.
  - It is ViT-L on TPUs, and the metric is downstream fine-tuning accuracy.
- **Reproduction risk:** official code and checkpoints exist. The 224-px gap (+0.2–0.5) would sit inside 5-seed noise at small scale.

### 8. LayoutLM (KDD 2020) / LayoutLMv2 (ACL 2021)

URLs: https://arxiv.org/abs/1912.13318 · https://arxiv.org/abs/2012.14740 · https://github.com/microsoft/unilm/tree/master/layoutlmv2 · https://huggingface.co/datasets/nielsr/funsd · licence https://guillaumejaume.github.io/FUNSD/work/

- **Citations:** v1 1,165; v2 761.
- **Mechanism:**
  - v1: 2-D `embed` of the box corners (x0, y0, x1, y1). Width and height embeddings exist only in the HF implementation, not in the v1 paper.
  - v2: spatial-aware self-attention `α + b1D(j−i) + b2Dx(xj−xi) + b2Dy(yj−yi)`, per head and shared across layers. This is exactly `attn_bias` from bucketed relative differences on three coordinates.
- **Headline:** v1 FUNSD F1 0.7866; v2 FUNSD 0.8276 (Base); v2 DocVQA test ANLS 0.7808 (Base).
- **Ablation:**
  - v2 Table 5, DocVQA val ANLS: 0.7124 without spatial-aware attention → 0.7217 with it. Single run, with the visual module present.
  - v1 has **no** ablation that removes the 2-D embedding.
- **Data:**
  - FUNSD: 149 train / 50 test forms; non-commercial, research use only.
  - Pretraining uses IIT-CDIP, 11M scanned pages.
- **Compute:** v1 Base used 8 × V100 at about 80 h per epoch. Neither (a) nor (b) is feasible.
- **Task type:** encoder + token-classification or span head, after pretraining. Large.
- **Reproduction risk:**
  - Code is MIT. The v2 weights are CC-BY-NC-SA-4.0.
  - The effect is small and single-run, and FUNSD is too small for from-scratch training.

### 9. MarkupLM (Li et al., ACL 2022)

URLs: https://arxiv.org/abs/2110.08518 · https://github.com/microsoft/unilm/tree/master/markuplm · https://huggingface.co/datasets/X-LANCE/WebSRC_v1.0

- **Citations:** 84.
- **Mechanism:**
  - Each XPath level j contributes `TagEmb_j(tag) + SubsEmb_j(index)` (d = 32 each, 50 levels).
  - The levels are concatenated, passed through an FFN, and added to the token embedding. This is `embed` of a path coordinate, the closest published analogue to topos's DOM path.
  - The paper says replacing the FFN with a single linear layer made training "much more unstable".
- **Headline:** WebSRC dev EM/F1 68.39 / 74.47 (Base); SWDE F1 82.1–95.9 depending on the number of seed sites.
- **Ablation:** only of pretraining objectives (Table 4). **There is no without-XPath ablation.**
- **Data:** WebSRC (cc-by-4.0, about 650 MB, on HF). Pretraining uses 24M Common Crawl pages on 8 × A100.
- **Task type:** encoder + span head. Large; no target to reproduce.

### 10. Uni-Mol (Zhou et al., ICLR 2023)

URLs: https://openreview.net/forum?id=6K2RM6wVqKu · supplementary https://openreview.net/references/attachment?id=xzm-g1G0a&name=supplementary_material · code https://github.com/deepmodeling/Uni-Mol (MIT) · https://huggingface.co/datasets/yairschiff/qm9

- **Citations:** 710.
- **Mechanism:**
  - The pair distance goes through a pair-type affine map (multiplier and bias per atom-type pair).
  - That feeds 128 Gaussians with learned means and widths.
  - An MLP turns those into a per-head attention bias, and the pair representation is updated each layer.
  - Mapping: the pairwise 3-D-distance `attn_bias` with a learned kernel.
- **Ablation (appendix Tables 9–10, from the submission version; the camera-ready may differ):**

  | Variant | QM7 MAE | ESOL RMSE |
  |---|---|---|
  | 3-D distance (full) | 41.8 | 0.788 |
  | 2-D shortest-path (Graphormer-like) | 60.6 | 0.831 |
  | 1-D relative position | 77.5 | 0.929 |

  Whether the swap variants were also pretrained is UNVERIFIED.
- **Compute:**
  - 15 layers × 512 dims, 64 heads. The model is about 45M params by my inference from the checkpoint size.
  - Pretrained on 19M molecules × 10 conformers. Pretraining compute is UNVERIFIED.
  - Not feasible.
- **Small QM9-from-scratch analogue:** feasible but unpublished. Note Transformer-M (https://arxiv.org/abs/2210.01765, Table 6): RDKit-generated 3-D coordinates gave almost no gain (0.0872 vs 0.0878), whereas DFT coordinates did (0.0787). Coordinate quality matters.

### 11. SA-BERT (Gu et al., CIKM 2020)

URLs: https://arxiv.org/abs/2004.03588 · https://github.com/JasonForJoy/SA-BERT (no licence) · https://huggingface.co/datasets/ubuntu-dialogs-corpus/ubuntu_dialogs_corpus

- **Citations:** 178.
- **Mechanism:** one of two learned speaker vectors added to every token of an utterance. This is `embed` of a speaker coordinate, the canonical dialogue imprinter.
- **Headline:** Ubuntu V1 R10@1 0.855 vs 0.808 for BERT. But most of that gain is domain-adaptive pretraining.
- **Ablation (Table 6, Ubuntu V2 only):** speaker embeddings add **+0.005** R10@1, both without adaptation (0.781→0.786) and with it (0.825→0.830). Single runs.
- **Data:** the Ubuntu HF loader is script-only with a manual download and licence "unknown". No HF copies of Douban or E-commerce were found (UNVERIFIED).
- **Task type:** BERT-base [CLS] classifier. Not reproducible and the effect is too small. MPC-BERT (ACL 2021, https://arxiv.org/abs/2106.01541) has no speaker-embedding ablation.
- **Practical note:** the dialogue structure type is better served by topos's own chat-role results than by any published target.

### 12. Code Transformer (Zügner et al., ICLR 2021) and TPTrans (Peng et al., NeurIPS 2021)

URLs: https://arxiv.org/abs/2103.11318 · https://github.com/danielzuegner/code-transformer (MIT) · https://proceedings.neurips.cc/paper/2021/file/4e0223a87610176ef0d24ef6d2dcde3a-Paper.pdf · https://github.com/AwdHanPeng/TPTrans

- **Citations:** Code Transformer 135. TPTrans 24 (OpenAlex; S2 UNVERIFIED).
- **Code Transformer mechanism:**
  - Relative attention terms for AST shortest-path, ancestor, sibling and personalized-PageRank distances, binned into 32 exponential bins.
  - Its ablation (Table 4, Java-small F1) uses one distance at a time: sibling 46.17, ancestor 47.89, shortest path 47.76, PPR 48.47, all four 48.75.
  - Table 3: without structure 50.34 vs full 52.22.
- **TPTrans mechanism:**
  - A GRU encodes the relative tree path between each token pair and adds it to keys and values.
  - Its ablation (Table 5, Python F1): vanilla 31.42 → relative path 36.59, the largest clean structural gap in the code literature.
  - Degrading paths to hop counts (the analogue of a bucketed-distance `attn_bias`) costs about 1 F1 on Python (35.88 → 34.89).
- **Task type:** encoder-decoder + pointer network for method-name summarisation. Large work. Error bars are reported but the number of runs is UNVERIFIED.
- **Use:** these are a mechanism menu for the automated researcher on the Kim et al. corpus, not reproduction targets.
- **Causality warning:** PPR is a whole-graph quantity and leaks future structure in a causal LM. Ancestor, preceding-sibling and tree-path distances do not.

Also checked and set aside:
- Shiv & Quirk 2019 (tree positional encoding; tree2tree encoder-decoder; exact results only in figures);
- MAT 2020 (distance-matrix attention; the ablation is within noise: removing distance *helped* BBBP and ESOL);
- Transformer-M 2023 (47M params, 4 × A100);
- ESM-IF1 2022 (data-scale paper);
- SaProt 2024 (structure tokens, masked-LM pretraining);
- Qwen2-VL M-RoPE (1.5B parameters);
- LlamaGen (no 1-D vs 2-D ablation found).

## Recommended first set

| | Kim et al. 2021 (code AST) | Ingraham et al. 2019 (protein 3-D) | Graphormer / SAN 2021 (molecular graph) |
|---|---|---|---|
| Hook | attn_bias, pairwise tree-path key (rotate depth as a competitor arm already in milestone 1) | attn_bias, pairwise 3-D distance + embed (dihedral projection) | attn_bias, pairwise shortest-path key + embed (degree / Laplacian PE) |
| Task | next-token LM | next-token LM with structure given | encoder + regression head |
| Data | py150 (SRI ETH) | CATH 4.2 (MIT CSAIL URL) | ZINC-12k (PyG / benchmarking-gnns) |
| Target ablation | internal-node MRR 87.3 → 91.9 (single run) | perplexity 6.85 full / 7.87 distances only / about 17 without structure | SAN: MAE 0.392 → 0.157 (4 seeds) |
| Est. cost | about 15–30 GPU-h | about 20–40 GPU-h | about 40 GPU-h on a shortened schedule |

**Why these three:**

- **Three different structure types, all from declared structure.** A parse tree, 3-D coordinates and a chemical graph. None needs an estimated coordinate.
- **They exercise three bias sources and both new hooks.**
  - `attn_bias` from a pair-derived integer: the tree path (Kim et al.) and the shortest-path distance (Graphormer).
  - `attn_bias` from a continuous pairwise distance (Ingraham et al.).
  - `embed` from a per-token table (degree) and from a projection (dihedrals).
  - Kim et al. on py150 also gives a free head-to-head against the existing *rotate* depth hook.
  - No well-regarded rotate-centred paper fits the budget: RoPE-ViT is ImageNet-scale. So rotate enters as a competitor arm, not a reproduction target.
- **Two of the three need no new task type.** Kim et al. and Ingraham et al. are next-token LMs, which is what the harness already trains. Only Graphormer/SAN forces an encoder and a regression head, and that is the cheapest way to add both.
- **Their effects are large enough for 5 seeds to resolve.** Ingraham et al. about 7 vs 17 perplexity; SAN 0.39 vs 0.16 MAE. Kim et al. is the weakest (+4.6 internal-node MRR, single run). It stays because it is the only well-regarded *code* imprinter paper with an LM objective, and its corpus is closest to milestone 1.
- **Data is public.** But only ZINC is even partly on the HF Hub, and that copy is the full set, not the 12k subset. py150 and CATH 4.2 are direct downloads with unstated licences (UNVERIFIED). Mirror all three into the cache with checksums.

**New harness capability required, in order of size:**

1. **Pairwise key for `attn_bias`.** A per-pair integer computed from structure, bucketed and looked up per head: tree up/down path (u, d) and graph shortest-path distance. The current design has relative difference, key-absolute value and 3-D distance only. This is shared by two of the three papers. Small–medium.
2. **"Structure given" metadata.** Coordinates available for every position, including future ones, under `FROM_SOURCE` / `task="read"` with a declared look-ahead, plus an optional k-nearest-neighbour attention mask (Ingraham et al.). Small, because the contract already names `FROM_SOURCE`.
3. **Encoder (bidirectional) mode with a pooled regression head and L1 loss**, and a non-text corpus where atoms or residues are tokens with small vocabularies (Graphormer/SAN). Medium.
4. **Metrics:** MRR with leaf vs internal-node splits; perplexity by subset (short / single chain / all); MAE. Small.

Not needed for the first set: pretraining then fine-tuning, cell or span heads, image input.

## Stretch candidate

**TableFormer vs TAPAS (Table 5).** It is the only published experiment that pits an `embed` imprinter (TAPAS row and column embeddings) against an `attn_bias` imprinter (TableFormer relations) on the same data while stripping position information step by step. That is the question imprinter exists to ask, on the structure type (spreadsheets and tables) topos already covers.

To do it the harness needs:
- encoder mode (from the first set);
- a cell-selection head;
- table pretraining, or a synthetic-table substitute that makes the comparison feasible but no longer a reproduction.

The causal-mask version cannot reproduce the row-shuffle invariance claim. Pre-register only the Table 5 ordering: the bias holds up as ids are removed, the embedding collapses.
