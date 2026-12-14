# Injecting per-token structure into a language model: published methods

Date: 2026-10-17
Scope: published methods that feed per-residue / per-token structural coordinates into a
*language model* (pretrained pLM, general LLM, or plain transformer) — explicitly excluding
methods that are purely graph message passing over the structure.
Purpose: find a reproduction target for imprinter's next campaign, and find published
evidence on the three injection routes imprinter implements (added per-token embedding,
additive attention-logit bias, rotary/positional).

All numbers below were read off the primary source (PDF text extraction or publisher page)
during this session unless explicitly marked UNVERIFIED.

---

## 1. LM-Design — VERIFIED, and the highest-value target

**It exists, exactly as suspected.**

- Zaixiang Zheng, Yifan Deng, Dongyu Xue, Yi Zhou, Fei Ye, Quanquan Gu.
  *Structure-informed Language Models Are Protein Designers.*
- ICML 2023 (oral). PMLR v202, ICML'23 Proceedings of the 40th International Conference on
  Machine Learning, Article 1781, pp. 42317–42338.
- arXiv: [2302.01649](https://arxiv.org/abs/2302.01649) (v1 2023-02-03, v2 2023-02-09)
- bioRxiv: doi:[10.1101/2023.02.03.526917](https://doi.org/10.1101/2023.02.03.526917)
- ACM DL: [10.5555/3618408.3620189](https://dl.acm.org/doi/10.5555/3618408.3620189)
- ICML virtual page: https://icml.cc/virtual/2023/oral/25489
- Code: https://github.com/BytedProtein/ByProt (ByProt)
- Affiliation: ByteDance AI Lab (+ UW-Madison).

### Mechanism (quoted from Appendix A of the arXiv PDF)

> "the structural adapter composes a multihead attention (MULTIHEAD ATTN) that **queries
> structure information from the structure encoder**, followed by a **bottleneck feedforward
> network (FFN)** to impose non-linearity and abstract features/representations. The
> bottleneck architecture of the FFN adheres to the best practice from Houlsby et al.
> (2019)... the intermediate dimension of the bottleneck FFN was set to be half of the model
> dimension. **ROPE (Su et al., 2021) was used [to] supplement MULTIHEAD ATTN** for better
> modeling of positional information. In all our experiments, **only one structural adapter
> was placed after the last layer of pLM**, although layer-wise placement is also an obvious
> alternative and we leave it for future study."

So, precisely:

| Question | Answer |
|---|---|
| Route | **Cross-attention** adapter. Sequence features are the query; structure-encoder output is the key/value. Houlsby-style bottleneck FFN after. |
| Where | **One adapter, after the last pLM layer only.** Not layer-wise. Layer-wise is named as future work. |
| Positional | RoPE is applied *inside the adapter's cross-attention*, to carry sequence position into the structure lookup. |
| Base LM frozen? | **Yes, effectively.** The pLM contributes ~650M total params and only 5.0–11.9M are trainable. Table 1's `Trainable/Total` column reads e.g. `5.0M/659M (0.7%)`; the text says "only a tiny proportion of parameters (i.e., those of the structural adapter) are trainable". The largest variant is "22M trainable out of 3B total params (0.07%)". The paper never writes the sentence "the pLM is frozen", so this is an inference from the parameter accounting — but it is not a close call. |
| Structure encoder | A *separate, existing* model: ProteinMPNN (primary), PiFold, or GVP-TransformerEncoder (ESM-IF1's encoder with its decoder discarded). It can be fine-tuned with the adapter or kept frozen; the paper recommends **freezing** ("As little difference in sequence recovery, we suggest that freezing is the best practice"). |
| pLM used | ESM-1b 650M by default; ESM-2 8M→3B for the scaling study. |
| Training objective | **Conditional masked LM (CMLM)**, not causal. Denoising auto-encoding. |
| Inference | **Iterative refinement, 5 cycles, argmax (no sampling).** Initialised from the structure encoder's own output head (i.e. ProteinMPNN's prediction), not from all-mask ("A 'full-mask' initialization also works well but considerably sub-optimal"). Gains from refinement are 1–2%; saturates past ~6 rounds. |

### LM-Design Table 1, transcribed verbatim

Caption: *"Performance comparison between LM-DESIGN and different baseline approaches on CATH
4.2 and CATH 4.3 datasets. LM-DESIGN's results are obtained by 5-cycle iterative refinement
with argmax operator (i.e., no sampling). †: benchmarked results are quoted from Gao et al.
(2022). ‡: 'Single-chain' in Hsu et al. (2022) is defined differently. ESM-1b 650M is used as
the default pLM."*

Columns are **Perplexity (↓)** then **Median Recovery (%, ↑)**, each split Short / Single-chain / All.

**CATH 4.2**

| Model | Trainable/Total | PPL Short | PPL Single | PPL All | Rec Short | Rec Single | Rec All |
|---|---|---|---|---|---|---|---|
| †Structured Transformer (Ingraham 2019) | 1.56M/1.56M | 8.39 | 8.83 | 6.63 | 28.14 | 28.46 | 35.82 |
| †GVP (Jing 2020) | 1.0M/1.0M | 7.23 | 7.84 | 5.36 | 30.60 | 28.95 | 39.47 |
| †ProteinMPNN (Dauparas 2022) | 1.9M/1.9M | 6.21 | 6.68 | 4.61 | 36.35 | 34.43 | 45.96 |
| PiFold (Gao 2022) | 6.6M/6.6M | 6.04 | 6.31 | 4.55 | 39.84 | 38.53 | 51.66 |
| ProteinMPNN + CMLM | 1.9M/1.9M | 7.16 | 7.25 | 5.03 | 35.42 | 35.71 | 48.62 |
| **LM-Design (ProtMPNN-CMLM)** | 6.9M/659M (1.0%) | 7.02 | 6.67 | **4.63** | 35.71 | 38.61 | **53.26** |
| LM-Design (pretrained ProtMPNN-CMLM: fine-tune) | 6.9M/659M (1.0%) | 7.33 | 6.83 | 4.63 | 36.47 | 40.91 | 54.62 |
| LM-Design (pretrained ProtMPNN-CMLM: freeze) | 5.0M/659M (0.7%) | 7.01 | 6.58 | 4.41 | 35.19 | 40.00 | 54.41 |
| PiFold (reimpl.) | 6.6M/6.6M | 6.94 | 6.82 | 4.69 | 36.67 | 38.21 | 50.22 |
| **LM-Design (PiFold)** | 11.9M/664M (1.7%) | 6.77 | 6.46 | **4.52** | 37.88 | 42.47 | **55.65** |

**CATH 4.3**

| Model | Trainable/Total | PPL Short | PPL Single | PPL All | Rec Short | Rec Single | Rec All |
|---|---|---|---|---|---|---|---|
| GVP-large (Hsu 2022) | 21M/21M | 7.68 | ‡6.12 | 6.17 | 32.60 | ‡39.40 | 39.20 |
| GVP-Transformer (Hsu 2022) | 142M/142M | 8.18 | ‡6.33 | 6.44 | 31.30 | ‡38.50 | 38.30 |
| + 1.2M AF2 predicted data (Hsu 2022) | 142M/142M | 6.05 | ‡4.00 | 4.01 | 38.10 | ‡51.50 | 51.60 |
| LM-Design (pretrained GVP-TransEncoder: freeze) | 6.3M/800M (0.8%) | 6.61 | 7.64 | 3.92 | 42.31 | 38.64 | 56.49 |
| ProteinMPNN + CMLM | 1.9M/1.9M | 6.31 | 6.32 | 4.85 | 40.30 | 39.02 | 48.25 |
| LM-Design (ProtMPNN-CMLM) | 6.9M/659M (1.0%) | 5.96 | 5.85 | 4.48 | 44.12 | 44.05 | 54.05 |
| LM-Design (pretrained ProtMPNN-CMLM: fine-tune) | 6.9M/659M (1.0%) | 5.94 | 5.80 | 4.20 | 45.65 | 46.15 | 55.92 |
| LM-Design (pretrained ProtMPNN-CMLM: freeze) | 5.0M/659M (0.7%) | 5.88 | 5.66 | 4.19 | 45.71 | 46.15 | 56.38 |
| PiFold (reimpl.) | 6.6M/6.6M | 5.88 | 5.55 | 4.47 | 42.86 | 43.69 | 50.68 |
| **LM-Design (PiFold)** | 11.9M/664M (1.7%) | 5.66 | 5.52 | **4.01** | 46.84 | 48.63 | **56.63** |

**Headline answers for imprinter's purposes:**
- **CATH 4.2 test perplexity (All):** LM-Design (PiFold) **4.52**; LM-Design (ProtMPNN-CMLM) **4.63**; best-perplexity variant is LM-Design (pretrained ProtMPNN-CMLM: freeze) at **4.41**.
- **CATH 4.2 test median recovery (All):** LM-Design (PiFold) **55.65%**.
- Note the perplexity improvement over PiFold is *tiny* (4.55 → 4.52) while the recovery
  improvement is large (51.66 → 55.65). This is because LM-Design's gain comes from iterative
  argmax refinement, which perplexity does not measure. **If imprinter benchmarks perplexity
  only, LM-Design looks like a no-op; the whole result lives in the decode protocol.** This is
  the single most important methodological warning in this document.

**Internal inconsistency to be aware of:** the body text says LM-Design improves
ProteinMPNN+CMLM on CATH 4.2 "48.62%→52.99%", but Table 1 gives 53.26 for the same row.
The abstract's "55.65%/56.63% on CATH 4.2/4.3" matches Table 1's LM-Design (PiFold) rows.
Prefer Table 1.

### Corrections to the "known already" list

- The previous review had **Ingraham 2019 perplexity 6.85**. That number is correct *as
  originally published* — Ingraham et al., NeurIPS 2019, Table 2: Structured Transformer
  8.54 / 9.03 / **6.85** on Short / Single chain / All, CATH 4.2, test set sizes **94 / 103 /
  1120**. But every subsequent benchmark table *reproduces* the model and gets a different
  number: PiFold's Table 1 reports StructGNN 6.40 and GraphTrans **6.63** on All, and
  LM-Design quotes 6.63. So "the Ingraham baseline on CATH 4.2 All" is 6.85 (original) or
  6.63 (reproduced). Cite which one you mean.
- **GVP 5.29** does not appear in either of the two benchmark tables I checked. Both PiFold
  (Table 1) and LM-Design (Table 1) report GVP perplexity **5.36** on CATH 4.2 All. 5.29 is
  plausibly from the GVP paper's own reporting — UNVERIFIED here. Use 5.36 for table-to-table
  comparability.
- **PiFold 4.55** confirmed exactly (PiFold Table 1, CATH 4.2 All).

---

## 2. Other published methods that inject per-residue structure into a *pretrained* LM

Ordered by how close they sit to imprinter's design.

### 2a. SI-Tuning — the one that actually uses an attention-logit bias

- Zhang Z, Zhou Y, Zheng J, Feng C, Cui S, Wang S, Li Z. *Boost Protein Language Model with
  Injected Structure Information Through Parameter Efficient Fine-tuning.*
- **Computers in Biology and Medicine** 195:110607 (2025).
- doi:[10.1016/j.compbiomed.2025.110607](https://doi.org/10.1016/j.compbiomed.2025.110607),
  PMID 40592174.
- Code: https://github.com/Nocturne0256/SI-tuning

Abstract, verbatim on the mechanism: *"SI-Tuning maintains the original model parameters in a
frozen state while optimizing task-specific vectors for **input embedding and attention
maps**. Structural features, including **dihedral angles and distance maps**, are used to
derive this vector."*

Secondary description (from search summary of the paper body, **UNVERIFIED** — ScienceDirect
full text was not reachable this session): distance maps are transformed by **radial basis
functions** and the resulting pairwise term is injected into the attention matrix of each
attention block; the dihedral-angle series becomes an angular embedding via a self-gate module
and is fused with the sequence embedding; LoRA is the adaptation learner; <2% additional
parameters.

Results: 93.95% accuracy on DeepLoc binary, 76.05% on Metal Ion Binding, on ESM-2 650M —
beating SaProt. No CATH 4.2 inverse-folding numbers (it is a property-prediction paper).

**This is the closest published analogue to imprinter's full three-route design**: a frozen
pretrained LM, a per-token structural embedding added to the input, *and* a distance-derived
additive term in the attention logits of every layer. The GitHub README confirms "both
individual-level (dihedral angle) and pairwise-level (distance map) structural features" and
LoRA, but does not document an ablation separating the embedding route from the attention-map
route. **If imprinter wants published evidence specifically on the attention-bias route, this
paper's ablation section is the single most important thing to read, and I could not reach
it.**

### 2b. ProSST — structure in the attention logits, with the ablation imprinter needs

- Mingchen Li, Yang Tan, Xinzhu Ma, Bozitao Zhong, Huiqun Yu, Ziyi Zhou, Wanli Ouyang,
  Bingxin Zhou, Pan Tan, Liang Hong. *ProSST: Protein Language Modeling with Quantized
  Structure and Disentangled Attention.*
- **NeurIPS 2024.** [Proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/3ed57b293db0aab7cc30c44f45262348-Paper-Conference.pdf)
- bioRxiv doi:[10.1101/2024.04.15.589672](https://doi.org/10.1101/2024.04.15.589672)
- Code: https://github.com/ai4protein/ProSST (also mirrored at openmedlab/ProSST)
- 110M params. **Pretrained from scratch** (MLM on 18.8M AlphaFold-DB structures) — *not* an
  adapter on a frozen LM. So it answers question 3, not question 2, strictly.

Mechanism, verbatim (Eq. 1 and Eq. 4 of the paper). Each residue position carries three
things: residue hidden state `R_i`, local-structure-token embedding `S_i`, relative-position
embedding `P_{i|j}`. DeBERTa-style disentangled attention expands the logit into nine terms,
of which five are kept:

> `Â_ij = Q^r_i K^r_j^T  (residue-to-residue)`
> `      + Q^r_i K^s_j^T  (residue-to-structure)`
> `      + Q^r_i K^p_δ(i,j)^T  (residue-to-position)`
> `      + K^r_j Q^s_i^T  (structure-to-residue)`
> `      + K^r_j Q^p_δ(j,i)^T  (position-to-residue)`
> scaled by `1/sqrt(5d)`, then `R_o = softmax(Â/sqrt(5d)) V^r`.

Structure tokens come from a **GVP encoder over each residue's local neighbourhood, k-means
quantized to K=2048 centroids** (richer than Foldseek's 3Di, which only sees the previous and
next residue).

**Table 4, the ablation that matters most for imprinter** (DeepLoc acc, ProteinGym Spearman,
NDCG, Top-Recall, pretraining-validation perplexity):

| Variant | DeepLoc Acc% | ProteinGym ρs | NDCG | Top-Recall | Pretrain PPL ↓ |
|---|---|---|---|---|---|
| ProSST (full) | 94.32 (±0.10) | 0.504 | 0.777 | 0.239 | **9.033** |
| − P2R (position-to-residue) | 91.31 | 0.478 | 0.778 | 0.227 | 9.173 |
| − R2P (residue-to-position) | 92.17 | 0.466 | 0.772 | 0.216 | 9.410 |
| **− R2S (residue-to-structure)** | 90.48 | 0.438 | 0.766 | 0.208 | **12.142** |
| − S2R (structure-to-residue) | 91.27 | 0.475 | 0.779 | 0.226 | 9.355 |
| − PE (all positional encoding) | 86.05 | 0.095 | 0.634 | 0.126 | 13.885 |
| **ProSST (standard self-attention, structure cues still present)** | 90.37 | 0.401 | 0.728 | 0.189 | **12.346** |

Paper's own reading, verbatim: *"removing 'R2S' item results in a significant increase in
Perplexity from 9.033 to 12.142, underscoring the important role of structure information...
Compared with standard self-attention, our attention formulation gets better results for all
metrics, indicating that explicitly modeling structure cues is crucial for integrating such
information."*

Also verbatim and important: *"There is almost no difference in performance between ProSST
(K=1) and ProSST (K=0), indicating that the improvement does not come from the rise in
parameters of disentangled attention."* — i.e. the gain is the structural signal, not the
extra capacity.

**This is the strongest published evidence that the attention-logit route carries real
structural signal in a protein LM: 9.03 → 12.35 perplexity when you keep the structure tokens
but route them only through the embeddings instead of the logits.** See §3 for why this does
*not* straightforwardly contradict imprinter's null result on distance bias.

### 2c. PST (Protein Structure Transformer) — structure added to Q, K and V

- Dexiong Chen, Philip Hartout, Paolo Pellizzoni, Carlos Oliver, Karsten Borgwardt.
  *Endowing protein language models with structural knowledge.*
- arXiv: [2401.14819](https://arxiv.org/abs/2401.14819) (2024-01-26)
- Journal version: Hartout P, Chen D, Pellizzoni P, Oliver C, Borgwardt K. **Bioinformatics**
  41(11):btaf582 (2025), doi:[10.1093/bioinformatics/btaf582](https://doi.org/10.1093/bioinformatics/btaf582),
  PMCID PMC12603367.

Mechanism, verbatim (Eq. 5):

> `Q_s = Q + φ_θ(X,G) W_Q^s`,  `K_s = K + φ_θ(X,G) W_K^s`,  `V_s = V + φ_θ(X,G) W_V^s`

where `φ_θ` is a GNN "structure extractor" over the local structural neighbourhood. So the
structural features are **added to the Q/K/V inputs** of each ESM-2 self-attention block —
*not* to the logits and *not* to the token embeddings at the bottom of the stack.
Initialised from pretrained ESM-2 weights and further pretrained with MLM on a small structure
DB (~542K structures).

Freezing: the paper offers both. Verbatim: *"refining only structure extractors while keeping
the backbone transformer frozen yields substantial improvements"*, and §4.4.3 reports that
structure-extractor-only pretraining is comparable to full-model pretraining at better
parameter efficiency.

### 2d. SES-Adapter — cross-attention adapter on a frozen pLM, discrete structure tokens

- Yang Tan, Mingchen Li, Bingxin Zhou, Bozitao Zhong, Lirong Zheng, Pan Tan, Ziyi Zhou,
  Huiqun Yu, Guisheng Fan, Liang Hong. *Simple, Efficient and Scalable Structure-aware Adapter
  Boosts Protein Language Models.*
- arXiv: [2404.14850](https://arxiv.org/abs/2404.14850) (2024-04-23).
  Journal venue UNVERIFIED.

Structure inputs: Foldseek **3Di tokens (20-dim alphabet)** and **DSSP secondary-structure
tokens (8-dim)**, each tokenized with the amino-acid vocabulary and passed through an
embedding layer. Fusion is **cross-modal attention with RoPE**, with an unusual direction:
*"PLM embeddings serve as both key and value, while structural embeddings function as the
query"* — the reverse of LM-Design. The PLM is **fully frozen**: *"The PLM is frozen during
downstream task training, meaning its gradients do not update."* Only the cross-modal
attention layers and the classification head train.
Reported: up to +11% (avg +3%) on downstream tasks, up to 1034% training speedup.

### 2e. SaProt — structure as a fused *vocabulary*, i.e. the embedding route in its purest form

- Jin Su, Chenchen Han, Yuyang Zhou, Junjie Shan, Xibin Zhou, Fajie Yuan. *SaProt: Protein
  Language Modeling with Structure-aware Vocabulary.* **ICLR 2024 (spotlight)**,
  OpenReview 6MRm3G4NiU.
  [Proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/1c42513b8895ab11fbbb5b7e8e6b6b02-Paper-Conference.pdf)
  Code: https://github.com/westlake-repl/SaProt
- Mechanism: take the 20 amino acids × Foldseek's 3Di structural alphabet and form a product
  vocabulary of "SA" tokens, each encoding residue + local structure jointly. Then train an
  ESM-backbone MLM on ~40M sequence/structure pairs. Structure enters **only through the token
  embedding table** — the cleanest published instance of imprinter's "added per-token
  embedding" route. Trained from scratch on the new vocabulary (not an adapter).
- Useful negative finding, worth knowing before imprinter trains on predicted structures: a
  decrease in loss on predicted structures did not correspond to a decrease in loss on real
  structures, and those models failed to learn useful representations. (Reported in the paper;
  I read this via search summary — **UNVERIFIED** against the PDF.)

### 2f. General LLMs: structure as a projected soft prefix

The only route published here is the multimodal-adapter recipe — a frozen structure encoder
whose output is linearly projected into the LLM's embedding space and **prepended** as soft
tokens. This is *not* per-token structure aligned to per-token text; it is a pooled or
fixed-length prefix. It is therefore a poor analogue for imprinter.

- **ProteinGPT** — [arXiv:2408.11363](https://arxiv.org/abs/2408.11363). Frozen ESM-IF1
  (`esm_if1_gvp4_t16_142M_UR50`) as structure encoder + frozen ESM-2 3B as sequence encoder →
  linear projection → soft prompt for Vicuna / LLaMA-2 / LLaMA-3. Two-stage training; in
  stage 1 only the projection adapter trains.
- **ProtChatGPT** — [arXiv:2402.09649](https://arxiv.org/abs/2402.09649). ESM-1b (1D) +
  NetSurfP (2D) + ESM-IF1 (3D), a Q-Former-style "PLP-former", then two FC layers project into
  the LLM embedding dimension; the projected protein prompts are **concatenated in front of**
  the question embeddings.

Venues/peer-review status for both: **UNVERIFIED**.

### 2g. METL — closest to imprinter's *positional* route, and closest to imprinter's *scale*

- Gelman S, Johnson B, Freschlin CR, Sharma A, D'Costa S, Peters J, Gitter A, Romero PA.
  *Biophysics-based protein language models for protein engineering.*
- **Nature Methods** 22(9):1868–1879 (2025).
  doi:[10.1038/s41592-025-02776-2](https://doi.org/10.1038/s41592-025-02776-2),
  PMID 40935922, PMCID PMC12446067.

Mechanism, verbatim from the PMC full text: the protein is represented as an undirected graph,
*"we place an edge between any pair of nodes if the beta carbon atoms (Cβ) of the residues are
within 8 Å of each other"*; graph distances are *"clip[ped]... at 3"*; and then —
*"When calculating attention between sequence positions i and j, we add the key and value
positional embedding vectors to the keys and values, respectively."*

That is Shaw-style **relative position embeddings whose index is a structural (graph) distance
rather than a sequence distance** — a direct structural analogue of imprinter's
rotary/positional route, implemented on K and V rather than on logits.

**Trained from scratch, not an adapter.** METL-Local ≈ **2.5M params**; METL-Global ≈ **20M**
(also 50M). Pretraining signal is **Rosetta biophysical simulation data**, not sequence
likelihood. This is the single published work closest to imprinter's own regime (4.7M params,
from scratch), and it is evidence that a small from-scratch transformer with structure-indexed
relative position embeddings is a publishable result in a top-tier venue.

Related, for completeness: **SeqDance / ESMDance** — Hou C, Zhao H, Shen Y, *Protein language
models trained on biophysical dynamics inform mutation effects*, PNAS 123(4) (2026),
doi:[10.1073/pnas.2530466123](https://doi.org/10.1073/pnas.2530466123), PMID 41576089. Trained
on MD- and normal-mode-derived dynamic properties of 64,000+ proteins. Injection mechanism
**UNVERIFIED** — not inspected this session.

---

## 3. Route-by-route mapping, and what the literature actually says about attention bias

### 3.1 Which imprinter route does each method resemble?

| Method | Added per-token embedding | Attention-logit bias | Rotary / positional | Other |
|---|---|---|---|---|
| **LM-Design** | — | — | RoPE, but only *inside* the adapter | **Cross-attention** adapter after the last pLM layer |
| **SI-Tuning** | ✔ (dihedral angles → input embedding) | ✔ (**distance map → RBF → attention matrix, every block**) | — | LoRA; frozen ESM-2 |
| **ProSST** | — (structure is a *separate* token stream, not summed) | ✔ (R2S and S2R terms added to logits) | ✔ (relative-position terms in logits, DeBERTa-style) | Disentangled attention replaces self-attention |
| **PST** | ✔-ish — added to **Q, K and V** at every layer, not to the embeddings | — | — | GNN structure extractor per layer |
| **SES-Adapter** | — | — | RoPE inside the fusion block | Cross-attention, structure as query |
| **SaProt** | ✔✔ (pure embedding route: structure folded into the vocabulary) | — | — | — |
| **METL** | — | — | ✔✔ (structure-distance-indexed relative position embeddings added to **K and V**) | — |
| **ProteinGPT / ProtChatGPT** | ✔ as a prepended soft prefix, not per-token | — | — | — |

Notable gap: **nobody publishes a scalar-distance additive bias as the *primary* structure
route in a protein LM.** SI-Tuning does it but bundles it with a dihedral embedding route and
does not isolate it (as far as I could verify). ProSST's attention-logit terms are *not* scalar
distance biases — they are learned bilinear products `Q^r_i · K^s_j` between a residue query
and a structure-token key, i.e. **content-dependent and full-rank, not a precomputed scalar
function of distance.**

### 3.2 Published evidence on the attention-bias route, specifically

**Yes, the route is published and it works — but the published wins use a richer bias than a
scalar distance.** This is the crux of reconciling imprinter's null result with PiFold's
ablation.

*Protein LMs:*
- **ProSST, NeurIPS 2024** (§2b). Keeping the structure tokens but routing them through plain
  self-attention instead of the structure-cross terms in the logits costs **9.03 → 12.35
  pretraining perplexity**. Removing just the residue-to-structure logit term costs
  **9.03 → 12.14**. The bias route is where most of the structural value lands. But the bias
  is a learned inner product against a 2048-way quantized local-structure embedding, not a
  function of pairwise distance.
- **SI-Tuning, CBM 2025** (§2a). Distance map → RBF → added to the attention matrix of every
  block, on a frozen ESM-2. Beats SaProt on DeepLoc and Metal Ion Binding. **No isolating
  ablation verified.**

*Molecular / graph transformers — the canonical precedent for a true scalar distance bias:*
- **Graphormer** — Ying et al., *Do Transformers Really Perform Bad for Graph
  Representation?*, NeurIPS 2021, [arXiv:2106.05234](https://arxiv.org/abs/2106.05234).
  Logits are `q_i·k_j + b_{ψ(i,j)} + (edge term)`, where `ψ(i,j)` is the shortest-path
  distance and `b` is a learnable per-distance scalar **shared across all layers**. This is
  almost exactly imprinter's distance-bias route. Known limitation stated in the follow-up
  literature: *the bias is parameterized only by relative position (SPD or edge type), so
  interaction with node features is lost.* That is precisely the degree of freedom ProSST's
  `Q^r_i · K^s_j` adds back.
- **Uni-Mol** — ICLR 2023, [OpenReview 6K2RM6wVqKu](https://openreview.net/pdf?id=6K2RM6wVqKu).
  3D distances → Gaussian basis with per-element-pair affine params → **pair representation**
  used as the attention bias, accumulated across layers. **Its ablation is the directly
  relevant one:** a variant that uses only the spatial positional encoding as a static
  attention bias (no pair-representation track that updates layer to layer) **performs worse**
  on downstream property prediction. Also: the pair-type-aware affine term ("PTAA"), which
  makes the bias depend on atom *types* and not just distance, "largely improves" performance.
  (Read via search summary of the paper and appendix; the exact ablation numbers are
  **UNVERIFIED**.)
- **Transformer-M** follows Graphormer and adds kernelized 3D inter-atomic distances as an
  additional attention bias channel. **UNVERIFIED** (not inspected).
- **RapidDock** ([arXiv:2411.00004](https://arxiv.org/abs/2411.00004)) discretizes pairwise
  distances into 257 buckets and adds learnable per-bucket attention biases. **UNVERIFIED.**

*What PiFold's ablation actually says, with the magnitude:*

PiFold Table 2 (feature-type ablation, 20 epochs, CATH 4.2 All). Removing **edge distance**
features: perplexity **4.55 → 4.80**, recovery **51.66 → 49.61**. That is the largest single
drop in the table (ranked #1 in importance). The paper's words: *"edge features are more
important than node features... edge distances are the essential features"*, with Cα–O and
C–N the most significant individual distances.

**So "essential" means about 2.05 points of recovery and 0.25 of perplexity.** That is real
but not transformative — and critically, PiFold consumes edge distances as **message-passing
edge features inside a GNN**, where they multiply into node-pair feature interactions, not as
a scalar added to a softmax logit. Three independent lines of evidence say the same thing:

1. Graphormer's own acknowledged limitation (bias parameterized by distance alone loses the
   interaction with node features).
2. Uni-Mol's ablation (static distance-derived bias < a pair track that updates per layer).
3. Uni-Mol's PTAA result (making the bias depend on the *identities* of the pair, not just
   their distance, "largely improves" results).

**Reading for imprinter: the published evidence does not contradict the measurement that a
scalar distance attention bias adds ~nothing. It predicts it.** A rank-1 scalar added to the
logits is the weakest possible form of the pair channel. The route only pays when the bias is
(a) content-dependent (ProSST's `Q^r · K^s`, Uni-Mol's PTAA) or (b) a stateful pair track that
updates across layers (Uni-Mol, AlphaFold-style pair bias). If imprinter wants to revive the
attention-bias route rather than abandon it, **the published fix is to make the bias depend on
the pair of tokens, not only on their distance** — which is the single cheapest experiment
suggested by this whole survey.

---

## 4. CATH 4.2 test native sequence recovery, with protocol per number

**Protocol facts that apply to the whole table.** The CATH 4.2 topology split originates in
Ingraham et al. 2019: **18,024 train / 608 validation / 1,120 test** chains, zero CAT-code
overlap. The three columns are: **Short** = proteins up to length 100 (**94 test chains**),
**Single chain** = recorded as single chains in the PDB (**103 test chains**), **All** = all
**1,120**. The Short and Single-chain subsets are tiny; a difference of a few points there is
a handful of proteins. Both PiFold and LM-Design state they report **median** recovery.

| Method | CATH 4.2 All | CATH 4.2 Short | CATH 4.2 Single-chain | Protocol |
|---|---|---|---|---|
| Ingraham 2019 (Structured Transformer) | **35.82%** | 28.14% | 28.46% | Median recovery, reproduced under PiFold's codeframe (PiFold Table 1 = LM-Design Table 1). |
| Ingraham 2019, *as originally published* | — | — | **27.6%** | Ingraham Table 4a. Single-chain test set (103 proteins), **sampled at T = 0.1**, "median of average over 100 designs". Also 39.2% on the separate 40-protein Ollikainen benchmark. **This is a different protocol from every number above it and is the one closest in spirit to a free-running sampled decode.** |
| GVP (Jing 2020) | **39.47%** | 30.60% | 28.95% | Median recovery, reproduced (PiFold Table 1). |
| ProteinMPNN (Dauparas 2022) | **45.96%** | 36.35% | 34.43% | Median recovery, reproduced on the CATH 4.2 split (PiFold Table 1). |
| ProteinMPNN, *as originally published* | — | — | — | **52.4%** "on native protein backbones" (vs 32.9% for Rosetta), Science 378:49–56, doi:10.1126/science.add2187. **Different test set — not the CATH 4.2 topology split.** Do not place this number in the CATH 4.2 column. |
| PiFold (Gao 2022) | **51.66%** | 39.84% | 38.53% | Median recovery, CATH 4.2 split, 10 PiGNN layers, **one-shot decode — "without autoregressive or iterative decoding schemas"**. LM-Design's reimplementation of PiFold got 50.22% All. |
| ESM-IF1 (Hsu 2022) | **not reported on CATH 4.2** | — | — | ESM-IF1 is trained and evaluated on **CATH 4.3**. PiFold's table marks the ESM-IF row as CATH 4.3. Treat any "ESM-IF1 on CATH 4.2" figure as UNVERIFIED / nonexistent. |
| **LM-Design (PiFold)** | **55.65%** | 37.88% | 42.47% | Median recovery, **5-cycle iterative refinement with argmax (no sampling)**, initialised from the structure encoder's own prediction. |
| LM-Design (ProtMPNN-CMLM) | 53.26% | 35.71% | 38.61% | Same protocol. (Body text says 52.99% for this row; prefer the table.) |
| LM-Design (pretrained ProtMPNN-CMLM: freeze) | 54.41% | 35.19% | 40.00% | Same protocol; structure encoder frozen, adapter-only training (5.0M trainable). |

For reference, on **CATH 4.3** (not 4.2):
- GVP-Transformer / ESM-IF1 without augmentation: 38.30% All.
- ESM-IF1 **with 1.2M AF2-predicted structures** (as tabulated by LM-Design): 51.60% All.
- Hsu et al.'s own abstract claims **"51% native sequence recovery on structurally held-out
  backbones"**, trained with **12M** AF2-predicted structures. (The 1.2M vs 12M discrepancy is
  between LM-Design's table label and Hsu's abstract; Hsu's abstract says 12M. Treat the exact
  augmentation scale in LM-Design's row label as UNVERIFIED.)
- LM-Design (PiFold) on CATH 4.3: 56.63%.

### Placing imprinter's 25.4%

Imprinter reports **25.4% free-running greedy recovery** (4.7M params, trained from scratch,
causal). Honest placements, best first:

1. Against **Ingraham et al.'s own 2019 published protocol** — 27.6% on the 103-protein
   single-chain set, sampled at T=0.1, median of mean over 100 designs — imprinter's 25.4% is
   **roughly at the 2019 state of the art**, modulo test subset and sampling protocol.
2. Against the modern **median-recovery-on-all-1120** convention, the comparison set starts at
   35.82% (Ingraham, reproduced) and runs to 55.65% (LM-Design). 25.4% sits **below the
   weakest entry in that table by ~10 points.**
3. **The protocols are not interchangeable.** Free-running greedy causal decode is the
   hardest of the three regimes in this table: ProteinMPNN decodes autoregressively in a
   *random* order with full structural context; PiFold decodes **one-shot** with no
   autoregression at all; LM-Design decodes with **five rounds of bidirectional argmax
   refinement warm-started from a trained inverse-folding model's output**. A single
   left-to-right greedy pass is strictly less informed than any of them. Before quoting 25.4%
   against these, either re-score imprinter under a matched protocol or state the mismatch
   every time.

---

## 5. Recommendation: the reproduction target

**LM-Design (ProtMPNN-CMLM, encoder frozen) on CATH 4.2.** Reasons:

- It is the only entry in this survey that is *simultaneously* a pretrained-LM-plus-lightweight-
  module method, a CATH 4.2 benchmark entry with both perplexity and recovery, and an
  open-source release (ByProt) with the exact data split pinned to Ingraham's published README.
- The trainable surface is **5.0M parameters** — the same order as imprinter's entire 4.7M
  model. The compute ask is an adapter, not a pretraining run. The paper reports convergence
  in "a negligible overhead of 10 epochs" when the structure encoder is frozen.
- It directly tests the hypothesis imprinter is built on: that a small learned module can hand
  per-token geometry to a language model that never saw geometry.
- Target numbers to hit: CATH 4.2 All **perplexity 4.41, median recovery 54.41%** (the
  freeze variant), or **4.52 / 55.65%** for the PiFold-encoder variant.

Two caveats before committing:

1. **LM-Design is masked/bidirectional (CMLM) and iteratively refined. Imprinter is causal and
   free-running greedy.** Reproducing LM-Design means adopting its decode protocol, or the
   recovery number will not be comparable at all. Note again that LM-Design beats PiFold by
   only 0.03 perplexity but 3.99 points of recovery — the delta is almost entirely decode, not
   modelling. A perplexity-only reproduction of LM-Design would look like a failure.
2. **Its structure "route" is cross-attention, which is a fourth route imprinter does not
   currently have.** Reproducing it faithfully means adding one.

**Second-best target, and arguably the better *first* target: METL** (§2g, Nature Methods
2025). From scratch, 2.5M/20M params, structure-distance-indexed relative position embeddings
added to keys and values — the same scale and the same spirit as imprinter's rotary route,
with a top-tier venue behind it. Much cheaper to reach than LM-Design, and it validates
imprinter's positional route rather than requiring a new one.

**Cheapest high-value experiment suggested by this survey (not a reproduction):** keep the
attention-bias route but make the bias content-dependent — a learned `Q_i · K^struct_j` term
in the logits, as in ProSST, instead of a scalar function of distance. Three independent
published results (ProSST's R2S ablation, Graphormer's stated limitation, Uni-Mol's PTAA
ablation) converge on this being the difference between the bias route paying and not paying.

---

## 6. Limitations of this review

- **WebSearch was not blocked for me this session.** The previous agent's safety-filter
  problem on protein-design queries did not recur; searches on LM-Design, protein structure
  adapters, Graphormer/Uni-Mol and multimodal protein LLMs all returned normally. Europe PMC
  and arXiv APIs also worked. No workaround was needed.
- Numbers marked verified were read from extracted PDF text or publisher metadata in this
  session: LM-Design (arXiv PDF, Tables 1–2 + Appendix A), PiFold (arXiv PDF, Tables 1–3),
  Ingraham 2019 (NeurIPS PDF, Tables 2 and 4), ProSST (NeurIPS PDF, Eqs. 1–5 + Table 4),
  ProteinMPNN (Europe PMC metadata + abstract), ESM-IF1 (PMLR page + abstract), METL (PMC full
  text), SI-Tuning (Europe PMC metadata + abstract), PST (PMC full text, Eq. 5), SES-Adapter
  (arXiv HTML).
- **Not reached:** the SI-Tuning full text on ScienceDirect (paywall). Its ablation is the one
  place that would isolate the attention-map route from the embedding route in a protein LM,
  and I could not read it. The GitHub repo is public and would answer the mechanism question
  from code if someone reads `SI_tuning.py` and the `esm/` modules.
- **Not verified:** Uni-Mol's ablation numbers, Transformer-M, RapidDock, SaProt's
  predicted-structure negative result, SES-Adapter's journal venue, peer-review status of
  ProteinGPT and ProtChatGPT, and SeqDance/ESMDance's injection mechanism. Each is flagged
  UNVERIFIED in place.
- The previously-reported GVP perplexity of **5.29** could not be reproduced from either
  benchmark table; both give **5.36**. Flagged in §1.
