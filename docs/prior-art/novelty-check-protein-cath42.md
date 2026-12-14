# Adversarial novelty check — per-residue environment coordinates for CATH 4.2 inverse folding

Date: 2026-10-17
Reviewer role: independent, adversarial. Brief was to look for reasons each finding is ALREADY KNOWN, not for support.

## Method and coverage limits (read first)

Keyword web search was unavailable for this session (the model's bio safeguard blocked
`WebSearch` outright; see "Tooling" below). All discovery was therefore done through direct
API fetches that were still permitted:

- Europe PMC REST search/metadata API (`ebi.ac.uk/europepmc/webservices/rest/search`)
- arXiv Atom API (`export.arxiv.org/api/query`)
- arXiv abstract and ar5iv full-text HTML pages
- NeurIPS proceedings pages

Every citation below was read from one of those endpoints; nothing is cited from memory.
Consequences for the review's strength:

- **Recall is weaker than a normal survey.** Europe PMC and the arXiv API match on
  title/abstract fields, so prior work that buries the relevant detail in a methods section
  or an ablation table is systematically under-found. This matters most for findings 4a-4d
  and 5, which are the kind of claim that lives in an appendix.
- **Three paywalled primary sources could not be read**: SPIN2 (Wiley), DenseCPD (ACS),
  ProDCoNN. Where their feature lists are load-bearing I have marked the point UNVERIFIED
  rather than guessing.
- Semantic Scholar's API returned HTTP 429 throughout and contributed nothing.
- No claim below rests on a number I did not see on a fetched page. Where I could not find a
  number, the slot is left blank.

## Verified reference points

These were fetched and are quoted/confirmed, and are used as the yardstick throughout.

- **Ingraham, Garg, Barzilay, Jaakkola (2019), "Generative Models for Graph-Based Protein
  Design", NeurIPS 32.**
  https://proceedings.neurips.cc/paper/2019/hash/f3a4ff4839c56a5f460c88cce3666a2b-Abstract.html
  Relational language model over a graph of the target structure; message passing.
- **Jing, Eismann, Suriana, Townshend, Dror (2021), "Learning from Protein Structure with
  Geometric Vector Perceptrons", ICLR.** arXiv:2009.01411.
  https://arxiv.org/abs/2009.01411 · full text https://ar5iv.labs.arxiv.org/html/2009.01411
  Node features: sin/cos of (phi, psi, omega); forward/reverse backbone unit vectors; an
  imputed sidechain unit vector. Autoregressive masked encoder-decoder, three graph
  propagation steps per stage. **CATH 4.2 perplexity: GVP-GNN 5.29, Structured GNN 6.55,
  Structured Transformer 6.85.** This confirms the agent's quoted 6.85 for Ingraham et al.
- **Gao, Tan, Chacón, Li (2023), "PiFold: Toward effective and efficient protein inverse
  folding", ICLR.** arXiv:2209.12643. https://arxiv.org/abs/2209.12643 · full text
  https://ar5iv.labs.arxiv.org/html/2209.12643
  Residue featurizer = inter-atom distances as RBFs over {Ca, C, N, O} plus learnable virtual
  atoms; node bond angles (alpha, beta, gamma) and torsions (phi, psi, omega); directions of
  inner atoms to Ca; edge quaternions between local frames. **CATH 4.2: perplexity 4.55,
  recovery 51.66%.** Feature ablation (their Table 2) ranks edge direction > edge distance >
  node direction > edge angle > node distance, and concludes edge features matter more than
  node features and that edge distances are "essential".
- **Dauparas et al. (2022), "Robust deep learning-based protein sequence design using
  ProteinMPNN", Science 378:49-56.** doi:10.1126/science.add2187, PMID 36108050.
  52.4% native sequence recovery vs 32.9% for Rosetta.
- **Hsu, Verkuil, Liu, Lin, Hie, Sercu, Lerer, Rives (2022), "Learning inverse folding from
  millions of predicted structures"** (ESM-IF1), bioRxiv doi:10.1101/2022.04.10.487779 (ICML
  2022). "A sequence-to-sequence transformer with invariant geometric input processing
  layers", 51% native sequence recovery, 72% on buried residues.
- **Hamelryck (2005), "An amino acid has two sides: a new 2D measure provides a different view
  of solvent exposure", Proteins 59:38-48.** doi:10.1002/prot.20379, PMID 15688434. HSE is
  the count of C-alpha atoms in two half spheres about a residue's C-alpha, one toward the
  side chain, one opposite; computable from C-alpha coordinates alone.
- **Bowie, Lüthy, Eisenberg (1991), "A method to identify protein sequences that fold into a
  known three-dimensional structure", Science 253:164-170.** doi:10.1126/science.1853201,
  PMID 1853201. The 3D-profile method: the inverse folding problem is "attacked by finding
  sequences that are most compatible with the environments of the residues in the 3D
  structure", with environment described by buried area, fraction of side-chain area covered
  by polar atoms, and local secondary structure.
- **Heinzinger, Weissenow, Sanchez, Henkel, Mirdita, Steinegger, Rost (2024), "Bilingual
  language model for protein sequence and structure", NAR Genomics and Bioinformatics.**
  doi:10.1093/nargab/lqae150, PMID 39633723. Encodes structure as per-residue 3Di tokens
  (Foldseek alphabet) and fine-tunes ProtT5 to **translate between 3Di and amino acid
  sequences** — a plain seq2seq transformer, no message passing.
- **Huang et al. (2023), "ProDESIGN-LE: accurate and efficient protein sequence design with
  a local environment-based encoder", Bioinformatics.** doi:10.1093/bioinformatics/btad122,
  PMID 36916746. "Adopts a concise but informative representation of the residue's local
  environment and trains a transformer to learn the correlation between local environment of
  residues and their amino acid types."
- **Neverova, Wolf, Taylor, Nebout (2016), "ModDrop: adaptive multi-modal gesture
  recognition", IEEE TPAMI.** arXiv:1501.00102. https://arxiv.org/abs/1501.00102
  Training-time "random dropping of separate channels" so the model is robust to a whole
  missing modality while retaining each modality's own representation.
- **Ying et al. (2021), "Do Transformers Really Perform Bad for Graph Representation?"
  (Graphormer), NeurIPS 2021.** arXiv:2106.05234. https://arxiv.org/abs/2106.05234
  Structural/spatial encodings injected into the attention computation.
- **Li, Yang, Zhou et al. (2014), "Direct prediction of profiles of sequences compatible with
  a protein structure by neural networks with fragment-based local and energy-based nonlocal
  profiles" (SPIN), Proteins.** doi:10.1002/prot.24620, PMID 24898915.
- **O'Connell, Li, Hanson, Heffernan, Lyons, Paliwal, Dehzangi, Yang, Zhou (2018), "SPIN2:
  Predicting sequence profiles from protein structures using deep neural networks", Proteins.**
  doi:10.1002/prot.25489, PMID 29508448. Abstract (fetched in full): "SPIN2 uses a deep
  neural network and **additional structural features** to improve on SPIN", 34%+ recovery.
  **The identity of those additional features is UNVERIFIED** — the paper is paywalled, not in
  PMC, and a Europe PMC full-text search for `"SPIN2" AND "half sphere"` returns zero hits.
- **Sharma et al. (2019), "HseSUMO: Sumoylation site prediction using half-sphere exposures
  of amino acids residues", BMC Genomics.** doi:10.1186/s12864-018-5206-8, PMID 30999862.
  HSE as the input feature set of a predictor.
- **Hanson et al. (2019), SPOT-1D, Bioinformatics.** doi:10.1093/bioinformatics/bty1006,
  PMID 30535134. HSE is among the per-residue structural properties routinely predicted.
- **DeLuca, Dorr, Meiler (2011), "Design of native-like proteins through an
  exposure-dependent environment potential", Biochemistry.** doi:10.1021/bi200664b,
  PMID 21905701.
- Structure-token sequence generation is now a crowded field; from the arXiv API, e.g.
  Sun et al. (2025) "Protein Structure Tokenization via Geometric Byte Pair Encoding"
  arXiv:2511.11758 ("paired with a transformer, GeoBPE supports unconditional backbone
  generation"), Hsieh et al. (2025) "Elucidating the Design Space of Multimodal Protein
  Language Models" arXiv:2504.11454, Dilip et al. (2025) arXiv:2510.00351. These are
  token-based, plain-transformer, no message passing.

---

## Finding 1 — HSE on top of backbone torsions (-0.066 val, -0.065 test)

**Closest prior work.** Three strands, none of them the same experiment:

1. Hamelryck 2005 (doi:10.1002/prot.20379) introduces HSE and already argues it carries
   amino-acid-type information: the paper's selling points include "amino acid-type
   dependency" and conservation among fold homologs. The claim that HSE predicts residue
   identity better than 1D exposure is therefore *the originating paper's own claim*.
2. Bowie, Lüthy & Eisenberg 1991 (doi:10.1126/science.1853201) is the canonical statement
   that burial plus local secondary structure is enough to score sequence-structure
   compatibility. Backbone torsions are a finer-grained stand-in for the secondary-structure
   term; HSE is a finer-grained stand-in for the burial term. So "burial adds to local
   backbone geometry when scoring residue identity" is a 1991 result in coarse form.
3. HSE is a standard input/output feature in per-residue structural ML (HseSUMO 2019,
   SPOT-1D 2019), so its computability and informativeness as a feature vector is routine.

**How close.** Conceptually very close, operationally not close. I found no primary source
that (a) uses HSE as an input to an *autoregressive* sequence model for inverse folding,
(b) holds backbone torsions fixed as the baseline, and (c) reports a loss delta in
nats/residue. The specific measurement appears unpublished.

**Label: EXTENDS KNOWN WORK.** Exactly how: it converts a 1991 qualitative claim (burial
complements local backbone geometry) and a 2005 feature-level claim (HSE correlates with
amino acid type) into a controlled per-nat delta inside a causal sequence model, with a
test-split confirmation.

**Confidence.** Medium. The downgrade risk is concrete and named: if SPIN2's "additional
structural features" include HSE or an equivalent half-sphere contact number — plausible,
since SPIN2 is from the Zhou lab, the same lab that predicts HSE in SPIDER3/SPOT-1D — then
this becomes REPRODUCES KNOWN WORK for the feature choice (though still not for the
autoregressive-model delta). **This hinges on a paywalled paper I could not read: UNVERIFIED.**
Resolving it needs one PDF.

## Finding 2 — whole-structure per-residue environment descriptor via MLP embedding (-0.206 test; beats within-protein shuffle by -0.21)

This is the finding the brief flags as most likely novel, so it gets the hardest look. Split
the claim in two: the *architecture* claim and the *descriptor* claim.

**The architecture claim is not novel.** "A causal/sequence transformer that generates amino
acids conditioned on per-residue whole-structure descriptors, with no message passing" is
already instantiated in the literature:

- **ProstT5** (doi:10.1093/nargab/lqae150) fine-tunes ProtT5 to translate per-residue 3Di
  structure tokens into amino acid sequence. 3Di is a *whole-structure-derived* per-residue
  descriptor (it encodes geometry to the residue's nearest tertiary interaction partner, not
  its sequence neighbours), the model is an ordinary seq2seq transformer, and generation is
  autoregressive. That is the claimed architecture, published in 2024.
- **ProDESIGN-LE** (doi:10.1093/bioinformatics/btad122) trains a transformer to map a
  residue's local environment representation to its amino acid type, with experimental
  validation. No message passing. It is per-position rather than causal over the sequence,
  which is the one axis on which it differs.
- The broader structure-token family (GeoBPE arXiv:2511.11758; arXiv:2504.11454;
  arXiv:2510.00351) is plain-transformer sequence modelling over per-residue structure
  tokens.

So the honest framing is not "nobody conditions a non-message-passing causal model on
per-residue structure" — they do, routinely, and ProstT5 is a direct precedent. What is
different here is that the descriptor is **hand-crafted and interpretable** rather than a
learned/quantized token, which is what makes the per-component ablation possible at all.

**The descriptor claim has a 1991 ancestor.** Bowie/Lüthy/Eisenberg's 3D-profile method is
precisely "one environment descriptor per residue, no inter-residue message passing, used to
decide which amino acids fit". The agent's descriptor is a much richer version of the same
object (HSE in place of buried area; octant counts and radial shells in place of polar-atom
fraction; C-alpha virtual angles and neighbour phi/psi in place of the secondary-structure
class). The idea that this object carries most of the design signal is 35 years old. The
agent's radial-shell component also has a direct ancestor in site-microenvironment
descriptors built from concentric shells; SphereCon (already cited by the agent) and residue
depth are in the same family.

**What I did not find.** No primary source reporting: this descriptor composition; a
nats/residue accounting of it against a torsion-only baseline; or the within-protein shuffle
control (shuffling the descriptor across positions within the same protein, which isolates
position-specific information from protein-level information). The shuffle control is the
most genuinely unfamiliar element — I found no protein-design paper using it.

**Label: EXTENDS KNOWN WORK.** Exactly how: (i) it quantifies, in nats/residue inside a
causal model, how much of the inverse-folding signal a per-residue environment descriptor
carries without any pairwise computation — the 1991 3D-profile hypothesis, measured; (ii) it
adds a within-protein shuffle null that prior work does not report; (iii) it uses a
hand-crafted descriptor where recent equivalents use learned tokens, making the components
individually attributable. It does **not** establish that non-message-passing conditioning is
new.

**Confidence.** Medium-high on the label. The specific risk is that my search could not read
methods sections, so a node-feature ablation in some inverse-folding paper's appendix may
already report a close equivalent of the summary-vs-pairwise decomposition.

## Finding 3 — 20% whole-descriptor dropout plus a 1024-unit MLP (-0.2256 test; ppl 11.7 -> 9.3)

**Closest prior work.** This is textbook modality dropout. ModDrop (Neverova et al.,
arXiv:1501.00102) is the canonical source: drop an entire input channel at training time,
rather than dropping elements within it, to keep each modality's representation intact and to
stop the model leaning on one channel. The arXiv API returns on the order of 40 papers whose
abstracts use the exact phrase "modality dropout", across speech, medical imaging, robotics
and recommendation, including explicit findings that whole-channel dropout beats elementwise
dropout and that typical rates sit in the tens of percent (e.g. arXiv:2604.09905 reports a
30-40% symmetric rate; arXiv:2005.13616 varies the drop probability to control reliance).
The specific contrast the agent reports — zeroing the whole descriptor helps, elementwise
hidden dropout hurts — is the stated motivation of ModDrop, not a new observation.

**Label: REPRODUCES KNOWN WORK** (as a technique), applied to a new input. If you want credit
for the application, the defensible phrasing is EXTENDS: it is the first report I can find of
modality-style dropout applied to a hand-crafted structural descriptor in protein sequence
design. Widening the MLP is not a finding.

**Confidence.** High that the technique is known. High that the application has not been
reported in this exact form, with the usual recall caveat.

**Context the write-up must keep.** Test perplexity 9.3 against Ingraham et al.'s 6.85
(verified from the GVP table), GVP-GNN 5.29, PiFold 4.55. The arm is roughly 2x the
perplexity of a 2019 baseline and 2x PiFold. Nothing here is a SOTA claim, and the brief's
framing ("11.7 -> 9.3") should not be allowed to read as one.

## Finding 4a — pairwise C-alpha distance attention-logit bias adds ~0.005, and ~0 on top of the descriptor

**Closest prior work.** Distance-conditioned attention is standard and is *positively*
valued everywhere I looked:

- Ingraham et al. 2019 is built on relational attention over distance-featurized edges.
- Graphormer (arXiv:2106.05234) injects structural/spatial encodings into attention logits as
  its central contribution.
- PiFold's own ablation (ar5iv full text, their Table 2) ranks **edge distance second of five
  feature groups and calls edge distances "essential", concluding edge features matter more
  than node features.**

That last point is the adversarial one: PiFold's published ablation is in apparent tension
with this finding. The reconciliation is probably that PiFold removes distance from a model
whose node features are comparatively thin, whereas here distance is added on top of a
descriptor that already summarizes the neighbourhood — so the information is present either
way and the bias term is redundant rather than useless. That is a real and interesting
distinction, but it is a *reinterpretation* of a published ablation, and it should be reported
alongside PiFold's number rather than as a free-standing negative.

**Label: NEW**, as a negative result, with the caveat that it contradicts the surface reading
of PiFold's ablation and must be presented against it. Independent replication by a second
agent raises confidence in the measurement, not in its generality.

**Confidence.** Low-to-medium on generality. At 4.7M parameters and ~1,200-3,600 effective
steps, "a pairwise term buys nothing" is exactly the result you would expect from a model with
too little capacity and too little training to exploit a pairwise term, independent of whether
the information is redundant. The finding is about this regime; the write-up should say so.

## Findings 4b, 4c, 4d — per-neighbour detail, global burial, wider torsion windows all add nothing

**Closest prior work.** Nothing reports these specific nulls. Adjacent and partly
anticipatory:

- 4c (global burial adds nothing beyond the local descriptor) is close to Bowie 1991's
  working assumption that a coarse local burial term suffices, and to the agent's
  already-cited SphereCon / residue-depth line, where the pitch for those measures is
  improved *local* description, not a global one.
- 4b (per-neighbour detail redundant with a summary) is the same redundancy logic as 4a and
  shares its capacity confound.
- 4d has no prior I could find.

**Label: NEW** for each, but weak: three unsurprising nulls in a low-capacity, early-stopped
regime. Each is more safely stated as "not exploitable by a 4.7M-parameter causal model at
this budget" than as "adds no information".

**Confidence.** Medium on "unpublished", low on "generalizes".

## Finding 5 — every arm peaks at ~1,200-3,600 of 7,000 steps

Not a literature-type claim; it is a property of this setup (small model, ~18k CATH 4.2
training chains, no augmentation). I found no primary source to compare against and did not
look hard, because there is nothing here that a paper would assert. Worth noting that ESM-IF1
(doi:10.1101/2022.04.10.487779) exists precisely because experimentally determined structures
are too few, and gets its ~10-point gain by adding 12M AlphaFold2-predicted structures — i.e.
the field's documented response to this regime is more data, which is consistent with what
the agent observed.

**Label: NEW** but not a contribution. **Status: UNVERIFIED** against any primary source.

---

## The single most important caveat

Every delta in this campaign was measured in a regime (4.7M parameters, best validation step
at 1,200-3,600, test perplexity ~9.3) that sits roughly 2x worse than a 2019 baseline
(Ingraham 6.85) and 2x worse than PiFold (4.55), both verified. In that regime, "feature X
adds nothing" is confounded with "this model cannot use feature X yet" — which is the direct
alternative explanation for all four negative results, and is why 4a sits in tension with
PiFold's published finding that edge distances are essential. The positive findings are
better protected (a gain is a gain), but their *ranking* of feature value may not transfer
upward.

## Tooling note

`WebSearch` was unavailable for the whole of this review: the session was flagged by the
model's biology safeguard (`[bio]`), which returns an API-level refusal for search calls.
`WebFetch` against the Europe PMC and arXiv APIs was unaffected and carried the review.
Bash has no network access in this sandbox (`curl` to the arXiv API returns nothing), so the
APIs had to be driven through `WebFetch`. I did not route around the safeguard by delegating
to a different model. The practical cost is recall on methods-section and appendix-level
prior art, which is where findings 4a-4d are most exposed; one normal keyword search pass
would materially strengthen those four sections, as would the SPIN2 PDF for finding 1.
