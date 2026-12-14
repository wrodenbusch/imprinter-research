# Round 10 — imprinting a pretrained VLA: design

The question rounds 8 and 9 ask on a model we train, asked on a published one.

## The gap, which is real rather than contrived

MiniVLA's checkpoint, inspected directly (`minivla-libero90-prismatic`, 1.39B parameters):

    vision_backbone   730.9M   fused DINOv2 (1024) + SigLIP (1152), 256 patches,
                               and its OWN 2D position embedding: pos_embed (1, 256, 1024)
    projector          27.6M   2176 -> 8704 -> 896, concatenating both encoders
    llm_backbone      630.2M   Qwen2.5-0.5B: vocab 151,936, width 896, q/k/v with biases

**The vision tower knows where a patch is in two dimensions. The language model that predicts the
actions does not.** After projection, 256 patch embeddings enter Qwen2.5 as a flat run of 256
positions and are addressed by ordinary 1-D rotary position. Nothing in that sequence says that
position 17 sits directly below position 1.

That is the same condition the chorales were in — position present, the structure that matters
invisible — and it is a gap in published practice, not an artefact of our setup. Nobody adds 2D
patch coordinates to the language half of a VLA; the field's answer to spatial structure is to
put a position embedding in the vision encoder and let the projector carry whatever survives.

## What makes this worth a round rather than a repeat

This project's own three-regime result: a coordinate is worth about **20% perplexity from
scratch, 7% fine-tuned and 0.04% frozen**. Rounds 8 and 9 measure the from-scratch end on robot
data and found +2.3% — already well below the from-scratch figure for text and protein, which is
itself worth explaining. Round 10 measures the fine-tuned end on the same task with a real VLA,
so the two rounds bracket the regimes on one problem for the first time.

It also tests whether the round-8/9 finding survives a model that already has a 2D position
embedding upstream. If the projector and the LLM reconstruct patch layout perfectly well from
the vision tower's own embedding, the coordinate should be worth nothing here — and that is a
clean, informative null rather than a failed round.

## The three things that have to be built

**1. A Qwen2.5 backbone with the imprint hooks.** The established pattern is
`imprinter_extensions/progen/model.py`: reimplement the architecture with imprinter's hooks
rather than depend on the upstream repo. That avoids the dependency problem (openvla-mini pins
`transformers==4.40.1` and `tokenizers==0.19.1`, which conflict with this project's environment)
and it is the only way to reach inside attention. Qwen2.5-0.5B specifics to honour exactly: q/k/v
**with biases** (unlike Llama), grouped-query attention, RMSNorm, SwiGLU, and its rotary base.

A frozen-base arm must be bit-identical to the pretrained model's own forward pass before any
coordinate is added. Round four's lesson applies with force here: a *zero-scale* arm scored
0.062 nats BETTER than its baseline because bf16 was corrupting the position angles, and the only
reason it was caught is that a zero arm is supposed to be exactly zero.

**2. The vision features.** Decision needed, and it is a real one. The continuous-tokens design
deliberately rejected pre-computing frozen vision embeddings, on the grounds that it bakes an
assumption into the data. That argument was about a round where the vision tower might train.
Here, for a LoRA or frozen-LLM arm with a **frozen** vision tower, pre-computing the 256 patch
features is exactly equivalent and perhaps ten times cheaper — 730.9M of the 1.39B parameters
never move. The honest resolution: pre-compute, and record in the pack that the tower was frozen,
so the assumption is visible in the data rather than hidden in the code. If a later round wants
to train the tower, it needs a different pack and should.

**3. Action tokenisation.** This checkpoint declares `action_tokenizer: extra_action_tokenizer` —
extra tokens added to Qwen's vocabulary, not the Residual VQ. That is the reason to prefer it:
the VQ variant needs the external `vq_bet_official` package AND a quantiser that the published
checkpoints do not ship, so its action tokeniser would have to be trained by us and would not be
the authors'. The normaliser is in the checkpoint's `dataset_statistics.json` (per-dimension mean
and standard deviation over `libero_90`) and must be used as published, not re-fitted.

## Arms

    base            the pretrained model, fine-tuned, no coordinate      the baseline
    patch_rc        2D patch position as a joint table at EMBED          the arm
    patch_rc_shuf   the same table over permuted positions               the values twin
    patch_rc_rot    2D patch position as two rotations                   the route question

Plus a **frozen** variant of the baseline and the arm, because the frozen regime is where this
project measured 0.04% and a fine-tuned number means little without it beside it.

## What this round must not claim

LIBERO-90 is the pretraining suite and LIBERO-Spatial is the evaluation suite, so they are
disjoint and a fine-tune here is a fair test rather than a re-run. But: offline action-token loss
is a proxy. The simulator is installed and verified to reset and step under GPU rendering, so
closed-loop success rate is available and is the number that matters — measured only for arms that
show an offline effect, because rollouts are slow and cannot resolve small differences.

And nothing here will be comparable to the published MiniVLA numbers, because those come from
eight-GPU training runs at global batch 256 and this is one 16GB card. The claim is the paired
within-model contrast, as it was for round 7.

## Status

Prerequisites verified: the checkpoints are downloaded (5.55 GB each, MIT licence), the code
repository is cloned, the simulator runs, and LIBERO-Spatial demonstrations are packed. The
Qwen2.5 backbone component is the next piece of work and is not started.
