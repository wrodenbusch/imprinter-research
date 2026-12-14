"""The chorale campaigns: how much of a published relative-attention gain can a
content-independent attention bias recover? Run to regenerate every campaign.json and specs/.

Music Transformer (Huang et al., arXiv:1809.04281, Table 2) is the only well-regarded causal
language-model paper that publishes an ablation separating a coordinate's *value* from the
*route* it enters by, on a dataset small enough to run in minutes (validation nats/token):

    baseline                                    0.417
    + time-step sinusoids                       0.398
    + sinusoids and voice labels                0.370
    relative attention                          0.357
    relative + sinusoids + voice labels         0.347

Their relative attention is **content-dependent**: it adds ``q . r_{i-j}``, a dot product
between the query and a learned relative-position embedding. imprinter's ``rel`` bias is a
learned scalar per distance bucket per head, with no dependence on what the two tokens are.
Both protein campaigns found the attention-bias route nearly worthless, and the literature
survey (docs/prior-art/llm-structure-injection.md) found that every published success
on that route is content-dependent. Here the route has a published gain -- the largest single
effect in the table, 0.417 to 0.357 -- so how much a content-independent scalar recovers is a
measurement rather than a guess. **That is this campaign's question.**

The architectures differ, as they did for Ingraham: theirs is a 6-layer, 256-wide model with
their own regularisation, this is a 4-layer, 128-wide causal LM on the same token stream. Only
the direction and the rough size of each effect are comparable, not the absolute nats. The
calibration campaign reports the paper's column beside ours and gates on nothing.

Every coordinate here is a function of the token's position -- voice is ``index % 4``, step is
``index // 4``, beat is ``step % 16`` -- so none of them can leak the future, and the campaign
is a clean test of routes and representations rather than of information content. They are read
at ``shift=1``: position t predicts token t+1, so the coordinate describes the token being
predicted, which is what Music Transformer conditions on.

The floor is **declared**, not pooled: no multi-seed spread exists yet for this corpus. A
pooled floor replaces it once a few families have run.
"""
import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))
from imprinter.campaign import Campaign  # noqa: E402
from imprinter.spec import (Coordinate, EmbedAllocation, ExtractorRef, Geometry,  # noqa: E402
                            InferenceMode, InferenceRule, Kind, LogitBiasAllocation, Provenance,
                            Schedule, Site, Spec)

from imprinter_extensions.chorale import LICENCE, RENDER  # noqa: E402

os.environ.setdefault("IMPRINTER_CACHE", "/mnt/ai/imprinter/cache")
#: Built by imprinter_extensions.chorale.build from /mnt/ai/datasets/jsb. Not content-addressed
#: and carrying no hf:// source: the encoding's terms are UNVERIFIED, so the bytes are never
#: republished and the pack stays local (see the extension's docstring).
PACK = "/mnt/ai/imprinter/packs/jsb16"
#: From the built meta.json: 382 pieces (229/76/77), 370,144 tokens, longest piece 2,560 tokens.
CORPUS = __import__("imprinter.spec", fromlist=["Corpus"]).Corpus(
    "jsb16", PACK, PACK, RENDER, 2560, 48, 47,
    format="imprinter_extensions.chorale:chorale_pack")
#: Chosen by measurement, not taste (four geometries, one seed, sequence-only, best validation):
#:
#:     4 x 4 x 128,  lr 1e-3   0.9512 is not reached; best 1.6124 at step 1750,  28 ms/step
#:     6 x 4 x 256,  lr 1e-3   best 0.9512 at step 1500,                          41 ms/step
#:     8 x 4 x 384,  lr 8e-4   best 0.9038 at step 1000,                          61 ms/step
#:    12 x 8 x 512,  lr 6e-4   best 0.9007 at step  800,                        1218 ms/step
#:
#: 8 x 4 x 384 it is: the 12-layer model reaches the same loss, so this corpus is data-limited
#: rather than capacity-limited, and paying 20x the step time for 0.003 nats buys nothing. 4
#: heads is also the width the ``rel`` table is sized for. Validation turns upward after the
#: best step -- 229 training pieces is not many -- so the schedule is short and every number
#: here is read at each seed's own best-validation step.
GEOM = Geometry(8, 4, 384)
SEARCH_SCHED = Schedule(records_per_step=8, token_budget=8192, max_iters=2500,
                        learning_rate=8e-4, min_lr=8e-5, warmup_iters=100, lr_decay_iters=2500,
                        eval_interval=100, eval_records=76, weight_decay=0.1, grad_clip=1.0,
                        betas=(0.9, 0.95), lr_smoked=True, compile=False, micro_batch=8,
                        eval_test_records=0, keep_checkpoints="best")
TEST_SCHED = dataclasses.replace(SEARCH_SCHED, eval_test_records=77)
CALIB_SCHED = TEST_SCHED
#: Measured, both rates. 2,500 steps at 61 ms/step is 2.5 minutes for an embed or rotary arm.
#: A logit-bias arm loses the flash-attention kernel (sdpa takes an additive mask or
#: ``is_causal``, not both) and measured **703 ms/step** here -- 11.5x, close to the 6.6x the
#: working repo saw -- so 2,500 steps is 29 minutes. One rate for both would either starve the
#: cheap arms of budget or let the expensive ones overrun it, which is what ``hours_by_site``
#: is for: an arm costs the largest rate among its coordinates' sites.
HOURS_PER_RUN = 0.08
HOURS_BY_SITE = {"logit_bias": 0.55}

#: ``shift=1``: position t predicts token t+1, so each coordinate describes the token being
#: predicted. All three are materialised fields the built-in ``field`` extractor reads.
def _field(name: str, shift: int = 1) -> ExtractorRef:
    return ExtractorRef("field", params={"name": name, "shift": shift})


#: The paper's "time-step sinusoids", as a learned table per sixteenth-note step: one row per
#: step up to the longest piece's 640 steps.
STEP_EMB = Coordinate("step", _field("step"), Kind.METRIC, Site.EMBED,
                      EmbedAllocation(rows=641, init="zeros"), Provenance.DECLARED,
                      InferenceRule(InferenceMode.FROM_SOURCE), width=1, range=640,
                      why="the sixteenth-note step of the token being predicted (paper: 0.417 "
                          "-> 0.398 as sinusoids)")
#: The paper's "voice labels": soprano, alto, tenor, bass.
VOICE_EMB = Coordinate("voice", _field("voice"), Kind.CATEGORICAL, Site.EMBED,
                       EmbedAllocation(rows=4, init="zeros"), Provenance.DECLARED,
                       InferenceRule(InferenceMode.FROM_SOURCE), width=1, range=3,
                       why="which of the four voices the token being predicted belongs to "
                           "(paper: 0.398 -> 0.370 with the step sinusoids)")
#: Beat-in-bar, which the paper does not have: metre is the obvious cyclic coordinate for music
#: and the step table can only learn it by memorising every step.
BEAT_EMB = Coordinate("beat", _field("beat"), Kind.CYCLIC, Site.EMBED,
                      EmbedAllocation(rows=16, init="zeros"), Provenance.DECLARED,
                      InferenceRule(InferenceMode.FROM_SOURCE), width=1, range=15,
                      why="the token's sixteenth-note position within its 4/4 bar")
#: THE QUESTION. A per-head scalar per signed step difference, clamped to four bars either way:
#: the content-independent analogue of the paper's relative attention. ``key_offset=1`` with a
#: shift=1 coordinate makes key j hold token j's own step, so the bucket is the time distance
#: from the token being predicted back to each token already read.
REL_STEP = Coordinate("rel_step", _field("step"), Kind.METRIC, Site.LOGIT_BIAS,
                      LogitBiasAllocation(form="rel", buckets=64, bucket_width=1.0,
                                          key_offset=1, shared_across_layers=True),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=1,
                      why="signed step distance from the token being predicted to each token "
                          "read, as a learned scalar per head per bucket: the paper's largest "
                          "single effect (0.417 -> 0.357), there content-dependent")
COMMON = dict(corpus=CORPUS, geometry=GEOM, hours_per_run=HOURS_PER_RUN,
              hours_by_site=HOURS_BY_SITE, device="cuda",
              data_licence=LICENCE, floors={"declared": 0.01})
NOTE = ("JSB Chorales, step-major over four voices (token 4t+v is voice v at step t). Data NOT "
        "redistributable (encoding terms UNVERIFIED): publish refuses to upload it. Floor "
        "declared 0.01 (no pooled spread yet for this corpus; replace it with a pooled floor once the calibration family has run).")
CAMPAIGNS = {
    "chorale-jsb-calib": Campaign(
        name="chorale-jsb-calib", root="/mnt/ai/imprinter/runs/chorale-jsb-calib",
        schedule=CALIB_SCHED, budget_gpu_hours=12.0, seeds_available=(0, 1, 2, 3, 4),
        notes="CALIBRATION against Music Transformer Table 2. Reported, gated on nothing; the "
              "test split IS evaluated here because the paper's numbers are what it is "
              "compared against. " + NOTE, **COMMON),
    "chorale-jsb": Campaign(
        name="chorale-jsb", root="/mnt/ai/imprinter/runs/chorale-jsb",
        schedule=SEARCH_SCHED, budget_gpu_hours=120.0, seeds_available=(0, 1, 2, 3, 4),
        notes="SEARCH: test split never evaluated (eval_test_records=0). " + NOTE, **COMMON),
    "chorale-jsb-confirm": Campaign(
        name="chorale-jsb-confirm", root="/mnt/ai/imprinter/runs/chorale-jsb-confirm",
        schedule=TEST_SCHED, budget_gpu_hours=20.0, seeds_available=(5, 6, 7, 8, 9),
        component_root="../chorale-jsb", adopt_schedule=True, single_family=True,
        notes="CONFIRM: one family, fresh seeds 5-9, the search arms retrained with the test "
              "split evaluated. " + NOTE, **COMMON),
}
#: The calibration family is the paper's table, arm for arm, plus beat (which the paper lacks).
SPECS = {"chorale-jsb-calib": {
    "seq": Spec(CORPUS, GEOM, CALIB_SCHED, (), task="read", name="jsb_seq",
                notes="Nothing injected. The paper's baseline, 0.417."),
    "step": Spec(CORPUS, GEOM, CALIB_SCHED, (STEP_EMB,), task="read", name="jsb_step",
                 notes="+ a learned step table. The paper's sinusoids row, 0.398."),
    "step_voice": Spec(CORPUS, GEOM, CALIB_SCHED, (STEP_EMB, VOICE_EMB), task="read",
                       name="jsb_step_voice",
                       notes="+ voice labels. The paper's 0.370 row."),
    "rel": Spec(CORPUS, GEOM, CALIB_SCHED, (REL_STEP,), task="read", name="jsb_rel",
                notes="The attention-bias route alone, content-independent. The paper's "
                      "relative-attention row is 0.357, content-dependent: the gap between "
                      "that and this arm is what this campaign exists to measure."),
    "all3": Spec(CORPUS, GEOM, CALIB_SCHED, (STEP_EMB, VOICE_EMB, REL_STEP), task="read",
                 name="jsb_all3",
                 notes="All three routes. The paper's 0.347 row."),
    "step_voice_beat": Spec(CORPUS, GEOM, CALIB_SCHED, (STEP_EMB, VOICE_EMB, BEAT_EMB),
                            task="read", name="jsb_step_voice_beat",
                            notes="+ beat-in-bar, which the paper does not have."),
}}

if __name__ == "__main__":
    for name, camp in CAMPAIGNS.items():
        d = os.path.join(ROOT, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "campaign.json"), "w") as f:
            f.write(camp.to_json())
        for arm, spec in SPECS.get(name, {}).items():
            os.makedirs(os.path.join(d, "specs"), exist_ok=True)
            with open(os.path.join(d, "specs", f"{arm}.json"), "w") as f:
                f.write(spec.to_json() + "\n")
            print(name, arm, spec.arm_id())
