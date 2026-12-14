"""Reproduce topos's sharpest claim through the harness: two rotary planes beating forty-four.

**What is being reproduced.** topos's cheap web cell (`webc`): a 4.7M model on 899k C4 pages,
sequence position on 16 geometric planes, against sequence + DOM depth on 2 more planes, against
sequence + the token's full tree path on 44 more. Recomputed here from
`/mnt/ai/topos-runs/webc/*/train.jsonl` at step 9375, ten seeds, final validation:

    depth vs sequence     -0.0202   10/10 seeds   t = -7.72
    tree  vs sequence     -0.0121   10/10 seeds   t = -6.52
    depth vs tree         -0.0081    9/10 seeds   t = -3.02

The paper quotes -0.0198, -0.0125 and -0.0085 for these, so the logs and the paper agree.

**Why this claim and not another.** The third line is the one worth an independent reproduction.
It says **two planes beat forty-four on prose**, and topos's own configuration note records that
this contradicted the paper's prediction: web is the one corpus where depth *cannot* rebuild the
tree, because its token stream is text nodes only -- every one a leaf, 0% of parents recoverable
against 100% on Python and spreadsheets -- so the paper argued depth there carries strictly less
information than the path. It is strictly less, and it still wins. Reconstruction was never why
depth works.

It is also the claim most exposed to chance. Paired spread on that contrast is 0.0084 against an
effect of 0.0081, so **nine seeds are needed for 80% power** and topos used ten, landing at
p = 0.036. The other two contrasts need two seeds. A reproduction that ran five seeds would be
reporting a coin flip on the only line that matters, which is why this campaign declares ten.

**Why the harness adds something rather than just re-running.** topos's comparison is paired and
honest, but the claim arrives with no pre-registered predicate, no multiplicity correction across
the matrix it sits in, and no declared resolution floor. Here the predicate is fixed before the
runs, the floor is declared from topos's own spread, the seeds are paired by construction, and
the confirmation evaluates a split the search never touched. If the effect survives that, it is
considerably more than p = 0.036.

**What else this exercises.** Every imprinter result so far is Python, protein or chorales. This
is the first web corpus through the harness, and it runs on the bundled `dompath` format with no
new extension -- the same format milestone 1 used for Python, on a pack built by a different
builder for a different medium. That is the extensibility claim, tested.

Geometry note: topos's webc cell uses 6 layers, 2 heads, 256 wide -- **identical to milestone 1's
geometry**, so the model, the learning rate and the plane budget are all already calibrated here.
"""
import json
import os

from imprinter.campaign import Campaign
from imprinter.spec import (Coordinate, Corpus, ExtractorRef, Geometry, InferenceMode,
                            InferenceRule, Kind, Provenance, RotaryAllocation, Schedule, Site,
                            Spec)

HERE = os.path.dirname(os.path.abspath(__file__))

#: topos's `web_whole_b2048`: 899,382 C4 pages, whole pages (not windowed), gpt2 tokenizer,
#: 22 DOM levels parsed. The sidecar carries node paths; `render` is "text" because the stream is
#: text nodes only -- no markup tokens, which is exactly why depth cannot rebuild the tree here.
#: **Fingerprinted, which makes this corpus content-addressed.** Every arm id and cache key now
#: hashes these nine sha256s instead of the two directory paths, so the paths become merely where
#: the bytes happen to sit on this machine and `imprint reproduce` can verify the data under a
#: result. Milestone 1 does NOT do this -- it points at its pack by bare path -- so until now
#: every reproduction this project claimed rested on data it could not verify had not changed.
#:
#: What this does and does not cover. The nine files are the pack's token stream and offsets and
#: the sidecar's node tables, which is everything the extractors read. It does NOT make the
#: reproduction cover topos's DATA PIPELINE: these bytes were produced by topos's own builder
#: from a C4-HTML source that is no longer on this machine, so tokenisation, DOM parsing and the
#: construction of node_path remain topos's work. That matters more than it sounds, because
#: `depth` is derived from node_path: an error there would flow identically into topos's number
#: and into ours, and our agreement would say nothing about that layer. Rebuilding the pack in
#: this stack needs a web pack builder (no extension has one) and a 1.3M-page re-download.
CORPUS = Corpus("web", "/mnt/ai/packs/web_whole_b2048", "/mnt/ai/packs/web_whole_b2048_dompath",
                "text", 2048, 50304, 50256,
                files=json.load(open(os.path.join(HERE, "webc-repro", "data_files.json"))))
#: Identical to milestone 1: head_dim 128, so 64 rotary planes, ~4.7M non-embedding.
GEOM = Geometry(6, 2, 256)
#: Ported from topos-release/config/webc_both.py. `compile` is False there deliberately: bucket
#: batching produces up to 128 distinct tensor shapes and torch.compile recompiles for each, so
#: three concurrent runs spent thirteen minutes without finishing step 0. Every arm is treated
#: the same, which is what the comparison needs.
SCHED = Schedule(records_per_step=32, token_budget=8192, max_iters=9375, learning_rate=1.2e-3,
                 min_lr=1.2e-4, warmup_iters=188, lr_decay_iters=9375, eval_interval=469,
                 eval_records=1024, weight_decay=0.1, grad_clip=1.0, betas=(0.9, 0.95),
                 lr_smoked=True, compile=False, micro_batch=2, eval_test_records=0)
TEST_SCHED = Schedule(**{**{f: getattr(SCHED, f) for f in SCHED.__dataclass_fields__},
                         "eval_test_records": 2048})

SEQ = Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                 RotaryAllocation(16, spectrum="geometric", presence=False, learned=False),
                 Provenance.DECLARED, InferenceRule(InferenceMode.FROM_PREFIX, parser="identity"),
                 why="topos rope_seq: the token index on 16 geometric planes, the baseline every "
                     "arm shares")
#: Two planes, a learned ladder step, no presence term -- milestone 1's depth coordinate exactly,
#: on a different corpus. 16 + 2 = 18 of 64 planes rotate.
DEPTH = Coordinate("depth", ExtractorRef("depth"), Kind.METRIC, Site.ROTARY,
                   RotaryAllocation(2, spectrum="ladder", presence=False, learned=True),
                   Provenance.DERIVED, InferenceRule(InferenceMode.FROM_SOURCE), range=23,
                   why="topos webc rope_depth: how many DOM levels enclose this token, on two "
                       "planes. FROM_SOURCE, not FROM_PREFIX: a web page's depth is not "
                       "computable from the text stream the model sees, which is the whole "
                       "point -- every token is a leaf and no ancestor is in the stream")
#: The token's full tree path: 22 levels, two planes each, 44 planes. 16 + 44 = 60 of 64.
TREE = Coordinate("path", ExtractorRef("path", params={"levels": 22}), Kind.ORDINAL, Site.ROTARY,
                  RotaryAllocation(2, spectrum="ladder", presence=True, learned=True),
                  Provenance.DERIVED, InferenceRule(InferenceMode.FROM_SOURCE), width=22,
                  why="topos webc rope_both: the ordinal of the token's ancestor at each of 22 "
                      "levels, two planes per level. Twenty-two times the planes of depth, and "
                      "the arm depth has to beat")

ARMS = {
    "seq": Spec(CORPUS, GEOM, SCHED, (SEQ,), task="read", name="webc_seq",
                notes="Port of topos-release/config/webc_seq.py."),
    "depth": Spec(CORPUS, GEOM, SCHED, (SEQ, DEPTH), task="read", name="webc_depth",
                  notes="Port of topos-release/config/webc_depth.py. Two planes."),
    "tree": Spec(CORPUS, GEOM, SCHED, (SEQ, TREE), task="read", name="webc_tree",
                 notes="Port of topos-release/config/webc_both.py (topos calls it `both`, "
                       "meaning sequence AND tree; it carries no depth group). Forty-four "
                       "planes."),
}

NAME = "webc-repro"
#: Declared from topos's own logs, not guessed: the paired sd of `depth vs tree` over ten seeds
#: at step 9375 is 0.0084. That is four times milestone 1's Python floor (0.002035), which is why
#: this campaign needs ten seeds where that one needed five.
FLOOR = {"pooled:webc": 0.0084}
#: Measured from /mnt/ai/topos-runs/webc/*_s0/train.jsonl: 0.88-1.55 h per run, mean about 1.2.
HOURS_PER_RUN = 1.3
NOTE = ("Reproducing topos's webc cell: sequence (16 planes) vs sequence + DOM depth (2 more) vs "
        "sequence + the full tree path (44 more), 4.7M model, 899k C4 pages, 9375 steps. topos's "
        "numbers, recomputed from its logs at ten seeds: depth vs seq -0.0202 (10/10), tree vs "
        "seq -0.0121 (10/10), depth vs tree -0.0081 (9/10, t=-3.02). THE THIRD IS THE CLAIM: two "
        "planes beating forty-four on prose, which topos's own notes record as contradicting the "
        "paper's prediction. Its paired spread is 0.0084 against an effect of 0.0081, so ten "
        "seeds are needed for 80% power -- five would be a coin flip on the only line that "
        "matters. Floor declared from that spread. Geometry is milestone 1's exactly.")

CAMPAIGNS = {
    NAME: Campaign(
        name=NAME, root=f"/mnt/ai/imprinter/runs/{NAME}", corpus=CORPUS, geometry=GEOM,
        schedule=SCHED, budget_gpu_hours=45.0, hours_per_run=HOURS_PER_RUN,
        seeds_available=tuple(range(10)), floors=FLOOR, device="cuda",
        notes=f"REPRODUCTION. SEARCH: test split never evaluated. {NOTE}"),
    NAME + "-confirm": Campaign(
        name=NAME + "-confirm", root=f"/mnt/ai/imprinter/runs/{NAME}-confirm", corpus=CORPUS,
        geometry=GEOM, schedule=TEST_SCHED, budget_gpu_hours=20.0,
        hours_per_run=HOURS_PER_RUN, seeds_available=tuple(range(10, 20)), floors=FLOOR,
        device="cuda", component_root=f"../{NAME}", adopt_schedule=True, single_family=True,
        notes=f"REPRODUCTION. CONFIRM: one family, fresh seeds 10-19, test split evaluated. "
              f"{NOTE}"),
}
SPECS = {NAME: ARMS}

if __name__ == "__main__":
    for name, camp in CAMPAIGNS.items():
        d = os.path.join(HERE, name)
        os.makedirs(os.path.join(d, "specs"), exist_ok=True)
        with open(os.path.join(d, "campaign.json"), "w") as f:
            f.write(camp.to_json())
        for arm, spec in SPECS.get(name, {}).items():
            with open(os.path.join(d, "specs", f"{arm}.json"), "w") as f:
                f.write(spec.to_json() + "\n")
        print(f"{name}: budget {camp.budget_gpu_hours:.0f} h at {camp.hours_per_run:.2f} h/run "
              f"= {camp.budget_gpu_hours / camp.hours_per_run:.0f} runs, "
              f"{len(SPECS.get(name, {}))} arms, seeds {camp.seeds_available[0]}-"
              f"{camp.seeds_available[-1]}")
