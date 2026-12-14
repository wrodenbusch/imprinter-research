"""Round 10: does an explicit 2-D patch coordinate help a model that already has one?

MiniVLA puts nothing explicit in its language model about where a patch is -- 2-D position lives
in the vision encoder and whatever survives the projector is all the language model gets. Nobody
in the field adds patch coordinates to the language half of a VLA. Rounds 8 and 9 tested the
from-scratch end with raw pixels and no positional encoding anywhere; this is the pretrained end
on the same task.

**No arms are generated here beyond the baseline.** The researcher proposes its own: rounds 11 and
12 were handed six and five pre-built arms and both spent their sessions auditing the setup rather
than designing experiments. The baseline exists because stage -1 requires the operator to run it
before the round is handed over -- it is what measures the floor and the number to beat.

Two values are PENDING until that baseline runs, and the campaign must not be pinned with
placeholders in them:

    FLOOR       measured from repeated baseline runs, never declared. A typed floor is not a
                measurement: `0.01` was typed once as a placeholder and became the declared floor
                of thirteen campaigns, four times too optimistic on the robot corpus.
    MAX_ITERS   chosen from where the baseline's best validation milestone lands. A baseline whose
                best milestone is its LAST has not converged, and every arm measured against it is
                inflated -- round 11 had to be re-pinned from 6,000 to 12,000 for exactly that.
"""
import dataclasses, json, os, sys

from imprinter.spec import Corpus, Geometry, Schedule, Spec

PACK = os.environ.get("R10_PACK", "/mnt/ai/imprinter/packs/minivla_libero90")
NAME = "libero-r10"

FLOOR: float | None = 0.0117      # MEASURED: paired sd from the stage -1 baseline
MAX_ITERS: int | None = 4000      # MEASURED: best milestone at 2,400, curve drifts up after

# The checkpoint's exact shape. The backbone refuses any other geometry, because a Qwen2 built to
# different dimensions cannot hold these weights -- so round 10's arms are not comparable with any
# earlier round's numbers, and that is a property of using someone else's model rather than a flaw.
GEOM = Geometry(n_layer=24, n_head=14, n_embd=896)

#: Learning rate for LoRA rather than full fine-tuning. LoRA trains 540,672 of 521,584,768
#: parameters (0.1%), and adapters conventionally take a rate an order of magnitude above a full
#: fine-tune's. This is a GUESS until the baseline shows the loss moving at a sane pace; it is in
#: the pinned terms, so changing it later is an operator repin and not a researcher's edit.
LORA_LR = 2e-4


def corpus() -> Corpus:
    m = json.load(open(f"{PACK}/meta.json"))
    return Corpus("minivla_libero_90", PACK, PACK, m["render"], m["block_size"],
                  m["vocab_size"], m["eot"],
                  continuous_dim=m["continuous_dim"], continuous_id=m["continuous_id"],
                  scored_ids=tuple(m["scored_ids"]))


def schedule(max_iters: int, *, test_records: int) -> Schedule:
    return Schedule(records_per_step=8, token_budget=2472, max_iters=max_iters,
                    learning_rate=LORA_LR, min_lr=LORA_LR / 10, warmup_iters=max(50, max_iters // 50),
                    lr_decay_iters=max_iters, eval_interval=max(100, max_iters // 20),
                    eval_records=1024, weight_decay=0.0, grad_clip=1.0, betas=(0.9, 0.95),
                    lr_smoked=True, compile=False, micro_batch=2,
                    eval_test_records=test_records, keep_checkpoints="best")


def baseline_spec(max_iters: int) -> Spec:
    """LoRA with no coordinate: what stage -1 runs, and the number to beat.

    **Not the frozen arm, though I wrote it that way first.** A frozen arm with no coordinate has
    ZERO trainable parameters: it never trains, so there is no convergence to measure and repeated
    seeds return an identical number. It is the pretrained model's loss, not a baseline.

    A baseline has to be capacity-matched to the arms it is compared against. The arms train LoRA
    adapters plus a coordinate; the baseline trains the same adapters and no coordinate. Then the
    contrast isolates the coordinate rather than confounding it with the adapter.

    The frozen arm still has a job -- the equivalence demonstration, showing the coordinate changes
    nothing when the backbone cannot move -- but that is an arm with a declared margin, not the
    number to beat.
    """
    return Spec(corpus(), GEOM, schedule(max_iters, test_records=0), (), task="read",
                name="libero_r10_base",
                backbone="imprinter_extensions.qwen2:qwen2_lora")


#: What the stage -1 baseline measured, on 2026-10-29, four seeds of LoRA-with-no-coordinate at
#: 4,000 steps on the libero_90 pack. Recorded here because a campaign that cannot say where its
#: floor came from is declaring one.
#:
#:    baseline, read at each seed's best milestone   2.8154 nats
#:    seed sd                                        0.0083
#:    paired sd  (= FLOOR)                           0.0117
#:    resolution at 5 seeds                          ~0.0134  (about 0.5% of the loss)
#:
#: And a warning that belongs in the terms rather than the prose: read at the ENDPOINT instead of
#: the best milestone, the seed spread is 1.9x larger and the mean shifts by 0.035 nats -- two and
#: a half times the resolution. The milestone rule is load-bearing here, not a detail.
BASELINE_NATS = 2.8154


def campaign(name: str, *, confirm: bool) -> dict:
    """The two campaigns. The confirm one gets its own test-evaluating schedule and `adopt_schedule`,
    so it retrains the chosen family's specs rather than a researcher editing one."""
    import json as _json
    c = corpus()
    sched = schedule(MAX_ITERS, test_records=8703 if confirm else 0)
    return {
        "name": name,
        "root": f"/mnt/ai/imprinter/runs/{name}",
        "component_root": f"../{NAME}",
        "corpus": _json.loads(_json.dumps(dataclasses.asdict(c), default=str)),
        "geometry": dataclasses.asdict(GEOM),
        "schedule": dataclasses.asdict(sched),
        "floors": {"declared": FLOOR},
        "seeds_available": [5, 6, 7, 8, 9] if confirm else [0, 1, 2, 3, 4],
        "budget_gpu_hours": 30.0 if confirm else 60.0,
        "hours_per_run": 0.4,          # 4,000 steps at 0.34 s/step plus eval
        "hours_by_site": {},
        "device": "cuda",
        "adopt_schedule": bool(confirm),
        "single_family": bool(confirm),
        "agent_readable": True,
        "ledger_chained": True,
        "data_source": "private",
        "data_licence": {"spdx": "apache-2.0", "redistributable": False,
                         "attribution": "LIBERO (Liu et al.) via yifengzhu-hf/LIBERO-datasets; "
                                        "MiniVLA checkpoint Stanford-ILIAD/minivla-libero90-prismatic"},
        "allowed_backbones": ["imprinter_extensions.qwen2:qwen2_lora",
                              "imprinter_extensions.qwen2:qwen2_frozen"],
        "allowed_statistics": ["imprinter.stats.paired:paired_t"],
        "leak_canary": {},
        "notes": (f"ROUND 10. Baseline {BASELINE_NATS:.4f} nats, floor {FLOOR} (paired sd, measured "
                  f"from {5} seeds of LoRA-with-no-coordinate). READ EFFECTS AT THE BEST VALIDATION "
                  f"MILESTONE: at the endpoint the seed spread is 1.9x larger and the mean shifts "
                  f"0.035 nats, more than twice the resolution. qwen2_tuned is NOT permitted -- full "
                  f"fine-tuning needs ~8 GB of optimiser state and will not fit; LoRA trains 0.1% of "
                  f"the weights, so this round does NOT measure the project's 7% fine-tuned figure. "
                  f"Do not run two arms on one card: this model OOMs at two concurrent runs."),
    }


def main() -> int:
    if FLOOR is None or MAX_ITERS is None:
        print(__doc__.split("Two values are PENDING")[1].strip(), file=sys.stderr)
        print("\nrefusing to generate: run the stage -1 baseline first, then set FLOOR and "
              "MAX_ITERS from it.", file=sys.stderr)
        return 2
    if not os.path.isdir(PACK):
        print(f"no pack at {PACK}: set R10_PACK or build it first", file=sys.stderr)
        return 2
    for cname, conf in ((NAME, False), (f"{NAME}-confirm", True)):
        d = f"campaigns/{cname}"
        os.makedirs(d, exist_ok=True)
        json.dump(campaign(cname, confirm=conf), open(f"{d}/campaign.json", "w"),
                  indent=1, sort_keys=True)
        print(f"  wrote {d}/campaign.json")
    out = f"campaigns/{NAME}/specs"
    os.makedirs(out, exist_ok=True)
    s = baseline_spec(MAX_ITERS)
    bad = [f"{f.code}: {f.message[:70]}" for f in s.validate() if f.level == "error"]
    open(f"{out}/base.json", "w").write(s.to_json() + "\n")
    print(f"  base  {s.arm_id()}  " + ("ERRORS " + str(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
