"""The three protein campaigns and their arms, as code. Run to regenerate every campaign.json
and specs/. Every number is morphe's protein_v3 (/home/will/morphe-linear/protein_config.py
settings(); arms.py protein_arms): residue index on 16 rope-spectrum planes; dihedral =
CoordSpec.angular(channels=2, harmonics=(1, 2)) with learned steps and no theta; coord_shift 1
(position t carries residue t+1's backbone: inverse folding).

Test-blindness by construction: the SEARCH schedule has eval_test_records=0, so no search run
ever computes a test number. CALIB (calibration against morphe) and CONFIRM (one family, at the
end) are the only schedules that evaluate the test split, and they differ from SEARCH in that one
field. Their arm ids therefore differ from search's, and nothing is reused across campaigns.

The generated campaign.json and spec files name this machine's paths (the materialised pack,
the run roots). The corpus is content-addressed, so those paths are not part of any arm id: on
another machine, run this script again (it fetches and builds the pack from the Hub) and every
id comes out the same.
"""
import dataclasses
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(ROOT))
from imprinter.campaign import Campaign  # noqa: E402
from imprinter.spec import (Coordinate, Corpus, EmbedAllocation, ExtractorRef, Geometry,  # noqa: E402
                            InferenceMode, InferenceRule, Kind, LogitBiasAllocation, Provenance,
                            RotaryAllocation, Schedule, Site, Spec, _to_jsonable)

from imprinter_extensions.cath import LICENCE, hub_corpus  # noqa: E402

#: The CATH corpus is content-addressed and names its public source (Task 19): built from
#: hf://datasets/cctien/protein_backbone_cath_4.2@97b8595a... by imprinter_extensions.cath, and
#: byte-identical to morphe's cath42_v2. hub_corpus() materialises it on first use (fetch, build,
#: verify) and verifies it every time after.
os.environ.setdefault("IMPRINTER_CACHE", "/mnt/ai/imprinter/cache")   # where Task 19 built the pack
CORPUS = hub_corpus()
META = json.load(open(os.path.join(CORPUS.pack, "meta.json")))
GEOM = Geometry(6, 2, 256)
SEARCH_SCHED = Schedule(records_per_step=128, token_budget=8192, max_iters=7000, learning_rate=3e-4,
                        min_lr=3e-5, warmup_iters=160, lr_decay_iters=7000, eval_interval=100,
                        eval_records=608, weight_decay=0.1, grad_clip=1.0, betas=(0.9, 0.95),
                        lr_smoked=True, compile=False, micro_batch=32, eval_test_records=0,
                        keep_checkpoints="best")
TEST_SCHED = dataclasses.replace(SEARCH_SCHED, eval_test_records=1120)
SEQ = Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                 RotaryAllocation(16, spectrum="geometric", presence=False, learned=False),
                 Provenance.DECLARED, InferenceRule(InferenceMode.FROM_PREFIX, parser="identity"),
                 why="residue index on 16 rope-spectrum planes (morphe RES_PLANES)")
DIHEDRAL = Coordinate("dihedral", ExtractorRef("field", params={"name": "dihedral", "shift": 1}),
                      Kind.CYCLIC, Site.ROTARY,
                      RotaryAllocation(2, spectrum="harmonic", harmonics=(1, 2), presence=False,
                                       learned=True),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2,
                      why="phi, psi of the residue being predicted; harmonics 1 and 2 (morphe prot_dihedral)")
#: Ingraham et al. 2019's features, as imprints (calibration only; reported, not gated). Their
#: pairwise distances become the dist attention bias: |x(residue being predicted) - x(residue j)|
#: over C-alpha coordinates, 32 buckets of 1 A (the arm Task 28 Step 2 times). Their dihedral node
#: features become a binned embedding: phi, psi jointly in 24 x 24 cells on [-pi, pi).
XYZ_DIST = Coordinate("xyz_dist", ExtractorRef("field", params={"name": "coords", "shift": 1}),
                      Kind.METRIC, Site.LOGIT_BIAS,
                      LogitBiasAllocation(form="dist", buckets=32, bucket_width=1.0, key_offset=1),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=3,
                      why="Ingraham et al. 2019 distance features as a pairwise attention bias")
DIHEDRAL_EMB = Coordinate("dihedral_emb", ExtractorRef("field", params={"name": "dihedral", "shift": 1}),
                          Kind.CYCLIC, Site.EMBED,
                          EmbedAllocation(bins=24, lo=-math.pi, hi=math.pi, init="zeros"),
                          Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=2,
                          why="Ingraham et al. 2019 dihedral node features as a binned embedding")


def arms(sched):
    return {"seq": Spec(CORPUS, GEOM, sched, (SEQ,), task="read", name="cath_seq",
                        notes="morphe prot_seq_only: residue index only."),
            "dihedral": Spec(CORPUS, GEOM, sched, (SEQ, DIHEDRAL), task="read", name="cath_dihedral",
                             notes="morphe prot_dihedral: + backbone torsions of the residue being predicted.")}


def calib_arms(sched):
    """morphe's two arms (gated) plus Ingraham et al. 2019's feature sets (reported, not gated)."""
    return {**arms(sched),
            "ingraham-features": Spec(CORPUS, GEOM, sched, (SEQ, XYZ_DIST, DIHEDRAL_EMB), task="read",
                                      name="cath_ingraham_features",
                                      notes="Ingraham et al. 2019: distances (dist bias) + dihedrals (embedding)."),
            "dist-only": Spec(CORPUS, GEOM, sched, (SEQ, XYZ_DIST), task="read", name="cath_dist_only",
                              notes="Ingraham et al. 2019's distances alone, as the dist bias.")}


FLOOR_NOTE = ("Floors: pooled paired sd over the 9 morphe protein_v3 arms vs prot_seq_only, step "
              "chosen on validation (df 36): val 0.002338, test 0.001868.")
#: Per-run GPU-hours. 0.5 covers morphe's measured mean 0.442 / max 0.492 h for rotary arms;
#: Task 28 re-measures rotary (calibration) and times the distance-bias arm, and sets
#: HOURS_BY_SITE if that projects above 1.0 h.
HOURS_PER_RUN = 0.5
#: Measured (Task 28 Step 2, TIMING.md): a distance-bias run projects to 1.78 h on one RTX A4000
#: (it loses the flash kernel), above 1.0 h, so search and confirm charge it at its own rate.
HOURS_BY_SITE: dict = {"logit_bias": 1.90}
#: Per-run GPU-hours of a distance-bias arm in calibration. 0.95 = 1.85 x 0.5, the CPU-measured
#: per-step ratio of the dist bias to rotary; Task 28 Step 2 replaces it with the GPU measurement.
DIST_HOURS = 1.90   # measured: TIMING.md (the CPU-ratio estimate was 0.95)
#: Calibration: 4 arms x 5 seeds, two of them distance-bias arms, plus a 20% margin.
CALIB_BUDGET = float(math.ceil(1.2 * (10 * HOURS_PER_RUN + 10 * DIST_HOURS)))
COMMON = dict(corpus=CORPUS, geometry=GEOM, hours_per_run=HOURS_PER_RUN, data_source=CORPUS.source,
              device="cuda", data_licence=LICENCE)
#: The leak canary (Task 24) for agent-written coordinates: their held-out val lookup gain must
#: not exceed 1.5x the best built-in structural coordinate's (dihedral, binned 24x24, the same
#: machinery) plus a 0.01-nat margin, and their lookup top-1 accuracy must not exceed 0.90.
#: allowed_statistics stays at its default (the built-in paired t-test) for every campaign.
CANARY = {"reference": _to_jsonable(DIHEDRAL),
          "bins": 24, "lo": -3.141592653589793, "hi": 3.141592653589793,
          "gain_ratio": 1.5, "gain_margin": 0.01, "max_acc": 0.90}
CAMPAIGNS = {
    "protein-cath42": Campaign(
        name="protein-cath42", root="/mnt/ai/imprinter/runs/protein-cath42", schedule=SEARCH_SCHED,
        budget_gpu_hours=72.0, seeds_available=(0, 1, 2, 3, 4),   # user, 2026-10-15 (was 48)
        floors={"pooled:cath42_val": 0.002338}, hours_by_site=HOURS_BY_SITE, leak_canary=CANARY,
        notes="SEARCH: test split never evaluated (eval_test_records=0). " + FLOOR_NOTE, **COMMON),
    "protein-cath42-confirm": Campaign(
        name="protein-cath42-confirm", root="/mnt/ai/imprinter/runs/protein-cath42-confirm",
        schedule=TEST_SCHED, budget_gpu_hours=30.0, seeds_available=(5, 6, 7, 8, 9),   # user, 2026-10-15 (was 16)
        floors={"pooled:cath42_test": 0.001868, "pooled:cath42_val": 0.002338},
        hours_by_site=HOURS_BY_SITE, component_root="../protein-cath42", adopt_schedule=True,
        single_family=True, leak_canary=CANARY,
        notes="CONFIRM: one family, fresh seeds 5-9, the search arms retrained with the test "
              "split evaluated; the predicate's form is fixed in protein-cath42/program.md. " + FLOOR_NOTE,
        **COMMON),
    "protein-cath42-calib": Campaign(
        name="protein-cath42-calib", root="/mnt/ai/imprinter/runs/protein-cath42-calib",
        schedule=TEST_SCHED, budget_gpu_hours=CALIB_BUDGET, seeds_available=(0, 1, 2, 3, 4),
        floors={"pooled:cath42_val": 0.002338, "pooled:cath42_test": 0.001868},
        hours_by_site={"logit_bias": DIST_HOURS}, agent_readable=False,   # it scored test
        notes="CALIBRATION against morphe protein_v3 (val and test; gated), and the reproduction of "
              "Ingraham et al. 2019 (reported, not gated). " + FLOOR_NOTE, **COMMON),
}
#: A second agent's copy of search and confirmation (user, 2026-10-16: Codex on one card). The
#: same corpus, geometry, schedules, budgets and canary as protein-cath42, with its own roots,
#: so neither agent's runs, ledger or results reach the other.
for _n in ("protein-cath42", "protein-cath42-confirm"):
    _c = CAMPAIGNS[_n]
    _new = _n.replace("protein-cath42", "protein-cath42-codex")
    CAMPAIGNS[_new] = dataclasses.replace(
        _c, name=_new, root=_c.root.replace("protein-cath42", "protein-cath42-codex"),
        component_root="../protein-cath42-codex" if _c.component_root else "",
        notes=_c.notes.replace("protein-cath42/program.md", "protein-cath42-codex/program.md"))
SPECS = {"protein-cath42": arms(SEARCH_SCHED), "protein-cath42-calib": calib_arms(TEST_SCHED),
         "protein-cath42-codex": arms(SEARCH_SCHED)}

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
