"""Round seven: the same coordinate, measured in the units the field actually reports.

Round six measured codon phase as **language-modelling loss** and found a period-3 rotation worth
2.20 millinats at 5/5 seeds -- 0.22% perplexity, real and clean and small. Nobody outside this
project reports perplexity on DNA. The published benchmark this corpus comes from is a
**classification** task, coding against intergenomic, and that is where the field's numbers live.

**There is a specific reason to expect the coordinate to matter more here, and it is measured
rather than hoped.** For next-token loss the three-base rhythm is one small part of a mostly local
prediction problem. For the classification task the rhythm *is* the discriminative signal. From
``imprinter_extensions.dna.baselines``, fitted on the published train rows and scored on the
published 25,000-row test split:

    majority class                               50.00%
    GC content alone (1 feature)                 74.58%
    period-3 power alone (5, frame-free)         78.04%
    2-mer frequencies (16)                       81.53%
    3-mer frequencies (64)                       86.98%   = published PyTorch CNN (87.6)
    3-mer + period-3 power (69)                  89.36%   = published TensorFlow CNN (89.6)
    5-mer frequencies (1024)                     89.48%

**The three-base rhythm is worth +2.38 accuracy points on top of codon composition** -- and that
is the quantity a period-3 rotation is supposed to deliver. Note also what the table says about
the benchmark: 69 hand-built numbers get within two points of HyenaDNA (91.3), so this task has
only a few points of headroom and cannot separate architectures by much. Treat any gap under a
point as noise until the seeds say otherwise.

## What this round can and cannot claim

**Can**: a paired, same-seed contrast between arms that differ only in the coordinate, on the
benchmark's own test split, reported in accuracy; and where a small from-scratch model lands
beside the classical feature baselines above.

**Cannot**: anything about beating pretrained models. HyenaDNA, DNABERT, Caduceus and ENBED were
pretrained on whole genomes; everything here is trained from scratch on this dataset's 67,500
training rows. Reporting our absolute number *next to* theirs is honest context. Claiming a
comparison is not. GENEB (arXiv:2606.04525, "Why Genomic Models Are Hard to Compare") evaluated
40 DNA foundation models on 100 tasks and found no consistent architectural ordering at all,
which is the state of the art in how much these numbers can bear.

## The leakage line, which is far more dangerous here than for next-token loss

GC content is ~54% in coding rows and ~40% in intergenomic rows, and **GC alone classifies at
74.58%**. So a coordinate computed from sequence CONTENT carries most of the label, and on this
task it would produce a spectacular, meaningless result. ``phase3``, ``phase21`` and every rotary
arm here are functions of the token index and cannot leak. Anything derived from the bases can,
and the harness cannot catch it -- which is also why the label is a Corpus field and not a
coordinate: a coordinate can be injected, and an injected label is a perfect leak.

## Two imperfections, recorded rather than fixed

34 of the 25,000 published test rows (0.14%) also appear in the training rows. They are **not**
removed: dropping them would alter the published test set and make a number here incomparable
with everything else measured on this benchmark. For scale, an independent reproduction found
**38%** leakage in the same suite's human-enhancer dataset, so 0.14% is a known small quantity
rather than this benchmark's problem.

The val split is the last tenth of the published training rows in content-hash order, which is
this project's convention and not the benchmark's -- the benchmark has no val split. So model
selection happens on data the published numbers trained on. That makes our selection slightly
more generous than theirs, in our favour, and it is stated here rather than buried.
"""
import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from imprinter.campaign import Campaign                                           # noqa: E402
from imprinter.spec import Schedule, Spec                                          # noqa: E402

from imprinter_extensions.dna import LICENCE, dna_corpus                           # noqa: E402
from imprinter_extensions.dna.baselines import (GC_ONLY_ACCURACY, LOCAL,            # noqa: E402
                                                PERIOD3_GAIN_OVER_CODON_COMPOSITION,
                                                PUBLISHED)

os.environ.setdefault("IMPRINTER_CACHE", "/mnt/ai/imprinter/cache")
PACKS = "/mnt/ai/imprinter/packs/dna"
#: The labelled corpus: both classes, 67,500 / 7,500 / 25,000, the test split exactly as
#: published. ``n_classes=2`` is what makes ``task="classify"`` legal.
BOTH = dna_corpus("both", pack=f"{PACKS}/both")

_r6 = __import__("importlib.util", fromlist=["util"])
_s = _r6.spec_from_file_location("r6", os.path.join(HERE, "make_round6_dna.py"))
_m = _r6.module_from_spec(_s)
_s.loader.exec_module(_m)
GEOM, SEQ, SEQ40 = _m.GEOM, _m.SEQ, _m.SEQ40
CODON_ROT, CODON_EMB, HELIX_ROT = _m.CODON_ROT, _m.CODON_EMB, _m.HELIX_ROT
CODON_EMB_SHUF = _m.CODON_EMB_SHUF

#: **Longer than round six's, and measured rather than guessed.** 67,500 training rows at 48 a
#: step is 1,406 steps an epoch, and the smoke was still climbing at 200 steps (73%, below the
#: 74.58% GC baseline). 6,000 steps is about four epochs and about eight minutes a run at the
#: measured 82 ms a step, so the schedule is not where the budget goes.
#:
#: ``eval_records`` is the whole validation split and ``eval_test_records`` the whole published
#: test split: accuracy on 25,000 records has a binomial standard error near 0.2 points, and with
#: a couple of points of headroom in the whole benchmark that is the resolution the round needs.
SEARCH_SCHED = Schedule(records_per_step=48, token_budget=16384, max_iters=6000,
                        learning_rate=8e-4, min_lr=8e-5, warmup_iters=200, lr_decay_iters=6000,
                        eval_interval=200, eval_records=7500, weight_decay=0.1, grad_clip=1.0,
                        betas=(0.9, 0.95), lr_smoked=True, compile=False, micro_batch=48,
                        eval_test_records=0, keep_checkpoints="best")
TEST_SCHED = dataclasses.replace(SEARCH_SCHED, eval_test_records=25000)


def _arm(name, coords, sched, notes=""):
    return Spec(BOTH, GEOM, sched, coords, task="classify", name=f"dnacls_{name}", notes=notes)


#: The four arms that matter, each the classification twin of a round-six arm so the two rounds
#: measure one coordinate in two units.
def _arms(sched):
    return {
        "seq": _arm("seq", (SEQ,), sched,
                    "Baseline: 16 geometric rotary planes on the token index, base 10000. Round "
                    "six measured base 40 as indistinguishable (+0.12 millinats, t=+0.92), so "
                    "only one baseline is carried here."),
        "codon_rot": _arm("codon_rot", (SEQ, CODON_ROT), sched,
                          "THE ARM. Period-3 rotation, frame-invariant. Worth -2.20 millinats on "
                          "next-token loss at 5/5 seeds; the classical analogue of this signal is "
                          f"worth {PERIOD3_GAIN_OVER_CODON_COMPOSITION:+.2f} accuracy points over "
                          "codon composition."),
        "codon_emb": _arm("codon_emb", (SEQ, CODON_EMB), sched,
                          "The absolute form, a null on next-token loss (-0.24 millinats, "
                          "t=-0.89). Carried because the two tasks could differ: a classifier "
                          "reads the whole record before deciding, so it has more opportunity to "
                          "bind to a per-sequence-arbitrary tag than a next-token predictor does "
                          "at any single position. If the embedding stops being a null here, THAT "
                          "is the round's finding."),
        "codon_rot_shuf": _arm("codon_rot_shuf", (SEQ, CODON_EMB_SHUF), sched,
                               "The values twin: the same table with the periodicity destroyed "
                               "within each record. Separates the periodicity from the extra "
                               "parameters, which matters more on a near-saturated benchmark "
                               "where two points is the whole headroom."),
        "helix_rot": _arm("helix_rot", (SEQ, HELIX_ROT), sched,
                          "The helical twist at 10.5 bases. Round six's IDEAS asked whether lag "
                          "21 carries anything lag 3 does not; this is the classification form "
                          "of that question."),
    }


ARMS = _arms(SEARCH_SCHED)
NAME = "dna-r7-cls"

BASELINES = ("CLASSICAL BASELINES on this exact test split, recomputable with `python -m "
             "imprinter_extensions.dna.baselines`: majority 50.00, GC alone "
             f"{GC_ONLY_ACCURACY:.2f}, period-3 power alone "
             f"{LOCAL['period-3 power alone (5, frame-free)']:.2f}, 3-mer "
             f"{LOCAL['3-mer frequencies (64)']:.2f}, 3-mer+period-3 "
             f"{LOCAL['3-mer + period-3 power (69)']:.2f}, 5-mer "
             f"{LOCAL['5-mer frequencies (1024)']:.2f}. The rhythm is worth "
             f"{PERIOD3_GAIN_OVER_CODON_COMPOSITION:+.2f} points over composition alone. ")
PUBLISHED_NOTE = ("PUBLISHED, same test split, NOT comparable to a from-scratch model: CNN "
                  f"{PUBLISHED['CNN (PyTorch, official baseline)'][0]}/"
                  f"{PUBLISHED['CNN (TensorFlow, official baseline)'][0]}, HyenaDNA "
                  f"{PUBLISHED['HyenaDNA'][0]}, DNABERT {PUBLISHED['DNABERT'][0]}, ConvNova "
                  f"{PUBLISHED['ConvNova'][0]}. Those were pretrained on whole genomes. Report "
                  "our number BESIDE them as context; claim no comparison. ")
METRIC = ("THE METRIC IS `val_cls_err` / `test_cls_err`, which is ERROR RATE -- lower is better, "
          "like every other metric here, so the predicates and the floors work unchanged. "
          "`cls_acc` is logged because it is what a benchmark quotes and nothing selects on it. A "
          "contrast must name a test_ metric when its split is 'test'; the harness refuses "
          "otherwise. ")
LEAK = (f"LEAKAGE: GC alone classifies at {GC_ONLY_ACCURACY:.2f}% because GC is ~54% in coding "
        "and ~40% in intergenomic. Every arm here is a function of the token index and cannot "
        "leak. A coordinate derived from the BASES can and the harness will not catch it -- say "
        "in notes.md which side of that line anything you propose falls on. ")
CAVEAT = ("34 of 25,000 published test rows (0.14%) also appear in train; left in place so the "
          "test set stays the published one, and pinned in a test. The val split is the last "
          "tenth of the published TRAIN rows (the benchmark has no val split), so selection "
          "happens on data the published models trained on -- slightly in our favour, stated "
          "rather than buried. ")

COMMON = dict(geometry=GEOM, hours_per_run=0.2, device="cuda", data_licence=LICENCE,
              floors={"declared": 0.004})
CAMPAIGNS = {
    NAME: Campaign(
        name=NAME, root=f"/mnt/ai/imprinter/runs/{NAME}", corpus=BOTH,
        schedule=SEARCH_SCHED, budget_gpu_hours=30.0, seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 7 (DNA CLASSIFICATION) SEARCH: test split never evaluated. The same "
              f"coordinate as round six, measured in the units the field reports. "
              f"{METRIC}{BASELINES}{LEAK}{CAVEAT}", **COMMON),
    NAME + "-confirm": Campaign(
        name=NAME + "-confirm", root=f"/mnt/ai/imprinter/runs/{NAME}-confirm", corpus=BOTH,
        schedule=TEST_SCHED, budget_gpu_hours=15.0, seeds_available=(5, 6, 7, 8, 9),
        component_root=f"../{NAME}", adopt_schedule=True, single_family=True,
        notes=f"ROUND 7 (DNA CLASSIFICATION) CONFIRM: one family, fresh seeds 5-9, the whole "
              f"25,000-row published test split evaluated. {METRIC}{BASELINES}{PUBLISHED_NOTE}"
              f"{CAVEAT}", **COMMON),
}
SPECS = {NAME: ARMS}

if __name__ == "__main__":
    for name, camp in CAMPAIGNS.items():
        d = os.path.join(HERE, name)
        os.makedirs(os.path.join(d, "specs"), exist_ok=True)
        with open(os.path.join(d, "campaign.json"), "w") as f:
            f.write(camp.to_json())
        for arm, sp in SPECS.get(name, {}).items():
            with open(os.path.join(d, "specs", f"{arm}.json"), "w") as f:
                f.write(sp.to_json() + "\n")
        print(f"{name}: {camp.budget_gpu_hours:.0f} h at {camp.hours_per_run:.3f} h/run "
              f"= {camp.budget_gpu_hours / camp.hours_per_run:.0f} runs, "
              f"{len(SPECS.get(name, {}))} arms")
