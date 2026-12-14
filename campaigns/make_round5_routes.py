"""Round five: do the three new delivery routes do anything, carrying a signal we know works?

**The design holds the coordinate fixed and varies only the mechanism**, which is the cleanest
route comparison this project has been able to make. Beat-in-bar on the chorales is the one
coordinate with a confirmed effect through more than one route, measured on fresh seeds and the
test split:

    beat through the embedding          -0.044   (4.3% perplexity)
    beat through the query side (QK)    -0.039   (3.8%)
    beat as a rotation                  -0.032   (3.1%)
    beat as a content-independent bias  -0.007   (0.7%, not separable)

So the baselines are already measured at five seeds and a new route's number is readable
immediately rather than after a calibration round. Three routes were added for this and none has
ever been measured:

* ``VALUE_SUM`` -- a vector added to v. Every other route changes WHO ATTENDS TO WHOM; this
  changes WHAT IS RETRIEVED once attention has decided. There is no prior result in this project
  that bears on it at all.
* ``QK_SCALE`` -- a per-token factor on q (and optionally k). On q alone it is a per-token
  attention TEMPERATURE that provably preserves the ordering of a token's attention while
  changing its entropy; on both sides it is an exact rank-1 multiplicative gate on the logits.
* ``RESIDUAL_GATE`` -- a factor on the block's contribution: how loudly a token speaks rather
  than who hears it. Setting it to zero silences a block exactly.

**The scale warning, which decides whether this round measures anything.** QK_SCALE is an order
of magnitude gentler than RESIDUAL_GATE at the same factor: with one factor applied, the gate
moved the output by 0.795 and the scale by 0.076. A sweep over comparable factor ranges will make
the scale look null for the wrong reason. Round four's helix arm died of exactly this -- a scale
chosen without measuring its induced displacement -- so every arm here starts at the identity and
the clamp is set per route rather than shared.

**What the round can and cannot conclude.** A null on a route here means "this mechanism does not
carry metrical phase on a 4.7M model trained from scratch on 229 chorales". It does not mean the
mechanism is useless; the route-by-corpus table in docs/ROUTES.md already shows one route that is
the equal of the best on this corpus and worth nothing on the protein backbone. State the scope.
"""
import dataclasses
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from imprinter.campaign import Campaign                                            # noqa: E402
from imprinter.spec import (QkScaleAllocation, ResidualGateAllocation, Site, Spec,  # noqa: E402
                            ValueSumAllocation, _coordinate_from_dict)


def _load(rel, name):
    import importlib.util
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ch = _load("chorale-jsb/make_specs.py", "r1_chorale")

#: The baseline and the beat coordinate are read from the campaign that MEASURED them -- round
#: four's stored family files, not its specs/ directory. The numbers quoted above belong to these
#: exact coordinates; a retyped one with a different content hash would not be comparable, and
#: the specs/ directory holds a round-one artefact that has never run (its unbinned integer
#: lookup over a float field crashes).
_R4 = "/home/will/wt-chorale-r4/campaigns/chorale-r4"
_R4_FAMS = "/mnt/ai/imprinter/runs/chorale-r4/families"
POS = _coordinate_from_dict(json.load(open(f"{_R4}/specs/pos.json"))["coordinates"][0])


def _measured(name, site, bins=16):
    """The exact coordinate an earlier round measured, by name, from a stored family."""
    for f in sorted(glob.glob(f"{_R4_FAMS}/*.json")):
        for sp in json.load(open(f))["family"].get("arms", {}).values():
            for c in sp.get("coordinates", []):
                if c["name"] == name and c["site"] == site and c["allocation"].get("bins") == bins:
                    return _coordinate_from_dict(c)
    raise SystemExit(f"no measured {name!r} at site {site!r} under {_R4_FAMS}")


BEAT_EMBED = _measured("beat_emb", "embed")
assert POS.name == "seq" and POS.allocation.planes == 16

#: Binned exactly as the measured embed arm bins it, so every route sees the identical
#: discretisation of beat and the contrast is the mechanism alone.
_BIN = dict(bins=16, lo=0.0, hi=16.0)


def _arm(name, coords):
    base = Spec.from_json(open(f"{_R4}/specs/pos.json").read())
    return dataclasses.replace(base, schedule=SEARCH_SCHED, coordinates=coords,
                               name=f"jsb_{name}")


def _route(name, site, alloc):
    return dataclasses.replace(BEAT_EMBED, name=name, site=site, allocation=alloc)


#: Screens truncated to 1200 of 2500 steps: best validation lands at step 300-500 for every
#: `pos` arm, and the lr schedule is unchanged so a screen is a bit-identical PREFIX of a full
#: run rather than a differently-scheduled model.
SEARCH_SCHED = dataclasses.replace(ch.SEARCH_SCHED, max_iters=1200)
COMMON = dict(ch.COMMON, hours_per_run=0.045, hours_by_site={"logit_bias": 0.5})
NAME = "chorale-r5-routes"

#: Three new routes, each carrying beat, each starting at its route's identity. `to_k=False` on
#: the scale arm makes it the temperature form -- ordering preserved, entropy changed -- which is
#: the one with a provable property worth testing first; the both-sides form is the rank-1 gate
#: and belongs in a second family if the first shows anything.
ARMS = {
    "pos": _arm("pos", (POS,)),
    "pos_beat_embed": _arm("pos_beat_embed", (POS, BEAT_EMBED)),
    "pos_beat_vsum": _arm("pos_beat_vsum",
                          (POS, _route("beat_vsum", Site.VALUE_SUM,
                                       ValueSumAllocation(shared_across_heads=True, **_BIN)))),
    "pos_beat_qkscale": _arm("pos_beat_qkscale",
                             (POS, _route("beat_qkscale", Site.QK_SCALE,
                                          QkScaleAllocation(to_q=True, to_k=False, **_BIN)))),
    "pos_beat_resgate": _arm("pos_beat_resgate",
                             (POS, _route("beat_resgate", Site.RESIDUAL_GATE,
                                          ResidualGateAllocation(**_BIN)))),
}

NOTE = ("Baseline is `pos`: 16 fixed geometric rotary planes on the token index, the encoding a "
        "standard transformer has. An arm with no coordinates is POSITION-FREE and is not a "
        "baseline. Beat is binned 16 on [0,16) in EVERY arm so the contrast is the mechanism "
        "alone. Measured references on fresh seeds and the test split: beat embed -0.044, beat "
        "query-side QK -0.039, beat rotary -0.032, beat pair bias -0.007. SCALE WARNING: "
        "QK_SCALE is ~10x gentler than RESIDUAL_GATE at the same factor; sweep each on its own "
        "range or one will read null for the wrong reason. Screens truncated to 1200 of 2500 "
        "steps (best val lands at 300-500); lr schedule unchanged, so a screen is a prefix of a "
        "full run.")
PROTOCOL = ("Method: docs/AUTORESEARCH-PROTOCOL.md, stages 0 to 8. Stage 0 is IDEAS.md -- every "
            "idea needs a verdict line in notes.md. Stage 6b is the combination stage: stack "
            "what works and compare against the best SINGLE arm. Stage 8 is lessons for the "
            "primer, and this campaign is the first to measure three of the five routes. ")

CAMPAIGNS = {
    NAME: Campaign(
        name=NAME, root=f"/mnt/ai/imprinter/runs/{NAME}",
        schedule=SEARCH_SCHED, budget_gpu_hours=20.0, seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 5 (routes). SEARCH: test split never evaluated. {PROTOCOL}{NOTE}",
        **COMMON),
    NAME + "-confirm": Campaign(
        name=NAME + "-confirm", root=f"/mnt/ai/imprinter/runs/{NAME}-confirm",
        schedule=ch.TEST_SCHED, budget_gpu_hours=10.0, seeds_available=(5, 6, 7, 8, 9),
        component_root=f"../{NAME}", adopt_schedule=True, single_family=True,
        notes=f"ROUND 5 (routes). CONFIRM: one family, fresh seeds 5-9, full length, test "
              f"evaluated. {NOTE}", **COMMON),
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
