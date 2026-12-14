"""Round four, chorales: the first measurement of the QK_SUM route, where runs cost three minutes.

Round three's chorale campaign produced the thing this project most needed and did not have: a
complete route-by-coordinate grid on one corpus at five seeds, against a corrected baseline
(``pos``, sixteen geometric rotary planes carrying the token index -- the encoding a standard
transformer has). Its findings are in ``docs/ROUTES.md``. The short version:

* **beat-in-bar** is the one coordinate that carries anything ``pos`` cannot supply: -0.044 as an
  embedding and -0.032 as a rotation, both at 5/5 seeds, with shuffled twins worth nothing.
* **voice** and **relative step** are fully restated by ``pos`` and worth ~0 through every route.
* the **absolute index as a learned table** is the worst arm in the campaign, +0.089.

That grid is the reason to run the new route here rather than on the proteins. A chorale arm
costs **0.045 h**; a protein arm costs 0.50 h even truncated. Eleven times cheaper, against a
five-seed reference for the identical coordinate -- so a route with no measurements at all gets
its first ones where a wrong guess is three minutes instead of half an hour.

**The question.** ``Site.QK_SUM`` adds a learned vector to the query and/or key after the
rotation. Expanding the logit gives four terms, and which of them exist is set by ``to_q`` and
``to_k``:

    (q + a_i).(k + a_j)  =  q.k  +  q.a_j  +  a_i.k  +  a_i.a_j

``a_i.a_j`` alone is what ``Site.LOGIT_BIAS`` computes, so this route contains that one and runs
at full kernel speed instead of 703 ms a step against 61. ``q.a_j`` is content-DEPENDENT -- the
query decides how much it cares about the key's coordinate -- which no scalar bias can express,
and which is Shaw et al.'s mechanism (arXiv:1803.02155) and therefore Music Transformer's. TUPE
(arXiv:2006.15595) argues both cross terms are noise; Transformer-XL (arXiv:1901.02860)
parameterises all four. On this corpus that disagreement is settleable for about four runs.

So the supplied arms carry **beat through all four routes**, two of them the new route's
variants, against the measured embed and rotary numbers. Nothing else in this project has a
comparison that clean.

**What would make this round a success** is not "the new route wins". It is a number in the
``qk_sum`` column of the grid in ``docs/ROUTES.md``, which currently reads as missing, plus a
verdict on whether the cross terms earn their place.
"""
import dataclasses
import importlib.util
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from imprinter.campaign import Campaign                                           # noqa: E402
from imprinter.spec import QkSumAllocation, Site, Spec, _coordinate_from_dict     # noqa: E402


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ch = _load("chorale-jsb/make_specs.py", "r1_chorale")

#: Round three's corrected baseline and its beat coordinate, read from the campaign that
#: MEASURED them rather than rebuilt here -- the numbers quoted above belong to these exact
#: coordinates, and a retyped one with a different content hash would not be comparable.
#:
#: ``beat`` comes out of a stored FAMILY file, not the campaign's specs/ directory, and that
#: distinction cost an afternoon. The spec file ``step_voice_beat.json`` is a round-one artefact
#: carrying ``rows=16`` with no binning, and it has never run on this pack: the integer lookup
#: path indexed a NaN (a float field's way of saying absent) and crashed. The arm that produced
#: -0.044 at five seeds carries a coordinate called ``beat_emb`` with ``bins=16, lo=0, hi=16``.
#: Reading the family file gets the arm that has numbers; reading specs/ gets one that does not
#: even run.
_R3 = "/home/will/wt-chorale-r3-claude/campaigns/chorale-r3-claude/specs"
_R3_FAMS = "/mnt/ai/imprinter/runs/chorale-r3-claude/families"
POS = _coordinate_from_dict(json.load(open(f"{_R3}/pos.json"))["coordinates"][0])


def _beat_from_the_arm_that_ran():
    for f in sorted(glob.glob(f"{_R3_FAMS}/*.json")):
        for sp in json.load(open(f))["family"].get("arms", {}).values():
            for c in sp.get("coordinates", []):
                if (c["name"] == "beat_emb" and c["site"] == "embed"
                        and c["allocation"].get("bins") == 16):
                    return _coordinate_from_dict(c)
    raise SystemExit(f"no measured beat embed arm under {_R3_FAMS}")


BEAT_EMBED = _beat_from_the_arm_that_ran()
assert POS.name == "seq" and POS.site is Site.ROTARY and POS.allocation.planes == 16
assert BEAT_EMBED.allocation.bins == 16            # 16 sixteenth-notes to the bar

#: Measured, not declared: 0.045 h for a 2500-step chorale run, 0.5 h for a logit-bias one.
#: QK_SUM keeps the fast kernel, so it is charged at the ordinary rate -- and if that turns out
#: to be wrong, it is the first thing the campaign should report.
COMMON = dict(ch.COMMON, hours_per_run=0.045, hours_by_site={"logit_bias": 0.5})
#: Best validation lands at step 300-500 of 2500 for every `pos` arm, so a screen at 1200 steps
#: costs half and loses nothing. lr_decay_iters is left alone, making a screen a bit-identical
#: prefix of a full run.
SEARCH_SCHED = dataclasses.replace(ch.SEARCH_SCHED, max_iters=1200)
BUDGET = 20.0
CONFIRM_BUDGET = 10.0


def _qk(name, **kw):
    """``beat`` through the new route, binned exactly as the measured embed arm bins it, so the
    two routes see the identical discretisation and the contrast is the route alone. Zero-init,
    so the arm starts bit-identical to `pos`."""
    return dataclasses.replace(
        BEAT_EMBED, name=name, site=Site.QK_SUM,
        allocation=QkSumAllocation(bins=16, lo=0.0, hi=16.0, shared_across_heads=True, **kw))


BEAT_QK_BOTH = _qk("beat_qk", to_q=True, to_k=True)
BEAT_QK_KEY = _qk("beat_qk_k", to_q=False, to_k=True)
BEAT_QK_QUERY = _qk("beat_qk_q", to_q=True, to_k=False)

NAME = "chorale-r4"
NOTE = ("Baseline is `pos`: 16 fixed geometric rotary planes on the token index, the encoding a "
        "standard transformer has. An arm with no coordinates is POSITION-FREE and is not a "
        "baseline -- measuring against it is how this corpus produced a 0.203-nat result that "
        "was mostly a position-free model acquiring position. Screens truncated to 1200 of 2500 "
        "steps (best val lands at 300-500); lr schedule unchanged, so a screen is a prefix of a "
        "full run. Read docs/ROUTES.md and IDEAS.md before proposing.")
PROTOCOL = ("Method: docs/AUTORESEARCH-PROTOCOL.md, stages 0 to 8. Stage 0 is IDEAS.md -- every "
            "idea needs a verdict line in notes.md; `imprint space` reports which are open. "
            "Stage 8 is lessons for the primer, and this campaign is the first to measure "
            "Site.QK_SUM, so its primer section is written from algebra and you have the data. ")

CAMPAIGNS = {
    NAME: Campaign(
        name=NAME, root=f"/mnt/ai/imprinter/runs/{NAME}",
        schedule=SEARCH_SCHED, budget_gpu_hours=BUDGET, seeds_available=(0, 1, 2, 3, 4),
        notes=f"ROUND 4 (chorales, one card). SEARCH: test split never evaluated. "
              f"{PROTOCOL}{NOTE}", **COMMON),
    NAME + "-confirm": Campaign(
        name=NAME + "-confirm", root=f"/mnt/ai/imprinter/runs/{NAME}-confirm",
        schedule=ch.TEST_SCHED, budget_gpu_hours=CONFIRM_BUDGET,
        seeds_available=(5, 6, 7, 8, 9), component_root=f"../{NAME}",
        adopt_schedule=True, single_family=True,
        notes=f"ROUND 4 (chorales). CONFIRM: one family, fresh seeds 5-9, full length, test "
              f"evaluated. {NOTE}", **COMMON),
}


def _arm(name, coords):
    base = Spec.from_json(open(f"{_R3}/pos.json").read())
    return dataclasses.replace(base, schedule=SEARCH_SCHED, coordinates=coords,
                               name=f"jsb_{name}")


#: Beat through all four routes, against the baseline. The embed and rotary numbers are already
#: known at five seeds (-0.044 and -0.032), which is what makes the two QK_SUM arms readable
#: immediately rather than after a calibration round.
SPECS = {NAME: {
    "pos": _arm("pos", (POS,)),
    "pos_beat_embed": _arm("pos_beat_embed", (POS, BEAT_EMBED)),
    "pos_beat_qk": _arm("pos_beat_qk", (POS, BEAT_QK_BOTH)),
    "pos_beat_qk_key": _arm("pos_beat_qk_key", (POS, BEAT_QK_KEY)),
    "pos_beat_qk_query": _arm("pos_beat_qk_query", (POS, BEAT_QK_QUERY)),
}}

if __name__ == "__main__":
    for name, camp in CAMPAIGNS.items():
        d = os.path.join(HERE, name)
        os.makedirs(os.path.join(d, "specs"), exist_ok=True)
        with open(os.path.join(d, "campaign.json"), "w") as f:
            f.write(camp.to_json())
        for arm, spec in SPECS.get(name, {}).items():
            with open(os.path.join(d, "specs", f"{arm}.json"), "w") as f:
                f.write(spec.to_json() + "\n")
        print(f"{name}: budget {camp.budget_gpu_hours:.0f} h at {camp.hours_per_run:.3f} h/run "
              f"= {camp.budget_gpu_hours / camp.hours_per_run:.0f} runs, "
              f"{len(SPECS.get(name, {}))} reference arms")
