# tests/test_protein_campaign.py
"""The three protein campaigns: the search campaign never evaluates the test split (and a run
under its schedule logs no test_* key); confirm differs from search only where it must;
calibration's specs fit it; morphe's targets recompute from morphe's own logs."""
import dataclasses
import importlib.util
import json
import os

import pytest

from imprinter.campaign import Campaign
from imprinter.spec import Spec
from imprinter.verbs.build import build
from imprinter.verbs.train import train
from tests.refs import depth_coord, make_synthetic, seq_coord, synth_spec

SEARCH, CONFIRM, CALIB = "campaigns/protein-cath42", "campaigns/protein-cath42-confirm", "campaigns/protein-cath42-calib"


def load(d):
    return Campaign.load(f"{d}/campaign.json")


def test_search_campaign_is_test_blind():
    s = load(SEARCH)
    assert s.schedule.eval_test_records == 0 and set(s.floors) == {"pooled:cath42_val"}
    assert s.seeds_available == (0, 1, 2, 3, 4) and not s.single_family and not s.adopt_schedule
    assert s.allowed_statistics == ("imprinter.stats.paired:paired_t",)      # the scorer boundary
    assert s.leak_canary["max_acc"] == 0.90 and s.leak_canary["reference"]["name"] == "dihedral"
    for arm in ("seq", "dihedral"):
        spec = Spec.from_json(open(f"{SEARCH}/specs/{arm}.json").read())
        assert s.check_arm(spec) == [] and spec.schedule.eval_test_records == 0


def test_a_run_under_the_search_schedule_logs_no_test_keys(tmp_path, cache_dir):
    sched = load(SEARCH).schedule
    base = synth_spec(make_synthetic(tmp_path / "d"), seq_coord(), depth_coord())
    spec = dataclasses.replace(base, schedule=dataclasses.replace(
        base.schedule, eval_test_records=sched.eval_test_records, keep_checkpoints=sched.keep_checkpoints))
    build(spec)
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu")
    rows = [json.loads(l) for l in open(out / "train.jsonl")]
    assert any("val_nats_tok" in r for r in rows)
    assert not [k for r in rows for k in r if k.startswith("test_")]
    best = __import__("torch").load(out / "ckpt_best.pt", weights_only=False)
    assert best.get("test_nats_tok") is None


def test_confirm_differs_from_search_only_where_it_must():
    s, c = load(SEARCH), load(CONFIRM)
    assert c.schedule == dataclasses.replace(s.schedule, eval_test_records=1120)
    assert (c.corpus, c.geometry) == (s.corpus, s.geometry)
    assert c.single_family and c.adopt_schedule and c.seeds_available == (5, 6, 7, 8, 9)
    assert c.dir == s.dir and c.root != s.root and "pooled:cath42_test" in c.floors
    assert c.hours_per_run == s.hours_per_run and c.hours_by_site == s.hours_by_site
    assert c.allowed_statistics == s.allowed_statistics and c.leak_canary == s.leak_canary


def test_calibration_campaign_and_specs():
    import math
    k = load(CALIB)
    assert k.schedule.eval_test_records == 1120
    dist_h = k.hours_by_site["logit_bias"]
    assert k.budget_gpu_hours == math.ceil(1.2 * (10 * k.hours_per_run + 10 * dist_h))   # 4 arms x 5 seeds
    for arm in ("seq", "dihedral", "ingraham-features", "dist-only"):
        spec = Spec.from_json(open(f"{CALIB}/specs/{arm}.json").read())
        assert k.check_arm(spec) == [] and not [f for f in spec.validate() if f.level == "error"]
    full = Spec.from_json(open(f"{CALIB}/specs/ingraham-features.json").read())
    x, e = full.coordinate("xyz_dist"), full.coordinate("dihedral_emb")
    assert (x.allocation.form, x.allocation.buckets, x.allocation.bucket_width, x.allocation.key_offset) == ("dist", 32, 1.0, 1)
    assert x.extract.params == {"name": "coords", "shift": 1} and x.width == 3
    assert (e.allocation.bins, e.allocation.lo, e.allocation.hi) == (24, -math.pi, math.pi) and e.width == 2
    dist = Spec.from_json(open(f"{CALIB}/specs/dist-only.json").read())
    assert [c.name for c in dist.coordinates] == ["seq", "xyz_dist"] and dist.coordinate("xyz_dist") == x
    assert not os.path.exists(f"{SEARCH}/specs/ingraham-features.json")       # calibration only
    d = Spec.from_json(open(f"{CALIB}/specs/dihedral.json").read()).coordinate("dihedral")
    assert d.allocation.harmonics == (1, 2) and d.extract.params == {"name": "dihedral", "shift": 1}
    s = Spec.from_json(open(f"{SEARCH}/specs/dihedral.json").read())
    assert s.coordinates == Spec.from_json(open(f"{CALIB}/specs/dihedral.json").read()).coordinates


@pytest.mark.skipif(not os.path.isdir("/mnt/ai/morphe-runs/protein_v3"), reason="morphe runs absent")
def test_morphe_targets_recompute():
    ps = importlib.util.spec_from_file_location("acc", f"{CALIB}/accept_calibration.py")
    mod = importlib.util.module_from_spec(ps)
    ps.loader.exec_module(mod)
    v, t = mod.morphe("val_nats_tok"), mod.morphe("test_nats_tok")
    assert abs(v["diff_mean"] + 0.31910) < 5e-5 and abs(v["diff_sd"] - 0.00156) < 5e-5
    assert abs(t["diff_mean"] + 0.35666) < 5e-5 and abs(t["diff_sd"] - 0.00222) < 5e-5
    assert abs(v["seq_mean"] - 2.84102) < 5e-5 and abs(t["seq_mean"] - 2.81476) < 5e-5


def _report_module():
    """``campaigns/protein-cath42/report.py`` as a module, without running it."""
    import sys
    p = os.path.abspath("campaigns/protein-cath42/report.py")
    spec = importlib.util.spec_from_file_location("protein_report", p)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules["protein_report"] = m
    spec.loader.exec_module(m)
    return m


def test_the_report_refuses_to_state_a_check_that_did_not_run(tmp_path):
    """Found in review: every path by which "the check did not run" became "the check passed".

    The report's audit section is the thing its own trust-model paragraph points at, so it must
    fail closed. A command that exits non-zero raises rather than returning its empty stdout --
    `git diff --stat` against a base sha git cannot resolve prints nothing and exits 1, and an
    empty diff is exactly what the report calls "the agent did not edit the harness"."""
    r = _report_module()
    assert r.sh("git", "rev-parse", "HEAD")                 # a command that works still works
    with pytest.raises(r.CheckFailed) as e:
        r.sh("git", "diff", "--stat", "0" * 40 + "..HEAD")
    assert "exited" in str(e.value)
    with pytest.raises(r.CheckFailed):
        r.sh("git", "rev-parse", "--verify", "no/such/ref")


def test_the_report_refuses_an_agent_whose_baseline_is_unknown(tmp_path):
    """The same failure with no mistake behind it: the base commit is read from a file under
    /mnt/ai, and a missing file reads as the empty string. An audit with no baseline is not an
    audit that passed."""
    r = _report_module()
    cfg = dict(r.RUNS["claude"], base_file=str(tmp_path / "absent"))
    run = r.Run.__new__(r.Run)
    run.key, run.search, run.worktree, run.base = "claude", cfg["search"], cfg["worktree"], ""
    with pytest.raises(r.CheckFailed) as e:
        run.audit()
    assert "base commit is unknown" in str(e.value)


def test_the_report_only_excuses_a_flagged_file_it_can_check(tmp_path):
    """The write audit flags the harness's own results.tsv for the confirmation campaign, which
    sits outside an allowlist written before that campaign existed. The excuse is verified
    against the ledger -- and a file truncated to its header verifies nothing, so it is not
    excused."""
    r = _report_module()
    run = r.Run.__new__(r.Run)
    run.key, run.confirm, run.worktree = "x", "conf", str(tmp_path)
    os.makedirs(tmp_path / "campaigns" / "conf")
    tsv = tmp_path / "campaigns" / "conf" / "results.tsv"
    tsv.write_text("family_id\tcommit\tverdict\tmean\tq\tstatus\tdescription\n")
    assert run.account("campaigns/conf/results.tsv") is None
    assert run.account("campaigns/conf/something_else.py") is None
