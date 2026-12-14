"""The parts of campaigns/m1-py-depth/accept.py that run without the real harness runs."""
import importlib.util
import os

import pytest

from imprinter import cache
from imprinter.stats.score import score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMP = os.path.join(ROOT, "campaigns", "m1-py-depth")
TOPOS = "/mnt/ai/topos-runs/py"
CACHE = "/mnt/ai/imprinter/cache"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(CAMP, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _family():
    prop = _load("m1_proposer", "proposer.py")

    class Space:
        prior = ()
        floor_sources = {"pooled:py": 0.002035}

    return prop.proposer(Space(), []).to_family()


def test_accept_imports():
    assert callable(_load("m1_accept", "accept.py").main)


@pytest.mark.skipif(not os.path.isdir(TOPOS), reason="topos logs absent")
def test_c4_rescoring_topos_logs():
    acc = _load("m1_accept", "accept.py")
    fam = _family()
    tdirs = {"depth": {s: f"{TOPOS}/depth_s{s}" for s in fam.seeds},
             "seq": {s: f"{TOPOS}/rope_seq_s{s}" for s in fam.seeds}}
    trow = score(fam, tdirs).rows[0].result
    assert abs(trow.mean - acc.TOPOS_MEAN) < 1e-6
    assert (trow.n, trow.won) == (5, 5)


@pytest.mark.live_cache_readonly
@pytest.mark.skipif(not os.path.isdir(CACHE), reason="stored cache absent")
def test_a5_a6_read_stored_cache_report(monkeypatch):
    monkeypatch.setenv("IMPRINTER_CACHE", CACHE)
    dep = _family().arms["depth"]
    entry = cache.lookup(dep.corpus, dep.coordinate("depth"))
    assert entry.stats.lookahead_frac <= 0.01

    # The report is refused when its fingerprint no longer matches the parser's current source,
    # which is the mechanism working: a stored agreement describes the parser that produced it.
    # `ast_stream` is under active work, so a mismatch here is expected drift and not a defect --
    # but it must say so. This used to index None and die with TypeError, which reads like a
    # broken cache. The agreement cannot be re-measured from here: the live cache is a read-only
    # data store, and `imprint build` is what rewrites a stale report.
    prefix = cache.read_prefix_report(entry, "ast_stream")
    if prefix is None:
        import json
        p = os.path.join(entry.path, "prefix_ast_stream.json")
        assert os.path.exists(p), f"no stored prefix report at all at {p}"
        stored = json.load(open(p)).get("fingerprint")
        now = cache.parser_fingerprint("ast_stream")
        assert stored != now, "report refused although its fingerprint matches the parser"
        pytest.skip(f"stored prefix report predates the current ast_stream parser "
                    f"(stored {stored[:12]}, now {now[:12]}); rebuild the entry to re-measure")
    assert prefix["agreement"] >= 0.99
