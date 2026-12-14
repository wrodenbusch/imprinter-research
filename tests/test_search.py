"""search(): proposer -> propose -> run -> wait -> results, stopping on None or budget."""
from imprinter.agent.api import Harness
from tests.refs import depth_coord, seq_coord, synth_spec
from tests.refs import fake_logs, harness, proposal


class FakeQueue(Harness):
    """run() writes a finished queue's leftovers instead of launching GPUs."""
    def run(self, family_id):
        fake_logs(self, family_id, {"seq": 3.0, "depth": 2.9})
        fam, _ = self._load(family_id)
        self._mark(fam, "running")
        return self.status(family_id)


def test_search_one_family_then_none(tmp_path, cache_dir):
    h0, corpus = harness(tmp_path)
    h = FakeQueue(h0.campaign)
    p = proposal({"seq": synth_spec(corpus, seq_coord()),
                  "depth": synth_spec(corpus, seq_coord(), depth_coord())})
    calls = []

    def proposer(space, reports):
        calls.append(space.gpu_hours_remaining)
        return p if not reports else None

    reps = h.search(proposer, poll_s=0, sleep=lambda s: None)
    assert len(reps) == 1 and reps[0].verdict is True
    assert calls[0] > calls[1]                     # the budget fell by the family's cost
    assert h.space().prior[-1].status == "complete"


def test_search_stops_on_budget(tmp_path, cache_dir):
    h0, corpus = harness(tmp_path, budget=0.03)
    h = FakeQueue(h0.campaign)
    p = proposal({"seq": synth_spec(corpus, seq_coord()),
                  "depth": synth_spec(corpus, seq_coord(), depth_coord())})
    assert h.search(lambda space, reports: p, poll_s=0, sleep=lambda s: None) == []


def test_milestone_proposer_preregisters_one_family():
    import importlib.util
    from types import SimpleNamespace
    ps = importlib.util.spec_from_file_location("proposer", "campaigns/m1-py-depth/proposer.py")
    mod = importlib.util.module_from_spec(ps)
    ps.loader.exec_module(mod)
    space = SimpleNamespace(floor_sources=("pooled:py",), prior=())
    p = mod.proposer(space, [])
    assert [a.name for a in p.arms] == ["seq", "depth"] and p.seeds == (0, 1, 2, 3, 4)
    assert p.floor.sd_paired == 0.002035 and p.floor.source == "pooled:py"
    assert p.hypothesis.predicate == "mean('depth vs seq') < 0 and q('depth vs seq') < 0.05"
    assert [a.spec.arm_id() for a in p.arms] == ["0c7b0b196cbf162d", "6396982bb5de7bb6"]
    assert mod.proposer(SimpleNamespace(floor_sources=(), prior=()), [object()]) is None


def _p(corpus):
    return proposal({"seq": synth_spec(corpus, seq_coord()),
                     "depth": synth_spec(corpus, seq_coord(), depth_coord())})


def test_failed_family_stays_abandoned_and_keeps_its_hours(tmp_path, cache_dir):
    from imprinter.agent.api import Status

    class FailQueue(FakeQueue):
        def run(self, family_id):
            fam, _ = self._load(family_id)
            self._mark(fam, "running")

        def status(self, family_id, **kw):
            return Status(family_id, "failed", {}, {}, None)

    h0, corpus = harness(tmp_path)
    h = FailQueue(h0.campaign)
    p = _p(corpus)
    calls = []

    def proposer(space, reports):
        calls.append(1)
        return p if len(calls) < 3 else None        # re-proposes after the failure

    import pytest
    from imprinter.agent.api import SearchStalled
    with pytest.raises(SearchStalled):                # the re-proposal is refused, not ledgered
        h.search(proposer, poll_s=0, sleep=lambda s: None)
    fid = p.to_family().family_id()
    assert h.ledger.latest("synth")[fid].status == "abandoned"
    assert h._committed_hours() == 4 * h.campaign.hours_per_run


def test_milestone_proposer_stands_down_after_abandon():
    import importlib.util
    from types import SimpleNamespace
    ps = importlib.util.spec_from_file_location("proposer2", "campaigns/m1-py-depth/proposer.py")
    mod = importlib.util.module_from_spec(ps)
    ps.loader.exec_module(mod)
    prior = (SimpleNamespace(status="abandoned"),)
    assert mod.proposer(SimpleNamespace(floor_sources=("pooled:py",), prior=prior), []) is None


def test_search_resumes_a_running_family(tmp_path, cache_dir):
    h0, corpus = harness(tmp_path)
    p = _p(corpus)
    out = h0.propose(p)
    fake_logs(h0, out.family_id, {"seq": 3.0, "depth": 2.9})
    h0._mark(h0._load(out.family_id)[0], "running")

    class NoPropose(Harness):
        def propose(self, proposal):
            raise AssertionError("propose called")

    h = NoPropose(h0.campaign)
    ensured = []
    h._ensure_queue = lambda: ensured.append(1)
    reps = h.search(lambda space, reports: None, poll_s=0, sleep=lambda s: None)
    assert len(reps) == 1 and reps[0].family_id == out.family_id
    assert ensured == [1]


def test_status_retries_a_torn_state_file(tmp_path, cache_dir):
    import pytest
    h, corpus = harness(tmp_path)
    out = h.propose(_p(corpus))
    sp = f"{h.root}/jobs.json.state.json"
    open(sp, "w").write("{")
    naps = []
    with pytest.raises(ValueError):
        h.status(out.family_id, sleep=naps.append)
    assert naps == [1, 1]
