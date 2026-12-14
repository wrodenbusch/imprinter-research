"""The built-ins are components: rotary is a rotate injection, paired_t a statistic, the py
format carries ast_stream, and an outside statistic plugs into score()."""
import pytest

from imprinter import api, resolve
from imprinter.spec import Kind
from imprinter.stats.family import Contrast, Family, Floor, Hypothesis
from imprinter.stats.paired import ArmRun
from imprinter.stats.score import score
from tests.refs import make_synthetic, seq_coord, depth_coord, synth_spec


def test_builtins_carry_component_metadata():
    pytest.importorskip("imprinter_extensions")
    from imprinter_extensions.pyast import py_ast
    from imprinter.sites.rotary import RotaryImprint
    assert api.meta(RotaryImprint)["hook"] == "rotate" and Kind.CYCLIC in api.meta(RotaryImprint)["kinds"]
    assert api.meta(py_ast)["render"] == "astcompact" and callable(py_ast.stream)
    from imprinter import contract
    assert contract.stream_factory("ast_stream") is not None
    assert contract.stream_factory("imprinter_extensions.pyast:py_ast") is py_ast.stream
    with pytest.raises(api.ComponentError):
        contract.stream_factory("imprinter.formats.dompath:dompath")   # a format without .stream


def _runs(tmp_path, finals):
    import json
    dirs = {}
    for arm, by_seed in finals.items():
        dirs[arm] = {}
        for s, v in by_seed.items():
            d = tmp_path / arm / f"s{s}"
            d.mkdir(parents=True)
            (d / "train.jsonl").write_text(json.dumps({"step": 0, "val_nats_tok": 9.0}) + "\n"
                                           + json.dumps({"step": 4, "val_nats_tok": v}) + "\n")
            dirs[arm][s] = str(d)
    return dirs


def test_an_outside_statistic_returning_a_dict(tmp_path, monkeypatch):
    comp = tmp_path / "components"
    comp.mkdir()
    (comp / "medstat.py").write_text(
        "from imprinter import api\n"
        "@api.statistic(api=1, version=1)\n"
        "def median_diff(A, B, *, contrast, floor, require_step=0, shift=0.0):\n"
        "    d = sorted(A[s].final - B[s].final + shift for s in sorted(set(A) & set(B)))\n"
        "    m = d[len(d) // 2] if len(d) % 2 else (d[len(d) // 2 - 1] + d[len(d) // 2]) / 2\n"
        "    return {'mean': m, 'p': 0.01, 'n': len(d), 'won': sum(x < 0 for x in d)}\n")
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    corpus = make_synthetic(tmp_path / "data")
    ref = resolve.canonical("file:components/medstat.py:median_diff")
    fam = Family("x", Hypothesis("h", "mean('d') < 0 and q('d') < 0.05"),
                 {"seq": synth_spec(corpus, seq_coord()), "depth": synth_spec(corpus, seq_coord(), depth_coord())},
                 (Contrast("depth", "seq", label="d", stat=ref, stat_args={"shift": 0.0}),), (0, 1, 2),
                 Floor("declared", 0.01))
    dirs = _runs(tmp_path / "runs", {"seq": {0: 3.0, 1: 3.1, 2: 3.2}, "depth": {0: 2.9, 1: 3.0, 2: 3.0}})
    from tests.conftest import purge_local_modules
    purge_local_modules()      # canonical() loaded the module; the scorer starts clean
    rep = score(fam, dirs, allowed_statistics=(ref,))
    assert rep.rows[0].result.mean == pytest.approx(-0.1) and rep.verdict is True
    bad = Family("x", fam.hypothesis, fam.arms,
                 (Contrast("depth", "seq", label="d", stat=ref, stat_args={"shfit": 1}),), (0, 1, 2),
                 fam.floor)
    with pytest.raises(api.ComponentError) as e:
        purge_local_modules()
        score(bad, dirs, allowed_statistics=(ref,))
    assert e.value.code == "COMPONENT_ARGS"
