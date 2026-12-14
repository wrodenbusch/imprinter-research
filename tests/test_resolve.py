# tests/test_resolve.py
"""resolve(): every way a reference can be wrong is a ComponentError with its spec §5 code."""
import os
import subprocess
import sys
import textwrap

import pytest

from imprinter import resolve
from imprinter.api import ComponentError
from imprinter.spec import ExtractorRef

GOOD = '''
from imprinter import api

@api.coordinate(api=1, version=1, kind=api.Kind.METRIC)
def width_scaled(rec, *, scale=1):
    return rec

@api.coordinate(api=99, version=1, kind=api.Kind.METRIC)
def future(rec):
    return rec
'''


def code(fn, *a, **k):
    with pytest.raises(ComponentError) as e:
        fn(*a, **k)
    return e.value.code


@pytest.fixture
def comp(tmp_path, monkeypatch):
    (tmp_path / "components").mkdir()
    (tmp_path / "components" / "good.py").write_text(GOOD)
    (tmp_path / "components" / "sneaky.py").write_text("from imprinter import cache\n")
    (tmp_path / "components" / "ok_from.py").write_text(
        "from imprinter import api\n" + textwrap.dedent(GOOD.split("\n", 2)[2]))
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    return tmp_path


def test_module_refs_both_spellings():
    a = resolve.resolve("imprinter.stats.paired:paired_t", role="statistic")
    b = resolve.resolve("imprinter.stats.paired.paired_t", role="statistic")
    assert a.obj is b.obj and a.meta["role"] == "statistic"
    assert a.dist in ("imprinter", None)        # an editable install may not map its top level


def test_unresolved_codes():
    assert code(resolve.resolve, "no_such_pkg.mod:x", role="coordinate") == "COMPONENT_UNRESOLVED"
    assert code(resolve.resolve, "imprinter.stats.paired:nope", role="statistic") == "COMPONENT_UNRESOLVED"
    assert code(resolve.resolve, "os.path:join", role="coordinate") == "COMPONENT_UNRESOLVED"
    assert code(resolve.resolve, "imprinter.stats.paired:paired_t", role="coordinate") == "COMPONENT_UNRESOLVED"
    assert code(resolve.resolve, ":", role="coordinate") == "COMPONENT_UNRESOLVED"


def test_local_file_api_args_and_pins(comp):
    ref = resolve.canonical("file:components/good.py:width_scaled")
    assert "#sha256=" in ref
    r = resolve.resolve(ref, role="coordinate", args={"scale": 2}, version=1)
    assert r.obj(5) == 5 and r.path.endswith("good.py") and r.sha256 in ref
    assert code(resolve.resolve, ref, role="coordinate", args={"scael": 2}) == "COMPONENT_ARGS"
    assert code(resolve.resolve, ref, role="coordinate", version=2) == "CODE_PIN"
    assert code(resolve.resolve, "file:components/good.py:future", role="coordinate") == "COMPONENT_API"
    stale = ref.rsplit("#sha256=", 1)[0] + "#sha256=" + "0" * 64
    assert code(resolve.resolve, stale, role="coordinate") == "CODE_PIN"
    assert code(resolve.canonical, stale) == "CODE_PIN"


def test_local_file_may_import_only_imprinter_api(comp):
    assert code(resolve.resolve, "file:components/sneaky.py:x", role="coordinate") == "COMPONENT_UNRESOLVED"
    assert resolve.resolve("file:components/ok_from.py:width_scaled", role="coordinate").obj(1) == 1


def test_check_pins_imports_nothing_and_says_how_to_install():
    m = code(resolve.check_pins, {"imprinter": "999"})
    assert m == "CODE_PIN"
    with pytest.raises(ComponentError) as e:
        resolve.check_pins({"definitely-not-a-dist": "1.0"})
    assert "not installed" in e.value.message and "pip install definitely-not-a-dist==1.0" in e.value.message
    probe = ("import sys; from imprinter.resolve import check_pins\n"
             "try:\n    check_pins({'imprinter': '999'})\nexcept Exception:\n    pass\n"
             "sys.exit(1 if 'torch' in sys.modules or 'numpy' in sys.modules else 0)")
    assert subprocess.run([sys.executable, "-c", probe]).returncode == 0


def test_builtin_alias_coordinates():
    r = resolve.coordinate_fn(ExtractorRef("seq"))
    assert r.meta["role"] == "coordinate" and r.meta["version"] == 1
    assert code(resolve.coordinate_fn, ExtractorRef("seq", version=2)) == "CODE_PIN"
    assert code(resolve.coordinate_fn, ExtractorRef("no_such_coordinate")) == "COMPONENT_UNRESOLVED"
    assert code(resolve.coordinate_fn, ExtractorRef("seq", params={"bogus": 1})) == "COMPONENT_ARGS"


# ---- carried from Task 1's review: strict marker values, and the marker must be the object's own
STRICT = '''
from imprinter import api

def _mk(**m):
    def deco(o):
        o.__imprinter__ = dict(role="coordinate", **m)
        return o
    return deco

@_mk(api=True, version=1)
def api_bool(rec): return rec

@_mk(api=1.0, version=1)
def api_float(rec): return rec

@_mk(api=1, version=True)
def version_bool(rec): return rec

@_mk(api=1, version=1.0)
def version_float(rec): return rec

@api.coordinate(api=1, version=3, kind=api.Kind.METRIC)
class Parent:
    pass

class Child(Parent):
    pass

@api.coordinate(api=1, version=4, kind=api.Kind.METRIC)
class Own(Parent):
    pass
'''


def test_api_and_version_are_checked_strictly(comp, monkeypatch):
    # The resolver's own checks (installed modules are not linted); the lint would refuse
    # these hand-written markers first.
    monkeypatch.setattr(resolve, "guard_imports", lambda *a, **k: None)
    (comp / "components" / "strict.py").write_text(STRICT)
    for name in ("api_bool", "api_float"):
        assert code(resolve.resolve, f"file:components/strict.py:{name}", role="coordinate") == "COMPONENT_API"
    for name in ("version_bool", "version_float"):
        assert code(resolve.resolve, f"file:components/strict.py:{name}", role="coordinate") == "COMPONENT_UNRESOLVED"
    # a bool is not a version pin either (True == 1 in Python)
    ok = "file:components/good.py:width_scaled"
    assert code(resolve.resolve, ok, role="coordinate", version=True) == "CODE_PIN"


def test_marker_must_be_on_the_object_itself(comp, monkeypatch):
    # The resolver's own checks (installed modules are not linted); the lint would refuse
    # these hand-written markers first.
    monkeypatch.setattr(resolve, "guard_imports", lambda *a, **k: None)
    (comp / "components" / "strict.py").write_text(STRICT)
    assert resolve.resolve("file:components/strict.py:Parent", role="coordinate", version=3).meta["version"] == 3
    # an undecorated subclass inherits the attribute through getattr; it must be refused
    assert code(resolve.resolve, "file:components/strict.py:Child", role="coordinate") == "COMPONENT_UNRESOLVED"
    assert resolve.resolve("file:components/strict.py:Own", role="coordinate", version=4).meta["version"] == 4


# ---- review round 1
def test_paired_t_refuses_allow_ragged():
    assert code(resolve.resolve, "imprinter.stats.paired:paired_t", role="statistic",
                args={"allow_ragged": True}) == "COMPONENT_ARGS"
    resolve.resolve("imprinter.stats.paired:paired_t", role="statistic", args={})


def test_files_cannot_escape_the_component_root(comp, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "evil.py").write_text(GOOD)
    (comp / "components" / "link.py").symlink_to(outside / "evil.py")
    (comp / "components" / "dirlink").symlink_to(outside, target_is_directory=True)
    for where in (str(outside / "evil.py"), "../" + outside.name + "/evil.py",
                  "../../" + outside.name + "/evil.py", "components/link.py",
                  "components/dirlink/evil.py"):
        ref = f"file:{where}:width_scaled"
        assert code(resolve.resolve, ref, role="coordinate") == "COMPONENT_UNRESOLVED", where
        assert code(resolve.canonical, ref) == "COMPONENT_UNRESOLVED", where


def test_unreadable_files_are_component_errors(comp):
    (comp / "components" / "bad_syntax.py").write_text("def (:\n")
    (comp / "components" / "bad_bytes.py").write_bytes(b"x = '\xff\xfe'\n")
    (comp / "components" / "adir.py").mkdir()
    for where in ("bad_syntax.py", "bad_bytes.py", "adir.py", "missing.py"):
        ref = f"file:components/{where}:x"
        assert code(resolve.resolve, ref, role="coordinate") == "COMPONENT_UNRESOLVED", where
    assert code(resolve.canonical, "file:components/adir.py:x") == "COMPONENT_UNRESOLVED"


def test_builtin_alias_version_is_strict():
    assert code(resolve.coordinate_fn, ExtractorRef("seq", version=True)) == "CODE_PIN"


def test_api_meta_does_not_inherit():
    from imprinter import api

    @api.statistic(api=1, version=1)
    class P:
        pass

    class C(P):
        pass
    assert api.meta(P)["version"] == 1 and api.meta(C) is None


def test_an_editable_install_owns_the_files_under_its_source_dir(tmp_path):
    """An editable install records no source files; its PEP 610 source directory stands in, so
    the distribution's own packages resolve and a same-named file elsewhere still does not."""
    import types
    from importlib import metadata
    import imprinter
    src = [resolve._editable_source(d) for d in metadata.distributions(name="imprinter")]
    if not any(src):
        pytest.skip("imprinter is not an editable install here")
    assert resolve._in_distribution(imprinter, "imprinter")
    (tmp_path / "x.py").write_text("")
    assert not resolve._in_distribution(types.SimpleNamespace(__file__=str(tmp_path / "x.py")),
                                        "imprinter")
    assert not resolve._in_distribution(types.SimpleNamespace(), "imprinter")


def test_an_editable_install_owns_only_its_own_package_dirs():
    """Inside the editable source tree, only the distribution's own top-level package directories
    count: a same-named package in a campaign folder (or a build dir, or a worktree) does not."""
    import types
    from importlib import metadata
    src = next((s for s in (resolve._editable_source(d)
                            for d in metadata.distributions(name="imprinter")) if s), None)
    if src is None:
        pytest.skip("imprinter is not an editable install here")
    pytest.importorskip("imprinter_extensions")
    import imprinter_extensions.cath as real
    assert resolve._in_distribution(real, "imprinter")

    def fake(name, *rel):
        return types.SimpleNamespace(__name__=name, __file__=os.path.join(src, *rel))
    for m in (fake("imprinter_extensions.cath", "campaigns", "x", "imprinter_extensions", "cath",
                   "__init__.py"),
              fake("imprinter_extensions.cath", "build", "lib", "imprinter_extensions", "cath",
                   "__init__.py"),
              fake("tests.refs", "tests", "refs.py"),                    # not a shipped package
              fake("imprinter", "imprinter_extensions", "__init__.py")):  # another package's dir
        assert not resolve._in_distribution(m, "imprinter"), m.__file__


def test_the_install_line_is_shell_quoted(tmp_path, monkeypatch):
    """check_pins prints a pip line for a human to paste. Its names and versions come from a
    shared file someone else wrote, so they are quoted, not interpolated raw."""
    from imprinter.api import ComponentError
    with pytest.raises(ComponentError) as e:
        resolve.check_pins({"imprinter": "1.0", "evil; rm -rf ~": "2.0"})
    msg = e.value.message
    assert "Install with: pip install" in msg
    assert "; rm -rf ~" not in msg.split("Install with:")[1].replace("'evil; rm -rf ~==2.0'", "")
    assert "'evil; rm -rf ~==2.0'" in msg          # quoted as one argument
