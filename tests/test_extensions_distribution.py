"""The extension side of the core/extension split.

The matching core-side invariants -- that no file under ``imprinter/`` imports an extension, that
the core holds no domain-named module, that it imports with the extensions hidden -- are asserted
in the imprinter tool repository, where the core actually is. **They cannot be asserted here**:
they are proved by walking ``imprinter/``, and this repository does not contain it, so a test of
that shape would walk an empty directory and pass without examining anything. This file exists
because the previous version of these tests did exactly that after the split.

What belongs here is the half that needs the extensions present: which distribution owns them,
that they carry their own component versions, and that the source pin reaches them.
"""
from __future__ import annotations

import os
import tomllib

import pytest

from imprinter import resolve, share

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The distribution that ships `imprinter_extensions` -- this repository's own, not the tool's.
#: Install metadata, not sys.path, decides this; `resolve` refuses a component whose module is not
#: a file of the distribution that owns it, which is what stops an import path from resolving to
#: arbitrary code someone dropped on the path.
EXPECTED_DIST = "imprinter-research"


def test_this_repository_does_not_contain_the_core():
    """A guard against the failure this file was written to replace. If someone vendors a copy of
    `imprinter/` back into this tree, core-neutrality tests elsewhere stop meaning what they say
    and the source pin starts covering a second, divergent copy."""
    assert not os.path.isdir(os.path.join(REPO, "imprinter")), (
        "imprinter/ is back in this repository. The core belongs to the imprinter tool repo and "
        "is installed as a pinned dependency; a vendored copy makes it ambiguous which code ran.")


def test_the_distribution_ships_the_extensions_and_nothing_else():
    from setuptools import find_packages
    cfg = tomllib.load(open(os.path.join(REPO, "pyproject.toml"), "rb"))
    include = cfg["tool"]["setuptools"]["packages"]["find"]["include"]
    found = set(find_packages(REPO, include=include))
    assert {"imprinter_extensions", "imprinter_extensions.cath",
            "imprinter_extensions.pyast"} <= found
    # No tests/, no campaigns/, and emphatically no imprinter/.
    assert {p.split(".")[0] for p in found} == {"imprinter_extensions"}
    assert {p.split(".")[0] for p in include} == {"imprinter_extensions"}


def test_the_extensions_are_owned_by_this_distribution():
    """Ownership comes from install metadata. Before the split these components resolved with
    ``dist == "imprinter"``, because one distribution shipped both packages; they now resolve to
    this one. A component that resolves to no distribution, or to a directory that is not a file
    of its owner, is refused -- so this also demonstrates the guard is live."""
    pytest.importorskip("imprinter_extensions")
    for ref, role in (("imprinter_extensions.cath:cath_pack", "format"),
                      ("imprinter_extensions.dna:dna_coding_pack", "format"),
                      ("imprinter_extensions.chat:speaker", "coordinate"),
                      ("imprinter_extensions.pystmt:stmt_ordinal", "coordinate")):
        r = resolve.resolve(ref, role=role)
        assert r.dist == EXPECTED_DIST, f"{ref} resolved to {r.dist!r}, not {EXPECTED_DIST!r}"


def test_domain_coordinates_are_extensions_not_core_built_ins():
    """The domain coordinates must not have crept back into the core's built-in registry, where
    they would resolve without naming a distribution at all."""
    from imprinter import api, extract
    moved = {"speaker", "exchange", "stmt_ordinal", "stmt_offset"}
    assert not moved & set(extract.names())
    pytest.importorskip("imprinter_extensions")
    for ref in ("imprinter_extensions.chat:speaker", "imprinter_extensions.chat:exchange",
                "imprinter_extensions.pystmt:stmt_ordinal",
                "imprinter_extensions.pystmt:stmt_offset"):
        r = resolve.resolve(ref, role="coordinate")
        assert r.dist == EXPECTED_DIST and api.meta(r.obj)["version"] == 1


def test_bundled_components_keep_their_own_versions():
    pytest.importorskip("imprinter_extensions")
    from imprinter import api, contract
    from imprinter_extensions.cath import FIELDS, cath_pack
    from imprinter_extensions.pyast import py_ast
    assert api.meta(cath_pack)["version"] == 1 and api.meta(cath_pack)["layout"] == "fields"
    assert api.meta(py_ast)["version"] == 1 and callable(py_ast.stream)
    assert contract.stream_factory("ast_stream") is py_ast.stream
    assert contract.stream_factory("imprinter_extensions.pyast:py_ast") is py_ast.stream
    assert set(FIELDS) == {"coords", "dihedral", "burial", "sse_class", "sse_elem", "sse_off",
                           "resolved"}


def test_the_source_pin_reaches_the_extensions_in_this_repository():
    """The pin must cover this repository's code, not only the harness's.

    ``source_identity`` resolves each package in ``share.PACKAGES`` through the import system and
    fingerprints it in its own checkout, so the two-repository layout is covered as the
    single-repository one was. In an environment where the extensions are installed from a wheel
    rather than a checkout there is no tree to read, and the honest answer is None -- asserted
    here as "either a value, or explicitly nothing", never a silently wrong value."""
    pytest.importorskip("imprinter_extensions")
    d = share.source_identity()
    assert set(d) == {"commit", "tree", "trees", "dirty"}
    if d["trees"] is None:
        assert d["tree"] is None            # nothing identified the code; it must not claim to
        return
    assert "imprinter_extensions" in d["trees"], (
        "the source pin does not cover imprinter_extensions, so editing an extractor would not "
        "change any arm id")
    if all(d["trees"].values()):
        assert d["tree"] is not None
