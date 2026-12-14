"""Python statement-grid coordinates (topos py_stmtgrid_pack.py). A bundled extension, referenced
by import path: ``ExtractorRef("stmt_ordinal", fn="imprinter_extensions.pystmt:stmt_ordinal")``.
Signatures only. The defaults are Python ASDL field ids (statement-bearing fields 5, 43, 17;
container fields 22, 7), which is why these left the core (Task 16). They are a package of their
own rather than part of ``imprinter_extensions.pyast`` so that the streaming parser's
fingerprint, which covers every file of that package, is not moved by coordinates it never runs.
"""
from __future__ import annotations

from imprinter import api


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, lookahead=api.Lookahead.NONE,
                provenance=api.Provenance.DERIVED)
def stmt_ordinal(rec, stmt_fields=(5, 43, 17), container_fields=(22, 7)):
    """Ordinal of the innermost statement containing the token's node, in pre-order; ABSENT
    outside every statement. Needs ``node_field``. Ports column A of
    py_stmtgrid_pack.record_coords (py_stmtgrid_pack.py:68-...). A global unit number -- the
    brief's grid family. Ruled a scalar (PORTING.md §3A): topos's [A, B] pair rotated A on 2
    planes at ratio 16 and B on 4 planes at ratio 4, which two coordinates express and one
    vector coordinate cannot."""
    raise NotImplementedError


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, lookahead=api.Lookahead.NONE,
                provenance=api.Provenance.DERIVED)
def stmt_offset(rec, stmt_fields=(5, 43, 17), container_fields=(22, 7)):
    """Token offset from its statement's first token (column B of record_coords); ABSENT
    outside every statement. Pairs with ``stmt_ordinal``; takes the within-style allocation
    (4 planes, ladder ratio 4)."""
    raise NotImplementedError
