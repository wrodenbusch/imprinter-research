"""Chat transcripts (topos's chat pack: one node per turn, build_chat_pack.py 'WHAT A NODE IS').
A bundled extension, referenced by import path: ``ExtractorRef("speaker",
fn="imprinter_extensions.chat:speaker")``. Signatures only: neither coordinate is implemented
yet, and both were core built-ins before the core became data-neutral (Task 16)."""
from __future__ import annotations

from imprinter import api


@api.coordinate(api=1, version=1, kind=api.Kind.CATEGORICAL, lookahead=api.Lookahead.NONE,
                provenance=api.Provenance.DECLARED)
def speaker(rec):
    """0 = user, 1 = assistant, read from the turn node's rank parity (chat_grid_pack.py
    docstring, 'speaker (0 user, 1 assistant)'). A boolean CATEGORICAL coordinate: the
    canonical case for which finding 1 says the embedding, not rotation."""
    raise NotImplementedError


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC, lookahead=api.Lookahead.NONE,
                provenance=api.Provenance.DECLARED)
def exchange(rec):
    """Which user-message-and-reply exchange the token is in (turn rank // 2)."""
    raise NotImplementedError
