"""Python in the compact prefix AST rendering (topos py_ast_423k), with its streaming parser. A
bundled extension, referenced as ``imprinter_extensions.pyast:py_ast``; milestone-1 specs name
the parser ``ast_stream``, which ``imprinter.resolve.LEGACY_ALIASES`` maps here."""
from __future__ import annotations

from imprinter import api


@api.format(api=1, version=1, render="astcompact", layout="dompath")
def py_ast(corpus):
    """The pack's ``_dompath`` sidecar; ``.stream`` recomputes tree depth from a token prefix."""
    from imprinter.structure import Structure
    return Structure.open(corpus.structure, corpus.pack)


def _stream(corpus):
    from imprinter_extensions.pyast.ast_stream import for_corpus
    return for_corpus(corpus)


py_ast.stream = _stream
