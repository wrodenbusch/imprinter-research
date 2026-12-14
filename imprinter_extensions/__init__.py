"""Domain extensions bundled with imprinter: one subpackage per kind of data. Each is an ordinary
extension, written against ``imprinter.api`` and referenced by import path
(``imprinter_extensions.cath:cath_pack``), exactly like third-party code. The core never imports
this package. A new domain goes here as ``imprinter_extensions/<name>/``.

    cath    the CATH 4.2 pack (per-residue backbone geometry beside a pack): format ``cath_pack``
    pyast   Python in the compact prefix AST rendering: format ``py_ast``, its streaming parser
            (``py_ast.stream``) and the ASDL tables it reads
    pystmt  Python statement-grid coordinates (``stmt_ordinal``, ``stmt_offset``); signatures
    chat    chat-turn coordinates (``speaker``, ``exchange``); signatures
"""
