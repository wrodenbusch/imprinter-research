# ast_stream agreement, re-measured after the M2 contracts refactor

Task 4 moved the parser's code path (contract.py, formats/py_ast.py), which changes the parser fingerprint and makes the stored report stale by design. Re-measured with `imprint build campaigns/m1-py-depth/depth.json`.

| measurement | fingerprint | agreement |
|---|---|---|
| M1-era code (branch m1-reproduce-py-depth, fingerprint recomputed; the original report was overwritten before it could be read) | `41e522aa1745ef5b4ef4d9e917a75ee68e4d5ac9ef1c7ddb5a31be63bd57f67d` | 1.0 on 5,411,111 tokens, 42,311 records (per M1 RESULT.md) |
| accidental rewrite during Task 4 (a test leaked into the live cache; fixed in e6e8c9d; kept as `prefix_ast_stream.accidental-87e34ee.json`) | `49b55f5558837217ee175ef371a6a2f77c836e6f3e9ff0ceece7fc05073c10f2` | 1.0 on 5,411,111 tokens, 42,311 records |
| deliberate re-measurement (Task 5) | `49b55f5558837217ee175ef371a6a2f77c836e6f3e9ff0ceece7fc05073c10f2` | 1.0 on 5,411,111 tokens, 42,311 records |
| re-measured after the parser moved into the bundled extensions (`imprinter_extensions/pyast/`, Task 16) | `e269377150fba4ec79c75195dc1f00e8cd808632d616ee75b6d2db6e1055fd3d` | 1.0 on 5,411,111 tokens, 42,311 records |
| re-measured after Task 16 fix round 1 (the legacy alias applied only on the parser path in `contract.stream_factory`; previous report kept as `prefix_ast_stream.task16-b889e3e.json`) | `27bafd23ed1786871dd9fe3766ca3fd2455c4862f042d41b7fcb44994dbf1557` | 1.0 on 5,411,111 tokens, 42,311 records |

Cache entry: `/mnt/ai/imprinter/cache/py/0290baac3e99a3aa`. accept.py 441e82b19f3e: exit 0 (six PASS); RESULT.md unchanged.
After Task 16: accept.py 441e82b19f3e exit 0; RESULT.md unchanged. The Task 5 report is kept beside the entry as `prefix_ast_stream.pre-task16-4cf37cd.json`.
After Task 16 fix round 1: accept.py 441e82b19f3e exit 0; RESULT.md unchanged.
