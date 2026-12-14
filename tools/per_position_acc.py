"""Baseline accuracy PER OUTPUT POSITION on a math-equals run, and the round's premise check.

The harness cannot do this and that is deliberate: `scored_span` is one `(lo, hi)` for a whole
corpus and `Contrast.mask` raises `NotImplementedError` (`stats/score.py`), so the pre-registered
predicate is the whole answer span and a per-position breakdown is a DIAGNOSTIC computed here. The
brief says so in as many words; this tool is that diagnostic.

## Why per position, and not per record

A record-level accuracy of 50% is consistent with 100% on the units column and 0% on every column
a carry reaches. The carry arm's gain lives on the carry-fed columns, so that is where the baseline
has to sit mid-range, and a pooled number cannot show it.

## The position-to-column map, which is where an off-by-one would hide

`Y[p]` is the target for position `p` and predicts token `p+1`. In the 4-digit layout the answer
digit for column `j` (units = column 0) sits at token position `14 - j`, so

    p + 1 = 14 - j   ->   j = 13 - p

giving p=9 -> column 4 (the leading digit, which IS the top carry-out), p=13 -> column 0 (units).
`COLUMN_OF` below is built from the pack's own `col` field rather than from this paragraph, and
`main` asserts the two agree before reporting anything.

## The premise, conditioned the way the premise is actually stated

"Carrying is the only serial part" requires the model to be at CEILING where no carry reaches.
Which columns those are is a property of each RECORD, not of the stratum, so accuracy is split by
the carry-in that column actually received:

    carry-free   (column j, records where c_j = 0)   must be at ceiling, or the premise is false
    carry-fed    (column j, records where c_j = 1)   must be INTERMEDIATE, or there is no headroom

Column 0 is carry-free in every record by construction (c_0 = 0), and the chain0 stratum has no
carries anywhere -- so chain0 is the strongest form of the test: every column must be at ceiling
there, and if it is not, the premise fails for this model before any arm runs.

Usage:
    python tools/per_position_acc.py <run_dir> [--records 2000] [--device cpu] [--untrained]

`--untrained` skips the checkpoint and runs a freshly built model. Accuracy is then meaningless,
but every shape, mask and mapping is exercised -- which is how this file was tested without a card.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

#: Accuracy at or above this counts as "ceiling" for the premise check. A carry-free column is an
#: independent single-digit sum with no dependence on anything else in the record; a model that
#: cannot do that is not in the regime the round is about.
CEILING = 0.99
#: A carry-fed column outside this band cannot show a gain either way: at the top there is no
#: headroom, at the bottom the model is not partly able to do the task, which is the regime the
#: carry arm needs (review §1, third point).
BAND = (0.05, 0.95)


def column_of(pack_root: str, seq_len: int) -> dict[int, int]:
    """position p -> the answer column whose digit p predicts, read from the pack's `col` field."""
    import numpy as np
    col = np.load(os.path.join(pack_root, "col.npy"), mmap_mode="r")[:seq_len]
    out = {}
    for p in range(seq_len - 1):
        c = int(col[p + 1])              # the column of the token p predicts
        if c >= 0:
            out[p] = c
    return out


def evaluate(run_dir: str, records: int, device: str, untrained: bool) -> dict:
    import numpy as np
    import torch
    from imprinter.model import build
    from imprinter.pack import ImprintedPack
    from imprinter.spec import Spec

    if untrained:
        spec = Spec.from_json(open(os.path.join(run_dir, "spec.json")).read())
        model = build(spec)
    else:
        from imprinter import weights
        name, step = weights.selected_checkpoint(run_dir)
        ck = torch.load(os.path.join(run_dir, name), map_location="cpu", weights_only=False)
        spec = Spec.from_json(ck["spec"])
        model = build(spec)
        model.load_state_dict(ck["model"])
    # A torch.device, not a string: get_batch_records reads `device.type` to decide whether to
    # pin and move asynchronously, and a str gets as far as the first batch before failing.
    dev = torch.device(device)
    model.to(dev).eval()

    pack = ImprintedPack.for_spec(spec)
    seq_len = spec.corpus.block_size
    cmap = column_of(spec.corpus.pack, seq_len)
    # The derivation in the docstring, checked against the pack rather than trusted.
    for p, j in cmap.items():
        assert j == (seq_len - 2) - p, f"position {p} maps to column {j}, not {(seq_len-2)-p}"

    carry = np.load(os.path.join(spec.corpus.pack, "carry_in.npy"), mmap_mode="r")
    # hits[(column, carry_in)] = [correct, total]; carry_in is 0, 1, or -1 where none is defined
    acc: dict[tuple[int, int], list[int]] = {}
    seen = 0
    with torch.no_grad():
        for ix in pack.eval_batches("val", records):
            X, Y, P, C, L = pack.get_batch_records(ix, dev)
            logits, _ = model(X, Y, pos=P)
            pred = logits.argmax(-1).cpu().numpy()
            yy = Y.cpu().numpy()
            for row, rec in enumerate(ix):
                base = rec * seq_len
                for p, j in cmap.items():
                    if yy[row, p] == -1:
                        continue                       # outside scored_span
                    # The carry-in this column actually received on THIS record. The field holds
                    # it at the digit's own position, which is p+1.
                    ci = int(carry[base + p + 1])
                    k = (j, ci)
                    e = acc.setdefault(k, [0, 0])
                    e[0] += int(pred[row, p] == yy[row, p])
                    e[1] += 1
            seen += len(ix)
    meta = json.load(open(os.path.join(spec.corpus.pack, "meta.json")))
    return {"spec": spec, "acc": acc, "records": seen,
            "chain": meta["chain_len"], "n_digits": meta["n_digits"]}


def report(res: dict) -> int:
    """Print the breakdown and the premise verdict. Returns 1 if the premise does NOT hold."""
    acc, chain, n = res["acc"], res["chain"], res["n_digits"]
    print(f"    stratum chain{chain}, {res['records']} validation records")
    print(f"    {'column':>8}  {'carry-in':>9}  {'n':>8}  {'accuracy':>9}")
    for (j, ci) in sorted(acc, key=lambda k: (-k[0], k[1])):
        hit, tot = acc[(j, ci)]
        lab = "none" if ci < 0 else str(ci)
        if j == n:
            note = "  <- leading digit: IS c_n, the DEEPEST position, never carry-free"
        elif j == 0:
            note = "  <- units: carry-free in every record (c_0 = 0)"
        else:
            note = ""
        print(f"    {j:>8}  {lab:>9}  {tot:>8}  {hit / tot:>9.4f}{note}")

    # The premise, as a gate rather than a table.
    #
    # CARRY-FREE is not simply "carry_in has no value here". The leading column (j == n) has no
    # carry_in stored -- c_n is held in the `carry_out` field, because it is the leading answer
    # digit verbatim -- but that digit is the OUTPUT of the entire carry chain and so the most
    # carry-dependent position in the record. Counting it as carry-free made this gate fire on
    # a model that was merely bad at the deepest column, which is the opposite of what the
    # premise asks. It is excluded from the ceiling test and reported on its own.
    free = {k: v for k, v in acc.items() if k[1] <= 0 and k[0] != n}
    fed = {k: v for k, v in acc.items() if k[1] == 1}
    lead = {k: v for k, v in acc.items() if k[0] == n}
    bad = {k: v[0] / v[1] for k, v in free.items() if v[0] / v[1] < CEILING}
    print()
    if bad:
        print(f"    *** THE ROUND'S PREMISE DOES NOT HOLD ON chain{chain}. ***")
        print(f"    These columns received NO carry and are still below {CEILING:.2f} accuracy:")
        for (j, ci), a in sorted(bad.items()):
            print(f"        column {j} (carry-in {'none' if ci < 0 else ci}): {a:.4f}")
        print("    'Carrying is the only serial part of addition' is therefore FALSE for this")
        print("    model at this schedule: it is failing columns that no carry reaches, so")
        print("    relieving carries cannot show much and a null on the carry arm would not be")
        print("    evidence about computation. Do NOT launch this stratum. Either train longer,")
        print("    smoke the learning rate, or drop the stratum -- and say which in notes.md.")
    else:
        print(f"    premise HOLDS on chain{chain}: every carry-free column is at or above "
              f"{CEILING:.2f}.")
    if fed:
        out = {k: v[0] / v[1] for k, v in fed.items()}
        lo = [f"column {j}: {a:.4f}" for (j, _), a in sorted(out.items()) if a > BAND[1]]
        hi = [f"column {j}: {a:.4f}" for (j, _), a in sorted(out.items()) if a < BAND[0]]
        if lo:
            print(f"    NOTE carry-fed columns ABOVE {BAND[1]}: {', '.join(lo)} -- no headroom "
                  f"there, so the carry arm cannot show a gain on them.")
        if hi:
            print(f"    NOTE carry-fed columns BELOW {BAND[0]}: {', '.join(hi)} -- the model is "
                  f"not partly able to do the task, which is the regime the carry arm needs.")
        if not lo and not hi:
            print(f"    carry-fed columns are all inside the {BAND[0]}-{BAND[1]} band: there is "
                  f"headroom for the carry arm to act on.")
    if lead:
        for (j, _), v in lead.items():
            a = v[0] / v[1]
            print(f"    leading column {j} (= c_n, the deepest position): {a:.4f}. Not part of "
                  f"the ceiling test; this is the digit-count arm's target.")
    if not fed:
        print(f"    (no carry-fed columns in chain{chain} -- by construction, it has no carries. "
              f"This stratum is the premise control, not a treatment stratum.)")
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--records", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--untrained", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.run_dir):
        print(f"  no such run directory: {a.run_dir}", file=sys.stderr)
        return 2
    return report(evaluate(a.run_dir, a.records, a.device, a.untrained))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
