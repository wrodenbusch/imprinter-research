"""Build the chorale pack from ``Jsb16thSeparated.npz``: tokens, tok_off and the three
positional fields, in the layout ``imprinter.formats.fields`` reads.

The serialisation is step-major over four voices, so token ``4t + v`` is voice ``v`` at step
``t`` (voices in score order: soprano, alto, tenor, bass). A resting voice becomes the single
``rest`` symbol. The vocabulary is built from the pitches that occur, in ascending order, with
``rest`` after them and ``<pad>`` last, so an unseen pitch at build time is impossible and the
ids are stable for a given source file.

Determinism: the vocabulary and the piece order come from the source file alone (the npz's own
split arrays, in their stored order), so two builds of the same bytes give byte-identical
arrays, which is what the cache key and ``imprint reproduce`` rely on.
"""
from __future__ import annotations

import json
import os
from typing import Any

#: Sixteenth-note steps per 4/4 bar, for the beat-in-bar field.
STEPS_PER_BAR = 16
VOICES = 4


def _pieces(npz: Any) -> dict:
    """The three splits in the npz's own order, each a list of (steps, 4) float arrays."""
    import numpy as np
    out = {}
    for key, name in (("train", "train"), ("valid", "val"), ("test", "test")):
        if key not in npz:
            raise ValueError(f"the source npz has no {key!r} split; found {sorted(npz.keys())}")
        out[name] = [np.asarray(p, np.float32) for p in npz[key]]
    for name, ps in out.items():
        for i, p in enumerate(ps):
            if p.ndim != 2 or p.shape[1] != VOICES:
                raise ValueError(f"{name}[{i}]: expected (steps, {VOICES}), got {p.shape}")
    return out


def build_pack(source_root: str, out: str, *, source: str = "") -> dict:
    """Write the pack into ``out`` and return its meta. ``source_root`` holds
    ``Jsb16thSeparated.npz``."""
    import numpy as np
    path = os.path.join(source_root, "Jsb16thSeparated.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path}: the chorale source file is missing")
    with np.load(path, allow_pickle=True, encoding="latin1") as npz:
        splits = _pieces(npz)
    order = [(name, p) for name in ("train", "val", "test") for p in splits[name]]
    pitches = np.unique(np.concatenate([p[np.isfinite(p)].ravel() for _, p in order]))
    if (pitches != np.round(pitches)).any():
        raise ValueError("non-integer pitches in the source")
    stoi = {str(int(v)): i for i, v in enumerate(pitches)}
    rest = len(stoi)
    stoi["rest"] = rest
    pad = rest + 1
    stoi["<pad>"] = pad
    toks, voice, step, beat, offs = [], [], [], [], [0]
    for _, p in order:
        t_steps = p.shape[0]
        flat = p.reshape(-1)                                   # step-major, voice within step
        ids = np.where(np.isfinite(flat),
                       np.searchsorted(pitches, np.nan_to_num(flat, nan=pitches[0])), rest)
        toks.append(ids.astype(np.int16))
        idx = np.arange(t_steps * VOICES, dtype=np.int64)
        voice.append((idx % VOICES).astype(np.int16))
        s = (idx // VOICES).astype(np.int32)
        step.append(s)
        beat.append((s % STEPS_PER_BAR).astype(np.int16))
        offs.append(offs[-1] + t_steps * VOICES)
    meta = {"source": source or SOURCE_NOTE, "render": "voice-steps", "steps_per_bar": STEPS_PER_BAR,
            "voices": VOICES, "n_records": len(order),
            "n_train": len(splits["train"]), "n_val": len(splits["val"]),
            "n_test": len(splits["test"]),
            "block_size": int(max(np.diff(offs))), "vocab_size": pad + 1,
            "stoi": list(stoi), "rest": rest, "eot": pad,
            "n_tokens": int(offs[-1]), "pitch_min": int(pitches[0]), "pitch_max": int(pitches[-1])}
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "tokens.npy"), np.concatenate(toks))
    np.save(os.path.join(out, "tok_off.npy"), np.asarray(offs, np.int64))
    np.save(os.path.join(out, "voice.npy"), np.concatenate(voice))
    np.save(os.path.join(out, "step.npy"), np.concatenate(step))
    np.save(os.path.join(out, "beat.npy"), np.concatenate(beat))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


SOURCE_NOTE = ("github.com/czhuang/JSB-Chorales-dataset Jsb16thSeparated.npz "
               "(Boulanger-Lewandowski split; encoding terms UNVERIFIED, not redistributed)")
