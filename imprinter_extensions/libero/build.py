"""Build the LIBERO pack: hdf5 demonstrations in, patch vectors and action tokens out.

Run it (needs h5py, which lives in the LIBERO environment rather than imprinter's):

    /home/will/codeborn1/codebornrobot/.venv-libero/bin/python -m imprinter_extensions.libero.build \\
        --out /mnt/ai/imprinter/packs/libero_spatial

Two things this does that a naive converter would get wrong, and both were measured first.

**Splits are assigned by EPISODE.** Consecutive frames of one demonstration differ by one control
step and are nearly identical images, so a timestep-level split puts a frame's own neighbours in
train and reports memorisation as generalisation. Episodes are assigned round-robin within each
task, so all ten tasks appear in all three splits.

**Bin edges come from the TRAIN split only**, per dimension. Fitting them on everything would let
the test split's own range set its own quantisation -- a small leak, but a free one to avoid.
"""
from __future__ import annotations

import glob
import json
import os

#: Where the demonstrations live: the datasets directory of the installed libero package, which
#: ``~/.libero/config.yaml`` also names.
DEFAULT_DATA = ("/home/will/codeborn1/codebornrobot/.venv-libero/lib/python3.10/"
                "site-packages/libero/datasets/libero_spatial")


def _here():
    import imprinter_extensions.libero as m
    return m


def _bin_edges(x, bins: int):
    """Interior edges of ``bins`` equal-probability cells between the 1st and 99th percentile.

    Percentiles rather than min/max: a single outlier timestep would otherwise compress every
    real value into a handful of bins. Values outside the range clamp to the end bins, which is
    what OpenVLA's tokeniser does and is the right behaviour -- an extreme action is still an
    extreme action.
    """
    import numpy as np
    lo, hi = np.percentile(x, 1.0), np.percentile(x, 99.0)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = lo + 1e-6
    return np.linspace(lo, hi, bins + 1)[1:-1], float(lo), float(hi)


def _digitise(x, edges):
    import numpy as np
    return np.digitize(x, edges).astype(np.int32)


def _episode_splits(n_per_task: int, spec: dict):
    """Which episode indices of one task go to which split. Round-robin by index, so the
    assignment is a pure function of the index and a rebuild cannot reshuffle it."""
    want = [("train", spec["train"]), ("val", spec["val"]), ("test", spec["test"])]
    total = sum(n for _, n in want)
    if total != n_per_task:
        raise ValueError(f"the split spec covers {total} episodes a task, and the data has "
                         f"{n_per_task}")
    out, i = {}, 0
    for name, n in want:
        for _ in range(n):
            out[i] = name
            i += 1
    return out


def build_suite(data_dir: str | None = None, out: str = "", *, source: str = "") -> dict:
    """Write the pack and return its meta."""
    import h5py
    import numpy as np
    L = _here()
    data_dir = data_dir or DEFAULT_DATA
    files = sorted(glob.glob(os.path.join(data_dir, "*.hdf5")))
    if not files:
        raise FileNotFoundError(f"{data_dir}: no .hdf5 demonstration files")

    # ---- pass one: read every episode's actions and proprioception, and decide the splits.
    # Images are NOT held in memory here: 62,250 timesteps of two 128x128x3 views is 6.1 GB as
    # uint8 and the patch vectors are 12.2 GB as float16, so they are streamed in pass two
    # straight into a memory-mapped output array.
    tasks, episodes = [], []
    for fi, path in enumerate(files):
        task = os.path.basename(path)[: -len("_demo.hdf5")]
        with h5py.File(path, "r") as f:
            d = f["data"]
            keys = sorted(d.keys(), key=lambda k: int(k.split("_")[1]))
            assign = _episode_splits(len(keys), L.SPLIT_EPISODES)
            for ei, k in enumerate(keys):
                g = d[k]
                episodes.append({
                    "file": path, "task": task, "task_index": fi, "demo": k,
                    "split": assign[ei], "n": int(g["actions"].shape[0]),
                    "actions": np.asarray(g["actions"], np.float32),
                    "proprio": np.concatenate(
                        [np.asarray(g["obs"][n], np.float32) for n, _ in L.PROPRIO], 1),
                })
        tasks.append(task)
    # Records are stored train, then val, then test: the harness reads a split as a contiguous
    # range, so the order is the split.
    order = {"train": 0, "val": 1, "test": 2}
    episodes.sort(key=lambda e: (order[e["split"]], e["task_index"], e["demo"]))
    counts = {s: sum(e["n"] for e in episodes if e["split"] == s) for s in order}
    n_rec = sum(e["n"] for e in episodes)

    # ---- bin edges, from the TRAIN split only.
    tr = [e for e in episodes if e["split"] == "train"]
    A = np.concatenate([e["actions"] for e in tr])
    P = np.concatenate([e["proprio"] for e in tr])
    act_edges, act_range = [], []
    for j in range(L.N_ACTION):
        bins = L.GRIPPER_BINS if j == L.GRIPPER_DIM else L.ACTION_BINS
        e, lo, hi = _bin_edges(A[:, j], bins)
        act_edges.append(e)
        act_range.append({"dim": j, "bins": bins, "lo": lo, "hi": hi,
                          "distinct_in_train": int(len(np.unique(A[:, j])))})
    pro_edges, pro_range = [], []
    for j in range(L.N_PROPRIO):
        e, lo, hi = _bin_edges(P[:, j], L.PROPRIO_BINS)
        pro_edges.append(e)
        pro_range.append({"channel": j, "bins": L.PROPRIO_BINS, "lo": lo, "hi": hi})

    # ---- the per-record field tile. Every field is a function of the position within the record,
    # so one tile repeated is the whole array -- exactly as the DNA pack's phase is.
    n = L.RECORD_LEN
    ppv, side = L.PATCHES_PER_VIEW, L.IMG // L.PATCH
    row = np.full(n, -1, np.int8)
    col = np.full(n, -1, np.int8)
    cam = np.full(n, -1, np.int8)
    mod = np.zeros(n, np.int8)
    adim = np.full(n, -1, np.int8)
    for p in range(L.N_PATCH):
        v, within = divmod(p, ppv)
        cam[p] = v
        row[p] = within // side
        col[p] = within % side
    mod[L.N_PATCH:L.N_PATCH + L.N_PROPRIO] = 1
    mod[L.N_PATCH + L.N_PROPRIO:] = 2
    for j in range(L.N_ACTION):
        adim[L.N_PATCH + L.N_PROPRIO + j] = j

    os.makedirs(out, exist_ok=True)
    # ---- pass two: stream the images, patchify, and write tokens and vectors.
    tokens = np.empty(n_rec * n, np.int16)
    embeds = np.lib.format.open_memmap(os.path.join(out, "embeds.npy"), mode="w+",
                                       dtype=np.float16,
                                       shape=(n_rec * L.N_PATCH, L.CONTINUOUS_DIM))
    r = 0
    by_file: dict[str, list] = {}
    for e in episodes:
        by_file.setdefault(e["file"], []).append(e)
    # Group by file so each hdf5 is opened once; the episode order within a file follows the
    # global record order, which the sort above already fixed.
    pos_of = {id(e): i for i, e in enumerate(episodes)}
    for path in sorted(by_file, key=lambda p: min(pos_of[id(e)] for e in by_file[p])):
        with h5py.File(path, "r") as f:
            for e in sorted(by_file[path], key=lambda e: pos_of[id(e)]):
                g = f["data"][e["demo"]]
                imgs = [np.asarray(g["obs"][v], np.uint8) for v in L.VIEWS]
                for t in range(e["n"]):
                    o = (r + t) * n
                    tokens[o:o + L.N_PATCH] = L.CONTINUOUS_ID
                    pv = []
                    for a in imgs:
                        # (side, PATCH, side, PATCH, 3) -> (side*side, PATCH*PATCH*3), row-major
                        # in patch order, which is what row/col above assume.
                        q = a[t].reshape(side, L.PATCH, side, L.PATCH, 3)
                        pv.append(q.transpose(0, 2, 1, 3, 4).reshape(ppv, -1))
                    embeds[(r + t) * L.N_PATCH:(r + t + 1) * L.N_PATCH] = (
                        np.concatenate(pv, 0).astype(np.float16) / 255.0)
                    pr = [L.PROPRIO_LO + int(_digitise(e["proprio"][t, j], pro_edges[j]))
                          for j in range(L.N_PROPRIO)]
                    tokens[o + L.N_PATCH:o + L.N_PATCH + L.N_PROPRIO] = pr
                    ac = [L.ACTION_LO + int(_digitise(e["actions"][t, j], act_edges[j]))
                          for j in range(L.N_ACTION)]
                    tokens[o + L.N_PATCH + L.N_PROPRIO:o + n] = ac
                r += e["n"]
    embeds.flush()
    assert r == n_rec, (r, n_rec)

    tok_off = np.arange(n_rec + 1, dtype=np.int64) * n
    cont_off = np.arange(n_rec + 1, dtype=np.int64) * L.N_PATCH
    fields = {"patch_row": row, "patch_col": col, "camera": cam, "modality": mod,
              "act_dim": adim}
    for name, tile in fields.items():
        np.save(os.path.join(out, f"{name}.npy"), np.tile(tile, n_rec))
    np.save(os.path.join(out, "tokens.npy"), tokens)
    np.save(os.path.join(out, "tok_off.npy"), tok_off)
    np.save(os.path.join(out, "cont_off.npy"), cont_off)

    meta = {
        "suite": L.SUITE,
        "source": source or "LIBERO (Liu et al., 2023), libero_spatial demonstrations",
        "render": L.RENDER,
        "fields": dict(L.FIELDS),
        "tasks": tasks,
        "n_tasks": len(tasks),
        "n_episodes": len(episodes),
        "episodes_per_task_per_split": dict(L.SPLIT_EPISODES),
        "split_by": "episode, round-robin by demo index within each task",
        "n_records": n_rec,
        "n_train": counts["train"],
        "n_val": counts["val"],
        "n_test": counts["test"],
        "block_size": n,
        "record_layout": {"patches": L.N_PATCH, "proprio": L.N_PROPRIO, "action": L.N_ACTION},
        "views": list(L.VIEWS),
        "image": L.IMG,
        "patch": L.PATCH,
        "vocab_size": L.VOCAB_SIZE,
        "eot": L.EOT,
        "continuous_dim": L.CONTINUOUS_DIM,
        "continuous_id": L.CONTINUOUS_ID,
        "n_classes": 0,
        "scored_ids": list(L.SCORED_IDS),
        "action_bins": act_range,
        "proprio_bins": pro_range,
        "n_tokens": int(len(tokens)),
        "n_continuous": int(n_rec * L.N_PATCH),
        "licence": dict(L.LICENCE),
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return meta


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    m = build_suite(a.data_dir, a.out)
    print(f"{m['suite']}: {m['n_episodes']} episodes over {m['n_tasks']} tasks, "
          f"{m['n_records']:,} records of {m['block_size']} positions "
          f"({m['n_train']:,}/{m['n_val']:,}/{m['n_test']:,} train/val/test)")
    print(f"  {m['n_tokens']:,} tokens, {m['n_continuous']:,} patch vectors of "
          f"{m['continuous_dim']} -> {a.out}")
    g = next(b for b in m["action_bins"] if b["dim"] == 6)
    print(f"  action dim 6 (gripper): {g['bins']} bins, {g['distinct_in_train']} distinct values "
          f"in train")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
