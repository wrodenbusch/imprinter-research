"""Build the MiniVLA pack: LIBERO demonstrations in, DINOv2+SigLIP patch features and published
action tokens out.

**A one-task gate is not a gate.** Three configuration questions here were settled by measuring
one or a few tasks, and two of those answers were wrong. Checking whether in-distribution data
helped, a single task scored 10.1 nats -- WORSE than the 9.4 it was meant to beat -- and would
have refuted a correct diagnosis outright; three tasks gave 7.9. Separately, the patch layout was
chosen on tasks the checkpoint had never seen, where every arm sat inside the noise, and it
picked the wrong one: re-measured in-distribution, the upstream layout is 0.74 nats better with z
accuracy tripling. Measure a configuration on data the model is not lost on, and on enough tasks
that one hard task cannot carry the result.

**Runs in the VLA environment, not imprinter's.** It needs h5py, timm, torchvision, PIL and
`transformers==4.40.1` -- the pin openvla-mini requires and the reason item 1 reimplemented the
language model rather than importing it. imprinter's own venv has none of them, and the existing
`libero` extension builds its pack the same way, from outside:

    CUDA_VISIBLE_DEVICES=5 \\
    /mnt/ai/archive/projects/codeborn1/codebornrobot/.venv-libero/bin/python \\
        -m imprinter_extensions.minivla.build --out /mnt/ai/imprinter/packs/minivla_libero90

Nothing in imprinter imports this module; the harness only ever reads the pack it writes.

**The vision tower is frozen and the pack says so.** Pre-computing features bakes that into the
data, which the continuous-tokens design rejected for a round where the tower might train. Here
it never moves, so pre-computing is exactly equivalent and far cheaper -- but the assumption is
recorded in `meta.json` (`vision_frozen`, `vision_checkpoint`, `vision_sha256`) rather than left
implicit in the code. A round that wants to train the tower needs a different pack and should
build one.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

import imprinter_extensions.minivla as M

#: Where the LIBERO demonstrations actually are. The path the `libero` extension documents
#: (`/home/will/codeborn1/...`) no longer exists; the tree was archived onto /mnt/ai.
#: `libero_90`, the suite this checkpoint was TRAINED on -- `dataset_statistics.json` records
#: that one suite and nothing else. The demonstrations come from the Hub repo
#: `yifengzhu-hf/LIBERO-datasets` (apache-2.0), fetched per task so ten cost ~7 GB of the
#: suite's 62 GB. Building on `libero_spatial` instead measured 1.85 nats worse: 91 tasks against
#: 10, with ZERO overlap, so the model had never seen a single one of them.
DEFAULT_DATA = "/mnt/ai/datasets/libero90_staging/libero_90"
DEFAULT_TOKENIZER = ("/home/will/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/"
                     "snapshots/7ae557604adf67be50417f59c2c2f167def9a775")


def checkpoint_path() -> str:
    hits = glob.glob("/home/will/.cache/huggingface/hub/models--Stanford-ILIAD--"
                     "minivla-libero90-prismatic/snapshots/*/checkpoints/*.pt")
    if not hits:
        raise FileNotFoundError(f"{M.CHECKPOINT} is not in the local HuggingFace cache")
    return hits[0]


def _episode_splits(n_per_task: int, spec: dict) -> dict:
    """Which episode indices of one task go to which split: round-robin by index, so the
    assignment is a pure function of the index and a rebuild cannot reshuffle it. Same rule as
    the `libero` extension, for the same reason."""
    want = [("train", spec["train"]), ("val", spec["val"]), ("test", spec["test"])]
    if sum(n for _, n in want) != n_per_task:
        raise ValueError(f"the split spec covers {sum(n for _, n in want)} episodes a task, and "
                         f"the data has {n_per_task}")
    out, i = {}, 0
    for name, n in want:
        for _ in range(n):
            out[i], i = name, i + 1
    return out


def action_stats(path: str) -> dict:
    """`libero_90`'s published action statistics, used as published.

    Re-fitting these on our split would leak its range into the tokenisation and silently change
    what the published model means -- the normaliser is part of the checkpoint, not of our data.
    """
    d = os.path.dirname(os.path.dirname(path))     # snapshots/<rev>/checkpoints/x.pt -> snapshots/<rev>
    stats = json.load(open(os.path.join(d, "dataset_statistics.json")))["libero_90"]["action"]
    for k in ("q01", "q99", "mask"):
        if k not in stats:
            raise ValueError(f"dataset_statistics.json lacks {k}; not the published statistics")
    return stats


def standardize_libero(a):
    """The RLDS standardisation the published statistics were computed under.

    `libero_dataset_transform` in `prismatic/.../oxe/transforms.py`:

        gripper_action = invert_gripper_actions(clip(raw, 0, 1))      # i.e. 1 - clip(raw, 0, 1)

    so a raw gripper of -1 (open) becomes +1 and +1 (close) becomes 0. **This is a clip and a
    FLIP, not a rescale**, and it inverts the sense -- `(raw + 1) / 2` would put the gripper
    backwards while looking perfectly reasonable.

    Why it has to happen here at all: the raw LIBERO hdf5 gives the gripper as
    {-1, +1}, while the published `libero_90` statistics record min 0.0 and max 1.0. Since the
    gripper's normalisation mask is False, its value goes **straight into the bins**, so feeding
    the raw convention would put every gripper token in a bin the published model never uses --
    a silent disagreement with the checkpoint, in the one dimension that is binary.

    The first six dimensions pass through untouched, as the transform leaves them.
    """
    import numpy as np
    out = np.asarray(a, np.float32).copy()
    out[:, M.GRIPPER_DIM] = 1.0 - np.clip(out[:, M.GRIPPER_DIM], 0.0, 1.0)
    return out


def normalize_actions(a, stats):
    """`BOUNDS_Q99`, exactly as `prismatic/vla/datasets/rlds/utils/data_utils.py` does it.

    Masked dimensions pass through unnormalised -- for `libero_90` that is the gripper, whose
    mask is False. Expects actions already in the RLDS convention (`standardize_libero`).
    """
    import numpy as np
    q01 = np.asarray(stats["q01"], np.float32)
    q99 = np.asarray(stats["q99"], np.float32)
    mask = np.asarray(stats["mask"], bool)
    scaled = np.clip(2 * (a - q01) / (q99 - q01 + M.EPS) - 1, -1, 1)
    return np.where(mask, scaled, a)


def tokenize_actions(a, stats):
    """Normalised actions to the published action token ids.

    `np.digitize` against 256 bin edges returns [1, 256], and the id is `tokenizer_len - that`,
    so the ids run from `ACTION_LO` to `ACTION_HI - 1` inclusive and the mapping is the
    ActionTokenizer's own, not a reimplementation of its intent.
    """
    import numpy as np
    bins = np.linspace(-1, 1, M.N_BINS)
    norm = normalize_actions(standardize_libero(a), stats)
    d = np.digitize(np.clip(norm, -1, 1), bins)
    return (M.TOKENIZER_LEN - d).astype(np.int64)


def _towers(device):
    """DINOv2 and SigLIP with the checkpoint's own weights, forwarding the second-to-last block.

    `pretrained=False`: the weights come from the VLA checkpoint, so nothing is downloaded and
    nothing depends on the timm hub being reachable. A missing or unexpected tensor is a refusal
    -- a partially loaded vision tower produces features that look entirely normal.
    """
    from functools import partial
    import timm
    import torch
    sd = torch.load(checkpoint_path(), map_location="cpu", weights_only=True,
                    mmap=True)["model"]["vision_backbone"]
    out = []
    for name, prefix in ((M.DINO, "dino_featurizer."), (M.SIGLIP, "siglip_featurizer.")):
        m = timm.create_model(name, pretrained=False, num_classes=0, img_size=M.IMG)
        part = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        r = m.load_state_dict(part, strict=False)
        if r.missing_keys or r.unexpected_keys:
            raise ValueError(f"{name}: {len(r.missing_keys)} missing and "
                             f"{len(r.unexpected_keys)} unexpected tensors; the checkpoint does "
                             f"not match this architecture")
        m.forward = partial(m.get_intermediate_layers,
                            n={len(m.blocks) - M.INTERMEDIATE_FROM_END})
        out.append(m.eval().to(device))
    return out


def _preprocess(frames, device):
    """uint8 (n, 128, 128, 3) to the two towers' inputs, `resize-naive`.

    A straight bicubic resize to 224 with antialiasing, then each tower's own normalisation --
    the same two steps `timm.data.create_transform` produces, applied to a batch on the GPU
    instead of one PIL image at a time.
    """
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(M.IMG, M.IMG), mode="bicubic", align_corners=False,
                      antialias=True).clamp_(0, 1)
    def norm(mean, std):
        m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        s = torch.tensor(std, device=device).view(1, 3, 1, 1)
        return (x - m) / s
    return norm(M.DINO_MEAN, M.DINO_STD), norm(M.SIGLIP_MEAN, M.SIGLIP_STD)


def build(data_dir: str = "", out: str = "", *, tokenizer_dir: str = "", batch: int = 32,
          limit_tasks: int = 0) -> dict:
    """Write the pack and return its meta."""
    import h5py
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    data_dir = data_dir or DEFAULT_DATA
    files = sorted(glob.glob(os.path.join(data_dir, "*_demo.hdf5")))
    if limit_tasks:
        files = files[:limit_tasks]
    if not files:
        raise FileNotFoundError(f"{data_dir}: no *_demo.hdf5 demonstrations")
    ckpt = checkpoint_path()
    stats = action_stats(ckpt)

    tok = AutoTokenizer.from_pretrained(tokenizer_dir or DEFAULT_TOKENIZER)
    added = tok.add_tokens([f"<|extra_{i}|>" for i in range(M.N_BINS)])
    if added != M.N_BINS or len(tok) != M.TOKENIZER_LEN:
        raise ValueError(f"tokenizer is {len(tok)} long after adding {added} extra tokens; "
                         f"expected {M.TOKENIZER_LEN}. The action ids depend on this exactly.")

    # ---- pass one: episodes, splits, prompts. Images are NOT held: 62,250 frames of 128x128x3
    # is 3.1 GB as uint8 and the features are 69 GB as float16, so both are streamed in pass two.
    tasks, episodes = [], []
    for fi, path in enumerate(files):
        task = os.path.basename(path)[: -len("_demo.hdf5")]
        instruction = task.replace("_", " ")
        ids = tok(M.prompt_text(instruction), return_tensors=None)["input_ids"]
        with h5py.File(path, "r") as f:
            d = f["data"]
            keys = sorted(d.keys(), key=lambda k: int(k.split("_")[1]))
            assign = _episode_splits(len(keys), M.SPLIT_EPISODES)
            for ei, k in enumerate(keys):
                episodes.append({"file": path, "task": task, "task_index": fi, "demo": k,
                                 "split": assign[ei], "n": int(d[k]["actions"].shape[0]),
                                 "prompt": ids,
                                 "actions": np.asarray(d[k]["actions"], np.float32)})
        tasks.append(task)
    # Records are stored train, then val, then test: the harness reads a split as a contiguous
    # range, so the order IS the split.
    order = {"train": 0, "val": 1, "test": 2}
    episodes.sort(key=lambda e: (order[e["split"]], e["task_index"], e["demo"]))
    counts = {s: sum(e["n"] for e in episodes if e["split"] == s) for s in order}
    n_rec = sum(e["n"] for e in episodes)
    # Variable-length records: the prompt differs per task. tok_off carries the offsets and
    # block_size is the longest, which is what the harness pads to.
    lens = {e["task"]: M.N_PATCH + len(e["prompt"]) + M.N_ACTION for e in episodes}
    block = max(lens.values())

    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino, siglip = _towers(device)

    embeds = np.lib.format.open_memmap(os.path.join(out, "embeds.npy"), mode="w+",
                                       dtype=np.float16,
                                       shape=(n_rec * M.N_PATCH, M.CONTINUOUS_DIM))
    tokens = np.empty(sum(lens[e["task"]] for e in episodes for _ in range(e["n"])), np.int64)
    tok_off = np.zeros(n_rec + 1, np.int64)
    rows = {k: np.empty(len(tokens), np.int16) for k in ("patch_row", "patch_col", "modality",
                                                         "act_dim")}

    # ---- pass two: stream frames through the towers, straight into the memory-mapped output.
    by_file: dict[str, list] = {}
    for e in episodes:
        by_file.setdefault(e["file"], []).append(e)
    pos_of = {id(e): i for i, e in enumerate(episodes)}
    r, w = 0, 0
    for path in sorted(by_file, key=lambda p: min(pos_of[id(e)] for e in by_file[p])):
        with h5py.File(path, "r") as f:
            for e in sorted(by_file[path], key=lambda e: pos_of[id(e)]):
                g = f["data"][e["demo"]]
                # VERTICALLY FLIPPED, per frame. The demonstrations record
                # `macros_image_convention: opengl` in their own attributes, so the stored rows
                # run bottom-to-top relative to what the towers were trained on. Measured on
                # three in-distribution tasks at the upstream layout: 7.163 nats flipped against
                # 10.434 unflipped, with gripper accuracy 0.96 against 0.34 -- the single largest
                # effect found in this corpus. `frames[:, ::-1]` flips each image's rows; never
                # `np.flipud` on the stacked array, which reverses TIME instead.
                frames = np.ascontiguousarray(
                    np.asarray(g["obs"][M.VIEWS[0]], np.uint8)[:, ::-1])
                acts = tokenize_actions(e["actions"], stats)
                for lo in range(0, e["n"], batch):
                    hi = min(lo + batch, e["n"])
                    a, b = _preprocess(frames[lo:hi], device)
                    with torch.no_grad():
                        fd, fs = dino(a), siglip(b)
                        fd = fd[0] if isinstance(fd, tuple) else fd
                        fs = fs[0] if isinstance(fs, tuple) else fs
                        fused = torch.cat([fd, fs], dim=-1).to(torch.float16).cpu().numpy()
                    if fused.shape[1:] != (M.N_PATCH, M.CONTINUOUS_DIM):
                        raise ValueError(f"features are {fused.shape[1:]}, expected "
                                         f"{(M.N_PATCH, M.CONTINUOUS_DIM)}")
                    base = (r + lo) * M.N_PATCH
                    embeds[base:base + (hi - lo) * M.N_PATCH] = fused.reshape(-1, M.CONTINUOUS_DIM)
                for t in range(e["n"]):
                    p = e["prompt"]
                    n = M.N_PATCH + len(p) + M.N_ACTION
                    tok_off[r + t] = w
                    # The patch block sits AFTER THE FIRST PROMPT TOKEN, as
                    # `prismatic.py:389-395` builds it -- not before the whole prompt. Written by
                    # segments rather than offset arithmetic, because the arithmetic is what made
                    # the previous layout hard to check.
                    #
                    # Why it matters: with the patches first, every prompt token sits 256
                    # positions later than the model was trained to see it, and Qwen2.5's rotary
                    # base is 1,000,000, so those positions are not interchangeable. Measured on
                    # three in-distribution tasks: 7.904 nats patches-first against 7.163
                    # patches-after-first, with z accuracy tripling (0.11 -> 0.33) and the
                    # rotation bin errors collapsing. An earlier comparison preferred
                    # patches-first; it was run on tasks this checkpoint had never seen, where
                    # every arm sat inside the noise, and it is withdrawn.
                    seg_tok, seg_md, seg_ad, seg_pr, seg_pc = [], [], [], [], []

                    def _emit(ids, modality, act_dim=None, patch=False):
                        k = len(ids)
                        seg_tok.append(np.asarray(ids, np.int64))
                        seg_md.append(np.full(k, modality, np.int16))
                        seg_ad.append(np.arange(k, dtype=np.int16) if act_dim == "range"
                                      else np.full(k, -1, np.int16))
                        if patch:
                            idx = np.arange(k)
                            seg_pr.append((idx // M.GRID).astype(np.int16))
                            seg_pc.append((idx % M.GRID).astype(np.int16))
                        else:
                            seg_pr.append(np.full(k, -1, np.int16))
                            seg_pc.append(np.full(k, -1, np.int16))

                    _emit(p[:1], 1)                                   # the first prompt token
                    _emit([M.CONTINUOUS_ID] * M.N_PATCH, 0, patch=True)
                    _emit(p[1:], 1)                                   # the rest of the prompt
                    _emit(acts[t], 2, act_dim="range")
                    tokens[w:w + n] = np.concatenate(seg_tok)
                    rows["modality"][w:w + n] = np.concatenate(seg_md)
                    rows["act_dim"][w:w + n] = np.concatenate(seg_ad)
                    rows["patch_row"][w:w + n] = np.concatenate(seg_pr)
                    rows["patch_col"][w:w + n] = np.concatenate(seg_pc)
                    w += n
                r += e["n"]
    embeds.flush()
    tok_off[n_rec] = w
    if r != n_rec or w != len(tokens):
        raise AssertionError(f"wrote {r}/{n_rec} records and {w}/{len(tokens)} tokens")

    np.save(os.path.join(out, "tokens.npy"), tokens)
    np.save(os.path.join(out, "tok_off.npy"), tok_off)
    np.save(os.path.join(out, "cont_off.npy"),
            np.arange(n_rec + 1, dtype=np.int64) * M.N_PATCH)
    for name, arr in rows.items():
        np.save(os.path.join(out, f"{name}.npy"), arr)

    h = hashlib.sha256()
    with open(ckpt, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    meta = {
        "suite": M.SUITE, "render": M.RENDER, "fields": dict(M.FIELDS),
        # Choices baked into the tokens, recorded so a reader can tell which pack they have
        # without re-deriving it. Both cost a full rebuild to change, and both were WRONG in the
        # first build: the system prompt was a generic "You are a helpful assistant." (0.185
        # nats) and the patch block sat before the whole prompt (0.74 nats, z accuracy a third
        # of what it should be).
        "system_prompt": M.SYSTEM_PROMPT,
        "patch_layout": "after_first_prompt_token",
        "image_flip": "vertical, per frame (demos record macros_image_convention: opengl)",
        "source": f"LIBERO {M.SUITE} demonstrations (yifengzhu-hf/LIBERO-datasets); "
                  f"features from {M.CHECKPOINT}",
        # The assumption, recorded in the data rather than left in the code.
        "vision_frozen": True,
        "vision_checkpoint": M.CHECKPOINT,
        "vision_sha256": h.hexdigest(),
        "vision_towers": {"dino": M.DINO, "siglip": M.SIGLIP},
        "vision_layer": f"second-to-last block (get_intermediate_layers n=len(blocks)-"
                        f"{M.INTERMEDIATE_FROM_END})",
        "vision_features": "fused pre-projector; the projector is NOT applied and stays trainable",
        "image_resize": f"{M.RESIZE}, 128 -> {M.IMG}, {M.INTERPOLATION}, antialias",
        "action_normalization": M.NORMALIZATION,
        "action_normalization_mask": list(stats["mask"]),
        "action_q01": list(stats["q01"]), "action_q99": list(stats["q99"]),
        "action_stats_source": f"{M.CHECKPOINT} dataset_statistics.json, libero_90, as published",
        "base_llm": M.BASE_LLM,
        "tasks": tasks, "n_tasks": len(tasks), "n_episodes": len(episodes),
        "episodes_per_task_per_split": dict(M.SPLIT_EPISODES),
        "split_by": "episode, round-robin by demo index within each task",
        "n_records": n_rec, "n_train": counts["train"], "n_val": counts["val"],
        "n_test": counts["test"], "n_tokens": int(len(tokens)),
        "block_size": int(block),
        "record_layout": {"patches": M.N_PATCH, "prompt": "variable", "action": M.N_ACTION},
        "prompt_lengths": {k: int(v - M.N_PATCH - M.N_ACTION) for k, v in lens.items()},
        "views": list(M.VIEWS), "image": M.IMG, "patch": M.PATCH,
        "vocab_size": M.VOCAB_SIZE, "eot": M.EOT,
        "continuous_dim": M.CONTINUOUS_DIM, "continuous_id": M.CONTINUOUS_ID,
        "n_continuous": int(n_rec * M.N_PATCH),
        "scored_ids": list(M.SCORED_IDS), "n_classes": 0,
        "tokenizer_len": M.TOKENIZER_LEN,
        "licence": dict(M.LICENCE),
    }
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit-tasks", type=int, default=0,
                    help="build from the first N tasks only, to validate the pipeline cheaply")
    a = ap.parse_args()
    m = build(a.data_dir, a.out, tokenizer_dir=a.tokenizer_dir, batch=a.batch,
              limit_tasks=a.limit_tasks)
    print(json.dumps({k: m[k] for k in ("n_records", "n_train", "n_val", "n_test", "n_continuous",
                                        "block_size", "continuous_dim", "scored_ids")}, indent=1))
