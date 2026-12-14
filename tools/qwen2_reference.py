"""Dump reference logits for Qwen2.5 from `transformers`, for the backbone equivalence test.

**Run this with the SYSTEM python, not the project venv:**

    python3 tools/qwen2_reference.py

`transformers` is deliberately not a dependency of this project — the round-10 design rejects it
because openvla-mini pins `transformers==4.40.1` and `tokenizers==0.19.1`, which conflict with
this environment. But "we reimplemented the architecture" is a claim that needs a trusted
reference, so the reference is computed once by a separate interpreter that happens to have
`transformers`, written to a file, and compared against in-process by the test. The project
environment never imports it.

What makes the dumped file trustworthy rather than a number we once saw: it records the
`transformers` and torch versions that produced it, the checkpoint directory, and the sha256 of
the weights file. The test asserts the weights hash matches the checkpoint it is testing against,
so a stale reference fails loudly instead of passing a changed model.

Everything is float32 and on CPU: the point is to check the architecture, not the precision, and
mixing those two questions is how a wrong implementation hides behind a plausible tolerance.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

OUT = "/mnt/ai/imprinter/cache/qwen2-ref"
#: A prismatic VLA checkpoint gets its own reference directory, so the base model's is not
#: clobbered and each test binds to the weights it actually describes.
OUT_PRISMATIC = "/mnt/ai/imprinter/cache/qwen2-ref-prismatic"
#: Fixed token ids, so the reference does not depend on a tokenizer being installed. Spread
#: across the vocabulary and past position 0 so rotary actually does something.
IDS = [[9707, 11, 358, 1079, 264, 4128, 1614, 13, 3555, 374, 697, 829, 30, 358,
        1079, 7853, 311, 3367, 498, 0, 1096, 374, 264, 1273, 315, 279, 1614,
        594, 4637, 1815, 304, 2224, 18, 17, 13]]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prismatic_reference(d: str) -> int:
    """Reference logits for a prismatic VLA's language half, built by `transformers` itself.

    The VLA ships no architecture config, so the reference is constructed the independent way:
    take `transformers`' own ``Qwen2Config`` for the base model it was fine-tuned from, override
    only what the VLA's tensors determine (vocabulary and whether the head is tied), instantiate
    `transformers`' ``Qwen2ForCausalLM``, and load the VLA's weights into it. Nothing from this
    project's implementation is involved, so agreement is real evidence rather than a tautology.

    If any tensor fails to place, this exits non-zero rather than dumping a reference built from a
    partially-loaded model -- which would certify our loader against a model nobody has.
    """
    import torch
    import transformers
    from transformers import AutoConfig, Qwen2ForCausalLM

    ckpts = sorted(glob.glob(os.path.join(d, "checkpoints", "*.pt")))
    if len(ckpts) != 1:
        print(f"{d}: expected exactly one checkpoints/*.pt, found {len(ckpts)}", file=sys.stderr)
        return 2
    blob = torch.load(ckpts[0], map_location="cpu", weights_only=True, mmap=True)
    src = blob["model"]["llm_backbone"]
    state, unmapped = {}, []
    for k, v in src.items():
        if k.startswith("llm."):
            state[k[len("llm."):]] = v          # transformers naming: model.*, lm_head.weight
        else:
            unmapped.append(k)
    if unmapped:
        print(f"{ckpts[0]}: {len(unmapped)} tensors outside 'llm.' ({unmapped[:4]})",
              file=sys.stderr)
        return 2

    emb = state["model.embed_tokens.weight"]
    tied = ("lm_head.weight" not in state
            or torch.equal(emb, state["lm_head.weight"]))
    base = os.environ.get("IMPRINTER_QWEN2_BASE", "Qwen/Qwen2.5-0.5B")
    try:
        cfg = AutoConfig.from_pretrained(base)
    except Exception:
        cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    cfg.vocab_size = int(emb.shape[0])
    cfg.tie_word_embeddings = bool(tied)
    if tied:
        state.pop("lm_head.weight", None)       # transformers ties it; a copy is 'unexpected'

    m = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
    missing, unexpected = m.load_state_dict(state, strict=False)
    missing = [k for k in missing if not (tied and k == "lm_head.weight")]
    if missing or unexpected:
        print(f"load_state_dict incomplete: missing {missing[:6]} unexpected {unexpected[:6]}",
              file=sys.stderr)
        return 2

    ids = torch.tensor(IDS, dtype=torch.long)
    with torch.no_grad():
        out = m(ids, output_hidden_states=True)
    os.makedirs(OUT_PRISMATIC, exist_ok=True)
    from safetensors.torch import save_file
    save_file({"input_ids": ids,
               "logits": out.logits.to(torch.float32).contiguous(),
               "last_hidden": out.hidden_states[-1].to(torch.float32).contiguous()},
              os.path.join(OUT_PRISMATIC, "ref.safetensors"))
    json.dump({"repo": d, "weights": ckpts[0], "weights_sha256": _sha256(ckpts[0]),
               "base_config": base, "tie_word_embeddings": bool(tied),
               "vocab_size": int(emb.shape[0]),
               "transformers": transformers.__version__, "torch": torch.__version__,
               "dtype": "float32", "n_tokens": ids.shape[1]},
              open(os.path.join(OUT_PRISMATIC, "ref.json"), "w"), indent=1)
    print(f"wrote {OUT_PRISMATIC}/ref.safetensors  logits {tuple(out.logits.shape)}")
    print(f"  tied={tied}  vocab={int(emb.shape[0])}  transformers {transformers.__version__}")
    return 0


def main() -> int:
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    repo = os.environ.get("IMPRINTER_QWEN2_DIR") or "Qwen/Qwen2.5-0.5B-Instruct"
    # A prismatic VLA run directory has no architecture config; it needs the other path.
    if os.path.isdir(repo) and glob.glob(os.path.join(repo, "checkpoints", "*.pt")):
        return prismatic_reference(repo)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cfg = AutoConfig.from_pretrained(repo)
    if getattr(cfg, "model_type", None) != "qwen2":
        print(f"{repo}: model_type {cfg.model_type!r}, expected qwen2", file=sys.stderr)
        return 2
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()

    # Locate the weights file this reference describes, so the test can bind to it.
    d = repo if os.path.isdir(repo) else None
    if d is None:
        from huggingface_hub import snapshot_download
        d = snapshot_download(repo, local_files_only=True,
                              allow_patterns=["config.json", "model.safetensors"])
    wp = os.path.join(d, "model.safetensors")

    ids = torch.tensor(IDS, dtype=torch.long)
    with torch.no_grad():
        out = m(ids, output_hidden_states=True)

    os.makedirs(OUT, exist_ok=True)
    from safetensors.torch import save_file
    save_file({"input_ids": ids,
               "logits": out.logits.to(torch.float32).contiguous(),
               "last_hidden": out.hidden_states[-1].to(torch.float32).contiguous()},
              os.path.join(OUT, "ref.safetensors"))
    json.dump({"repo": repo, "weights": wp, "weights_sha256": _sha256(wp),
               "transformers": transformers.__version__, "torch": torch.__version__,
               "dtype": "float32", "n_tokens": ids.shape[1]},
              open(os.path.join(OUT, "ref.json"), "w"), indent=1)
    print(f"wrote {OUT}/ref.safetensors  logits {tuple(out.logits.shape)}")
    print(f"  transformers {transformers.__version__}, torch {torch.__version__}")
    print(f"  weights sha256 {_sha256(wp)[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
