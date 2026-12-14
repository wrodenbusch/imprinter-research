"""Loading a prismatic VLA checkpoint's language half, with the architecture inferred.

The gate that matters is the first test: our forward pass, holding MiniVLA's language weights,
against `transformers`' own Qwen2 holding the same weights. Without it, "we loaded the VLA" is an
assertion. Round 10 cannot start until it passes, because the alternative -- base Qwen2.5's
weights under MiniVLA's vision features -- is a different model whose loss looks entirely
ordinary.

The rest guard the two traps this checkpoint actually contains: an ``lm_head`` that is present but
a materialised copy of the tied embedding, and an architecture that no config file states.
"""
from __future__ import annotations

import glob
import json
import os

import pytest

torch = pytest.importorskip("torch")

from imprinter.spec import Geometry, Spec
from tests.refs import SCHED, make_synthetic

REF_DIR = "/mnt/ai/imprinter/cache/qwen2-ref-prismatic"
CKPT_GLOB = ("/home/will/.cache/huggingface/hub/"
             "models--Stanford-ILIAD--minivla-libero90-prismatic/snapshots/*")
pytestmark = pytest.mark.qwen2


def _dir() -> str:
    hits = sorted(d for d in glob.glob(CKPT_GLOB) if os.path.isdir(d))
    if not hits:
        pytest.skip("MiniVLA prismatic checkpoint is not in the local HF cache")
    return hits[0]


def _prismatic():
    return pytest.importorskip("imprinter_extensions.qwen2.prismatic")


def _reference():
    """The dumped reference, bound by hash to the checkpoint under test.

    A stale reference that still passes is worse than none: it would certify this loader against
    a different set of weights.
    """
    import hashlib
    from safetensors.torch import load_file
    meta_p = os.path.join(REF_DIR, "ref.json")
    if not os.path.exists(meta_p):
        pytest.skip(f"no reference at {REF_DIR}; regenerate with IMPRINTER_QWEN2_DIR=<prismatic "
                    f"dir> python3 tools/qwen2_reference.py (system python, needs transformers)")
    meta = json.load(open(meta_p))
    p = _prismatic().checkpoint_path(_dir())
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == meta["weights_sha256"], (
        f"the reference describes {meta['weights_sha256'][:12]} but the checkpoint under test is "
        f"{h.hexdigest()[:12]}; regenerate tools/qwen2_reference.py")
    return meta, load_file(os.path.join(REF_DIR, "ref.safetensors"))


# --- the gate ----------------------------------------------------------------------------------

def test_fp32_logits_match_transformers_holding_the_same_vla_weights(tmp_path):
    """The equivalence gate for the VLA's language half.

    `transformers` built the reference from its own ``Qwen2ForCausalLM`` with the VLA's weights
    loaded into it, in a separate interpreter; nothing of this implementation took part. So an
    exact match is evidence that the inferred architecture and the name mapping are both right,
    rather than a tautology.
    """
    from imprinter.model import Imprint
    from imprinter_extensions.qwen2.model import Qwen2
    meta, ref = _reference()
    cfg, state = _prismatic().read(_dir())
    assert cfg["vocab_size"] == meta["vocab_size"]
    assert cfg["tie_word_embeddings"] == meta["tie_word_embeddings"]

    geom = Geometry(cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["hidden_size"])
    spec = Spec(make_synthetic(tmp_path), geom, SCHED, (), name="minivla_eq")
    m = Qwen2(spec, Imprint(spec), state, cfg, freeze_base=True).eval().to(torch.float32)
    ids = ref["input_ids"]
    with torch.no_grad():
        x = m._continuous(ids, m.embed_tokens(ids), None)
        for block in m.layers:
            x = block(x)
        x = m.norm(x)
        logits = m._logits(x)
    d_hidden = (x - ref["last_hidden"]).abs().max().item()
    d_logits = (logits - ref["logits"]).abs().max().item()
    print(f"\nprismatic equivalence: hidden {d_hidden:.4e}  logits {d_logits:.4e}")
    assert d_hidden == 0.0 and d_logits == 0.0


# --- the tie trap ------------------------------------------------------------------------------

def _mini_state(vocab=8, hidden=4, lm_head=None):
    s = {"embed_tokens.weight": torch.arange(vocab * hidden,
                                             dtype=torch.float32).reshape(vocab, hidden)}
    if lm_head is not None:
        s["lm_head.weight"] = lm_head
    return s


def test_tie_is_detected_by_value_not_by_presence():
    """The trap in this checkpoint. Prismatic materialises the tied weight, so an ``lm_head``
    tensor EXISTS while the published model ties. A presence test concludes 'untied', creates a
    second independent parameter, and a fine-tuned arm then trains the two copies apart from each
    other and from the published model."""
    pm = _prismatic()
    emb = _mini_state()["embed_tokens.weight"]

    # absent: tied, as base Qwen2.5 is
    assert pm._tied(_mini_state(), "embed_tokens.weight", "lm_head.weight") is True
    # present but equal: tied, materialised -- this is MiniVLA
    assert pm._tied(_mini_state(lm_head=emb.clone()),
                    "embed_tokens.weight", "lm_head.weight") is True
    # present and different: genuinely untied
    assert pm._tied(_mini_state(lm_head=emb.clone() + 1),
                    "embed_tokens.weight", "lm_head.weight") is False


def test_a_differently_shaped_head_is_refused_rather_than_guessed():
    from imprinter.api import ComponentError
    pm = _prismatic()
    with pytest.raises(ComponentError):
        pm._tied(_mini_state(lm_head=torch.zeros(3, 4)),
                 "embed_tokens.weight", "lm_head.weight")


def test_the_real_checkpoint_is_tied_and_its_duplicate_head_is_not_loaded():
    """291 language tensors in, 290 out: the materialised ``lm_head`` is dropped because the
    output projection IS the embedding."""
    pm = _prismatic()
    raw = pm.language_state(_dir())
    cfg, state = pm.read(_dir())
    assert cfg["tie_word_embeddings"] is True
    assert "lm_head.weight" in raw and "lm_head.weight" not in state
    assert len(state) == len(raw) - 1


# --- the inference -----------------------------------------------------------------------------

def test_architecture_is_inferred_from_tensors_and_corroborated():
    cfg = _prismatic().read(_dir())[0]
    assert (cfg["hidden_size"], cfg["num_hidden_layers"]) == (896, 24)
    assert cfg["intermediate_size"] == 4864
    assert (cfg["num_attention_heads"], cfg["num_key_value_heads"]) == (14, 2)
    # The trap from item 1: Qwen2.5 raised the rotary base, and at 10,000 every angle past the
    # first few positions is wrong while the model still produces plausible output.
    assert cfg["rope_theta"] == 1_000_000.0
    assert cfg["assumptions_corroborated"] is True


def test_the_vocabulary_is_not_resized_and_the_action_ids_live_inside_it():
    """The design doc says the tokenizer adds action tokens, which reads as a resized embedding.
    It is not: the embedding is base Qwen2.5's 151,936 rows, and the 256 action bins occupy ids
    inside that range. A loader that 'handles' a larger vocabulary would be inventing a problem,
    and a pack that assumed one would index past the end."""
    cfg = _prismatic().read(_dir())[0]
    assert cfg["vocab_size"] == 151936
    meta_p = "/mnt/ai/imprinter/packs/minivla_libero_spatial/meta.json"
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        lo, hi = meta["scored_ids"]
        assert 0 <= lo < hi <= cfg["vocab_size"], (lo, hi)
        assert int(meta["continuous_id"]) < cfg["vocab_size"]
        assert int(meta["eot"]) < cfg["vocab_size"]


def test_head_dim_that_does_not_divide_the_projections_is_refused():
    """``head_dim`` is the one architectural value no tensor's shape determines: ``q_proj`` is
    (hidden, hidden) for any factorisation. So the loader asserts the assumed split is consistent
    and refuses otherwise rather than silently applying Qwen2.5-0.5B's head count to another
    model's weights."""
    from imprinter.api import ComponentError
    pm = _prismatic()
    s = {"embed_tokens.weight": torch.zeros(32, 100),       # hidden 100: not a multiple of 64
         "layers.0.mlp.gate_proj.weight": torch.zeros(200, 100),
         "layers.0.self_attn.q_proj.weight": torch.zeros(100, 100),
         "layers.0.self_attn.k_proj.weight": torch.zeros(50, 100)}
    with pytest.raises(ComponentError):
        pm.infer(s)


def test_non_contiguous_layer_indices_are_refused():
    from imprinter.api import ComponentError
    pm = _prismatic()
    s = {"embed_tokens.weight": torch.zeros(8, 896),
         "layers.0.mlp.gate_proj.weight": torch.zeros(4864, 896),
         "layers.0.self_attn.q_proj.weight": torch.zeros(896, 896),
         "layers.0.self_attn.k_proj.weight": torch.zeros(128, 896),
         "layers.7.mlp.gate_proj.weight": torch.zeros(4864, 896)}
    with pytest.raises(ComponentError):
        pm.infer(s)


def test_tensors_disagreeing_with_the_base_config_refuse_the_assumptions():
    """Corroboration is one-directional: the base config may only supply what no tensor
    determines, and only once everything the tensors DO determine agrees with it."""
    from imprinter.api import ComponentError
    pm = _prismatic()
    s = {"embed_tokens.weight": torch.zeros(151936, 896),
         "layers.0.mlp.gate_proj.weight": torch.zeros(9999, 896),   # wrong intermediate
         "layers.0.self_attn.q_proj.weight": torch.zeros(896, 896),
         "layers.0.self_attn.k_proj.weight": torch.zeros(128, 896)}
    with pytest.raises(ComponentError):
        pm.infer(s)


# --- detection and completeness ----------------------------------------------------------------

def test_is_prismatic_discriminates_on_the_absent_architecture(tmp_path):
    """Both halves of the test matter: a ``.pt`` under ``checkpoints/`` AND a config with no
    architecture. An ordinary checkpoint directory that happens to ship a ``.pt`` is not this."""
    pm = _prismatic()
    assert pm.is_prismatic(_dir()) is True

    d = tmp_path / "ordinary"
    (d / "checkpoints").mkdir(parents=True)
    (d / "checkpoints" / "x.pt").write_bytes(b"")
    (d / "config.json").write_text(json.dumps({"hidden_size": 896, "num_hidden_layers": 24}))
    assert pm.is_prismatic(str(d)) is False

    e = tmp_path / "no-ckpt"
    e.mkdir()
    (e / "config.json").write_text(json.dumps({"run_id": "x"}))
    assert pm.is_prismatic(str(e)) is False


def test_every_language_tensor_is_placed_or_the_load_refuses(tmp_path):
    """Zero unmapped tensors, asserted rather than assumed. A silently half-loaded pretrained
    model trains and its loss merely looks poor, which makes it the most expensive failure
    available here."""
    from imprinter.api import ComponentError
    from imprinter.model import Imprint
    from imprinter_extensions.qwen2.model import Qwen2
    pm = _prismatic()
    cfg, state = pm.read(_dir())
    geom = Geometry(cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["hidden_size"])
    spec = Spec(make_synthetic(tmp_path), geom, SCHED, (), name="minivla_load")

    # a tensor with nowhere to go is a refusal, not a skip
    with pytest.raises(ComponentError):
        Qwen2(spec, Imprint(spec), dict(state, **{"llm.stray.weight": torch.zeros(1)}), cfg,
              freeze_base=True)
    # and so is a missing one
    short = {k: v for k, v in state.items() if k != "layers.3.self_attn.q_proj.bias"}
    with pytest.raises(ComponentError):
        Qwen2(spec, Imprint(spec), short, cfg, freeze_base=True)


def test_weights_routes_by_directory_shape(tmp_path):
    """``weights()`` returns a safetensors PATH for an ordinary Qwen directory and an in-memory
    STATE DICT for a prismatic one. Two shapes because a prismatic checkpoint has no safetensors
    file to point at and the HF cache is read-only, so no converted copy can be written."""
    import imprinter_extensions.qwen2 as q
    got = q.weights(_dir())
    assert isinstance(got, dict) and "embed_tokens.weight" in got

    try:
        base = q.model_dir() if not os.environ.get("IMPRINTER_QWEN2_DIR") else None
    except Exception:
        base = None
    if base and not _prismatic().is_prismatic(base):
        p = q.weights(base)
        assert isinstance(p, str) and p.endswith("model.safetensors") and os.path.exists(p)


def test_the_corpus_pins_the_weights_and_a_disagreeing_env_var_is_refused(monkeypatch, tmp_path):
    """A forgotten `IMPRINTER_QWEN2_DIR` once loaded base Qwen2.5 with a VLA's vision features
    and projector -- a mixed model that answers a different question and looks entirely normal
    (13.71 nats against 9.38 for the right weights). So the corpus pins the checkpoint, and a
    variable that disagrees is an error rather than an override: one of the two is a mistake and
    the harness cannot tell which."""
    import json as _json

    import imprinter_extensions.qwen2 as q
    from imprinter.api import ComponentError

    class _C:
        pack = str(tmp_path)
    class _S:
        corpus = _C()

    # A corpus that names no checkpoint pins nothing, so the variable still works.
    (tmp_path / "meta.json").write_text(_json.dumps({"render": "x"}))
    assert q.pinned_checkpoint(_S()) == ""
    assert q.pinned_checkpoint(None) == ""

    # A corpus naming a checkpoint absent from the cache refuses rather than falling back.
    (tmp_path / "meta.json").write_text(_json.dumps({"vision_checkpoint": "nobody/not-a-model"}))
    with pytest.raises(ComponentError) as e:
        q.pinned_checkpoint(_S())
    assert "not in the local HuggingFace cache" in str(e.value)

    # A corpus naming a real checkpoint pins it, and the pin beats an unset variable.
    repo = "Stanford-ILIAD/minivla-libero90-prismatic"
    import glob
    if not glob.glob("/home/will/.cache/huggingface/hub/models--Stanford-ILIAD--"
                     "minivla-libero90-prismatic/snapshots/*"):
        pytest.skip("MiniVLA checkpoint not in the local cache")
    (tmp_path / "meta.json").write_text(_json.dumps({"vision_checkpoint": repo}))
    pin = q.pinned_checkpoint(_S())
    assert os.path.isdir(pin)
    monkeypatch.delenv("IMPRINTER_QWEN2_DIR", raising=False)
    assert q.model_dir(_S()) == pin

    # Agreeing is fine; disagreeing is refused by name.
    monkeypatch.setenv("IMPRINTER_QWEN2_DIR", pin)
    assert q.model_dir(_S()) == pin
    monkeypatch.setenv("IMPRINTER_QWEN2_DIR", str(tmp_path))
    with pytest.raises(ComponentError) as e:
        q.model_dir(_S())
    assert "disagrees with the checkpoint" in str(e.value)
