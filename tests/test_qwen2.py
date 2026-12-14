"""The Qwen2.5 backbone: equivalent to the published model, and exactly inert when the imprint is.

Two gates, and the second is the one that matters.

**Equivalence** compares our forward pass against logits dumped from `transformers` by
``tools/qwen2_reference.py`` (run under the system python -- `transformers` is deliberately not a
dependency here; see the package docstring). Everything is float32 on CPU, because the question
is whether the architecture is right, and mixing that with a precision question is how a wrong
implementation hides behind a plausible tolerance.

**A zero arm must be bit-identical**, asserted with ``torch.equal`` rather than ``allclose``.
This is not pedantry: on the other pretrained backbone here a *zero-scale* arm once scored
0.062 nats BETTER than its baseline, because the position angles were being formed under bf16
autocast, and the only reason anyone noticed is that a zero arm is supposed to be exactly zero.
A tolerance would have hidden it.
"""
from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from imprinter.model import Imprint
from imprinter.spec import (Coordinate, EmbedAllocation, ExtractorRef, Geometry, InferenceMode,
                            InferenceRule, Kind, Provenance, RotaryAllocation, Site, Spec)
from tests.refs import SCHED, make_synthetic

REF_DIR = "/mnt/ai/imprinter/cache/qwen2-ref"
pytestmark = pytest.mark.qwen2


def _qwen():
    return pytest.importorskip("imprinter_extensions.qwen2")


def _cfg():
    q = _qwen()
    try:
        d = q.model_dir()
    except Exception as e:                                     # weights absent on this machine
        pytest.skip(f"Qwen2.5 checkpoint unavailable: {e}")
    return q, d, q.config(d)


def _reference():
    """The dumped reference, bound to the checkpoint it describes.

    A reference whose weights hash no longer matches is stale, and a stale reference that still
    passes is worse than none: it would certify an implementation against a different model.
    """
    import hashlib
    from safetensors.torch import load_file
    meta_p = os.path.join(REF_DIR, "ref.json")
    if not os.path.exists(meta_p):
        pytest.skip(f"no reference at {REF_DIR}; regenerate with "
                    f"`python3 tools/qwen2_reference.py` (system python, needs transformers)")
    meta = json.load(open(meta_p))
    q, d, _ = _cfg()
    wp = q.weights_path(d)
    h = hashlib.sha256()
    with open(wp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == meta["weights_sha256"], (
        f"the reference describes weights {meta['weights_sha256'][:12]} but the checkpoint under "
        f"test is {h.hexdigest()[:12]}; regenerate tools/qwen2_reference.py")
    return meta, load_file(os.path.join(REF_DIR, "ref.safetensors"))


def _corpus(tmp_path):
    """One synthetic corpus per test: ``make_synthetic`` refuses to rebuild into a directory it
    already wrote, and these tests need a baseline and an arm over the same corpus."""
    return make_synthetic(tmp_path)


def _spec(tmp_path, *coords, cfg=None, corpus=None):
    """A spec whose geometry matches the checkpoint. The corpus is synthetic and unused by the
    equivalence tests -- the backbone reads its vocabulary from the checkpoint config, not the
    pack -- but a Spec needs one."""
    cfg = cfg or _cfg()[2]
    geom = Geometry(cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["hidden_size"])
    return Spec(corpus if corpus is not None else _corpus(tmp_path), geom, SCHED,
                tuple(coords), name="qwen2_test")


def _model(spec, *, freeze_base=True):
    q, d, cfg = _cfg()
    from imprinter_extensions.qwen2.model import Qwen2
    return Qwen2(spec, Imprint(spec), q.weights_path(d), cfg, freeze_base=freeze_base).eval()


# --- gate 1: the architecture ------------------------------------------------------------------

def test_fp32_logits_match_transformers(tmp_path):
    """Our forward pass against `transformers`', float32, no coordinate. This is the whole
    'did I transcribe the architecture correctly' question in one number."""
    meta, ref = _reference()
    m = _model(_spec(tmp_path))
    ids = ref["input_ids"].to(torch.long)
    with torch.no_grad():
        logits, loss = m(ids, targets=None)
        full, _ = m(ids, targets=torch.full_like(ids, -1))
    assert loss is None
    d_log = (full.to(torch.float32) - ref["logits"]).abs().max().item()
    # It is currently EXACTLY 0.0 even across torch builds (2.11 produced the reference, 2.14
    # runs this), but the threshold stays loose because bit-equality across builds and hardware
    # is not something this test can promise. 1e-3 still has teeth: each transcription trap was
    # introduced deliberately and measured, against logits whose scale is ~20 --
    #
    #     correct                                0.0000e+00
    #     rotary base 10,000 instead of 1e6      5.8320e+00
    #     q/k/v biases zeroed                    2.5196e+01
    #     GQA repeat instead of repeat_interleave 2.2039e+01
    #
    # so a wrong architecture misses by four orders of magnitude, not by a tolerance.
    print(f"\n  max |logit diff| vs transformers {meta['transformers']} "
          f"(torch {meta['torch']} vs {torch.__version__}): {d_log:.3e}")
    assert d_log < 1e-3, f"max logit difference {d_log:.3e}"
    # The last position's logits are also what the no-targets path returns -- to float32
    # rounding, not bit-for-bit: the shortcut is a (1, E) x (E, V) matmul where the full path is
    # (T, E) x (E, V), and a different shape reduces in a different order. That is torch's
    # business rather than the architecture's, so the tolerance is deliberate here and nowhere
    # else in this file.
    assert torch.allclose(logits[:, 0], full[:, -1], atol=1e-4, rtol=0)


def test_the_pieces_that_llama_derived_code_gets_wrong(tmp_path):
    """Each of these is a transcription trap, and each would still train if wrong."""
    q, d, cfg = _cfg()
    m = _model(_spec(tmp_path))
    a = m.layers[0].self_attn
    assert a.q_proj.bias is not None and a.k_proj.bias is not None and a.v_proj.bias is not None
    assert a.o_proj.bias is None                      # q/k/v have biases, o_proj does not
    assert m.layers[0].mlp.gate_proj.bias is None
    assert (a.n_head, a.n_kv_head) == (cfg["num_attention_heads"], cfg["num_key_value_heads"])
    assert a.reps == cfg["num_attention_heads"] // cfg["num_key_value_heads"] > 1   # GQA is real
    assert a.base == 1_000_000.0, "Qwen2.5 raised the rotary base; 10,000 is the Llama value"
    assert m.tie and not hasattr(m, "lm_head"), "the checkpoint ships no lm_head: tied"
    assert isinstance(m.norm, type(m.layers[0].input_layernorm))                    # RMSNorm


# --- gate 2: a zero arm is exactly zero -------------------------------------------------------

def _zero_embed():
    return Coordinate("depth", ExtractorRef("depth"), Kind.METRIC, Site.EMBED,
                      EmbedAllocation(bins=8, lo=0.0, hi=8.0), Provenance.DERIVED,
                      InferenceRule(InferenceMode.FROM_SOURCE), range=7)


def _rot(planes: int = 2, **kw):
    return Coordinate("depth", ExtractorRef("depth"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes=planes, presence=False, **kw), Provenance.DERIVED,
                      InferenceRule(InferenceMode.FROM_SOURCE), range=7)


def test_a_zero_init_embed_arm_is_bit_identical(tmp_path):
    """EMBED's table is zero at step 0, so the arm must be the pretrained model exactly."""
    ids = torch.tensor([[9707, 11, 358, 1079, 264, 4128, 1614, 13]], dtype=torch.long)
    c = _corpus(tmp_path)
    base = _model(_spec(tmp_path, corpus=c))
    arm = _model(_spec(tmp_path, _zero_embed(), corpus=c))
    pos = {"depth": torch.arange(ids.shape[1])[None].to(torch.long)}
    with torch.no_grad():
        a, _ = base(ids, targets=None)
        b, _ = arm(ids, targets=None, pos=pos)
    assert not arm.imprint.embed.tables["depth"].any()
    assert torch.equal(a, b), f"max diff {(a - b).abs().max().item():.3e} -- must be exactly 0"


def test_an_all_absent_rotary_arm_is_bit_identical(tmp_path):
    """A rotary coordinate contributes angle 0 wherever its value is ABSENT, so an arm whose
    every position is absent must leave the pretrained forward untouched -- cos exactly 1 and sin
    exactly 0 through `apply_rotary`.

    This is the sharper version of the zero test for this backbone, because here a rotary
    coordinate SHARES position's planes (every channel of every head is already in use), so the
    identity case is the only thing standing between the coordinate and the pretrained model's
    own position signal.
    """
    from imprinter.spec import ABSENT
    ids = torch.tensor([[9707, 11, 358, 1079, 264, 4128, 1614, 13]], dtype=torch.long)
    c = _corpus(tmp_path)
    base = _model(_spec(tmp_path, corpus=c))
    arm = _model(_spec(tmp_path, _rot(spectrum="ladder", learned=True), corpus=c))
    pos = {"depth": torch.full((1, ids.shape[1]), ABSENT, dtype=torch.long)}
    with torch.no_grad():
        a, _ = base(ids, targets=None)
        b, _ = arm(ids, targets=None, pos=pos)
    assert torch.equal(a, b), f"max diff {(a - b).abs().max().item():.3e} -- must be exactly 0"


def test_a_present_rotary_arm_does_change_the_output(tmp_path):
    """The companion to the two tests above: inertness must come from the coordinate being zero,
    not from the hook being unwired. A test suite that only checks the zero cases passes just as
    well when `rotate` is never called."""
    ids = torch.tensor([[9707, 11, 358, 1079, 264, 4128, 1614, 13]], dtype=torch.long)
    c = _corpus(tmp_path)
    base = _model(_spec(tmp_path, corpus=c))
    arm = _model(_spec(tmp_path, _rot(spectrum="ladder", learned=True), corpus=c))
    pos = {"depth": torch.arange(ids.shape[1])[None].to(torch.long)}
    with torch.no_grad():
        a, _ = base(ids, targets=None)
        b, _ = arm(ids, targets=None, pos=pos)
    assert not torch.equal(a, b), "the rotate hook is not reaching attention"


# --- precision, characterised rather than inherited -------------------------------------------

def test_position_angles_are_formed_in_float32_under_autocast(tmp_path):
    """The trap that justifies the bit-identical gate, tested directly.

    Under bf16 autocast an index of 500 has an absolute precision of about 2, so angles formed
    there are wrong by a large fraction of a radian on a model whose attention was pretrained on
    exact ones. Qwen2.5's base of 1,000,000 widens the dynamic range that must survive, so this
    matters more here than on the base-10,000 backbone where it was first measured.
    """
    from imprinter_extensions.qwen2.model import position_angles
    _, _, cfg = _cfg()
    hd = cfg["hidden_size"] // cfg["num_attention_heads"]
    want = position_angles(600, hd, float(cfg["rope_theta"]), torch.device("cpu"), torch.float32)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        got = position_angles(600, hd, float(cfg["rope_theta"]), torch.device("cpu"),
                              torch.float32)
    for w, g in zip(want, got):
        assert torch.equal(w, g), "the angles moved under autocast: the float32 guard is not holding"


def test_bf16_divergence_is_reported(tmp_path):
    """Not a correctness gate -- a recorded figure, so the round knows what precision costs it
    before it reads an effect of a few millinats."""
    meta, ref = _reference()
    ids = ref["input_ids"].to(torch.long)
    m = _model(_spec(tmp_path))
    with torch.no_grad():
        fp32, _ = m(ids, targets=torch.full_like(ids, -1))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            bf16, _ = m(ids, targets=torch.full_like(ids, -1))
    d = (fp32.to(torch.float32) - bf16.to(torch.float32)).abs().max().item()
    print(f"\n  max |logit diff| fp32 vs bf16 autocast: {d:.3e} "
          f"(vs {(fp32.to(torch.float32) - ref['logits']).abs().max().item():.3e} against the reference)")
    assert d < 1.0, "bf16 divergence this large suggests something other than rounding"


# --- refusals ---------------------------------------------------------------------------------

def test_per_position_vectors_without_a_named_checkpoint_are_refused(tmp_path):
    """The projector and the features it consumes must come from the same model, and a mismatch
    between them is undetectable in the loss -- so a corpus carrying vectors whose pack does not
    record which checkpoint produced them is refused, not pushed through a random head. A
    randomly initialised projector in front of a frozen language model is not the pretrained
    model, and the frozen arm is where round 10's smallest effects live."""
    from imprinter.api import ComponentError
    spec = _spec(tmp_path)
    corpus = dataclasses.replace(spec.corpus, continuous_dim=2176, continuous_id=5)
    with pytest.raises(ComponentError, match="vision_checkpoint"):
        _model(dataclasses.replace(spec, corpus=corpus))


def test_a_geometry_that_does_not_match_the_checkpoint_is_refused(tmp_path):
    from imprinter.api import ComponentError
    q, _, cfg = _cfg()
    spec = _spec(tmp_path)
    wrong = dataclasses.replace(spec, geometry=Geometry(12, cfg["num_attention_heads"],
                                                        cfg["hidden_size"]))
    with pytest.raises(ComponentError, match="cannot be reshaped"):
        q._check_geometry(wrong, cfg)
    too_many = dataclasses.replace(spec, coordinates=(_rot(spectrum="ladder", learned=True,
                                                           planes=64),))
    with pytest.raises(ComponentError, match="rotary planes requested"):
        q._check_geometry(too_many, cfg)


def test_rotary_planes_are_shared_with_position_and_say_so(tmp_path):
    """Not a behaviour test -- a documentation gate. This backbone's rotary budget means
    something different from ProGen2's, and a round that assumes the ProGen2 reading would
    misreport what its coordinate did."""
    from imprinter_extensions.qwen2 import model as mod
    q, _, cfg = _cfg()
    assert mod.ROTARY_SHARES_POSITION_PLANES is True
    hd = cfg["hidden_size"] // cfg["num_attention_heads"]
    assert q.planes_available(cfg) == hd // 2       # all of them, because position uses all of them


def test_frozen_trains_only_the_imprint_and_tuned_trains_everything(tmp_path):
    spec = _spec(tmp_path, _zero_embed())
    frozen, tuned = _model(spec, freeze_base=True), _model(spec, freeze_base=False)
    ftr, ftot = frozen.trainable()
    ttr, ttot = tuned.trainable()
    assert ftot == ttot
    assert ftr == sum(p.numel() for p in frozen.imprint.parameters())
    assert ttr == ttot and ftr < ftot
    # The optimizer must see the imprint in the frozen arm -- that is the arm's whole point.
    opt = frozen.configure_optimizers(0.1, 1e-4, (0.9, 0.95), "cpu")
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == ftr


# --- LoRA: the fine-tuned regime as it fits on this hardware -----------------------------------

def _lora(spec, **args):
    """A LoRA model over the same spec, with ``backbone_args`` as the spec would carry them."""
    import dataclasses
    q, d, cfg = _cfg()
    from imprinter_extensions.qwen2.model import Qwen2
    s = dataclasses.replace(spec, backbone_args=args) if args else spec
    return Qwen2(s, Imprint(s), q.weights_path(d), cfg, freeze_base=False, lora=True).eval()


def test_a_lora_arm_is_bit_identical_before_training(tmp_path):
    """LoRA's B matrix is zero at init, so the adapter contributes exactly nothing and the arm
    must BE the frozen model -- torch.equal, not allclose.

    This is the gate, not a nicety. An arm whose contribution should be zero once scored 0.062
    nats BETTER than its baseline here because bf16 was corrupting position angles, and the only
    reason anyone noticed is that zero is supposed to be exactly zero.
    """
    ids = torch.tensor([[9707, 11, 358, 1079, 264, 4128, 1614, 13]], dtype=torch.long)
    c = _corpus(tmp_path)
    spec = _spec(tmp_path, corpus=c)
    frozen, lora = _model(spec), _lora(spec)
    with torch.no_grad():
        a, _ = frozen(ids, targets=None)
        b, _ = lora(ids, targets=None)
    assert not lora.layers[0].self_attn.q_proj.b.weight.any(), "B must be zero-initialised"
    assert torch.equal(a, b), f"max diff {(a - b).abs().max().item():.3e} -- must be exactly 0"


def test_lora_trains_only_the_adapters_and_the_imprint(tmp_path):
    """The pretrained weights stay frozen, including a target's own weight and bias while its
    adapter trains. A LoRA arm that trained the base would be the full fine-tune that does not
    fit in 16 GB."""
    spec = _spec(tmp_path)
    lora = _lora(spec, rank=8)
    tr = {n for n, p in lora.named_parameters() if p.requires_grad}
    assert tr, "nothing trains"
    stray = sorted(n for n in tr
                   if not (n.endswith((".a.weight", ".b.weight")) or n.startswith("imprint.")))
    assert not stray, f"unexpected trainable parameters: {stray}"
    assert lora.layers[0].self_attn.q_proj.base.weight.requires_grad is False
    assert lora.layers[0].self_attn.q_proj.base.bias.requires_grad is False
    # Only the declared targets are adapted.
    assert hasattr(lora.layers[0].self_attn.q_proj, "a")
    assert not hasattr(lora.layers[0].self_attn.k_proj, "a")


def test_lora_rank_and_targets_are_part_of_the_arm_id(tmp_path):
    """What was trained has to be recorded, or two different models share one id. The default is
    hashed as absent, so no existing arm moves."""
    import dataclasses
    spec = _spec(tmp_path)
    base = dataclasses.replace(spec, backbone="imprinter_extensions.qwen2:qwen2_lora")
    r8 = dataclasses.replace(base, backbone_args={"rank": 8})
    r16 = dataclasses.replace(base, backbone_args={"rank": 16})
    qv = dataclasses.replace(base, backbone_args={"rank": 8, "targets": ["q_proj", "v_proj"]})
    assert r8.arm_id() != r16.arm_id(), "rank must change the arm id"
    assert r8.arm_id() != qv.arm_id(), "naming targets explicitly is a different record"
    assert base.arm_id() == dataclasses.replace(base, backbone_args={}).arm_id(), \
        "an empty backbone_args must hash as absent, or existing arm ids move"


def test_lora_refuses_a_rank_or_target_it_cannot_honour(tmp_path):
    """A silently ignored argument would train something other than what the arm records."""
    from imprinter.api import ComponentError
    spec = _spec(tmp_path)
    for bad in ({"rank": 0}, {"targets": ["mlp"]}, {"targets": []}):
        with pytest.raises(ComponentError) as e:
            _lora(spec, **bad)
        assert e.value.code == "COMPONENT_ARGS", (bad, e.value.code)
