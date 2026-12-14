"""POS_SHIFT: move a token along the backbone's own position line.

The route aimed at a frozen pretrained model. The tests that matter are the two contracts:
**absent means the unmodified model, bit for bit** (every protein result rests on ProGen2's
position angles), and **a shift of the index is a shift of the relative angle**, which is the
mechanism the whole argument rests on.
"""
import math

import pytest
import torch

from imprinter.model import Imprint
from imprinter.spec import (Coordinate, ExtractorRef, Geometry, InferenceMode, InferenceRule,
                            Kind, PosShiftAllocation, Provenance, Site, Spec)
from tests.refs import M1

GEOM = Geometry(n_layer=2, n_head=4, n_embd=32)


def coord(name="depth", *, scale=1.0, learned=True, absent=0.0, clamp=None, width=1):
    return Coordinate(name, ExtractorRef("field", params={"name": name}), Kind.METRIC,
                      Site.POS_SHIFT,
                      PosShiftAllocation(scale=scale, learned=learned, absent=absent, clamp=clamp),
                      Provenance.DERIVED, InferenceRule(InferenceMode.FROM_SOURCE), width=width)


def _spec(coords):
    base = Spec.from_json(open(f"{M1}/depth.json").read())
    return Spec(base.corpus, GEOM, base.schedule, coords)


def test_no_coordinate_leaves_the_angles_bit_identical():
    """ProGen2's position angles carry every protein result this project has. With no POS_SHIFT
    coordinate the shift is None and the angle computation must take exactly the path it took
    before the route existed -- not a batched path that happens to agree to 1e-7."""
    pytest.importorskip("imprinter_extensions")
    from imprinter_extensions.progen.model import _pos_sincos
    a = _pos_sincos(7, 8, torch.device("cpu"), torch.float32)
    b = _pos_sincos(7, 8, torch.device("cpu"), torch.float32, None)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert a[0].shape == (1, 7, 1, 8)                     # no batch axis when nothing shifts

    # and a zero shift must agree with no shift, to numerical precision
    z = _pos_sincos(7, 8, torch.device("cpu"), torch.float32, torch.zeros(2, 7))
    assert torch.allclose(z[0][0], a[0][0], atol=1e-6) and z[0].shape == (2, 7, 1, 8)


def test_a_shift_moves_the_token_along_the_position_line():
    """The mechanism: shifting the index by s is the same as being at position t + s. If this
    does not hold exactly, the route is not doing what the argument for it says."""
    pytest.importorskip("imprinter_extensions")
    from imprinter_extensions.progen.model import _pos_sincos
    dev, dt = torch.device("cpu"), torch.float32
    plain = _pos_sincos(10, 8, dev, dt)
    shifted = _pos_sincos(10, 8, dev, dt, torch.full((1, 10), 3.0))
    # token 0 shifted by 3 must equal token 3 unshifted, on every plane
    assert torch.allclose(shifted[0][0, 0], plain[0][0, 3], atol=1e-6)
    assert torch.allclose(shifted[1][0, 0], plain[1][0, 3], atol=1e-6)
    # and the RELATIVE angle is what attention sees: equal separations, equal angles
    assert torch.allclose(shifted[0][0, 5], plain[0][0, 8], atol=1e-6)


def test_the_relative_angle_picks_up_the_shift_difference():
    """``(t_i - t_j) + (s_i - s_j)``: two tokens 1 apart with shifts 0 and 4 must look 5 apart."""
    pytest.importorskip("imprinter_extensions")
    from imprinter_extensions.progen.model import _pos_sincos
    dev, dt = torch.device("cpu"), torch.float32
    plain = _pos_sincos(12, 8, dev, dt)
    s = torch.zeros(1, 12)
    s[0, 1] = 4.0                                    # token 1 pushed four positions out
    got = _pos_sincos(12, 8, dev, dt, s)
    assert torch.allclose(got[0][0, 1], plain[0][0, 5], atol=1e-6)
    assert torch.allclose(got[0][0, 0], plain[0][0, 0], atol=1e-6)   # token 0 unmoved


def test_one_trainable_scalar_and_nothing_else():
    """What makes a frozen result interpretable: the arm trains a single number, which cannot
    overfit. With learned=False it trains nothing at all."""
    imp = Imprint(_spec((coord(scale=0.5, learned=True),)))
    ps = [p for p in imp.parameters() if p.requires_grad]
    assert len(ps) == 1 and ps[0].numel() == 1
    assert float(ps[0].detach()) == 0.5
    assert imp.report().qk_sum_params == 0

    fixed = Imprint(_spec((coord(scale=0.5, learned=False),)))
    assert [p for p in fixed.parameters() if p.requires_grad] == []


def test_absent_lands_at_the_true_position_not_at_nan():
    """NaN means absent. One NaN in the shift would poison every angle in that row, so an absent
    value takes the declared shift -- 0.0 by default, i.e. the token's real position.

    Note what -1.0 does here and does NOT do: for a FLOAT coordinate it is a real value worth a
    shift of -2.0, not an absence. This test previously asserted the opposite, which encoded a
    bug -- `v < 0` was treated as absent for floats too, so a signed metric silently lost half
    its range. Integer coordinates still use -1 for ABSENT; see the dtype-convention test."""
    imp = Imprint(_spec((coord(scale=2.0, learned=False),)))
    v = torch.tensor([[1.0, float("nan"), 3.0, -1.0]])
    s = imp.pos_shift({"depth": v}, 4)
    assert torch.equal(s, torch.tensor([[2.0, 0.0, 6.0, -2.0]]))
    assert torch.isfinite(s).all()

    moved = Imprint(_spec((coord(scale=2.0, learned=False, absent=10.0),)))
    got = moved.pos_shift({"depth": v}, 4)
    assert float(got[0, 1]) == 10.0          # only the NaN takes the declared absent shift
    assert float(got[0, 3]) == -2.0


def test_clamp_keeps_the_effective_index_in_range():
    """A pretrained model has never seen a position beyond its context. An unclamped shift on a
    raw coordinate pushes the effective index outside the range its angles were trained on,
    which looks like 'the route does not work' and is an out-of-range artefact."""
    imp = Imprint(_spec((coord(scale=1.0, learned=False, clamp=5.0),)))
    v = torch.tensor([[0.0, 50.0, -50.0]])
    s = imp.pos_shift({"depth": v}, 3)
    # the clamp is symmetric, and -50 is a real float value rather than an absence
    assert float(s[0, 1]) == 5.0 and float(s[0, 2]) == -5.0


def test_a_wide_coordinate_is_refused():
    with pytest.raises(ValueError, match="one scalar per token"):
        Imprint(_spec((coord(width=3),)))


def test_the_bundled_backbone_refuses_rather_than_ignoring():
    """The bundled nanoGPT has no built-in position to shift: its position arrives as an
    ordinary rotary coordinate. Silently doing nothing would be the worst outcome -- an arm that
    looks like a contrast and is a duplicate of its baseline."""
    from imprinter.model import build
    m = build(_spec((coord(),)))
    idx = torch.randint(0, 8, (2, 6))
    with pytest.raises(ValueError, match="no built-in position to shift"):
        m(idx, idx, {"depth": torch.zeros(2, 6)})


def test_gradient_reaches_the_scale():
    """One parameter, and it had better receive gradient: the whole arm is that scalar."""
    pytest.importorskip("imprinter_extensions")
    imp = Imprint(_spec((coord(scale=1.0, learned=True),)))
    s = imp.pos_shift({"depth": torch.tensor([[1.0, 2.0, 3.0]])}, 3)
    s.sum().backward()
    g = imp.posshift.scales["depth"].grad
    assert g is not None and math.isclose(float(g), 6.0)


def test_position_angles_are_formed_in_float32_under_autocast():
    """A regression test for a bug that silently degraded every ProGen2 run.

    ``torch.einsum`` is on autocast's reduced-precision list, so under the bf16 training context
    ProGen2's position angles were computed in bfloat16 -- where an index of 500 carries an
    absolute precision of about 2. The measured angle error against float32 was up to 1.64
    radians, a quarter turn, on a pretrained model whose attention was trained on exact angles.
    Forming them in float32 moved a frozen ProGen2 from 2.486 to 2.424 val nats with nothing
    trained.
    """
    pytest.importorskip("imprinter_extensions")
    from imprinter_extensions.progen.model import _pos_sincos
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        pytest.skip("autocast downcasting is a CUDA path")
    dim, t = 32, 500
    inv = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=dev, dtype=torch.float32) / dim))
    exact = (torch.arange(t, device=dev, dtype=torch.float32)[:, None] * inv[None, :])
    want_sin = exact.sin().repeat_interleave(2, -1)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        got = _pos_sincos(t, dim, dev, torch.float32)
    err = (got[0][0, :, 0, :] - want_sin).abs().max().item()
    assert err < 1e-5, f"position angles lost precision under autocast: max sin error {err}"


def test_absence_follows_the_dtype_convention_not_the_sign():
    """The pack pads an integer coordinate with ABSENT (-1) and a float one with NaN. Treating
    `v < 0` as absent for a FLOAT coordinate silently discards every legitimately negative
    value, so a signed metric -- or one centred by subtracting its mean -- would lose half its
    range and look like it simply did not help."""
    g = GEOM
    imp = Imprint(_spec((coord(scale=1.0, learned=False),)))
    f = torch.tensor([[-2.5, 1.5, float("nan")]])
    assert imp.pos_shift({"depth": f}, 3).tolist() == [[-2.5, 1.5, 0.0]], \
        "a negative float is a real shift, only NaN is absent"
    i = torch.tensor([[-1, 3, 5]])
    assert imp.pos_shift({"depth": i}, 3).tolist() == [[0.0, 3.0, 5.0]], \
        "for an integer coordinate -1 is ABSENT"
