"""The ProGen2 backbone: the pretrained weights load into our own forward pass, all four
imprint hooks reach the model, freezing leaves only the imprint trainable, and a geometry or
plane budget that does not fit the checkpoint is refused."""
import json
import math
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("huggingface_hub")
from imprinter.api import ComponentError
from imprinter.model import build
from imprinter.spec import Spec

pytest.importorskip("imprinter_extensions.progen")
from imprinter_extensions.progen import PACK_LETTERS

CATH = "campaigns/protein-cath42/specs/seq.json"
PG = "imprinter_extensions.progen:progen2_frozen"
pytestmark = pytest.mark.skipif(not os.path.exists(CATH), reason="the CATH specs are absent")


def spec_with(site: str, backbone: str = PG, planes: int = 1, geometry=(12, 16, 1024)) -> Spec:
    d = json.loads(open(CATH).read())
    d["geometry"] = dict(zip(("n_layer", "n_head", "n_embd"), geometry))
    d["backbone"] = backbone
    c = d["coordinates"][0]
    c["site"] = site
    if site == "rotary":
        c["allocation"] = {"_type": "RotaryAllocation", "planes": planes, "spectrum": "geometric",
                           "presence": False, "learned": False}
    elif site == "embed":
        c["allocation"] = {"_type": "EmbedAllocation", "bins": 16, "lo": 0.0, "hi": 600.0,
                           "init": "zeros"}
    elif site == "logit_bias":
        c["allocation"] = {"_type": "LogitBiasAllocation", "form": "rel", "buckets": 8,
                           "bucket_width": 16.0}
    elif site == "qk_sum":
        c["allocation"] = {"_type": "QkSumAllocation", "bins": 16, "lo": 0.0,
                           "hi": 600.0, "to_q": True, "to_k": True}
    elif site == "value_sum":
        c["allocation"] = {"_type": "ValueSumAllocation", "bins": 16, "lo": 0.0, "hi": 600.0}
    elif site == "qk_scale":
        c["allocation"] = {"_type": "QkScaleAllocation", "bins": 16, "lo": 0.0, "hi": 600.0,
                           "to_q": True, "to_k": True}
    elif site == "residual_gate":
        c["allocation"] = {"_type": "ResidualGateAllocation", "bins": 16, "lo": 0.0, "hi": 600.0}
    return Spec.from_dict(d)


@pytest.fixture(scope="module")
def cached():
    """Skip unless the pretrained weights are already on this machine: no test downloads."""
    from huggingface_hub import hf_hub_download
    from imprinter_extensions.progen import REPO, REVISION, WEIGHTS
    try:
        return hf_hub_download(REPO, WEIGHTS, revision=REVISION, local_files_only=True)
    except Exception:
        pytest.skip(f"{REPO}@{REVISION[:7]} is not in the local Hub cache")


#: Human ubiquitin (P0CG48 residues 1-76), a sequence any protein language model knows well.
UBIQUITIN = ("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG")


def _nats(m, letters: str) -> float:
    ids = torch.tensor([[PACK_LETTERS.index(ch) for ch in letters]])
    with torch.no_grad():
        logits, _ = m(ids[:, :-1], ids[:, 1:], pos={})
    return float(torch.nn.functional.cross_entropy(logits.reshape(-1, 20), ids[:, 1:].reshape(-1)))


def test_the_pretrained_weights_load_and_predict_real_protein_order(cached):
    """A wrong qkv split or rotary convention destroys the sequence prior. Two signals: the
    absolute loss on a well-known protein, and that the real residue order scores better than
    the same residues shuffled -- which a model with a broken forward pass cannot do."""
    import random
    m = build(spec_with("none")).eval()
    assert m.trainable() == (0, 151148576)
    real = _nats(m, UBIQUITIN)
    shuffled = [_nats(m, "".join(random.Random(i).sample(UBIQUITIN, len(UBIQUITIN))))
                for i in range(3)]
    assert real < math.log(20), f"{real:.3f} nats on ubiquitin: worse than guessing"
    assert real < min(shuffled) - 0.1, (f"real order {real:.3f} vs shuffled {shuffled}: the "
                                        "forward pass is not using sequence order")


@pytest.mark.parametrize("site", ["rotary", "embed", "logit_bias", "qk_sum",
                                 "value_sum", "qk_scale", "residual_gate"])
def test_every_hook_reaches_the_model(site, cached):
    """The coordinate must change the logits. A hook the backbone forgets to route would leave
    them identical to the no-coordinate arm, and the whole campaign would measure nothing.
    Coordinate values are synthesised here, so no cache or pack is involved."""
    B, T = 2, 48
    X = torch.randint(0, 20, (B, T))
    Y = torch.randint(0, 20, (B, T))
    name = json.loads(open(CATH).read())["coordinates"][0]["name"]
    pos = {name: torch.arange(T, dtype=torch.float32).expand(B, T).contiguous()}
    off = build(spec_with("none")).eval()
    on = build(spec_with(site)).eval()
    with torch.no_grad():                        # make the coordinate's parameters do something
        for p in on.imprint.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        a, _ = off(X, Y, pos=pos)
        b, _ = on(X, Y, pos=pos)
    assert not torch.allclose(a, b, atol=1e-5), f"the {site} hook does not reach the model"


@pytest.mark.parametrize("site", ["qk_sum", "value_sum", "qk_scale", "residual_gate"])
def test_an_identity_initialised_hook_matches_no_coordinate(site, cached):
    """The bit-identity contract on the PRETRAINED backbone, where it matters most: every
    protein result rests on this forward pass. At initialisation each of these routes is its own
    identity -- additive tables are zero, multiplicative factors are exactly one -- so the arm
    must be the untouched model to the bit, not merely close to it."""
    x = torch.randint(0, 20, (1, 24))
    name = json.loads(open(CATH).read())["coordinates"][0]["name"]
    pos = {name: torch.arange(24, dtype=torch.float32)[None]}
    off = build(spec_with("none")).eval()
    on = build(spec_with(site)).eval()
    with torch.no_grad():
        a, _ = off(x, pos=pos)
        b, _ = on(x, pos=pos)
    assert torch.equal(a, b), f"{site} at initialisation is not the identity"


def test_freezing_leaves_only_the_imprint_and_tuning_does_not(cached):
    frozen = build(spec_with("embed", PG))
    tuned = build(spec_with("embed", "imprinter_extensions.progen:progen2_tuned"))
    f_tr, f_all = frozen.trainable()
    t_tr, t_all = tuned.trainable()
    assert f_all == t_all and f_tr < t_tr
    assert f_tr == sum(p.numel() for p in frozen.imprint.parameters())   # only the imprint
    assert t_tr == t_all                                                  # everything trains
    opt = frozen.configure_optimizers(0.1, 1e-4, (0.9, 0.95), "cpu")
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == f_tr


def test_a_mismatched_geometry_or_plane_budget_is_refused(cached):
    from imprinter_extensions.progen import PLANES_AVAILABLE
    assert PLANES_AVAILABLE == 16
    with pytest.raises(ComponentError) as e:
        build(spec_with("none", geometry=(6, 2, 256)))
    assert e.value.code == "COMPONENT_ARGS" and "cannot be reshaped" in e.value.message
    with pytest.raises(ComponentError) as e:
        build(spec_with("rotary", planes=PLANES_AVAILABLE + 1))
    assert e.value.code == "COMPONENT_ARGS" and "leaves 16 free" in e.value.message
