"""Continuous positions: a position whose identity is a VECTOR rather than a symbol.

Needed so a vision-language-action model's image patches can live in a pack, and useful for any
continuous per-position input -- proprioception, sensor streams, audio frames, pre-computed
embeddings. Design: ``the imprinter tool repo's docs/design/continuous-tokens.md``.

**The line these tests defend.** A continuous token's vector is its *identity*, as a patch
embedding is; it is an INPUT and not an imprint. What imprinter studies remains the coordinate
layered on top -- the patch's row and column, the modality, the action-chunk step -- and those
stay ordinary coordinates read by ordinary extractors. Every route, extractor, statistic and
floor is untouched, which is what ``test_a_discrete_corpus_pays_nothing`` is about.
"""
import json
import os

import numpy as np
import pytest
import torch

from imprinter.model import ImprintedGPT
from imprinter.pack import ImprintedPack
from imprinter.spec import Spec
from imprinter.verbs.build import build
from tests.refs import GEOM, SCHED, make_continuous, make_fields, seq_coord

CPU = torch.device("cpu")


def _spec(corpus):
    return Spec(corpus, GEOM, SCHED, (seq_coord(),), name="cont")


def _pack(corpus):
    spec = _spec(corpus)
    assert not [f for f in build(spec) if f.level == "error"]
    return spec, ImprintedPack.for_spec(spec)


# --------------------------------------------------------------------------- the discrete path

def test_a_discrete_corpus_pays_nothing(tmp_path, cache_dir):
    """Every result this project has rests on the discrete path, so a corpus with no continuous
    positions must not pay a tensor operation -- or an RNG draw -- for the feature's existence.

    The RNG half of that is what matters most and is not visible here: ``cont_proj`` is
    registered last and only for a continuous corpus, so a discrete model makes no draw on its
    account and nanoGPT's init order is unchanged. The suite's topos-parity tests are what would
    catch a regression in that; this test pins the two things parity cannot see -- that no
    parameter appears, and that passing ``cont=None`` is indistinguishable from not passing it.
    """
    corpus = make_fields(tmp_path)
    spec, pack = _pack(corpus)
    assert corpus.continuous_dim == 0 and corpus.continuous is False
    assert pack.continuous_dim == 0
    assert pack.embeds is None and pack.cont_off is None and pack.continuous_id is None

    x, y, pos, cont, _ = pack.get_batch_records([0, 1, 2], CPU)
    assert cont is None, "a discrete corpus must not allocate a continuous tensor"
    assert pack.record(0)[2] is None

    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    assert model.cont_proj is None
    assert not [n for n in model.state_dict() if "cont" in n], "no continuous parameter may exist"
    with torch.no_grad():
        a, _ = model(x, y, pos=pos)
        b, _ = model(x, y, pos=pos, cont=None)
    assert torch.equal(a, b), "cont=None must take exactly the path that omitting it takes"


def test_a_discrete_model_refuses_vectors(tmp_path, cache_dir):
    """Handing vectors to a model that cannot project them is a configuration error, and the
    silent alternative -- ignoring them -- would train on the reserved id's embedding and look
    like a null result."""
    corpus = make_fields(tmp_path)
    spec, pack = _pack(corpus)
    x, y, pos, _, _ = pack.get_batch_records([0, 1], CPU)
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    with pytest.raises(ValueError, match="continuous_dim is 0"):
        model(x, y, pos=pos, cont=torch.zeros(x.shape + (4,)))


# ------------------------------------------------------------------- the vectors reach the model

def test_the_vectors_land_at_the_continuous_positions(tmp_path, cache_dir):
    """The round trip, and the reason the fixture's vectors are recognisable rather than random:
    this asserts WHICH row landed where, which an all-float check would pass with the rows
    permuted. Row ``j`` is ``[j, j+1, ...]/100``, and rows are assigned in order of continuous
    position across the whole pack -- so the right answer is computable from the tokens alone,
    without reading ``cont_off``, which is what makes this a test of the mapping and not a
    restatement of it."""
    corpus = make_continuous(tmp_path)
    spec, pack = _pack(corpus)
    cid, dim = corpus.continuous_id, corpus.continuous_dim
    ix = [0, 1, 2, 5]
    x, y, pos, cont, _ = pack.get_batch_records(ix, CPU)
    assert cont is not None and cont.shape == x.shape + (dim,)
    toks = np.asarray(pack.tokens)
    for i, r in enumerate(ix):
        a = int(pack.tok_off[r])
        t = int(pack.tok_off[r + 1]) - a - 1          # x drops the record's last token
        before = int((toks[:a] == cid).sum())         # rows are assigned in pack order
        seen = 0
        for p in range(t):
            if int(x[i, p]) == cid:
                want = (np.arange(dim) + before + seen) / 100.0
                got = cont[i, p].numpy().astype(np.float64)
                assert np.allclose(got, want, atol=1e-3), (r, p, got, want)
                seen += 1
            else:
                assert torch.equal(cont[i, p], torch.zeros(dim)), (r, p)
        assert seen == int((x[i, :t] == cid).sum()) > 0
        # Padding past the record's end carries no vector.
        assert torch.equal(cont[i, t:], torch.zeros(cont.shape[1] - t, dim))


def test_the_projection_replaces_the_embedding_rather_than_adding_to_it(tmp_path, cache_dir):
    """A position is either a symbol or a vector, never both. "Add" was ruled out at design time
    because it is nearly indistinguishable from the existing EMBED route, which also adds a
    vector per token -- so this is the test that keeps the two mechanisms distinguishable."""
    corpus = make_continuous(tmp_path)
    spec, pack = _pack(corpus)
    x, y, pos, cont, _ = pack.get_batch_records([0, 1], CPU)
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    assert model.cont_proj is not None
    assert model.cont_proj.in_features == corpus.continuous_dim
    with torch.no_grad():
        wte = model.transformer.wte(x)
        got = model._continuous(x, wte, cont)
        proj = model.cont_proj(cont)
    m = (x == corpus.continuous_id)
    assert m.any() and (~m).any(), "the fixture must mix symbols and vectors"
    assert torch.equal(got[m], proj[m]), "a continuous position IS its projected vector"
    assert torch.equal(got[~m], wte[~m]), "a symbol position must be untouched"
    assert not torch.equal(got[m], (wte + proj)[m]), "replace, not add"


def test_the_projection_is_not_zero_initialised(tmp_path, cache_dir):
    """The one place the zero-init principle deliberately does not apply. Zero-init exists so an
    arm starts bit-identical to its baseline, which makes sense for an imprint -- a perturbation
    of an identity that already exists. A continuous token's vector IS the identity, so a zero
    projection would give it none, and the whole position would be indistinguishable from every
    other continuous position in the batch."""
    corpus = make_continuous(tmp_path)
    spec, _ = _pack(corpus)
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    assert model.cont_proj.weight.abs().sum() > 0
    assert torch.equal(model.cont_proj.bias, torch.zeros_like(model.cont_proj.bias))


def test_the_projection_receives_gradient(tmp_path, cache_dir):
    """If it did not, the vectors would be decoration: the model would see a constant at every
    continuous position and the round would measure nothing."""
    corpus = make_continuous(tmp_path)
    spec, pack = _pack(corpus)
    x, y, pos, cont, _ = pack.get_batch_records([0, 1], CPU)
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    _, loss = model(x, y, pos=pos, cont=cont)
    loss.backward()
    g = model.cont_proj.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def test_a_continuous_corpus_refuses_a_forward_pass_with_no_vectors(tmp_path, cache_dir):
    corpus = make_continuous(tmp_path)
    spec, pack = _pack(corpus)
    x, y, pos, _, _ = pack.get_batch_records([0, 1], CPU)
    torch.manual_seed(0)
    model = ImprintedGPT(spec)
    with pytest.raises(ValueError, match="no vectors reached the forward pass"):
        model(x, y, pos=pos, cont=None)


# ----------------------------------------------------------------------------------- refusals

def _broken(tmp_path, name, mutate):
    corpus = make_continuous(tmp_path / name)
    mutate(corpus)
    return corpus


def test_a_missing_embeds_file_is_refused_at_open(tmp_path, cache_dir):
    """At open, not at the first batch: a run that dies three minutes in has already taken a card
    and written a log that looks like a real failure."""
    corpus = _broken(tmp_path, "a", lambda c: os.remove(os.path.join(c.pack, "embeds.npy")))
    with pytest.raises(ValueError, match="no embeds.npy"):
        ImprintedPack(corpus, {})


def test_a_missing_cont_off_is_refused_at_open(tmp_path, cache_dir):
    corpus = _broken(tmp_path, "b", lambda c: os.remove(os.path.join(c.pack, "cont_off.npy")))
    with pytest.raises(ValueError, match="no cont_off.npy"):
        ImprintedPack(corpus, {})


def _rewrite_meta(corpus, **changes):
    p = os.path.join(corpus.pack, "meta.json")
    m = json.load(open(p))
    m.update(changes)
    json.dump(m, open(p, "w"))


def test_a_width_disagreement_between_spec_and_pack_is_refused(tmp_path, cache_dir):
    """Either answer would train a model on the wrong inputs without an error."""
    corpus = _broken(tmp_path, "c", lambda c: _rewrite_meta(c, continuous_dim=5))
    with pytest.raises(ValueError, match="continuous_dim 5 != corpus continuous_dim 6"):
        ImprintedPack(corpus, {})


def test_an_id_disagreement_between_spec_and_pack_is_refused(tmp_path, cache_dir):
    corpus = _broken(tmp_path, "d", lambda c: _rewrite_meta(c, continuous_id=7))
    with pytest.raises(ValueError, match="continuous_id 7 != corpus continuous_id"):
        ImprintedPack(corpus, {})


def test_a_reserved_id_outside_the_vocabulary_is_refused(tmp_path, cache_dir):
    """The reserved id has to be a real row of ``wte``: the discrete embedding is computed for
    the whole batch and overwritten at continuous positions, which is what keeps the all-symbol
    path free of a gather."""
    import dataclasses
    corpus = make_continuous(tmp_path / "e")
    _rewrite_meta(corpus, continuous_id=99)
    with pytest.raises(ValueError, match="not a row of a 23-token embedding"):
        ImprintedPack(dataclasses.replace(corpus, continuous_id=99), {})


def test_a_truncated_embeds_file_is_refused(tmp_path, cache_dir):
    """The position-to-row mapping is implied by order, so a count mismatch means some record's
    vectors are wrong and none of them can be trusted."""
    def drop_a_row(c):
        p = os.path.join(c.pack, "embeds.npy")
        np.save(p, np.load(p)[:-1])
    corpus = _broken(tmp_path, "f", drop_a_row)
    with pytest.raises(ValueError, match="cont_off ends at"):
        ImprintedPack(corpus, {})


# ------------------------------------------------------------------------------ the content id

def test_the_vectors_are_part_of_the_content_id(tmp_path, cache_dir):
    """``share.data_files`` fingerprints every .npy in the pack, so a continuous corpus is
    content-addressed over its vectors by construction -- no entry anywhere has to remember to
    include them. Changing one vector must change the corpus's identity."""
    from imprinter.share import data_files
    corpus = make_continuous(tmp_path / "g")
    before = data_files(corpus)
    assert "pack/embeds.npy" in before and "pack/cont_off.npy" in before
    p = os.path.join(corpus.pack, "embeds.npy")
    e = np.load(p)
    e[0, 0] = np.float16(e[0, 0] + 1)
    np.save(p, e)
    assert data_files(corpus)["pack/embeds.npy"] != before["pack/embeds.npy"]


def test_a_backbone_that_cannot_project_refuses_the_corpus(tmp_path, cache_dir):
    """Silently ignoring the vectors is the dangerous alternative: every continuous position
    would train on the reserved id's embedding and the round would report an ordinary null.
    ProGen2's refusal is not an omission -- its embedding is pretrained over 32 protein tokens,
    and a projector bolted on would change what those weights mean."""
    pytest.importorskip("imprinter_extensions")
    from imprinter_extensions.progen.model import ProGen2
    corpus = make_continuous(tmp_path / "h")
    spec = _spec(corpus)
    with pytest.raises(ValueError, match="ProGen2 has no projection"):
        ProGen2(spec, imprint=None, weights="/nonexistent", freeze_base=True)


def test_a_continuous_position_is_not_a_target(tmp_path, cache_dir):
    """Predicting "a vector comes next" out of the vocabulary is FREE -- the reserved id's
    positions are structural, not semantic -- so scoring them would dilute nats/token with
    positions whose prediction is trivial. On a VLA where most positions are image patches, most
    of the loss would be exactly that, and the headline number would mostly measure how fast the
    model learned where the patches are. Masking keeps the number meaning "nats per predicted
    symbol", comparable with every other corpus here (design doc section 7).
    """
    corpus = make_continuous(tmp_path)
    spec, pack = _pack(corpus)
    cid = corpus.continuous_id
    ix = [0, 1, 2, 7]
    x, y, pos, cont, _ = pack.get_batch_records(ix, CPU)
    assert (y == -1).any(), "the fixture must produce masked targets"
    assert not (y == cid).any(), "no scored target may be the reserved id"
    # The masking is exactly the reserved-id targets and nothing else: every unscored position is
    # either past the record's end or has the reserved id as its true next token.
    toks = np.asarray(pack.tokens)
    for i, r in enumerate(ix):
        a, b = int(pack.tok_off[r]), int(pack.tok_off[r + 1])
        t = b - a - 1
        nxt = toks[a + 1:b]
        for p in range(t):
            if int(nxt[p]) == cid:
                assert int(y[i, p]) == -1, (r, p)
            else:
                assert int(y[i, p]) == int(nxt[p]), (r, p)
        assert (y[i, t:] == -1).all(), "padding stays unscored"


def test_a_discrete_corpus_scores_every_target(tmp_path, cache_dir):
    """The masking must not leak into the discrete path: a corpus with no continuous positions
    scores exactly the targets it scored before the feature existed -- every non-padding one."""
    corpus = make_fields(tmp_path)
    spec, pack = _pack(corpus)
    for r in (0, 1, 5):
        x, y, pos, cont, _ = pack.get_batch_records([r], CPU)
        a, b = int(pack.tok_off[r]), int(pack.tok_off[r + 1])
        want = np.asarray(pack.tokens)[a + 1:b]
        assert np.array_equal(y[0, :b - a - 1].numpy(), want.astype(np.int64))
        assert not (y[0, :b - a - 1] == -1).any()
