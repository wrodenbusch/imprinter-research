"""The chorale pack: the serialisation is step-major over four voices, the positional fields
agree with it, rests become one symbol, the build is deterministic, and the format opens."""
import json
import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("imprinter_extensions.chorale")
from imprinter_extensions.chorale import FIELDS, LICENCE
from imprinter_extensions.chorale.build import STEPS_PER_BAR, VOICES, build_pack

SRC = "/mnt/ai/datasets/jsb"
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(SRC, "Jsb16thSeparated.npz")),
                                reason="the JSB chorale source file is absent")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("jsb")
    meta = build_pack(SRC, str(out))
    arrays = {n: np.load(os.path.join(out, f"{n}.npy")) for n in
              ("tokens", "tok_off", "voice", "step", "beat")}
    return meta, arrays, str(out)


def test_the_splits_and_vocabulary_are_the_published_ones(built):
    meta, a, _ = built
    assert (meta["n_train"], meta["n_val"], meta["n_test"]) == (229, 76, 77)
    assert meta["n_records"] == 382 == len(a["tok_off"]) - 1
    # 46 distinct pitches (36..81) plus rest plus pad
    assert meta["pitch_min"] == 36 and meta["pitch_max"] == 81
    assert meta["vocab_size"] == 48 and meta["rest"] == 46 and meta["eot"] == 47
    assert len(meta["stoi"]) == 48 and meta["stoi"][-2:] == ["rest", "<pad>"]
    assert meta["n_tokens"] == 370144 == len(a["tokens"])


def test_token_4t_plus_v_is_voice_v_at_step_t(built):
    """The serialisation the coordinates depend on. If this is wrong every coordinate in the
    campaign is misaligned and nothing it measures means anything."""
    meta, a, _ = built
    with np.load(os.path.join(SRC, "Jsb16thSeparated.npz"), allow_pickle=True,
                 encoding="latin1") as npz:
        first = np.asarray(npz["train"][0], np.float32)
    lo = int(a["tok_off"][0])
    for t in range(3):
        for v in range(VOICES):
            i = lo + t * VOICES + v
            assert a["voice"][i] == v and a["step"][i] == t
            assert a["beat"][i] == t % STEPS_PER_BAR
            pitch = first[t, v]
            assert meta["stoi"][a["tokens"][i]] == str(int(pitch))


def test_a_resting_voice_becomes_the_rest_symbol(built):
    meta, a, _ = built
    n_rest = 0
    with np.load(os.path.join(SRC, "Jsb16thSeparated.npz"), allow_pickle=True,
                 encoding="latin1") as npz:
        for key in ("train", "valid", "test"):
            for p in npz[key]:
                n_rest += int(np.isnan(np.asarray(p, np.float32)).sum())
    assert n_rest == 1284                                   # 0.35% of the grid
    assert int((a["tokens"] == meta["rest"]).sum()) == n_rest
    assert not (a["tokens"] == meta["eot"]).any()           # pad never appears in the stream


def test_the_build_is_deterministic(tmp_path):
    """Two builds of the same bytes must be byte-identical: the cache key and reproduce rely on
    it."""
    a, b = tmp_path / "a", tmp_path / "b"
    m1, m2 = build_pack(SRC, str(a)), build_pack(SRC, str(b))
    assert m1 == m2
    for n in ("tokens", "tok_off", *FIELDS):
        assert open(a / f"{n}.npy", "rb").read() == open(b / f"{n}.npy", "rb").read(), n


def test_the_format_opens_the_pack_and_reads_its_fields(built):
    import dataclasses
    from imprinter.spec import Corpus
    from imprinter_extensions.chorale import chorale_pack
    meta, a, out = built
    corpus = Corpus("jsb", out, out, meta["render"], meta["block_size"], meta["vocab_size"],
                    meta["eot"], format="imprinter_extensions.chorale:chorale_pack")
    st = chorale_pack(corpus)
    rec = st.record(0)
    assert set(FIELDS) <= set(rec.fields)
    assert len(rec.fields["voice"]) == rec.n_tokens == int(a["tok_off"][1]) - int(a["tok_off"][0])
    assert list(rec.fields["voice"][:5]) == [0, 1, 2, 3, 0]
    assert dataclasses.replace(corpus, name="other").pack == out    # a plain dataclass


def test_the_data_is_marked_not_redistributable():
    """Bach is public domain; the encoding repository states no licence, so publish must refuse
    to upload the data."""
    from imprinter.publish import REDISTRIBUTABLE
    assert LICENCE["redistributable"] is False
    assert LICENCE["spdx"] not in REDISTRIBUTABLE
    assert "UNVERIFIED" in LICENCE["attribution"]
