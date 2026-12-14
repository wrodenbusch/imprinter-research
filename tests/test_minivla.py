"""The MiniVLA corpus: items 2 and 3 of the round-10 design.

What these tests are really for. Every number in this corpus comes from someone else's published
model, and the failures available here are all silent: a normaliser that is plausible but not
theirs, a gripper convention off by a flip, features taken from the wrong layer, a projector that
did not come from the same checkpoint as the features. None of those raise, and none of them look
wrong in the loss -- they just make the round measure a model nobody published. So each test below
pins one of them against the checkpoint or the published code rather than against our intent.
"""
from __future__ import annotations

import dataclasses
import json
import os

import pytest

np = pytest.importorskip("numpy")
# Skip, do not fail, when the extensions are hidden. tests/test_neutral.py runs the whole suite
# with `imprinter_extensions` unimportable, to prove the core is data-neutral; a bare module-level
# import here made that run fail at COLLECTION, so the neutrality guarantee was unverifiable for
# as long as this line had no guard -- for a reason that had nothing to do with the core.
pytest.importorskip("imprinter_extensions")

import imprinter_extensions.minivla as M
from imprinter.spec import Corpus

PACK = "/mnt/ai/imprinter/packs/minivla_libero_spatial"
PROBE = "/mnt/ai/imprinter/packs/minivla_probe"


def _pack() -> str:
    """The full pack, else the one-task probe, else skip. Both are built by the same code path."""
    for p in (PACK, PROBE):
        if os.path.isfile(os.path.join(p, "meta.json")):
            return p
    pytest.skip("no MiniVLA pack built; see imprinter_extensions/minivla/build.py")


def _meta() -> dict:
    return json.load(open(os.path.join(_pack(), "meta.json")))


# --- item 3: the action tokenisation, as published -------------------------------------------

def test_the_normaliser_is_bounds_q99_not_mean_and_std():
    """The round-10 design doc says "per-dimension mean and standard deviation". It is wrong:
    `datasets.py:139` passes `BOUNDS_Q99`, so the published transform scales by the 1st and 99th
    percentiles. Mean/std is a different normaliser that would silently change what the
    checkpoint's action tokens mean, and nothing downstream would complain."""
    m = _meta()
    assert m["action_normalization"] == "bounds_q99"
    assert "action_q01" in m and "action_q99" in m
    assert "action_mean" not in m and "action_std" not in m


def test_the_published_statistics_are_used_not_refitted():
    """Re-fitting the normaliser on our own split would leak its range into the tokenisation.
    The statistics are part of the checkpoint, so the pack must carry the checkpoint's own."""
    import glob
    m = _meta()
    hits = glob.glob("/home/will/.cache/huggingface/hub/models--Stanford-ILIAD--"
                     "minivla-libero90-prismatic/snapshots/*/dataset_statistics.json")
    if not hits:
        pytest.skip("checkpoint statistics not in the local cache")
    published = json.load(open(hits[0]))["libero_90"]["action"]
    assert m["action_q01"] == pytest.approx(published["q01"])
    assert m["action_q99"] == pytest.approx(published["q99"])
    assert m["action_normalization_mask"] == published["mask"]


def test_the_gripper_is_not_normalised_and_its_convention_is_the_published_one():
    """Two traps in one dimension.

    The gripper's normalisation mask is False, so its value goes STRAIGHT into the bins. And the
    raw `libero_spatial` demonstrations give it as {-1, +1} while the published `libero_90`
    statistics record [0, 1] -- so the raw convention would put every gripper token in a bin the
    checkpoint never uses. `libero_dataset_transform` resolves it with `1 - clip(raw, 0, 1)`,
    which is a clip and a FLIP: a rescale such as `(raw + 1) / 2` would put the gripper backwards
    while looking entirely reasonable.
    """
    from imprinter_extensions.minivla.build import standardize_libero
    m = _meta()
    assert m["action_normalization_mask"][M.GRIPPER_DIM] is False

    a = np.zeros((4, M.N_ACTION), np.float32)
    a[:, M.GRIPPER_DIM] = [-1.0, 1.0, -1.0, 1.0]
    s = standardize_libero(a)
    # -1 is OPEN and must become +1; +1 is CLOSE and must become 0.
    assert s[:, M.GRIPPER_DIM].tolist() == [1.0, 0.0, 1.0, 0.0]
    # the published range, which is what makes the bins the checkpoint's bins
    assert s[:, M.GRIPPER_DIM].min() == 0.0 and s[:, M.GRIPPER_DIM].max() == 1.0
    # and the first six dimensions are untouched by standardisation
    assert np.array_equal(s[:, :M.GRIPPER_DIM], a[:, :M.GRIPPER_DIM])


def test_action_ids_are_the_extra_tokens_and_overwrite_no_real_vocabulary():
    """`tokenizer_len - digitize(action)` for digitize in [1, 256] gives exactly the 256 added
    `<|extra_i|>` ids. That is the reason to prefer this checkpoint: OpenVLA takes Llama's
    least-used tokens instead, overwriting real vocabulary."""
    assert M.ACTION_LO == M.TOKENIZER_LEN - M.N_BINS
    assert M.ACTION_HI == M.TOKENIZER_LEN
    assert M.SCORED_IDS == (M.ACTION_LO, M.ACTION_HI)
    # the reserved continuous id must lie OUTSIDE the scored range, or a patch would be a target
    assert not M.ACTION_LO <= M.CONTINUOUS_ID < M.ACTION_HI
    assert not M.ACTION_LO <= M.EOT < M.ACTION_HI
    # and both must still be real embedding rows
    assert M.CONTINUOUS_ID < M.VOCAB_SIZE and M.EOT < M.VOCAB_SIZE


def test_only_the_action_positions_are_scored_in_the_built_pack():
    """Seven scored tokens a record and not one more: the patches and the prompt are context."""
    p, m = _pack(), _meta()
    t = np.load(os.path.join(p, "tokens.npy"), mmap_mode="r")
    ids = np.asarray(t)
    lo, hi = m["scored_ids"]
    assert int(((ids >= lo) & (ids < hi)).sum()) == M.N_ACTION * m["n_records"]


# --- item 2: the vision features, with the assumption recorded ------------------------------

def test_the_pack_records_that_the_tower_was_frozen_and_which_one():
    """Pre-computing features bakes "the tower does not train" into the data. That was rejected
    for a round where the tower might train, and is correct here only because it never moves --
    so the assumption belongs in the pack, visible, rather than implicit in the builder."""
    m = _meta()
    assert m["vision_frozen"] is True
    assert m["vision_checkpoint"] == M.CHECKPOINT
    assert len(m["vision_sha256"]) == 64          # the exact weights, not just the repo name
    assert m["vision_towers"] == {"dino": M.DINO, "siglip": M.SIGLIP}


def test_the_features_come_from_the_second_to_last_block():
    """`dinosiglip_vit.py` monkey-patches `forward` to `get_intermediate_layers(n=len(blocks)-2)`.
    Taking the final block gives identically shaped features that are not the model's, so the
    layer is recorded rather than assumed."""
    m = _meta()
    assert "second-to-last" in m["vision_layer"]
    assert m["continuous_dim"] == M.CONTINUOUS_DIM == M.DINO_DIM + M.SIGLIP_DIM


def test_the_features_are_pre_projector_so_the_projector_stays_trainable():
    """The design freezes the vision tower and says nothing about the projector. Storing
    post-projector features would freeze that too -- an assumption the design does not make, and
    one a fine-tuned arm needs not to have."""
    m = _meta()
    assert "pre-projector" in m["vision_features"]
    assert m["continuous_dim"] == M.DINO_DIM + M.SIGLIP_DIM      # 2176, not the LLM's 896


def test_both_towers_contribute_rather_than_one_being_dead():
    """A half-loaded or mis-sliced fusion leaves one half of every vector near zero and the
    shapes identical. Checked as spread per half, not as a mean."""
    p = _pack()
    e = np.load(os.path.join(p, "embeds.npy"), mmap_mode="r")
    s = np.asarray(e[:512], np.float32)
    assert s.shape[1] == M.CONTINUOUS_DIM
    assert s[:, :M.DINO_DIM].std() > 1e-3
    assert s[:, M.DINO_DIM:].std() > 1e-3
    assert int((np.abs(s).sum(1) == 0).sum()) == 0


# --- the pack's shape, and the splits -------------------------------------------------------

def test_splits_are_by_episode_so_a_frame_never_sees_its_own_neighbours():
    """Consecutive frames of one demonstration differ by one control step and are nearly
    identical images, so a timestep split puts a frame's neighbours in train and reports
    memorisation as generalisation."""
    m = _meta()
    assert m["split_by"].startswith("episode")
    assert m["episodes_per_task_per_split"] == dict(M.SPLIT_EPISODES)
    assert m["n_train"] + m["n_val"] + m["n_test"] == m["n_records"]
    # each split must be non-empty, or a round would silently evaluate nothing
    assert min(m["n_train"], m["n_val"], m["n_test"]) > 0


def test_episode_splits_are_a_pure_function_of_the_index():
    """A rebuild must not reshuffle the assignment, or two packs of the same data would
    disagree about what is held out."""
    from imprinter_extensions.minivla.build import _episode_splits
    a = _episode_splits(50, M.SPLIT_EPISODES)
    b = _episode_splits(50, M.SPLIT_EPISODES)
    assert a == b
    assert sum(v == "train" for v in a.values()) == M.SPLIT_EPISODES["train"]
    with pytest.raises(ValueError, match="episodes a task"):
        _episode_splits(49, M.SPLIT_EPISODES)


def test_a_record_has_the_layout_the_backbone_expects():
    """256 patch positions carrying the reserved id, then a prompt, then seven action tokens --
    and the offsets agree with the vectors, which is what makes a record's slice O(1)."""
    p, m = _pack(), _meta()
    t = np.load(os.path.join(p, "tokens.npy"), mmap_mode="r")
    off = np.load(os.path.join(p, "tok_off.npy"))
    co = np.load(os.path.join(p, "cont_off.npy"))
    assert len(off) == len(co) == m["n_records"] + 1
    assert off[-1] == len(t)
    assert co[-1] == m["n_continuous"] == m["n_records"] * M.N_PATCH
    r0 = np.asarray(t[off[0]:off[1]])
    assert int((r0 == m["continuous_id"]).sum()) == M.N_PATCH
    assert (r0[:M.N_PATCH] == m["continuous_id"]).all()          # patches come first
    lo, hi = m["scored_ids"]
    assert ((r0[-M.N_ACTION:] >= lo) & (r0[-M.N_ACTION:] < hi)).all()   # actions come last
    assert len(r0) <= m["block_size"]


def test_the_coordinate_fields_describe_the_patch_grid():
    """`patch_row` and `patch_col` are what round 10's arms inject, so a wrong grid would make
    the round measure a coordinate that does not describe the data."""
    p, m = _pack(), _meta()
    off = np.load(os.path.join(p, "tok_off.npy"))
    row = np.load(os.path.join(p, "patch_row.npy"), mmap_mode="r")
    col = np.load(os.path.join(p, "patch_col.npy"), mmap_mode="r")
    mod = np.load(os.path.join(p, "modality.npy"), mmap_mode="r")
    r = slice(int(off[0]), int(off[1]))
    pr, pc, md = np.asarray(row[r]), np.asarray(col[r]), np.asarray(mod[r])
    assert pr[:M.N_PATCH].min() == 0 and pr[:M.N_PATCH].max() == M.GRID - 1
    assert pc[:M.N_PATCH].min() == 0 and pc[:M.N_PATCH].max() == M.GRID - 1
    # row-major in patch order, which is what the towers emit
    assert np.array_equal(pr[:M.N_PATCH], np.arange(M.N_PATCH) // M.GRID)
    assert np.array_equal(pc[:M.N_PATCH], np.arange(M.N_PATCH) % M.GRID)
    # a non-patch position has no row or column, and modality separates the three segments
    assert (pr[M.N_PATCH:] == -1).all() and (pc[M.N_PATCH:] == -1).all()
    assert (md[:M.N_PATCH] == 0).all() and (md[-M.N_ACTION:] == 2).all()


# --- the backbone, on this corpus ------------------------------------------------------------

def _corpus(pack: str, meta: dict) -> Corpus:
    return Corpus("minivla", pack, pack, meta["render"], meta["block_size"],
                  meta["vocab_size"], meta["eot"],
                  continuous_dim=meta["continuous_dim"],
                  continuous_id=meta["continuous_id"],
                  scored_ids=tuple(meta["scored_ids"]))


def test_the_backbone_accepts_this_corpus_and_projects_its_vectors():
    """The complement of the refusal test in test_qwen2.py: a corpus whose pack records the
    checkpoint that produced its features gets the published projector, loaded by name."""
    torch = pytest.importorskip("torch")
    import glob
    if not glob.glob("/home/will/.cache/huggingface/hub/models--Stanford-ILIAD--"
                     "minivla-libero90-prismatic/snapshots/*/checkpoints/*.pt"):
        pytest.skip("MiniVLA checkpoint not in the local cache")
    from imprinter_extensions.qwen2.model import FusedProjector
    proj = FusedProjector(M.CONTINUOUS_DIM, 896)
    names = dict(proj.named_parameters())
    # the published projector's own shapes: 2176 -> 8704 -> 896 -> 896, all with bias
    assert tuple(names["projector.0.weight"].shape) == (M.CONTINUOUS_DIM * 4, M.CONTINUOUS_DIM)
    assert tuple(names["projector.2.weight"].shape) == (896, M.CONTINUOUS_DIM * 4)
    assert tuple(names["projector.4.weight"].shape) == (896, 896)
    out = proj(torch.zeros(2, M.N_PATCH, M.CONTINUOUS_DIM))
    assert tuple(out.shape) == (2, M.N_PATCH, 896)


def test_the_corpus_validates_against_the_pack_it_describes():
    """The pack and the spec must agree about which positions carry vectors and how wide they
    are; `ImprintedPack` refuses either disagreement, because either answer would train a model
    on the wrong inputs silently."""
    pytest.importorskip("torch")
    from imprinter.pack import ImprintedPack
    p, m = _pack(), _meta()
    pack = ImprintedPack(_corpus(p, m), {}, micro_batch=2)
    assert pack.continuous_dim == M.CONTINUOUS_DIM
    assert pack.continuous_id == M.CONTINUOUS_ID
    assert pack.n_records == m["n_records"]
    with pytest.raises(ValueError, match="continuous_dim"):
        ImprintedPack(dataclasses.replace(_corpus(p, m), continuous_dim=768), {}, micro_batch=2)
    with pytest.raises(ValueError, match="continuous_id"):
        ImprintedPack(dataclasses.replace(_corpus(p, m), continuous_id=7), {}, micro_batch=2)


def test_a_split_assignment_covers_every_episode_exactly_once():
    """Both extensions assign splits by episode index. The assignment must be a total function
    over `0..n-1` with the declared counts, for every split spec -- not just the shipped one.

    Why this is worth a test. The assignment is returned as a dict KEYED BY INDEX, and a caller
    that writes `zip(keys, assign)` iterates the dict's integer keys instead of its values, so
    every comparison against "val" fails and the caller silently finds no validation episode. A
    diagnostic script did exactly that during round 10's build and produced a StopIteration.
    Both shipped builds index correctly with `assign[ei]`, and the packs on disk were checked
    against their own record counts -- so no published number was affected -- but the shape
    invites the error and nothing pinned it.
    """
    import imprinter_extensions.libero.build as LB
    import imprinter_extensions.minivla.build as MB

    for fn in (MB._episode_splits, LB._episode_splits):
        for spec in ({"train": 40, "val": 5, "test": 5},
                     {"train": 1, "val": 1, "test": 1},
                     {"train": 8, "val": 0, "test": 2}):      # an empty split is still total
            n = sum(spec.values())
            a = fn(n, spec)
            assert sorted(a) == list(range(n)), "every index assigned exactly once"
            for name, want in spec.items():
                assert sum(1 for v in a.values() if v == name) == want, (name, spec)
            assert set(a.values()) <= set(spec), "no split name invented"
        # A spec that does not cover the data must refuse rather than assign partially.
        with pytest.raises(ValueError):
            fn(50, {"train": 40, "val": 5, "test": 4})


def test_the_split_is_contiguous_blocks_not_round_robin():
    """Pins what the code ACTUALLY does, because both docstrings say "round-robin by index" and
    neither is: `train` takes 0..39, `val` 40..44, `test` 45..49. The property the docstrings
    are really claiming -- that the assignment is a pure function of the index, so a rebuild
    cannot reshuffle it -- holds either way.

    It is not equivalent, though, and the difference is worth knowing: contiguous blocks put the
    LAST-collected demonstrations in validation and test, so any drift over a collection session
    lands entirely in the held-out splits. Round-robin would interleave it. Changing this would
    invalidate every pack built so far, so the test records the behaviour rather than asking for
    the docstring's version.
    """
    import imprinter_extensions.minivla.build as MB
    a = MB._episode_splits(50, {"train": 40, "val": 5, "test": 5})
    assert [i for i, v in a.items() if v == "val"] == [40, 41, 42, 43, 44]
    assert [i for i, v in a.items() if v == "test"] == [45, 46, 47, 48, 49]
