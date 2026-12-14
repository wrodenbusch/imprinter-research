"""Bach's four-part chorales as a "fields" structure: the dataset behind Music Transformer's
per-token-coordinate ablation.

Why this exists. Music Transformer (Huang et al., arXiv:1809.04281) runs an ablation on this
exact dataset and split, which makes it a place to compare routes for feeding a model
per-token information. Its table, read from the paper's own text (note-wise validation NLL):

    Transformer baseline (5L, 256 hidden, 256 att, 8 heads)          0.417
    + CONCATENATED positional sinusoids                              0.398
    + concatenated sinusoids and instrument labels                   0.370
    Relative Transformer (5L, 512 hidden, 512 att)                   0.357
    Relative + concatenated sinusoids and instrument labels          0.347

**Do not use 0.417 - 0.357 as the gain from relative attention.** It is confounded: that row
also doubles the model, from 256 hidden and 256 attention to 512 and 512. A campaign here spent
three rounds treating 0.060 as the attention-route effect to beat, and it is not one. Two
further mismatches make the rows non-comparable to ours: their extra sinusoids are
*concatenated* to the input rather than added to the embedding, and their baseline is a
standard Transformer, which already has positional encoding.

That last point bites hardest, because **this harness's model has no positional input except
the imprinter** (model.py's first line). An arm with no coordinates is position-free -- not a
baseline transformer -- so a coordinate measured against it is measured against nothing. The
large early effects on this corpus (a token-distance bias worth 0.203 nats) are mostly a
position-free model acquiring position, which is why the same bias is worth 0.013 once real
coordinates are present. Campaigns here compare against an arm carrying ``seq`` on fixed
geometric rotary planes, the encoding a standard transformer has.

What remains useful is the dataset and the split: four parts, a sixteenth-note grid, small
enough to run an experiment in minutes, and a published ablation showing that *some* way of
telling the model where it is on the timing-and-voice grid matters a great deal. Comparisons
between our own arms, with the model held fixed, are the measurements; the paper's column is
context.

The serialisation. A chorale is a grid of sixteenth-note steps by four voices (soprano, alto,
tenor, bass, in that order: their pitch ranges descend). One token is one voice's pitch at one
step, written step-major, so token ``4t + v`` is voice ``v`` at step ``t``. Every coordinate
here is therefore a function of position -- voice is ``index % 4``, step is ``index // 4``,
beat-in-bar is ``step % 16`` -- which means none of them can leak the future and the campaign is
a clean test of routes and representations rather than of information content.

Data and licence. ``Jsb16thSeparated.npz`` from github.com/czhuang/JSB-Chorales-dataset (the
Boulanger-Lewandowski split, 229 / 76 / 77 pieces), float16 MIDI pitches with NaN for a resting
voice. **Bach's music is public domain, but that repository carries no licence and the terms of
the encoding are UNVERIFIED**, so this corpus is for research here and must not be
redistributed.

``LICENCE`` is a declaration, not a mechanism, and it is worth being exact about what enforces
it. ``imprint publish`` refuses to upload data (PUBLISH_LICENCE) when the **campaign's**
``data_licence`` does not permit it -- not when this dict does. A campaign using this corpus
must therefore pass ``data_licence=LICENCE``; the fail-safe is that a campaign which passes
nothing also refuses, since an empty licence is not a permitting one. There is no chorale
campaign yet, so nothing reads this dict in anger: the first one to exist must wire it, and
copying a protein campaign's ``make_specs.py`` would carry CATH's permissive licence and
publish someone else's unlicensed encoding under a correct-looking attribution. That is the
trap this paragraph exists to name.

The corpus has no ``hf://`` source: the bytes are not republished, so a campaign points at a
locally built pack and the ``Corpus`` is not content-addressed.
"""
from __future__ import annotations

from imprinter import api

#: Per-token fields the pack carries beside the tokens. All three are functions of the token's
#: position (see the serialisation above); they are materialised so the built-in ``field``
#: extractor can read them, exactly as the CATH pack does.
FIELDS = {"voice": 1, "step": 1, "beat": 1}
#: One token is one voice's pitch at one sixteenth-note step.
RENDER = "voice-steps"
SOURCE_URL = "https://github.com/czhuang/JSB-Chorales-dataset/raw/master/Jsb16thSeparated.npz"
LICENCE = {"spdx": "other", "redistributable": False,
           "attribution": "J. S. Bach, public domain. Encoding: JSB-Chorales-dataset "
                          "(github.com/czhuang/JSB-Chorales-dataset), no licence stated; the "
                          "Boulanger-Lewandowski split. Terms of the encoding UNVERIFIED, so the "
                          "data is not redistributed.",
           "tags": ["music", "symbolic-music", "chorales"]}


@api.format(api=1, version=1, render=RENDER, layout="fields")
def chorale_pack(corpus):
    from imprinter.formats.fields import FieldStructure
    return FieldStructure.open(corpus.structure, corpus.pack, FIELDS)


from imprinter_extensions.chorale.build import build_pack  # noqa: E402

chorale_pack.build = build_pack
