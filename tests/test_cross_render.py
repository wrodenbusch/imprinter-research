"""Comparing two renderings of one corpus: bases against codons.

A cross-render family used to be unbuildable, and the two halves of the refusal asked for
opposite things. ``Family.validate`` required that some contrast naming a differently-packed arm
declare a ``mask``; ``stats.score`` raised NotImplementedError for any contrast that had one. So
round 12 -- does triplet tokenisation, the genetics field's own answer to reading frame, beat or
combine with round 6's confirmed period-3 rotation -- could not be expressed at all.

``Corpus.unit_scale`` plus ``scored_span`` replace the declaration with a check: the scored
atomic units have a closed form, and the harness compares them itself.
"""
import dataclasses

import pytest

from imprinter.campaign import Campaign
from imprinter.spec import Corpus, Spec
from imprinter.stats.family import Contrast, Family, Floor, Hypothesis
from tests.refs import spec_depth as depth, spec_seq as seq

BASE_SPAN, CODON_SPAN = (5, 198), (1, 66)


def _corpus(name, pack, span, scale, block=200):
    return Corpus(name, pack, pack, "nucleotides", block, 8, 4,
                  scored_span=span, unit_scale=scale)


def base_corpus():
    return _corpus("dna_coding", "/packs/coding", BASE_SPAN, 1)


def codon_corpus():
    return _corpus("dna_coding_codon", "/packs/codon", CODON_SPAN, 3, block=66)


def _spec(corpus, *coords):
    from tests.refs import GEOM, SCHED
    return Spec(corpus, GEOM, SCHED, tuple(coords) or (seq(),), name=corpus.name)


def _family(arms, metric="val_nats_page"):
    return Family("c", Hypothesis("h", "mean('x') < 0"), arms,
                  (Contrast("b", "a", metric=metric, label="x"),), (0, 1, 2),
                  Floor("declared", 0.1152))


# --- the closed form ---------------------------------------------------------------------------

def test_the_closed_form_agrees_with_the_generators_element_by_element_derivation():
    """``campaigns/make_round12_dna.py`` derives both streams' scored bases by building the
    lists and asserting they are equal. ``scored_units`` claims the same thing in closed form,
    and the acceptance check trusts the closed form -- so the two must agree, or the harness is
    verifying something other than what the round's author verified by hand."""
    # the generator's long way, verbatim (make_round12_dna.py:14-17)
    cp = list(range(CODON_SPAN[0], CODON_SPAN[1] - 1))
    cbases = [b for k in (p + 1 for p in cp) for b in (3 * k, 3 * k + 1, 3 * k + 2)]
    bp = list(range(BASE_SPAN[0], BASE_SPAN[1] - 1))
    gen_base = [p + 1 for p in bp]
    assert gen_base == cbases, "the generator's own premise"

    assert base_corpus().scored_units() == (6, 198)
    assert codon_corpus().scored_units() == (6, 198)
    # the closed interval is exactly the explicit list, not merely the same length
    assert list(range(*base_corpus().scored_units())) == gen_base
    assert list(range(*codon_corpus().scored_units())) == cbases
    assert len(gen_base) == 192


def test_a_corpus_with_no_span_scores_no_defined_units():
    assert dataclasses.replace(base_corpus(), scored_span=None).scored_units() is None


def test_unit_scale_defaults_to_one_so_every_older_corpus_is_unchanged():
    """The default has to be the identity, because every corpus predating cross-render
    comparison has a token that IS the unit."""
    c = Corpus("x", "/p", "/p", "r", 200, 8, 4, scored_span=(0, 10))
    assert c.unit_scale == 1 and c.scored_units() == (1, 10)


def test_a_scale_without_a_span_is_refused():
    """A scale is only ever read through scored_units(), which is None without a span, so a
    scale on its own expresses nothing while looking like it bought a comparison."""
    bad = dataclasses.replace(base_corpus(), scored_span=None, unit_scale=3)
    codes = [f.code for f in _spec(bad).validate() if f.level == "error"]
    assert "UNIT_SCALE_NEEDS_SPAN" in codes


def test_a_scale_below_one_is_refused():
    bad = dataclasses.replace(base_corpus(), unit_scale=0)
    codes = [f.code for f in _spec(bad).validate() if f.level == "error"]
    assert "UNIT_SCALE_RANGE" in codes


# --- the family-level acceptance check -------------------------------------------------------

def test_a_cross_render_family_whose_arms_score_the_same_units_is_accepted():
    fam = _family({"a": _spec(base_corpus()), "b": _spec(codon_corpus(), seq(), depth())})
    assert fam.validate() == []


def test_a_cross_render_family_whose_arms_score_different_units_is_refused():
    """One base off is enough: the whole point is that the two losses are over the same data."""
    off = dataclasses.replace(codon_corpus(), scored_span=(1, 65))
    fam = _family({"a": _spec(base_corpus()), "b": _spec(off, seq(), depth())})
    p = fam.validate()
    assert any("atomic units" in x for x in p), p
    assert any("[6, 195)" in x and "[6, 198)" in x for x in p), p


def test_a_cross_render_family_with_no_scored_span_is_still_refused():
    """The old refusal was right that losses are not comparable across renders; what changed is
    only that there is now a way to show they are."""
    naked = dataclasses.replace(codon_corpus(), scored_span=None, unit_scale=1)
    fam = _family({"a": _spec(base_corpus()), "b": _spec(naked, seq(), depth())})
    p = fam.validate()
    assert any("no scored_span" in x for x in p), p


def test_a_cross_render_family_scored_per_token_is_refused():
    """A codon token and a base token are different units. The two streams' order-0 entropies
    already differ by ~20 millinats/base -- ten times round 6's whole effect -- so a per-token
    comparison reports the tokenisation rather than the model."""
    arms = {"a": _spec(base_corpus()), "b": _spec(codon_corpus(), seq(), depth())}
    p = _family(arms, metric="val_nats_tok").validate()
    assert any("per RECORD and not per token" in x for x in p), p
    # and the page metrics are the ones that pass. `test_nats_page` needs split="test" too --
    # a separate, older check requires the declared split and the metric actually read to agree.
    assert _family(arms, metric="val_nats_page").validate() == []
    on_test = Family("c", Hypothesis("h", "mean('x') < 0"), arms,
                     (Contrast("b", "a", metric="test_nats_page", split="test", label="x"),),
                     (0, 1, 2), Floor("declared", 0.1152))
    assert on_test.validate() == []


def test_a_single_render_family_is_untouched_by_any_of_this():
    """Round 6's confirmed result is a single-stream family scored on val_nats_tok, and must
    stay exactly as acceptable as it was: the page-metric rule applies only across renders."""
    c = base_corpus()
    fam = _family({"a": _spec(c), "b": _spec(c, seq(), depth())}, metric="val_nats_tok")
    assert fam.validate() == []
    # also with no span at all, which is every family before round 12
    n = dataclasses.replace(c, scored_span=None)
    assert _family({"a": _spec(n), "b": _spec(n, seq(), depth())},
                   metric="val_nats_tok").validate() == []


# --- the campaign side ------------------------------------------------------------------------

def _campaign(primary, alts, tmp_path):
    from tests.refs import GEOM, SCHED
    return Campaign("c", str(tmp_path), primary, GEOM, SCHED, 1.0, 0.1, (0, 1, 2),
                    floors={"declared": 0.1152}, alt_corpora=tuple(alts))


def test_an_arm_may_read_any_corpus_the_campaign_permits(tmp_path):
    c = _campaign(base_corpus(), [codon_corpus()], tmp_path)
    assert c.check_arm(_spec(base_corpus())) == []
    assert c.check_arm(_spec(codon_corpus())) == []


def test_an_arm_reading_a_corpus_the_campaign_does_not_permit_is_refused(tmp_path):
    c = _campaign(base_corpus(), [], tmp_path)
    p = c.check_arm(_spec(codon_corpus()))
    assert p and "not one this campaign permits" in p[0]


def test_an_alternate_corpus_must_be_aligned_with_the_primary(tmp_path):
    """``alt_corpora`` exists to permit a second RENDERING of the same data, not a second
    dataset. Without this the field would be a hole in the very control it sits beside."""
    off = dataclasses.replace(codon_corpus(), scored_span=(1, 65))
    p = _campaign(base_corpus(), [off], tmp_path).problems()
    assert any("scores atomic units" in x for x in p), p

    naked = dataclasses.replace(codon_corpus(), scored_span=None, unit_scale=1)
    p = _campaign(base_corpus(), [naked], tmp_path).problems()
    assert any("declares no scored_span" in x for x in p), p

    assert _campaign(base_corpus(), [codon_corpus()], tmp_path).problems() == []


def test_an_empty_alt_corpora_is_omitted_from_the_pinned_terms(tmp_path):
    """Adding a field to Campaign would otherwise move EVERY campaign's terms id and break
    every pin at once, including a campaign that is training at the time -- whose next run
    would be refused for terms nobody changed. A since-3 field is omitted while it holds its
    default; one that is SET is present, so the pin still covers it."""
    from imprinter.campaign import terms
    plain = _campaign(base_corpus(), [], tmp_path)
    assert "alt_corpora" not in terms(plain)
    used = _campaign(base_corpus(), [codon_corpus()], tmp_path)
    assert "alt_corpora" in terms(used)
    from imprinter.campaign import terms_id
    assert terms_id(plain) != terms_id(used)


def test_a_default_unit_scale_is_omitted_but_a_real_one_is_pinned(tmp_path):
    """Same guarantee one level down: ``unit_scale`` lives on the Corpus, which the campaign
    terms serialise in full, so a default must not appear or the pins move."""
    from imprinter.campaign import terms
    plain = _campaign(dataclasses.replace(base_corpus(), scored_span=None), [], tmp_path)
    assert "unit_scale" not in terms(plain)["corpus"]
    scaled = _campaign(codon_corpus(), [], tmp_path)
    assert terms(scaled)["corpus"]["unit_scale"] == 3


# --- round 12 itself --------------------------------------------------------------------------

@pytest.mark.parametrize("camp", ["dna-r12", "dna-r12-confirm"])
def test_round_twelves_five_arms_are_acceptable_to_both_of_its_campaigns(camp):
    """The round shipped unrunnable: all five arms were refused, the two codon arms because a
    single-corpus campaign cannot express a cross-render round at all."""
    import glob
    import os
    from tests.refs import REPO
    c = Campaign.load(os.path.join(REPO, "campaigns", camp, "campaign.json"))
    assert c.problems() == []
    files = sorted(glob.glob(os.path.join(REPO, "campaigns", "dna-r12", "specs", "*.json")))
    assert len(files) == 5, files
    for f in files:
        s = Spec.from_json(open(f).read())
        if c.adopt_schedule:
            s = dataclasses.replace(s, schedule=c.schedule)
        assert c.check_arm(s) == [], (camp, os.path.basename(f), c.check_arm(s))


@pytest.mark.parametrize("camp", ["dna-r12", "dna-r12-confirm"])
def test_round_twelves_floor_is_in_page_units(camp):
    """0.0006 was measured as nats per BASE and this round's only honest metric is nats per
    RECORD, so the floor had to be converted: 192 scored bases per record, 0.0006 x 192 =
    0.1152. The shipped value was the per-base one, declaring a resolution 192x finer than the
    measurement supports -- which is how noise passes as a finding."""
    import os
    from tests.refs import REPO
    c = Campaign.load(os.path.join(REPO, "campaigns", camp, "campaign.json"))
    assert c.floors == {"declared": 0.1152}, c.floors
    lo, hi = c.corpus.scored_units()
    assert hi - lo == 192
    assert c.floors["declared"] == pytest.approx(0.0006 * (hi - lo))
