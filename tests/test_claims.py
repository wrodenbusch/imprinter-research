"""Scope parsing, scope matching, and the declaration cross-check.

The property that matters most is the last one here: selection reproduces a claim byte-for-byte.
A primer that paraphrased its source would be a third document to keep in step with two others,
and the labels would stop meaning what the primer says they mean.
"""
import glob

import pytest

from imprinter.claims import (BACKBONES, CORPORA, CORPUS_FAMILIES, ClaimError, RoundScope, Scope,
                              check_declaration, parse, select)

DOCS = ("docs/RULES.md", "docs/MEASURED.md", "docs/GUESSES.md")
ALL_FOUR = DOCS + ("docs/COMMON.md",)


def _claims():
    return [b for d in DOCS for b in parse(d) if b.is_claim]


def _round(corpora=("dna_coding",), task="read", backbone="scratch", sites=("rotary",)):
    return RoundScope(frozenset(corpora), task, backbone, frozenset(sites))


# --- parsing -------------------------------------------------------------------------------

def test_every_label_marker_lands_in_some_block():
    """The block splitter must not drop a claim. It breaks on list items as well as blank lines,
    because consecutive bullets routinely carry separate claims with separate scopes."""
    import re
    label = re.compile(r"\*\*(RULE|MEASURED|GUESS)\b")
    for d in DOCS:
        in_blocks = sum(len(b.kinds) for b in parse(d))
        in_source = len(label.findall(open(d).read()))
        assert in_blocks == in_source, d


def test_untagged_blocks_are_universal():
    uni = [b for b in _claims() if b.scope.universal]
    assert len(uni) > 100, "most of the protocol is method and must stay universal"
    assert all(b.scope.describe() == "universal" for b in uni)


def test_a_family_name_expands_to_its_concrete_corpora():
    """A claim may say `corpus=dna`; a round declares a concrete pack. The claim still applies."""
    scoped = [b for b in _claims() if b.scope.corpus]
    assert scoped, "the grid claims are corpus-scoped"
    for b in scoped:
        assert b.scope.corpus <= set(CORPORA), f"{b.doc}:{b.line} names a non-concrete corpus"


def test_a_malformed_scope_is_refused(tmp_path):
    for body, why in (("corpus=nonsuch", "unknown corpus"),
                      ("site=nonsuch", "unknown site"),
                      ("task=nonsuch", "unknown task"),
                      ("nonsuch=dna", "unknown key"),
                      ("corpus", "not key=value"),
                      ("corpus=", "no values")):
        p = tmp_path / "d.md"
        p.write_text(f"**RULE** A claim. <!--scope {body}-->\n")
        with pytest.raises(ClaimError):
            parse(str(p))


def test_two_scopes_in_one_block_are_refused(tmp_path):
    """Ambiguity about which scope governs a claim is the one thing worse than no scope."""
    p = tmp_path / "d.md"
    p.write_text("**RULE** A claim. <!--scope site=rotary-->\nmore text <!--scope site=embed-->\n")
    with pytest.raises(ClaimError, match="scope comments in one block"):
        parse(str(p))


def test_a_legend_block_is_not_a_claim(tmp_path):
    p = tmp_path / "d.md"
    p.write_text("- **RULE** — binding, not open to disagreement. <!--scope legend-->\n")
    (block,) = parse(str(p))
    assert block.kinds == ("RULE",) and block.legend and not block.is_claim


def test_the_real_legend_is_excluded():
    """Every generated file opens by defining the three labels and explaining how the four relate.
    Those mention RULE, MEASURED and GUESS without being claims; counting them would inflate every
    file and show a round the legend as though it were method."""
    for d in ALL_FOUR:
        legend = [b for b in parse(d) if b.legend]
        assert len(legend) >= 3, f"{d} should carry at least the three label definitions"
        assert not any(b.is_claim for b in legend)
        defs = "\n".join(b.text for b in legend)
        assert "binding" in defs and "observed" in defs and "hypothesis" in defs


# --- matching ------------------------------------------------------------------------------

def test_a_universal_claim_applies_to_every_round():
    uni = Scope()
    for corpus in CORPORA:
        for backbone in BACKBONES:
            assert _round(corpora=(corpus,), backbone=backbone).applies(uni)


def test_a_site_scoped_claim_needs_the_round_to_use_that_site():
    rotary_only = Scope(site=frozenset({"rotary"}))
    assert _round(sites=("rotary",)).applies(rotary_only)
    assert _round(sites=("rotary", "embed")).applies(rotary_only)
    assert not _round(sites=("embed",)).applies(rotary_only)


def test_every_named_dimension_must_match():
    """`site=rotary backbone=pretrained` is about rotation on a pretrained model. A from-scratch
    rotary round does not need it, and a pretrained embed-only round does not either."""
    s = Scope(site=frozenset({"rotary"}), backbone=frozenset({"pretrained"}))
    assert _round(sites=("rotary",), backbone="pretrained").applies(s)
    assert not _round(sites=("rotary",), backbone="scratch").applies(s)
    assert not _round(sites=("embed",), backbone="pretrained").applies(s)


def test_a_round_spanning_two_renderings_matches_either():
    s = Scope(corpus=frozenset({"dna_coding_codon"}))
    assert _round(corpora=("dna_coding", "dna_coding_codon")).applies(s)
    assert not _round(corpora=("dna_coding",)).applies(s)


def test_pretrained_findings_are_hidden_from_scratch_rounds_and_shown_to_pretrained_ones():
    claims = _claims()
    scratch = select(claims, _round(corpora=("libero_spatial",), sites=("rotary",)))
    trained = select(claims, _round(corpora=("libero_spatial",), sites=("rotary",),
                                    backbone="pretrained"))
    assert len(trained) > len(scratch)
    gained = [b for b in trained if b not in scratch]
    assert gained and all("pretrained" in b.scope.backbone for b in gained)


def test_claims_stay_in_their_original_order():
    """Order now comes from each claim's `origin` marker, not its position in whichever file it
    landed in: the protocol is a workflow and partitioning by kind would otherwise shuffle the
    stages. Protocol claims sort before route claims, and within each, by original line."""
    from imprinter.claims import all_claims
    cs = all_claims(DOCS)
    assert cs == sorted(cs, key=lambda c: c.sort_key)
    protocol = [c for c in cs if c.origin.startswith("protocol:")]
    assert protocol == [c for c in cs[:len(protocol)]], "protocol claims come first"
    lines = [int(c.origin.split(":")[1].split(" ")[0]) for c in protocol]
    assert lines == sorted(lines), "protocol claims keep their stage order"


# --- the declaration is refused when it could not match anything --------------------------

def test_an_unknown_corpus_or_site_is_refused_not_silently_unmatched():
    with pytest.raises(ClaimError, match="not known"):
        RoundScope(frozenset({"nonsuch"}), "read", "scratch", frozenset({"rotary"}))
    with pytest.raises(ClaimError, match="imprinter.spec.Site"):
        RoundScope(frozenset({"dna_coding"}), "read", "scratch", frozenset({"nonsuch"}))
    with pytest.raises(ClaimError, match="task"):
        RoundScope(frozenset({"dna_coding"}), "nonsuch", "scratch", frozenset({"rotary"}))
    with pytest.raises(ClaimError, match="backbone"):
        RoundScope(frozenset({"dna_coding"}), "read", "nonsuch", frozenset({"rotary"}))
    with pytest.raises(ClaimError, match="not known"):
        RoundScope(frozenset(), "read", "scratch", frozenset({"rotary"}))


# --- the cross-check, in both directions --------------------------------------------------

class _Coord:
    def __init__(self, site): self.site = type("S", (), {"value": site})()


class _Corpus:
    def __init__(self, name): self.name = name


class _Spec:
    def __init__(self, corpus, sites, task="read"):
        self.corpus, self.coordinates, self.task = _Corpus(corpus), [_Coord(s) for s in sites], task


def test_check_warns_when_the_specs_use_a_site_the_declaration_omits():
    specs = [_Spec("dna_coding", ["rotary", "embed"])]
    (w,) = check_declaration(_round(sites=("rotary",)), specs)
    assert "embed" in w and "omits" in w


def test_check_warns_when_the_declaration_names_a_site_no_spec_uses():
    specs = [_Spec("dna_coding", ["rotary"])]
    (w,) = check_declaration(_round(sites=("rotary", "qk_sum")), specs)
    assert "qk_sum" in w and "no spec uses" in w


def test_check_warns_on_a_corpus_mismatch_in_both_directions():
    assert any("omits" in w for w in check_declaration(
        _round(corpora=("dna_coding",)), [_Spec("dna_coding_codon", ["rotary"])]))
    assert any("no spec reads" in w for w in check_declaration(
        _round(corpora=("dna_coding", "dna_both")), [_Spec("dna_coding", ["rotary"])]))


def test_check_warns_on_a_task_mismatch():
    specs = [_Spec("dna_coding", ["rotary"], task="classify")]
    assert any("task" in w for w in check_declaration(_round(sites=("rotary",)), specs))


def test_an_agreeing_declaration_warns_about_nothing():
    specs = [_Spec("dna_coding", ["rotary"]), _Spec("dna_coding", ["rotary", "embed"])]
    assert check_declaration(_round(sites=("rotary", "embed")), specs) == []


def test_the_check_runs_against_a_real_campaign_on_disk():
    """libero-r11's six arms are all rotary over the robot pack, which is what it declares."""
    from imprinter.spec import Spec
    files = sorted(glob.glob("campaigns/libero-r11/specs/*.json"))
    if not files:
        pytest.skip("libero-r11 specs absent")
    specs = [Spec.from_json(open(f).read()) for f in files]
    declared = RoundScope(frozenset({"libero_spatial"}), "read", "scratch", frozenset({"rotary"}))
    assert check_declaration(declared, specs) == []


# --- the property the whole design rests on -----------------------------------------------

def test_selection_reproduces_a_claim_byte_for_byte():
    """A selected claim must be the source's bytes, not a paraphrase: the scope marker is the
    only thing removed, and the label, the round annotation and the `(enforced: …)` note all
    survive. Tagging the documents must not have altered a single claim."""
    import re
    strip = re.compile(r" ?<!--\s*scope\s+[^>]*?-->")
    for d in DOCS:
        src = open(d).read()
        for b in parse(d):
            assert "<!--" not in b.text, f"{d}:{b.line} leaked a comment into the claim text"
            assert b.text in strip.sub("", src), f"{d}:{b.line} is not verbatim in the source"


def test_tagging_changed_nothing_but_the_markers():
    """Re-deriving the untagged document from the tagged one reproduces claims exactly; this is
    what lets the tagging pass be reviewed as metadata rather than as an edit."""
    import re
    strip = re.compile(r" ?<!--\s*scope\s+[^>]*?-->")
    for d in DOCS:
        stripped = strip.sub("", open(d).read())
        assert "<!--scope" not in stripped
        for marker in ("**RULE**", "**MEASURED**", "**GUESS**"):
            assert stripped.count(marker) == open(d).read().count(marker)


def test_enforcement_notes_survive_selection():
    """`(enforced: …)` is what separates a rule the harness refuses on from an honour-system one.
    Losing it in selection would silently promote every rule."""
    enforced = [b for b in _claims() if "(enforced" in b.text]
    assert len(enforced) > 25
    sel = select(_claims(), _round(sites=("rotary", "embed", "qk_sum", "logit_bias")))
    assert sum(1 for b in sel if "(enforced" in b.text) > 25


# --- the four standing files ---------------------------------------------------------------

def test_the_three_kind_files_are_a_complete_and_disjoint_partition():
    """Every claim appears in exactly one kind file. "Complete record" is the promise each file's
    header makes, and a claim in two files would be a claim that can be edited in one and not the
    other."""
    from imprinter.claims import all_claims
    per_file = {d: [c for c in all_claims((d,))] for d in DOCS}
    for d, cs in per_file.items():
        kind = {"docs/RULES.md": "RULE", "docs/MEASURED.md": "MEASURED",
                "docs/GUESSES.md": "GUESS"}[d]
        assert cs and all(c.kind == kind for c in cs), f"{d} holds only {kind} claims"
    texts = [(c.kind, c.text) for cs in per_file.values() for c in cs]
    assert len(texts) == len(set(texts)), "a claim appears in two kind files"


def test_common_is_exactly_the_universal_subset_verbatim():
    """COMMON is a view, not a fifth record. Every claim in it must be byte-identical to its copy
    in a kind file, or the two will drift and a researcher will have read the stale one."""
    from imprinter.claims import all_claims
    record = {(c.kind, c.text) for c in all_claims(DOCS)}
    universal = {(c.kind, c.text) for c in all_claims(DOCS) if c.scope.universal}
    common = {(c.kind, c.text) for c in all_claims(("docs/COMMON.md",))}
    assert common == universal, "COMMON is not exactly the universal subset"
    assert common <= record, "COMMON holds a claim that is in no kind file"


def test_regeneration_is_idempotent():
    """The generator's own output must be a fixed point, or every run produces a diff and nobody
    can tell a real edit from churn."""
    from tools.build_primers import build
    files = build(DOCS)
    for path, body in files.items():
        assert body == open(path).read(), f"{path} is not a fixed point of the generator"


def test_the_old_paths_are_stubs_that_point_at_the_four():
    """Claims cite `docs/ROUTES.md` in their own text, and claim text is never rewritten — so the
    old paths have to keep resolving. The stubs are what make those citations land somewhere."""
    for old in ("docs/AUTORESEARCH-PROTOCOL.md", "docs/ROUTES.md"):
        body = open(old).read()
        assert len(body.split()) < 120, f"{old} should be a pointer, not a document"
        assert not [b for b in parse(old) if b.is_claim], f"{old} still holds claims"
        assert "COMMON.md" in body and "RULES.md" in body


def test_every_claim_keeps_a_scope_marker_or_is_universal():
    """A claim that lost its marker in generation would silently become universal and be shown to
    every round."""
    from imprinter.claims import all_claims
    for c in all_claims(DOCS):
        if c.scope.universal:
            assert c.scope_raw == ""
        else:
            assert c.scope_raw, f"{c.origin} is scoped but carries no marker"


def test_every_claim_records_where_it_came_from():
    from imprinter.claims import all_claims
    for c in all_claims(DOCS):
        assert c.origin.startswith(("protocol:", "routes:")), c.origin
        assert " § " in c.origin, f"{c.origin} has no section"


def test_the_record_holds_every_claim_the_originals_had():
    """Pinned counts, because the generator rewrites all four files on every run and a dropped
    claim would otherwise be invisible. Verified once against the pre-partition documents at
    commit 6b5e750: all 185 claim texts appear there verbatim, and the 7-marker difference from
    the originals' 192 is exactly the legend blocks, which are definitions rather than claims.

    If you add or retire a claim, update these numbers in the same commit and say which.

    **185 -> 223 on 2026-10-30**: thirty-six added, two recovered. The last is the
    seed-headroom rule: four briefs told a researcher to add seeds where a result was
    unclear while their campaigns pinned a seed list the first family spent entirely.

    Added, all from re-reading rounds 6 and 12 off disk (``docs/RESULTS.md``, "Rounds 6 and 12,
    every arm, re-read from disk"): a MEASURED that exactly one of five routes works on DNA
    language modelling; a MEASURED narrowing "a coordinate table buys a little whatever is in it"
    to round 7's classification task, since all nine of round 6's shuffled controls are null; a
    GUESS recording how close that comes to refuting the capacity hypothesis and naming the one
    control that would finish it; and a GUESS, scoped to Python, that its schedule may be as
    short as DNA's turned out to be. Then two more, later the same day, when the period-curve
    researcher pointed out that FIVE of round 6's nine shuffled controls are rotary with
    `learned=False` -- a built model puts a period-3 rotary arm at one extra parameter out of
    14,164,224, so those five were never capacity controls and the claim narrows to four
    small-table nulls. The second records what the capacity hypothesis therefore has to claim:
    0.0433% more parameters for 7% of the loss is a 160x leverage, so it cannot mean "more
    parameters help".

    Then three more when a gate review refused the round those two were written for. The GUESS
    "a coordinate table buys a little whatever is in it" is now MEASURED DEAD on chorales --
    eight routes, fresh seeds, held-out test, every empty table a small cost rather than a small
    benefit -- plus a MEASURED note that a shuffled arm controls only for the coordinate it
    actually shuffled, and a RETRACTION in GUESSES.md of the same morning's claim that no arm in
    the project had ever run an empty-table control. It had run four times; `shuffled_field`
    permutes among token POSITIONS, not among the alphabet, which the retraction records.

    Then two more when re-reading protein's confirmation showed the same thing there and larger:
    nine emptied structural coordinates make the model +0.04822 nats WORSE than `dihedral` alone
    (t +9.20), a penalty bigger than the entire confirmed chorale effect. With that the GUESS is
    dead on every corpus that has ever tested it. The second records why it stayed hidden -- the
    arm was scored against the BASELINE, where it reads -0.27094 and looks like a large gain,
    rather than against the arm it controls for, where it is a cost. A control read against the
    wrong reference can invert its sign.

    Then five more from a gate review's remaining defects and a researcher's reading of them:
    three RULES -- that `max_iters` is not the schedule and a floor does not transfer across
    decay horizons; that a `constant` control bounds machinery cost (about zero) rather than
    learnability, since one zero-init row is a global embedding bias the token-embedding matrix
    already absorbs; and that a control is scored against the arm it controls for. Plus two
    MEASURED on chorale same-seed non-determinism: the drift is schedule-dependent (RMS gap
    0.00315 at 1,200 steps, 0.00673 at 2,500, step 0 identical in all ten pairs, so it is kernel
    reduction order), and the BARE BASELINE is the least stable arm in the family -- sd 0.00731
    against beat_emb's 0.00326 -- which converts the standing GUESS about arm-vs-arm robustness
    into a measured result.

    Then two more RULES from a run that HUNG: wrap every run in a timeout, because imprint train
    checks completion on exit but has no watchdog, so a hang holds a card indefinitely and
    reports nothing (a 47.8M chorale baseline sat at 100% CPU, 0% GPU, forty minutes, zero-byte
    log, while its siblings each finished in 220-250 s); and a readable log is not proof a run
    finished, the reading-side twin of "a clean exit is not proof" -- an in-flight run's best
    value is a minimum over fewer milestones and biased high, and reading one mid-measurement put
    a baseline on the wrong side of a reported comparison.

    Then two MEASURED from the period-curve round's first family, which overturned a result this
    project had published: read at step 2,500 those runs reproduce round 6 almost exactly, and by
    step 6,000 period 3 retains 70% of its effect while period 3.5 retains none and reverses
    sign. So round 6's headline is an overestimate rather than a lower bound, its second finding
    was a transient, and "worth nothing early and everything late" runs the OTHER way on this
    corpus. The second claim keeps two incidentals: the rotary start-in-a-hole cost is +0.0003
    nats at step 0 paid equally by every period, and `still_moving` is true by construction at any
    schedule sized to bracket its own optimum.

    Then two RULES from a third gate review, which found a proposed campaign to be round 6's
    campaign under a different extractor name -- same corpus bytes, geometry, schedule and seeds,
    arms differing only in that `field{"name": "phase21"}` is the index mod 21 and 21/3.5 is an
    integer, so it is the same rotation as `seq` at period 3.5. Run tools/already_run.py on every
    arm spec before writing a brief, because equivalence is not textual; and if the brief's
    MOTIVATION states the number the round would measure, the round is redundant -- that brief
    cited the answer at its own lines 9-10. Then one more: rebuilding a pack to fix its
    METADATA invalidates every cached coordinate and every spec hash built against it, because a
    pack is content-addressed over all its files -- so a corrected field in meta.json changes the
    corpus identity though no token moved, and every subsequent run fails CacheMissing until
    imprint build is re-run. Then two more, both about mistaking a healthy thing for a broken
    one: never pipe a command whose exit code you need, because a pipeline reports its LAST
    element's status (three instances in one session across two agents -- a wait that had timed
    out looked complete, a pytest that refused an argument looked successful, a raised ClaimError
    vanished); and a run that has just started looks exactly like one that has died, so read the
    log's modification time and the process table before calling it dead. Then four from the
    vision round's two gate passes: check_arm does not run validate(), so "passes check_arm" and
    "builds" are different claims; a binned embedding over N distinct values with N bins IS a
    lookup table whatever the values are labelled, so two arms differing only by a monotone
    relabelling are the same computation; cells_torch CLAMPS, so a binned table is defined for
    every value and off-range position is misaligned rather than undefined; and across a grid-size
    change each 2-D delivery preserves exactly one of relative adjacency or absolute alignment,
    which makes the ordering on a next-token loss predictable by arithmetic. One RULE was also
    REPLACED rather than added -- the timeout rule, which had claimed imprint train has no
    watchdog and told researchers to wrap their runs: false on the queue path, which has a
    900-second stall watchdog, and impossible there, since the harness builds the job command
    itself. And one Stage 2 claim: a single rotary plane cannot express "directly above" because
    that is the phase-unwrapping problem, unambiguous only within one wavelength.

    Recovered: the two schedule RULES were hand-written into ``docs/RULES.md`` with no origin
    marker, so the parser never counted them -- they sat in a GENERATED file as untracked prose,
    and a routine regeneration deleted them along with their table. They now carry markers. The
    table moved to ``docs/RESULTS.md``, which nothing generates, and ``build_primers.py`` now
    refuses to write when regeneration would eat one.
    """
    from imprinter.claims import all_claims
    cs = all_claims(DOCS)
    kinds = {k: sum(1 for c in cs if c.kind == k) for k in ("RULE", "MEASURED", "GUESS")}
    assert len(cs) == 223, f"claim count moved to {len(cs)}"
    assert kinds == {"RULE": 116, "MEASURED": 76, "GUESS": 31}, kinds
    assert sum(1 for c in cs if c.scope.universal) == 161
