"""Round 12: does the field's own answer to reading frame beat ours, or combine with it?"""
import dataclasses, json, os, sys
sys.path.insert(0, "/home/will/imprinter-work/wt-dash")
from imprinter.spec import (Coordinate, Corpus, ExtractorRef, Geometry, InferenceMode,
                            InferenceRule, Kind, Provenance, RotaryAllocation, Schedule, Site,
                            Spec, _to_jsonable)
P = "/mnt/ai/imprinter/packs/dna"
bm = json.load(open(f"{P}/coding/meta.json"))
cm = json.load(open(f"{P}/coding_codon/meta.json"))

# The spans, worked out and asserted rather than guessed: both streams score EXACTLY bases 6..197
# (0-indexed), 192 bases. y[p] predicts token p+1, and a span [lo,hi) scores p in [lo, hi-1).
BASE_SPAN, CODON_SPAN = (5, 198), (1, 66)
cp = list(range(CODON_SPAN[0], CODON_SPAN[1] - 1))
cbases = [b for k in (p + 1 for p in cp) for b in (3 * k, 3 * k + 1, 3 * k + 2)]
bp = list(range(BASE_SPAN[0], BASE_SPAN[1] - 1))
assert [p + 1 for p in bp] == cbases, "the two streams must score identical bases"
print(f"  both streams score bases {cbases[0]}..{cbases[-1]} ({len(cbases)} bases)")

BASE = Corpus("dna_coding", f"{P}/coding", f"{P}/coding", "nucleotides", 200,
              bm["vocab_size"], bm["eot"],
              format="imprinter_extensions.dna:dna_coding_pack", scored_span=BASE_SPAN)
# unit_scale=3: one codon token spans three bases, which is what makes CODON_SPAN comparable
# with BASE_SPAN at all. Corpus.scored_units() turns each span into the base interval it covers
# and the harness refuses the family unless they agree -- see the assertion above, which this
# field lets the harness repeat for itself instead of taking this script's word for it.
CODON = Corpus("dna_coding_codon", f"{P}/coding_codon", f"{P}/coding_codon", "codons",
               cm["block_size"], cm["vocab_size"], cm["eot"],
               format="imprinter.formats.fields:fields_pack", scored_span=CODON_SPAN,
               unit_scale=3)

# Content-address both corpora HERE, so the campaign's copy and the arms' copies are the same
# object. Round 12 shipped with fingerprints on the campaign's corpus and none on the specs',
# and with scored_span on the specs' and none on the campaign's, so check_arm refused all five
# arms with "corpus 'dna_coding' is not the campaign's 'dna_coding'" -- two corpora of one name
# differing in fields the message did not print. One definition, used by both, cannot drift.
from imprinter.share import data_files
BASE = dataclasses.replace(BASE, files=data_files(BASE))
CODON = dataclasses.replace(CODON, files=data_files(CODON))
assert BASE.scored_units() == CODON.scored_units() == (6, 198), \
    (BASE.scored_units(), CODON.scored_units())
GEOM = Geometry(8, 4, 384)
SCHED = Schedule(records_per_step=48, token_budget=16384, max_iters=2500, learning_rate=8e-4,
                 min_lr=8e-5, warmup_iters=100, lr_decay_iters=2500, eval_interval=100,
                 eval_records=3750, weight_decay=0.1, grad_clip=1.0, betas=(0.9, 0.95),
                 lr_smoked=True, compile=False, micro_batch=48, eval_test_records=0,
                 keep_checkpoints="best")

def seq(base=10000.0):
    return Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                      RotaryAllocation(planes=16, spectrum="geometric", base=base,
                                       presence=False, learned=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=1,
                      why="the position encoding a standard transformer has")

def rot(name, period, why, extract=None):
    return Coordinate(name, extract or ExtractorRef("seq"), Kind.CYCLIC, Site.ROTARY,
                      RotaryAllocation(planes=1, spectrum="period", period=float(period),
                                       presence=False, learned=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE), width=1,
                      # `range` IS the declared period for a CYCLIC rotary coordinate; the
                      # harness refuses without it (PERIOD_UNDECLARED) so a cyclic value cannot
                      # silently alias against a period nobody wrote down.
                      range=int(period) if float(period).is_integer() else int(period) + 1,
                      why=why)

ARMS = {
  "base":        (BASE,  (seq(),)),
  "base_codon":  (BASE,  (seq(), rot("codon_rot", 3,
                    "round 6's CONFIRMED winner: period-3 rotation on the base stream, worth "
                    "-2.35 millinats on held-out test data at 5/5 seeds"))),
  "base_p7":     (BASE,  (seq(), rot("period7_rot", 7,
                    "the matched-capacity meaningless control: coprime with 3, identical cost. "
                    "On DNA CLASSIFICATION this matched the codon period exactly (-0.03 points), "
                    "so it must be carried here too"))),
  "codon":       (CODON, (seq(),)),
  "codon_helix": (CODON, (seq(), rot("helix_rot", 3.5,
                    "the COMBINED case: triplet tokenisation plus a helical rotation at 3.5 "
                    "codons (10.5 bases). Tokenisation cannot express a period longer than one "
                    "token, so this is the coordinate carrying what the tokenisation cannot"))),
}
out = "campaigns/dna-r12/specs"
os.makedirs(out, exist_ok=True)
specs = {}
for name, (corpus, coords) in ARMS.items():
    s = Spec(corpus, GEOM, SCHED, coords, task="read", name=f"dna_r12_{name}")
    bad = [f"{f.code}" for f in s.validate() if f.level == "error"]
    open(f"{out}/{name}.json", "w").write(s.to_json() + "\n")
    specs[name] = s
    print(f"  {name:12s} {s.arm_id()}  {corpus.name:17s} span {corpus.scored_span}  "
          + ("ERRORS " + str(bad) if bad else "ok"))

# --- the campaign terms, from the SAME corpus objects the arms use -----------------------------
#
# THE FLOOR IS IN PAGE UNITS. 0.0006 was measured as nats per BASE, and this round's only honest
# metric is nats per RECORD (a codon token and a base token are not the same unit), so the floor
# has to be converted: both streams score exactly 192 bases of every record, and every record is
# full length in both packs, so 0.0006 x 192 = 0.1152 nats/record. Copying the per-base number
# into a per-record round would have declared a resolution 192x finer than the measurement
# supports -- i.e. passed noise as a finding.
FLOOR_PER_BASE = 0.0006
N_BASES = BASE.scored_units()[1] - BASE.scored_units()[0]
FLOOR_PER_PAGE = round(FLOOR_PER_BASE * N_BASES, 6)
assert N_BASES == 192 and FLOOR_PER_PAGE == 0.1152, (N_BASES, FLOOR_PER_PAGE)

for camp in ("dna-r12", "dna-r12-confirm"):
    p = f"campaigns/{camp}/campaign.json"
    d = json.load(open(p))
    d["corpus"] = json.loads(json.dumps(_to_jsonable(BASE)))
    d["alt_corpora"] = [json.loads(json.dumps(_to_jsonable(CODON)))]
    d["floors"] = {"declared": FLOOR_PER_PAGE}
    json.dump(d, open(p, "w"), indent=1, sort_keys=True)
    open(p, "a").write("\n")
    print(f"  {camp}: corpus+alt_corpora rewritten, floor {FLOOR_PER_BASE} /base -> "
          f"{FLOOR_PER_PAGE} /record ({N_BASES} bases)")

# --- and prove the arms are acceptable, which is the thing that was broken ---------------------
from imprinter.campaign import Campaign
for camp in ("dna-r12", "dna-r12-confirm"):
    c = Campaign.load(f"campaigns/{camp}/campaign.json")
    probs = c.problems()
    print(f"  {camp}: problems {probs or '[]'}")
    for name, s in specs.items():
        s2 = dataclasses.replace(s, schedule=c.schedule) if c.adopt_schedule else s
        bad = c.check_arm(s2)
        print(f"     {name:12s} {'OK' if not bad else bad}")
