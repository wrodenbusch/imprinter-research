"""Round 11: the three coordinates that only ever said "what I am", now saying "how I relate".

Round 8 tested which-camera, which-modality and which-action-dimension as learned TABLES. All
three made the model worse: +0.0123, +0.0242, +0.0325 nats. A table says "I am the wrist view".
A rotation says "are you and I the same view", which is the question a patch actually has when
attending to another patch -- and it is the form these three quantities naturally take, since the
field encodes all three implicitly through ORDERING, which is itself relational.

Three properties make this round cheap and clean in a way no previous LIBERO round was:

* a fixed rotation adds ZERO trainable parameters, so there is no capacity confound and nothing
  for a shuffled control to be mismatched against -- the defect that broke round 9's control;
* the period spectrum uses one plane per coordinate, and `seq` uses 16 of 48, so five
  coordinates cost 5 planes with 27 to spare;
* `presence=False`, because with `learned=False` the presence term costs six times the step time
  and changes nothing (596 ms against 98, identical loss to four decimals).

Kind is CYCLIC because the period spectrum requires it, and for these quantities that is the
right reading rather than a workaround: period 2 puts the two cameras at 0 and pi -- maximally
apart; period 3 spaces the three modalities evenly; period 7 the action dimensions. The cyclic
metric is a real assumption and it is wrong if ORDER matters among the values. For "same or not
same" it does not.
"""
import dataclasses, os
from imprinter.spec import (Coordinate, ExtractorRef, InferenceMode, InferenceRule, Kind,
                            Provenance, RotaryAllocation, Site, Spec)
import imprinter_extensions.libero as L

base = Spec.from_json(open("campaigns/libero-r9/specs/rot.json").read())

# Round 9's schedule, doubled. Its baseline peaks at its FINAL step in 3 of 5 seeds, so 6,000
# steps had not converged and every round-9 arm's gain was measured against a baseline still
# improving. At ~101 ms a step on a free card, doubling costs ten minutes a run.
#
# lr_decay_iters moves with max_iters here, unlike the chorale and protein truncated probes
# where a short run deliberately rides a long decay horizon: this is a FULL run being made
# longer, so its decay should finish where it does.
SCHED = dataclasses.replace(base.schedule, max_iters=12000, lr_decay_iters=12000,
                            eval_test_records=0)  # search stays test-blind; the confirm
                                                  # campaign supplies its own test schedule
base = dataclasses.replace(base, schedule=SCHED)
SEQ = next(c for c in base.coordinates if c.name == "seq")
ROWR = next(c for c in base.coordinates if c.name == "row_rot")
COLR = next(c for c in base.coordinates if c.name == "col_rot")

def rot(name, field, period, why):
    return Coordinate(name, ExtractorRef("field", params={"name": field, "shift": 0}),
                      Kind.CYCLIC, Site.ROTARY,
                      RotaryAllocation(planes=1, spectrum="period", period=float(period),
                                       presence=False, learned=False),
                      Provenance.DECLARED, InferenceRule(InferenceMode.FROM_SOURCE),
                      width=1, range=period - 1, why=why)

CAM = rot("cam_rot", "camera", 2,
          "which camera, as a rotation: two patches at the same angle are the same view and two "
          "at opposite angles are different views. Round 8 tested this as a table -- 'I am the "
          "wrist view' -- and it cost +0.0123 nats.")
MOD = rot("mod_rot", "modality", 3,
          "patch / proprioception / action, as a rotation: an action token attending to "
          "proprioception is a different relationship from one attending to a patch, and only "
          "the attention logit can express that difference. As a table it cost +0.0242 nats.")
ACT = rot("act_rot", "act_dim", 7,
          "which of the 7 action dimensions, as a rotation: 'are we the same dimension' across "
          "the action block. As a table it cost +0.0325 nats, the worst single arm of round 8.")

ARMS = {
    "seq":      (SEQ,),
    "cam_rot":  (SEQ, CAM),
    "mod_rot":  (SEQ, MOD),
    "act_rot":  (SEQ, ACT),
    "all_rot":  (SEQ, ROWR, COLR, CAM, MOD, ACT),
    "rc_rot":   (SEQ, ROWR, COLR),
}
out = "campaigns/libero-r11/specs"
os.makedirs(out, exist_ok=True)
for name, coords in ARMS.items():
    s = dataclasses.replace(base, coordinates=coords, name=f"libero_r11_{name}")
    bad = [f"{f.code}: {f.message[:70]}" for f in s.validate() if f.level == "error"]
    open(f"{out}/{name}.json", "w").write(s.to_json() + "\n")
    print(f"  {name:10s} {s.arm_id()}  {len(coords)-1} coord(s)  "
          + ("ERRORS " + str(bad) if bad else "ok"))
