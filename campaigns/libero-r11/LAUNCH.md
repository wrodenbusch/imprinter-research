# Round 11 — the three block coordinates as rotations, not tables

Read this, then `docs/COMMON.md` — the claims that apply to every round, in the order the method
runs. Then, from `docs/RULES.md`, `docs/MEASURED.md` and `docs/GUESSES.md`, the sections for this
round's declared scope: **`site=rotary`** and **`site=rotary backbone=pretrained`** is not yours,
so `site=rotary` alone. Read the **"Controls, every time"** claims in `COMMON.md` before you
design a single family; three rounds in two days lost their headline to a control, and two of
those had the control added after the result was reported.

The four files are generated from the claims themselves (`tools/build_primers.py`), partitioned by
kind so you can see at a glance what is binding, what was measured, and what is still a guess you
are invited to refute. A **RULE** with no `(enforced: …)` note is honour-system.

## The question

Round 8 gave a model three coordinates as learned **tables** and all three made it worse:

    which camera a patch came from      +0.0123 nats
    which modality a position is        +0.0242
    which of 7 action dimensions        +0.0325

A table says *"I am the wrist view."* A rotation says *"are you and I the same view"* — which is
the question a patch actually has when attending to another patch. And it is the form these three
naturally take: the field encodes all three implicitly through **ordering**, which is relational.
None of them has ever been run as a rotation. **That is the round.**

## What is already built

Six arm specs in `campaigns/libero-r11/specs/`, validated, caches built:

    seq        baseline: position in the record, nothing else
    rc_rot     patch row and column as rotations (the reference; -0.0065 at 5 seeds in round 9)
    cam_rot    which camera, period 2 — the two views at 0 and pi, maximally apart
    mod_rot    patch / proprioception / action, period 3
    act_rot    which of the 7 action dimensions, period 7
    all_rot    all five together

`campaign.json` is pinned. The harness refuses on a change and names what moved.

**The two campaigns and what each may see.** `libero-r11` is the search: 12,000 steps, seeds 0–4,
60 GPU-hours, and `eval_test_records=0` — it **cannot** read the held-out split, by design.
`libero-r11-confirm` is the confirmation: the same 12,000 steps, seeds 5–9, 30 GPU-hours, and
`eval_test_records=6269` (the whole test split). It takes one family and retrains that family's
arm specs under its own schedule, which is how a confirmation gets fresh seeds and test numbers
without you editing anything. So: search first on seeds 0–4, then confirm the one family that
looks real on seeds 5–9.

## Why this round can conclude what rounds 8 and 9 could not

**A fixed rotation adds zero trainable parameters.** The whole five-coordinate arm costs **5**,
against 6,144 to 24,576 for an embed arm. So there is no capacity confound, and nothing for a
mismatched shuffled control to undermine — which is precisely the defect that broke round 9,
where my shuffled twin had 3,072 parameters against the arms' 6,144 and 24,576.

That does **not** excuse you from controls. It changes which one you need: the values twin is
less informative here, and the **matched-capacity meaningless alternative** is the one that bites
— a rotation at a period that means nothing for this data, costing exactly the same single plane.
Round 7 died on exactly that control and round 4's best finding came from one.

## Two measured problems you must fix before interpreting anything

**1. The baseline had not converged, and the schedule is already fixed.** In round 9 it peaked at
its *final* step in 3 of 5 seeds, which by this project's own rule means it had not finished, and
every round-9 arm's gain was inflated against it. **Both campaigns are now pinned at 12,000 steps**
(`lr_decay_iters` moved with it) and the six arm specs were regenerated to match, so you do not
need to fix this and must not change it — `campaign.py` refuses any arm whose schedule differs
from its campaign's. Runs are ~101 ms a step on a free card, so a run is about 20 minutes.

**Check it worked.** 12,000 was chosen by doubling, not by measurement. If the baseline *still*
peaks at its final milestone, say so in `notes.md` and ask for another extension rather than
reading gains against it — the campaign terms are the operator's to change, not yours, and asking
is what got this one fixed.

**2. Nothing in round 9's family separated.** Seven contrasts, Benjamini-Hochberg corrected,
smallest q **0.38**. The protocol calls that "unclear" and says it is the one place more seeds are
worth buying. Do not read a direction as a result: I did exactly that in round 9's first close-out
and had to withdraw it.

## Facts about the data you should not have to rediscover

* One record is one timestep: **128 image patches + 15 proprioception + 7 action = 150 positions**.
* A patch position holds a **vector of 768 raw pixels**, not a pretrained encoder's features.
* **Only the 7 action positions are scored**, so `val_nats_tok` is nats per predicted *action*.
* Splits are by **episode** (40/5/5 per task). Consecutive frames of one demonstration are nearly
  identical, so a timestep split would report memorisation as generalisation.
* Coordinates are read at **shift=0**, unlike every other corpus here: they describe the record's
  layout, which is a property of the position itself, not of its neighbour.
* Action dimension 6 is the **gripper** and takes exactly two values over all 62,250 timesteps,
  so it has 2 bins rather than 256.

## The limitation of this encoding, stated rather than buried

A period rotation imposes a **cyclic** metric. With period 7, action dimension 6 sits adjacent to
dimension 0. For "same or not same" that is harmless. If any *ordering* among the values matters,
it is wrong, and no amount of seeds will fix it. Say in `notes.md` whether you think it matters
for each coordinate.

Likewise `presence=False` on every rotary coordinate: with `learned=False` the presence term
costs **six times** the step time and changes the loss by nothing — 596 ms against 98, identical
to four decimal places at both step 0 and step 200.

## Rules

* **One GPU, the one named in your launch prompt.** Never another card. This project uses cards 5 and 6 only; 3 belongs to another project, 4 is reserved, 7 is never ours.
* **If the brief and the pinned terms disagree, say so and stop — do not work around it.** The
  brief is written by the operator before the round; the pins are what the harness enforces during
  it. When they contradict each other one of them is a mistake, and only the operator can fix the
  pins. This round's own launch was blocked exactly that way: the brief asked for a longer schedule
  and a held-out confirmation while both campaigns were pinned to a schedule that forbade the first
  and an `eval_test_records=0` that made the second impossible. The researcher reported it instead
  of improvising, three broken campaigns got fixed, and the harness now refuses to pin that shape
  at all. A worked-around contradiction produces a number nobody can interpret.
* **Never poll.** One blocking `imprint run FID --campaign campaign.json --wait --timeout-h 6`
  per family. Round four's researchers made 535 status calls and almost no waits, and it was most
  of those sessions' cost.
* Edit only `campaigns/libero-r11/components/`.
* Write `campaigns/libero-r11/notes.md` as you go: every family and why, every number, every
  idea's verdict, every refutation of your own earlier claims, and a close-out stating plainly
  whether anything improved the model by the confirmation standard — fresh seeds **and** the
  held-out test split — and by how much in nats and perplexity percent.
* **Stage 8 is not optional.** Whatever happens, this is the first round to test the relational
  form of coordinates whose absolute form actively harmed the model. That belongs in the lessons
  either way, including "the relational form is no better", if that is the answer.
