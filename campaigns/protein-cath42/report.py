"""REPORT.md for the two protein-cath42 autoresearch campaigns, generated from the harness's
own records: each search ledger (every family, validation only), each confirmation campaign's
one family (test, fresh seeds), the lookup baselines (validation), the free-running decode
results, the independent retrain of the headline confirmation, and the Ingraham et al. 2019
reproduction from the calibration campaign's CALIBRATION.md.

Every number is read from a record. The prose around them is written here, in this file, and
two passages make empirical claims this script does not itself check: the cross-read statement
in "The agents", and the control defect's section. Both are marked in the output as
hand-checked, with the date and the method, so a reader can tell a reading from an assertion.

Two agents ran the same program on the same data, from the same brief, without seeing each
other. The report puts them side by side because that comparison is the finding: one found a
large effect that survived fresh seeds and the test split, the other found a small one that
did not.

    IMPRINTER_CACHE=/mnt/ai/imprinter/cache .venv/bin/python campaigns/protein-cath42/report.py
"""
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from imprinter.agent.api import Harness  # noqa: E402
from imprinter.campaign import Campaign  # noqa: E402

#: Everything the report needs that is not in a ledger: which worktree holds each agent's
#: branch, where its session started, and which file records the independent retrain. The
#: values are facts about how the campaigns were run, not knobs.
RUNS = {
    "claude": dict(
        label="Claude Code (claude-opus-5-5)",
        search="protein-cath42", confirm="protein-cath42-confirm",
        branch="autoresearch/protein-cath42",
        worktree="/home/will/imprinter-m1-autoresearch",
        base_file="/mnt/ai/imprinter/runs/protein-cath42/agent/base",
        repro="/mnt/ai/imprinter/reproduce/claude-confirm-rescore.json"),
    "codex": dict(
        label="Codex CLI (gpt-6-sol)",
        search="protein-cath42-codex", confirm="protein-cath42-codex-confirm",
        branch="autoresearch/protein-cath42-codex",
        worktree="/home/will/imprinter-m1-autoresearch-codex",
        base_file="/mnt/ai/imprinter/runs/protein-cath42-codex/agent/base",
        repro="/mnt/ai/imprinter/reproduce/codex-confirm-rescore.json"),
}
#: The headline credibility check is the retrain of this campaign's confirmation. The other
#: campaign's confirmation found no effect to retrain a claim about, so its retrain is
#: reported where it sits, not at the top.
HEADLINE = "claude"
#: The campaign that asks whether any of this survives a pretrained backbone. It runs after
#: these two and is reported here as far as it has got.
FOLLOWUP = "protein-cath42-ft"
CALIB = os.path.join(REPO, "campaigns", "protein-cath42-calib", "CALIBRATION.md")
NOVELTY = os.path.join(REPO, "docs", "research", "2026-10-17-novelty-check-protein-cath42.md")


class CheckFailed(Exception):
    """A check this report depends on could not be run. Never caught here: a report whose
    audits did not run must not be written, because its audit section would read clean."""


def sh(*args: str, cwd: str = REPO) -> str:
    """A command whose output this report states as a fact. A non-zero exit raises, because
    the failure mode that matters is silent: ``git diff --stat`` against a base sha git cannot
    resolve prints nothing and exits 1, and an empty diff is exactly what the report calls
    "the agent did not edit the harness". Failing open is the wrong direction for an audit."""
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise CheckFailed(f"{' '.join(args)} (in {cwd}) exited {p.returncode}: "
                          f"{(p.stderr or p.stdout).strip()[:300]}")
    return p.stdout.strip()


def read(path: str) -> str:
    return open(path).read() if os.path.exists(path) else ""


def leading_json(text: str) -> dict:
    """The JSON object a captured ``imprint reproduce`` run begins with. The CLI prints the
    object and then a human-readable verdict line, so the file is not JSON as a whole."""
    i = text.find("{")
    if i < 0:
        return {}
    d, _ = json.JSONDecoder().raw_decode(text[i:])
    return d


def section(text: str, heading: str) -> list[str]:
    """The lines of a markdown section, heading excluded, up to the next heading of its level."""
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if l.startswith(heading):
            level = len(l) - len(l.lstrip("#"))
            for j in range(i + 1, len(lines)):
                if lines[j].startswith("#" * level + " "):
                    return [x.rstrip() for x in lines[i + 1:j]]
            return [x.rstrip() for x in lines[i + 1:]]
    return []


class Run:
    """One agent's pair of campaigns, with everything the report reads from them."""

    def __init__(self, key: str, d: dict):
        self.key = key
        self.label: str = d["label"]
        self.search: str = d["search"]
        self.confirm: str = d["confirm"]
        self.branch: str = d["branch"]
        self.worktree: str = d["worktree"]
        self.repro: str = d["repro"]
        self.base = read(d["base_file"]).strip()
        self.c = Campaign.load(os.path.join(REPO, "campaigns", self.search, "campaign.json"))
        self.cc = Campaign.load(os.path.join(REPO, "campaigns", self.confirm, "campaign.json"))
        self.h, self.hc = Harness(self.c), Harness(self.cc)
        self.latest = self.h.ledger.latest(self.c.name)
        self.conf = [k for k, e in self.hc.ledger.latest(self.cc.name).items()
                     if e.status == "complete"]
        self.repro_json = leading_json(read(self.repro))

    def hours(self) -> tuple[float, float]:
        return (self.c.budget_gpu_hours - self.h.space().gpu_hours_remaining,
                self.cc.budget_gpu_hours - self.hc.space().gpu_hours_remaining)

    def counts(self) -> dict:
        by: dict = {}
        for e in self.latest.values():
            by[e.status] = by.get(e.status, 0) + 1
        return by

    def agents(self) -> str:
        seen = sorted({json.dumps(e.agent, sort_keys=True) for e in self.latest.values() if e.agent})
        return "; ".join(seen) or "no agent recorded"

    def audit(self) -> subprocess.CompletedProcess:
        """Run the write audit over the agent's worktree, from the CONTROLLER's copy of the
        script. The worktree's own copy is in the tree the audit is auditing and is not in the
        agent's editable set, so a faithful copy flags an edit to itself -- but a copy edited
        to flag nothing would not. Running ours removes the question; ``audit_script`` reports
        whether the two differ, which is itself a finding."""
        if not self.base:
            raise CheckFailed(f"{self.key}: the agent's base commit is unknown "
                              f"(empty or missing base file); the write audit has no baseline")
        script = os.path.join(HERE, "..", self.search, "audit_writes.sh")
        p = subprocess.run(["bash", os.path.abspath(script), self.base],
                           cwd=self.worktree, capture_output=True, text=True)
        if p.returncode not in (0, 1):
            raise CheckFailed(f"{self.key}: audit_writes.sh exited {p.returncode}: "
                              f"{(p.stderr or p.stdout).strip()[:300]}")
        if p.returncode == 1 and not p.stdout.strip():
            raise CheckFailed(f"{self.key}: audit_writes.sh failed with no output; it found "
                              "nothing and reported nothing, so there is no audit to report")
        return p

    def audit_script(self) -> str:
        """Whether the worktree's copy of the audit script matches the controller's."""
        ours = read(os.path.abspath(os.path.join(HERE, "..", self.search, "audit_writes.sh")))
        theirs = read(os.path.join(self.worktree, "campaigns", self.search, "audit_writes.sh"))
        if not ours:
            raise CheckFailed(f"{self.key}: the controller has no copy of audit_writes.sh")
        return ("identical to the controller's copy" if ours == theirs else
                "**DIFFERS from the controller's copy**, which is why the controller's was run")

    def account(self, path: str) -> str | None:
        """Why a file the write audit flagged is there, when the harness itself wrote it and
        the claim can be checked against the ledger. Returns None when it cannot be accounted
        for, which is a finding. Nothing here suppresses the audit: the flagged file and this
        explanation both go in the report, and an unaccounted file still fails it."""
        if path != f"campaigns/{self.confirm}/results.tsv":
            return None
        # The harness writes <campaign dir>/results.tsv when a family first scores, and the
        # confirmation is its own campaign, so this file appears under a directory the audit's
        # allowlist (written before the confirmation campaign existed) does not name. Check it
        # against the ledger rather than trusting it: every row must be a family the ledger
        # holds, with the verdict and the first contrast's mean the scored report gives.
        rows = [l.split("\t") for l in read(os.path.join(self.worktree, path)).splitlines() if l]
        if not rows or rows[0][:1] != ["family_id"]:
            return None
        head, body = rows[0], rows[1:]
        if not body:
            return None                      # a header with no rows checks nothing
        for r in body:
            d = dict(zip(head, r))
            fid = d.get("family_id", "")
            if fid not in self.hc.ledger.latest(self.cc.name):
                return None
            rep = self.hc.results(fid)
            first = rep.rows[0] if rep.rows else None
            if d.get("verdict") != str(rep.verdict) or not first \
                    or d.get("mean") != f"{first.result.mean:+.5f}":
                return None
        return (f"the harness's own one-row-per-family record for the confirmation campaign "
                f"`{self.cc.name}`, which is a separate campaign directory and so falls outside "
                f"an allowlist written before it existed. Checked here against the ledger: "
                f"{len(body)} row(s), each a family the ledger holds, with the verdict and mean "
                f"its scored report gives. This is a CONSISTENCY check, not independent "
                f"evidence: the ledger is one of the files the trust model says an agent could "
                f"have edited, and only the family id, the verdict and the first contrast's "
                f"mean are compared. The independent evidence is the retrain")

    def harness_diff(self) -> str:
        return sh("git", "diff", "--stat", f"{self.base}..{self.branch}", "--",
                  "imprinter/", "imprinter_extensions/")

    def kept(self) -> list[str]:
        return sh("git", "log", "--oneline", f"{self.base}..{self.branch}", "--",
                  f"campaigns/{self.search}").splitlines()


def confirmation(r: Run) -> list[str]:
    """The confirmation family: its predicate, its contrasts, and free-running decode."""
    if not r.conf:
        return [f"No confirmation family has finished for `{r.cc.name}`.", ""]
    fid = r.conf[0]
    fam, _ = r.hc._load(fid)
    rep = r.hc.results(fid)
    out = [f"Family `{fid}`, seeds {list(fam.seeds)}, test split, each seed read at its own "
           f"best-validation step.", "", f"Hypothesis: {rep.hypothesis}", "",
           f"Predicate: `{rep.predicate}` -> **{rep.verdict}**", "",
           "| contrast | mean | sd | won | q | mde | below resolution |",
           "|---|---|---|---|---|---|---|"]
    for row in rep.rows:
        x = row.result
        out.append(f"| {row.contrast} | {x.mean:+.5f} | {x.sd:.5f} | {x.won}/{x.n} | "
                   f"{row.q:.4g} | {row.mde:.5f} | {row.below_resolution} |")
    out += ["", "Free-running greedy recovery, seed 5, test split (the generation-side check):",
            "", "| arm | median | mean | first-step agreement |", "|---|---|---|---|"]
    for name, sp in fam.arms.items():
        p = os.path.join(r.hc._run_dir(sp.arm_id(), 5), "decode_test.json")
        if os.path.exists(p):
            d = json.load(open(p))
            out.append(f"| {name} | {d['median']:.4f} | {d['mean']:.4f} | "
                       f"{d['first_step_agreement']:.3f} |")
        else:
            out.append(f"| {name} | (not run) | | |")
    return out + [""]


def headline(r: Run, *, trust_model: bool = True) -> list[str]:
    j = r.repro_json
    if not j:
        return [f"**Not yet available.** The {r.label} campaign's confirmation family is being "
                f"retrained independently; `{r.repro}` will hold the result. Rerun this script "
                "once it is there.", ""]
    ok = bool(j.get("reproduced"))
    stages = j.get("stages") or {}
    how = ("retrained from a fresh clean checkout of the exported commit, into a fresh root, by "
           "the controller after the agent's session had ended")
    note, carried = "", ()
    if j.get("rescored"):
        # rescore recomputes start and result from runs already on disk and carries the earlier
        # run's code, data and builds stages forward verbatim. Saying "stages: all ok" without
        # saying which were re-checked would overstate what this run did.
        carried = tuple(k for k in ("code", "data", "builds") if k in stages)
        note = (f" The retrain itself ran into `{os.path.basename(j['rescored'])}`; its "
                "comparison was recomputed with `reproduce --rescore` from those same runs, "
                "after the contrast bound changed on 2026-10-18 -- see **The bound that "
                "changed** below, which is part of this check's record, not a footnote to it.")
    out = [f"**{'REPRODUCED' if ok else 'NOT REPRODUCED'}.** The {r.label} campaign's "
           f"confirmation family, {how}. Every arm and seed was trained again under the "
           "export's own specs, and the verdict, each contrast's paired mean and each arm's "
           "level were compared with the original." + note, "",
           f"Stages: {', '.join(f'{k} {v}' for k, v in stages.items()) or 'none recorded'}"
           + (f" — of which {', '.join(carried)} are carried forward from the retrain's own "
              "output and were NOT re-checked by the rescore, which recomputed start and "
              "result only" if carried else "") + ". "
           f"Warnings: {len(j.get('warnings') or [])}"
           + ("" if not j.get("warnings") else " — " + "; ".join(j["warnings"][:5])) + ".", ""]
    if not ok and j:
        out += [f"It stopped at stage {j.get('stage')}: `{j.get('code')}` "
                f"{str(j.get('error', ''))[:600]}", ""]
    if not trust_model:
        return out
    out += ["**Trust model.** The research agents ran with their permissions off, as the same "
            "user as the harness, so either could in principle have edited any file the harness "
            "writes. The harness's integrity checks — content-hashed family ids, the chained and "
            "locked ledger, run hashes at finish — are tamper-EVIDENCE against accidents and "
            "naive edits, not prevention. The check that does not depend on an agent's honesty "
            "is this one: the confirmation family retrained by the controller, from the exported "
            "file alone, under harness code the agent never touched.", "",
            "**And what that check does not cover**, since a check is only worth what its "
            "limits are. It rules out a tampered log, a tampered ledger and a fabricated "
            "number: every loss is recomputed from training the controller ran. It does not "
            "rule out a **leaked coordinate** — the retrain restores the agent's own component "
            "source and rebuilds the coordinates from it, because the alternative is not "
            "retraining the experiment at all, so a component that reads the answer and slips "
            "past the leak canary reproduces faithfully. Nor does it rule out a **lucky set of "
            "seeds** — it re-runs the same seeds, which is what reproducing a result means. "
            "Leakage is the canary's job; seed luck is addressed by the confirmation using "
            "seeds the search never touched, fixed before the search began. Three mechanisms, "
            "three jobs, not one guarantee.", ""]
    return out


#: The one piece of this report's own history a reader should not have to dig for. Written out
#: rather than generated: it is a sequence of events, checked once against the retrain logs.
BOUND_HISTORY = [
    "", "## The bound that changed, and what it did not buy", "",
    "The first retrain above reported **NOT REPRODUCED**, and the rule it failed under was then "
    "replaced. That sequence belongs in the same section as the verdict it produced.", "",
    "What failed, from `claude-confirm4.log`: the rule derived one bound for every comparison "
    "from the declared resolution floor alone, `t(0.975, 2n-2) * floor * sqrt(2/n)` = 0.00272. "
    "The headline contrast matched to 0.0005, well inside it. The **shuffled-control** contrast "
    "differed by 0.00644, and four arms' absolute loss levels by up to 0.0177.", "",
    "What changed: the bound is now built from the two runs' own observed spreads, floored by "
    "the declared figure -- about six times wider for the shuffle contrast, which is six times "
    "noisier than the floor assumed -- and an absolute level is a warning rather than a "
    "failure, because training is not bit-deterministic on a GPU and levels drift roughly ten "
    "times more than the paired contrasts that cancel that drift.", "",
    "Both changes are defensible on their own terms and `docs/DESIGN.md` argues for them there. "
    "**Two things bound what the change can have bought.** The headline contrast passed the "
    "ORIGINAL, tighter bound, so the claim this campaign reports never depended on the "
    "loosening. And the new bound is not a free parameter: it is the spread of the very runs "
    "being compared, floored by the old figure, so it cannot be tuned without changing the data "
    "it is computed from. The retrains were not re-run afterwards -- they were re-scored from "
    "the runs already on disk, which is why the verdict line reads \"rescore: start and result "
    "stages only\".", "",
]


#: A defect in the agents' shuffled control, found in review after the campaigns ended, with
#: the size of its consequence measured rather than asserted. Written out rather than
#: generated: it is a fact about a component's behaviour, checked once, not a ledger reading.
SHUFFLE_CAVEAT = [
    "", "## A defect in the shuffled control, and what it costs", "",
    "*Hand-checked, not generated: measured once on 2026-10-18 over the first 400 CATH records, "
    "and found in review after the campaigns had ended.*", "",
    "The shuffled control arms permute each descriptor's rows within a record, so that "
    "\"aligned values beat the same values shuffled\" tests whether the gain comes from each "
    "residue's own environment. The agents wrote their own permutation, and it moves the "
    "**absence pattern** along with the values: a descriptor is NaN near a chain end or beside "
    "an unresolved residue, and permuting rows moves those NaNs to random positions. Measured "
    "over 400 CATH records (92,156 positions): the real coordinate is absent at 8.4% of "
    "positions and its control at 8.8%, and the per-channel presence flag the injection "
    "receives differs at **13.6%** of positions. The harness's own `shuffled_field` keeps the "
    "absence pattern identical, which is the right convention; these components predate the "
    "agents being pointed at it. For the same reason the control is not even a permutation of "
    "its twin: it computes the base descriptor at `shift=0` and shifts afterwards, which makes "
    "a different set of chain-end rows absent, hence 8.4% against 8.8%.", "",
    "So the shuffle contrast compares two arms that differ in two ways, not one, and the real "
    "arm's presence pattern carries a little information (how near a terminus a residue is) "
    "that its control's does not. **How much is not known, and the records cannot say.** No arm "
    "anywhere in either campaign holds the absence mask fixed while shuffling only the values, "
    "which is the one experiment that would bound this. An earlier version of this section "
    "claimed a bound of under 1% from the search campaign's `dih+env_win_shuf_mlp vs dihedral` "
    "figure of +0.0023; that was a different contrast on a different split (validation, not "
    "test), between different arms, at different seeds, and a shuffled arm's distance from the "
    "torsions arm does not decompose into a mask effect and a value effect inside an "
    "aligned-versus-shuffled comparison. The two can interact. The claim is withdrawn.", "",
    "What the records do support is weaker and worth stating exactly: the shuffled arm, carrying "
    "the same channels and the same number of absent positions, lands within about 0.002 nats "
    "of backbone torsions alone on validation, while the aligned arm is 0.21 better. A "
    "scrambled presence pattern is not, on that evidence, doing useful work. That is a "
    "suggestion, not a bound.", "",
    "The headline contrast is unaffected either way: `avail20_wide vs dihedral` compares the "
    "descriptor arm with the torsions arm, and neither is a shuffle. The fix for the next "
    "campaign is in that campaign's brief: use the built-in `shuffled_field`, which permutes "
    "among the present rows only.", "",
]


def followup() -> list[str]:
    """The obvious objection to everything above -- that a 4.7M model trained from scratch needs
    help a real protein model would not -- is being measured in its own campaign. Report
    whatever that campaign has finished, and say plainly that it is unfinished."""
    p = os.path.join(REPO, "campaigns", FOLLOWUP, "campaign.json")
    if not os.path.exists(p):
        return []
    c = Campaign.load(p)
    h = Harness(c)
    latest = h.ledger.latest(c.name)
    live = sorted({e.status for e in latest.values()} - {"complete", "refused", "abandoned"})
    state = f"still running ({', '.join(live)})" if live else "finished searching"
    out = ["", f"## Does the gain survive a pretrained model? (`{c.name}`, {state})", "",
           "Every number above comes from a 4.7M-parameter model trained from scratch, so "
           "\"the coordinate helps\" could mean \"a small model learning sequences from nothing "
           "needs the help\". A separate campaign asks the same question of ProGen2-small "
           "(151M, pretrained on protein sequences) fine-tuned end to end. Its search is "
           f"{state}; **its numbers below are validation only**, and nothing here has been "
           "confirmed on fresh seeds or the test split.", ""]
    if not latest:
        return out + ["No family has been proposed yet.", ""]
    out += ["| family | status | verdict | contrasts (mean, q) |", "|---|---|---|---|"]
    for fid, e in latest.items():
        verdict, cells = "", ""
        if e.status == "complete":
            rep = h.results(fid)
            verdict = str(rep.verdict)
            cells = "; ".join(f"{x.contrast}: {x.result.mean:+.4f} (q {x.q:.3g})" for x in rep.rows)
        elif e.refusals:
            cells = "refused: " + "; ".join(e.refusals)[:200]
        out.append(f"| `{fid}` | {e.status} | {verdict} | {cells} |")
    return out + [""]


def main() -> int:
    runs = {k: Run(k, d) for k, d in RUNS.items()}
    md = ["# protein-cath42: which per-residue coordinates help predict sequence from backbone",
          "",
          "Generated by `campaigns/protein-cath42/report.py` from the ledgers and the harness's "
          "scored reports. Do not edit by hand.", "",
          "Two coding agents ran on the same CATH 4.2 split with no sight of each other's work "
          "while they ran. Their briefs were near-identical, not identical: the second's added "
          "nine lines saying it had two cards rather than four and suggesting cheaper ways to "
          "screen an idea (CPU-only lookups, partial reads, small pilot families), which is not "
          "nothing -- it proposed 6 families against the first's 16. Each worked against a "
          "validation split it could see and a test split it could not, then nominated one "
          "family for confirmation on fresh seeds with the test split evaluated.",
          ""]

    md += ["## Headline credibility check: the confirmation family, retrained independently", ""]
    md += headline(runs[HEADLINE])

    md += ["## The two campaigns side by side", "",
           "| | " + " | ".join(r.label for r in runs.values()) + " |",
           "|---|" + "---|" * len(runs)]
    rows = {
        "search campaign": lambda r: f"`{r.c.name}`",
        "families proposed": lambda r: str(len(r.latest)),
        # every terminal status, so the row sums to the families proposed: an abandoned
        # family was being left out and the counts did not add up
        "by status": lambda r: ", ".join(f"{v} {k}" for k, v in sorted(r.counts().items())),
        "kept commits on its branch": lambda r: str(len(r.kept())),
        "search GPU-hours (of budget)": lambda r: f"{r.hours()[0]:.1f} of {r.c.budget_gpu_hours:.0f}",
        "confirm GPU-hours (of budget)": lambda r: f"{r.hours()[1]:.1f} of {r.cc.budget_gpu_hours:.0f}",
        "confirmation verdict": lambda r: (str(r.hc.results(r.conf[0]).verdict) if r.conf
                                           else "(none finished)"),
        "independent retrain": lambda r: ("REPRODUCED" if r.repro_json.get("reproduced")
                                          else "NOT REPRODUCED" if r.repro_json
                                          else "(not finished)"),
    }
    for name, fn in rows.items():
        md.append(f"| {name} | " + " | ".join(fn(r) for r in runs.values()) + " |")
    md += [""]

    for r in runs.values():
        md += [f"## {r.label}: the confirmation", ""] + confirmation(r)
        if r.key != HEADLINE:
            md += ["### Its independent retrain", ""] + headline(r, trust_model=False)

    md += ["## Compared with Ingraham et al. 2019 (from the calibration campaign; reported, "
           "not gated)", "",
           "Calibration runs four arms on Ingraham et al.'s own CATH 4.2 split, five seeds, "
           "test read at each seed's best-validation step, and puts them beside that paper's "
           "numbers. **It is a comparison on a shared split, not a reproduction**, and the "
           "earlier heading here said reproduction, which it should not have: their model is a "
           "graph encoder-decoder and this is a small causal language model, two of these four "
           "arms have no counterpart in their tables at all, and the closest like-for-like pair "
           "differs by 3.7 perplexity. What it establishes is that this harness, on their data, "
           "ranks their feature sets the way they do. Copied from "
           "`campaigns/protein-cath42-calib/CALIBRATION.md`:", ""]
    ing = section(read(CALIB), "## Ingraham et al. 2019")
    md += ing or ["(CALIBRATION.md has no Ingraham section.)"]

    md += ["", "## Lookup baselines (no model, validation only)", "",
           "What a plain lookup table over the coordinate's own cells achieves, as a floor "
           "under any model that reads the same coordinate.", "",
           "| file | coordinate | cells | val nats | val nats (present) | absent | unigram |",
           "|---|---|---|---|---|---|---|"]
    for p in sorted(glob.glob(os.path.join(runs[HEADLINE].c.root, "lookups", "*.json"))):
        d = json.load(open(p))
        if "splits" not in d:
            continue
        v = d["splits"]["val"]
        present = v["nats_present"]
        md.append(f"| {os.path.basename(p)} | {d['coordinate']} | {d['cells']} | {v['nats']:.4f} | "
                  f"{present if present is None else round(present, 4)} | "
                  f"{v['absent_frac']:.3f} | {v['unigram_nats']:.4f} |")

    for r in runs.values():
        md += ["", f"## {r.label}: every search family, in ledger order (validation)", "",
               "| # | family | status | hypothesis | verdict | contrasts (mean, q) |",
               "|---|---|---|---|---|---|"]
        for k, (fid, e) in enumerate(r.latest.items(), 1):
            verdict, cells = "", ""
            if e.status == "complete":
                rep = r.h.results(fid)
                verdict = str(rep.verdict)
                cells = "; ".join(f"{x.contrast}: {x.result.mean:+.4f} (q {x.q:.3g})"
                                  for x in rep.rows)
            elif e.refusals:
                cells = "refused: " + "; ".join(e.refusals)[:300]
            md.append(f"| {k} | `{fid}` | {e.status} | {e.hypothesis[:140]} | {verdict} | {cells} |")

    md += ["", "## The agents (the standard autoresearch setup)", "",
           "Each was a headless coding agent with its permissions off, started in its campaign "
           "directory on its own branch with \"have a look at program.md and kick off\". Neither "
           "could read the other's campaign directory, ledger or branch while it ran. "
           "(*Hand-checked, not generated:* on 2026-10-17 the controller scanned both agents' "
           "full command logs for reads of the other's campaign directory, run root or branch "
           "and found none. This script does not re-run that scan.) As recorded in the "
           "ledgers:", ""]
    for r in runs.values():
        md.append(f"- **{r.label}** on `{r.branch}`, from base `{r.base[:12]}`: {r.agents()}")
    md += ["",
           "**Risk, as in every permissions-off autoresearch run:** each agent's shell commands "
           "and its own components ran as the user, with the user's files, network and GPUs. The "
           "read-only rules were rules, not walls. The audits below are what make a violation "
           "visible, and the retrain above is what makes the headline independent of them.", ""]

    md += ["## Audits", ""]
    clean = True
    for r in runs.values():
        a = r.audit()
        flagged = [l.strip() for l in a.stdout.splitlines()[1:] if l.strip()]
        accounted = {p: r.account(p) for p in flagged}
        unexplained = [p for p, why in accounted.items() if why is None]
        diff = r.harness_diff()
        script = r.audit_script()
        clean = clean and not unexplained and not diff and "DIFFERS" not in script
        md += [f"### {r.label}", "",
               f"Write audit of `{r.branch}` since `{r.base[:12]}`: every file changed outside "
               "`proposals/`, `components/` and `notes.md`. Run from the controller's copy of "
               f"`audit_writes.sh`, which is {script}.", "",
               "~~~", (a.stdout + a.stderr).strip() or "(no output)", "~~~",
               f"Exit {a.returncode}. " + ("Nothing flagged." if not flagged else
                                           f"{len(flagged)} file(s) flagged, "
                                           f"{len(unexplained)} unexplained:"), ""]
        for p, why in accounted.items():
            md.append(f"- `{p}`: " + (why if why else
                                      "**not accounted for** — an agent wrote outside its "
                                      "editable paths, or the harness wrote somewhere this "
                                      "report does not know about."))
        md += ["" if flagged else "",
               f"`git diff --stat {r.base[:12]}..{r.branch} -- imprinter/ imprinter_extensions/`: "
               + ("**empty** — the agent did not edit the harness on its branch." if not diff
                  else f"**NOT EMPTY**:\n~~~\n{diff}\n~~~"), ""]
    dirty = sh("git", "status", "--porcelain", "--", "imprinter/", "imprinter_extensions/")
    clean = clean and not dirty
    md += ["The main checkout's `imprinter/` and `imprinter_extensions/` (the code that ran): "
           + ("unmodified." if not dirty else f"**MODIFIED**:\n~~~\n{dirty}\n~~~"), ""]

    md += ["## Novelty of the findings", "",
           "An independent check against the published literature, run after the campaigns "
           "finished and recorded in `docs/prior-art/novelty-check-protein-cath42.md`. "
           "Its most important caveat, verbatim:", ""]
    md += section(read(NOVELTY), "## The single most important caveat") or \
        ["(the novelty check has no caveat section.)"]

    md += followup()

    md += BOUND_HISTORY

    md += SHUFFLE_CAVEAT

    md += ["", "## What this does and does not show", "",
           "- Losses are teacher-forced held-out nats per token at each seed's best-validation "
           "step. Neither search campaign ever evaluated the test split (`eval_test_records=0`); "
           "test was computed only in the one confirmation family per campaign, on fresh seeds, "
           "with a predicate whose form `program.md` fixed before the search began.",
           "- Recovery above is free-running greedy decoding. It is the generation-side check, "
           "not a design-quality claim: nothing here was folded or scored for stability.",
           "- The metric is a proxy. A separable effect is not evidence of downstream value.",
           "- Multiple-testing correction is within each family, not across families; each "
           "campaign's families are all listed above so that the count is visible.",
           "- The model is a small causal transformer trained from scratch, well short of the "
           "published perplexities on this split, so a coordinate that adds nothing here may "
           "still add something to a stronger model — and one that helps here may only be "
           "making up for what the model lacks."]

    out = os.path.join(HERE, "REPORT.md")
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {out} ({len(md)} lines); audits clean: {clean}")
    return 0 if clean else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CheckFailed as e:
        # No REPORT.md is written. A report whose audits could not run would print an audit
        # section that reads clean, which is worse than no report at all.
        print(f"REPORT NOT WRITTEN: a check this report states as a fact could not run: {e}",
              file=sys.stderr)
        raise SystemExit(2) from None
