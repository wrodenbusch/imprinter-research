# tests/test_program.py
"""The research program names its rules, and every campaign component imports only the API."""
import glob
import re
import subprocess

from imprinter.resolve import guard_imports

PROGRAM = "campaigns/protein-cath42/program.md"


def test_program_states_the_rules():
    s = open(PROGRAM).read()
    for needle in ("## Setup", "## The loop", "NEVER STOP", "results.tsv", "imprint wait",
                   "proposals/", "components/", "notes.md", "read-only", "git commit", "git restore",
                   "seeds 5", "best_val", "imprinter.api", "pooled:cath42_val", "imprint lookup",
                   "confirm.json", "lint, not a sandbox", "protein-cath42-confirm", "campaign_closed",
                   "pooled:cath42_test", "eval_test_records=0", "Do not open", "imprint train"):
        assert needle in s, needle
    assert not re.search(r"codex|claude|gpt-|docker|container|reviewer", s, re.I)   # any agent


def test_campaign_components_import_only_the_api():
    for p in glob.glob("campaigns/*/components/*.py"):
        guard_imports(p)


def test_audit_script_flags_outside_writes(tmp_path):
    import shutil
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    camp = tmp_path / "campaigns" / "protein-cath42"
    (camp / "proposals").mkdir(parents=True)
    shutil.copy("campaigns/protein-cath42/audit_writes.sh", camp / "audit_writes.sh")
    git("init", "-q"); git("-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    run = lambda: subprocess.run(["bash", str(camp / "audit_writes.sh"), "HEAD"], cwd=tmp_path,
                                 capture_output=True, text=True)
    (camp / "proposals" / "p.json").write_text("{}")
    (camp / "notes.md").write_text("x")
    (camp / "results.tsv").write_text("x")
    assert run().returncode == 0
    (tmp_path / "campaigns" / "protein-cath42" / "campaign.json").write_text("{}")
    out = run()
    assert out.returncode == 1 and "campaign.json" in out.stdout


def test_audit_catches_renames_staged_edits_and_ignored_files(tmp_path):
    import shutil
    def git(*a):
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=tmp_path,
                       check=True, capture_output=True)
    camp = tmp_path / "campaigns" / "protein-cath42"
    (camp / "proposals" / "arms").mkdir(parents=True)
    (camp / "specs").mkdir()
    (camp / "specs" / "seq.json").write_text("{}")
    (camp / "proposals" / "arms" / ".gitkeep").write_text("")
    (tmp_path / ".gitignore").write_text("cache/\n")
    shutil.copy("campaigns/protein-cath42/audit_writes.sh", camp / "audit_writes.sh")
    git("init", "-q"); git("add", "."); git("commit", "-qm", "base")
    run = lambda: subprocess.run(["bash", str(camp / "audit_writes.sh"), "HEAD"], cwd=tmp_path,
                                 capture_output=True, text=True)
    assert run().returncode == 0
    git("mv", "campaigns/protein-cath42/specs/seq.json", "campaigns/protein-cath42/proposals/arms/seq.json")
    out = run()
    assert out.returncode == 1 and "specs/seq.json" in out.stdout          # a rename out of specs/
    git("reset", "-q", "--hard")
    (tmp_path / "x.py").write_text("1")
    git("add", "x.py")                                                       # staged only
    assert "x.py" in run().stdout
    git("reset", "-q", "--hard")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "v.npy").write_text("x")                          # ignored
    assert "cache/v.npy" in run().stdout
