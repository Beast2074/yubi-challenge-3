"""Phase P12 submission finalization helper: stamps candidate info, C1 SHA, and `submission` tag."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import orjson

from aegis.tools.verify_gates import check_v02_submission_md

ROOT = Path(__file__).resolve().parents[3]


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)


def populate_submission_fields(
    submission_text: str,
    *,
    name: str,
    college: str,
    roll: str,
    repo_url: str,
    commit_sha: str,
    ai_summary: str,
) -> str:
    """Replace candidate header fields & `<FILL>` placeholders cleanly; check `<= 800` words."""
    replacements = (
        (r"^Candidate Name:.*$", f"Candidate Name: {name.strip()}"),
        (
            r"^Institution & Roll Identifier:.*$",
            f"Institution & Roll Identifier: {college.strip()} ({roll.strip()})",
        ),
        (r"^GitHub Repository Link:.*$", f"GitHub Repository Link: {repo_url.strip()}"),
        (r"^Target Commit Hash:.*$", f"Target Commit Hash: `{commit_sha.strip()}`"),
    )
    updated = submission_text
    for pattern, repl in replacements:
        updated = re.sub(pattern, repl, updated, count=1, flags=re.MULTILINE)
    updated = re.sub(
        r"<FILL>.*?</FILL>",
        ai_summary.strip(),
        updated,
        flags=re.DOTALL,
    )
    if "<FILL>" in updated or "</FILL>" in updated:
        raise ValueError("Residual <FILL> placeholder remains in SUBMISSION.md")
    words = len(re.findall(r"\S+", updated))
    if words > 800:
        raise ValueError(f"Finalized SUBMISSION.md word count {words} > 800")
    return updated


def finalize_submission(
    *,
    root: Path = ROOT,
    name: str,
    college: str,
    roll: str,
    repo_url: str,
    ai_summary: str,
    commit_tag: bool = False,
) -> dict[str, object]:
    """Stamp `SUBMISSION.md`, validate schema/provenance, and optionally tag `submission`."""
    st = _git(["status", "--porcelain"], cwd=root)
    if st.returncode != 0:
        raise RuntimeError("Not a git repository")
    if commit_tag and st.stdout.strip():
        raise RuntimeError(
            f"Working tree must be clean at code freeze C1 before finalizing:\n{st.stdout}"
        )

    c1_sha = _git(["rev-parse", "HEAD"], cwd=root).stdout.strip()
    sub_path = root / "SUBMISSION.md"
    final_txt = populate_submission_fields(
        sub_path.read_text(encoding="utf-8"),
        name=name,
        college=college,
        roll=roll,
        repo_url=repo_url,
        commit_sha=c1_sha,
        ai_summary=ai_summary,
    )
    sub_path.write_text(final_txt, encoding="utf-8", newline="\n")

    v02 = check_v02_submission_md(root)
    if v02.status != "PASS":
        raise RuntimeError(f"V02 check failed after finalization: {v02.evidence}")

    c2_sha = c1_sha
    if commit_tag:
        _git(["add", "SUBMISSION.md"], cwd=root)
        cm = _git(["commit", "-m", "P12: finalize submission metadata and freeze commit"], cwd=root)
        if cm.returncode != 0:
            raise RuntimeError(f"Failed to commit C2: {cm.stderr}")
        c2_sha = _git(["rev-parse", "HEAD"], cwd=root).stdout.strip()
        diff_files = _git(["diff", "--name-only", c1_sha, c2_sha], cwd=root).stdout.splitlines()
        if diff_files != ["SUBMISSION.md"]:
            raise RuntimeError(f"Unexpected diff files between C1 and C2: {diff_files}")
        _git(["tag", "-f", "submission", c2_sha], cwd=root)

    return {
        "status": "ok",
        "c1_freeze_sha": c1_sha,
        "c2_final_sha": c2_sha,
        "tagged_submission": commit_tag,
        "v02_evidence": v02.evidence,
        "word_count": len(re.findall(r"\S+", final_txt)),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m aegis.tools.finalize`."""
    parser = argparse.ArgumentParser(prog="aegis.tools.finalize")
    parser.add_argument("--name", required=True)
    parser.add_argument("--college", required=True)
    parser.add_argument("--roll", required=True)
    parser.add_argument("--repo-url", required=True)
    parser.add_argument("--ai-summary", required=True)
    parser.add_argument("--commit-tag", action="store_true")
    args = parser.parse_args(argv)
    out = finalize_submission(
        name=args.name,
        college=args.college,
        roll=args.roll,
        repo_url=args.repo_url,
        ai_summary=args.ai_summary,
        commit_tag=args.commit_tag,
    )
    sys.stdout.write(orjson.dumps(out, option=orjson.OPT_INDENT_2).decode() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
