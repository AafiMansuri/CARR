"""Download SWE-PRBench (pinned revision) and load the Python subset as PRRecords.

Only raw JSON is used (no `datasets` library): prs.jsonl for PR metadata and diffs,
annotations/*_human.json for the filtered ground truth, evals/eval_100.json for the
paper's split. The raw `human_review_comments` field in prs.jsonl is deliberately
ignored: it includes replies and unfiltered comments.
"""

import json
import re
from pathlib import Path

from carr.schema import GroundTruth, HumanComment, PRInput, PRRecord

REPO_ID = "foundry-ai/swe-prbench"
# Pinned dataset commit (Nov 25, 2026; last modified Mar 30, 2026). Bump only deliberately.
REVISION = "b87f5797aef3ed2c3153bb1304ea4d801d36ba6e"
RAW_DIR = Path("data/raw/swe-prbench")  # gitignored

DESCRIPTION_MAX_WORDS = 400


def download(raw_dir: Path = RAW_DIR) -> Path:
    """Fetch the files we need at the pinned revision. Idempotent: re-runs reuse local files."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=REPO_ID, repo_type="dataset", revision=REVISION, local_dir=raw_dir,
        allow_patterns=["dataset/prs.jsonl", "dataset/evals/*", "dataset/annotations/*"],
    )
    return raw_dir / "dataset"


_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_CHECKBOX = re.compile(r"^\s*[-*]\s*\[[ xX]\].*$", re.M)
_BARE_HEADING = re.compile(r"^\s*#+\s.*$", re.M)


def clean_description(text: str | None, max_words: int = DESCRIPTION_MAX_WORDS) -> str:
    """Strip PR-template noise (HTML comment hints, checklists, bare headings), then cap length.

    Headings are removed because templates leave them even when the section is empty
    ("## Issue Link / Problem Description"); real content under them is kept.
    """
    t = _HTML_COMMENT.sub("", text or "")
    t = _CHECKBOX.sub("", t)
    t = _BARE_HEADING.sub("", t)
    t = re.sub(r"\n{3,}", "\n\n", t.replace("\r\n", "\n")).strip()
    words = t.split()
    if len(words) > max_words:
        t = " ".join(words[:max_words]) + " [...]"
    return t


# AI review bots that slipped through the dataset's own filter (found Nov 25: 37 comments,
# almost all `gemini-code-assist`). Rule is about authorship, fixed before any results.
_BOT_REVIEWER = re.compile(r"(\[bot\]$|-bot$|^gemini-code-assist$|^copilot|^coderabbit)", re.I)
_BOT_BADGE = re.compile(r"gstatic\.com/codereviewagent", re.I)


def is_bot_comment(c: dict) -> bool:
    return bool(_BOT_REVIEWER.search(c.get("reviewer") or "") or _BOT_BADGE.search(c.get("body") or ""))


def _to_record(pr: dict, ann: dict) -> PRRecord:
    comments = tuple(
        HumanComment(comment_id=c["comment_id"], body=c["body"], file=c["file"],
                     line=c.get("line"), is_in_diff=bool(c["is_in_diff"]),
                     diff_hunk=c.get("diff_hunk") or "")
        for c in ann["comments"] if not is_bot_comment(c)
    )
    return PRRecord(
        input=PRInput(
            task_id=pr["task_id"], repo=pr["repo"], title=pr["title"] or "",
            description=clean_description(pr.get("description")),
            base_commit=pr["base_commit"], diff=pr["diff_patch"],
            changed_files=tuple(pr["changed_files"]),
        ),
        truth=GroundTruth(difficulty=pr["difficulty"], comments=comments),
        repo_clone_url=pr["repo_clone_url"],
    )


def load_records(dataset_dir: Path | None = None) -> dict[str, PRRecord]:
    """Python PRs with at least one ground-truth comment, keyed by task_id."""
    d = dataset_dir or (RAW_DIR / "dataset")
    records: dict[str, PRRecord] = {}
    with open(d / "prs.jsonl") as f:
        for line in f:
            pr = json.loads(line)
            if pr["language"] != "Python":
                continue
            ann = json.loads((d / "annotations" / f"{pr['task_id']}_human.json").read_text())
            rec = _to_record(pr, ann)
            if not rec.truth.comments:
                continue  # no (human) ground truth -> recall undefined
            records[pr["task_id"]] = rec
    return records


def load_eval100_ids(dataset_dir: Path | None = None) -> set[str]:
    d = dataset_dir or (RAW_DIR / "dataset")
    return {e["task_id"] for e in json.loads((d / "evals" / "eval_100.json").read_text())}


SPLITS_DIR = Path("data/splits")


def load_split(name: str, splits_dir: Path = SPLITS_DIR) -> list[str]:
    """Read a frozen split file (one task_id per line)."""
    return [l.strip() for l in (splits_dir / f"{name}.txt").read_text().splitlines() if l.strip()]
