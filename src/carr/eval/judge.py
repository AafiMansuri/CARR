"""LLM judge: one call per (PR, run) that labels every pipeline issue against the human
comments. Labels follow SWE-PRBench RUBRIC.md v0.4.1 (CONFIRMED / PLAUSIBLE / FABRICATED).

Design (roadmap Section 4, approved Nov 30):
  - Judges the *consolidated* list once; post-critique metrics use the subset in `final`.
  - Blind: no condition, model, severity, category or specialist names. Issues are sorted by
    file and line and relabelled I1..In; human comments H1..Hm. Code maps ids back.
  - Two stages, propose then verify:
      1. one call labels every issue and *proposes* matches (each with a verbatim quote
         of the human's concern, checked by code);
      2. one small call per proposed (issue, human comment) pair answers a single yes/no
         question: same requested change? Only verified pairs count as matches.
    The verifier sees neither the proposer's reasoning nor the other comments, so it can't
    be anchored by them. It can only remove matches, never add them.
  - One-to-one matching, DUPLICATE, and human CAUGHT/MISSED are computed by code
    (matching.py), never by the judge.
  - Failures are visible: an issue the judge skips is UNJUDGED (never silently PLAUSIBLE),
    and every correction code makes to the reply is recorded in `notes`.

Plain functions, not a LangGraph graph: a fixed two-step sequence with no branching
decided by the model, so a graph would add ceremony without adding control flow.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from carr.eval.reference import Reference, build_reference
from carr.llm.client import LLMError
from carr.schema import HumanComment, Issue, PRRecord

# JUDGE_VERSION: bump on any prompt/logic change; recorded with every judgment.
# v1 -> v2 (Nov 30, dev PRs agents__3524 + chia-blockchain__20282): v1 matched on topic and
# on code visible in a human comment's hunk rather than the comment's concern. These two
# PRs were used to tune the prompt, so they are excluded from the judge-validation sample.
# v2 -> v3: v2 still asserted things the human never said. Each match now carries a verbatim
# quote of the human's concern, checked by code (quote_found); unquotable matches are dropped.
# v3 -> v4: v3 still matched real quotes to different concerns. Added the pairwise verifier;
# hunk tail 12 -> 30 lines (12 showed the full hunk for only 48% of comments) plus the
# enclosing function from the hunk header; outdated comments relocated where possible.
# v4 -> v5: evidence windows (reference.py + evidence.py); two proposer samples with pooled
# matches (v4 lost real matches between samples), labels from sample 1, sample agreement
# recorded as a judge-noise measure.
# v5 -> v6 (Dec 1, from the paraphrase/decoy control, scripts/judge_control.py): (1) a
# quote filed under the wrong H-id is moved to the one comment that contains it (5 of 25
# paraphrase misses); (2) the verifier accepts an issue covering one of several requests in
# a comment, as the rubric already said (6 of 25 misses). Proposer prompt unchanged.
JUDGE_VERSION = "v6"
RUN_ID = "judge"       # cache namespace; the prompt text itself is in the cache key
# two samples, then a retry slot used only if an issue is missing from both
SAMPLE_RUN_IDS = (RUN_ID, f"{RUN_ID}-s2", f"{RUN_ID}-retry1")
VERIFY_RUN_ID = "verify"
HUNK_TAIL = 30         # lines of a human comment's diff hunk shown (same as the +-30 window)
MAX_TOKENS = 12000
VERIFY_MAX_TOKENS = 4000

Label = Literal["CONFIRMED", "PLAUSIBLE", "FABRICATED"]

JUDGE_SYSTEM = """\
You evaluate an automated code reviewer by comparing its issues with the review comments \
human reviewers left on the same pull request.

You are given:
1. The PR title, description and full diff.
2. Line-numbered excerpts of the repository after the PR, around every cited location.
3. The human review comments (H1, H2, ...), each with the end of the diff hunk the reviewer \
was looking at; the comment refers to the last line shown. The code may have changed after \
the comment was written.
4. The automated issues (I1, I2, ...), each with the code it quotes as evidence.

Label every issue with exactly one of:

CONFIRMED - at least one human comment raises the same underlying concern: it is about the \
same code or functional area and would lead to the same kind of code change. Wording, \
abstraction level and the exact line may differ, and a partial match counts if the core \
concern is the same. List every matching human comment in `matches`.

PLAUSIBLE - no human comment raises this concern, but the issue is grounded in the code \
shown, its claims about that code are factually correct, and a reasonable engineer might \
raise it. Not being raised by a human is never, on its own, a reason for FABRICATED.

FABRICATED - the issue makes a factually incorrect claim about the code, describes a \
problem that does not exist in the code shown, or relies on files, functions, variables or \
behaviour that do not exist where it says they do.

Rules:
- Check claims against the diff and the excerpts, not against the issue's own evidence: the \
evidence may be misquoted.
- An issue may depend on code elsewhere in the repository that you cannot see. Do not call \
it FABRICATED for that alone; use FABRICATED only when the code shown contradicts it or \
shows that what it names does not exist.
- A human comment's concern is what its comment text asks for. The code in its diff hunk \
only shows where it was written; an issue about other aspects of that same code does not \
match it.
- Being about the same file, function or topic is not enough: match only if the human \
comment and the issue ask for the same kind of change.
- For every match, `quote` must copy word for word the words of that human comment's text \
(not its diff hunk) that state the concern the issue shares. If no words in the comment \
ask for the same change as the issue, it is not a match.
- A generic concern (e.g. "add tests", "add error handling") matches a human comment only \
if the human asked for the same thing about the same code.
- `matches` must be empty unless the label is CONFIRMED.
- Write `reason` (one to three sentences) before choosing the label.
- Return exactly one entry per issue id."""


class Match(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(description="Human comment id, e.g. H2.")
    quote: str = Field(description="Words copied exactly from that human comment's text "
                                   "stating the shared concern.")


class JudgeItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(description="Issue id, e.g. I3.")
    reason: str = Field(description="One to three sentences justifying the label. For a "
                                    "match, name the change each side asks for.")
    label: Label
    matches: list[Match] = Field(description="Human comments raising the same concern. "
                                             "Empty unless label is CONFIRMED.")


class JudgeReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[JudgeItem]


# --------------------------------------------------------------------------- prompt


def hunk_tail(hunk: str, n: int = HUNK_TAIL) -> str:
    lines = [l for l in hunk.splitlines() if not l.startswith("@@")]
    return "\n".join(lines[-n:])


def hunk_scope(hunk: str) -> str:
    """The enclosing function/class git writes after the hunk header ('@@ -1,2 +1,3 @@ def f(')."""
    first = hunk.split("\n", 1)[0]
    parts = first.split("@@")
    return parts[2].strip() if first.startswith("@@") and len(parts) >= 3 else ""


def blind_order(issues: list[Issue]) -> list[Issue]:
    """Sort so ids/categories can't be inferred from position (specialists emit in blocks)."""
    return sorted(issues, key=lambda i: (i.file, i.start_line, i.end_line or 0, i.description))


def _render_human(hid: str, c: HumanComment, relocated: int | None = None) -> str:
    if c.line is not None:
        where = f"line {c.line}"
    elif relocated is not None:
        where = f"outdated; the code it refers to is now around line {relocated}"
    else:
        where = "outdated: the code it refers to changed after this comment"
    scope = hunk_scope(c.diff_hunk)
    return "\n".join([f"### {hid} - {c.file} ({where})" + (f", in `{scope}`" if scope else ""),
                      "Code the reviewer was looking at (the comment is on the last line):",
                      "```diff", hunk_tail(c.diff_hunk), "```", "Comment:", c.body.strip()])


def _render_issue(iid: str, i: Issue) -> str:
    lines = f"line {i.start_line}" if i.end_line is None else f"lines {i.start_line}-{i.end_line}"
    return "\n".join([f"### {iid} - {i.file} ({lines})", i.description.strip(),
                      "Evidence quoted by the reviewer:", "```", i.evidence.rstrip(), "```"])


def judge_messages(record: PRRecord, ref: Reference, issues: list[Issue],
                   comments: list[HumanComment]) -> list[dict]:
    """Order for prompt caching: shared PR material first, the issues (which vary by
    condition) last."""
    pr = record.input
    header = [f"# Pull request: {pr.title}", f"Repository: {pr.repo}"]
    if pr.description:
        header += ["", "Description:", pr.description]
    human = "\n\n".join(_render_human(f"H{k}", c, ref.relocated.get(c.comment_id))
                         for k, c in enumerate(comments, 1))
    auto = "\n\n".join(_render_issue(f"I{k}", i) for k, i in enumerate(issues, 1))
    user = "\n\n".join(["\n".join(header), ref.text, "## Human review comments", human,
                        "## Automated issues to label", auto,
                        f"Label all {len(issues)} issues (I1-I{len(issues)})."])
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------- normalise


class IssueJudgment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    issue_id: str                               # pipeline id, e.g. "correctness-3"
    label: Literal["CONFIRMED", "PLAUSIBLE", "FABRICATED", "UNJUDGED"]
    matches: tuple[str, ...] = ()               # dataset comment_ids, verified
    reason: str = ""
    notes: tuple[str, ...] = ()                 # corrections code made to the raw reply
    proposed: tuple[str, ...] = ()              # matches before verification (proposer quality)
    sample_labels: tuple[str, ...] = ()         # each proposer sample's label, in order
    verifications: tuple["Verification", ...] = ()


class Verification(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    comment_id: str
    same_change: bool | None                    # None = verifier call failed (not a match)
    human_asks: str = ""
    issue_asks: str = ""


IssueJudgment.model_rebuild()

MIN_QUOTE_WORDS = 4


def _norm(text: str) -> str:
    return " ".join(text.replace("`", "").lower().split())


def quote_found(quote: str, body: str) -> bool:
    """The judge's quote must really be in the human comment (case/whitespace/backtick-
    insensitive) and be long enough to carry a concern: >= MIN_QUOTE_WORDS words, or the
    whole comment if it is shorter."""
    q, b = _norm(quote), _norm(body)
    return bool(q) and q in b and len(q.split()) >= min(MIN_QUOTE_WORDS, len(b.split()))


def normalise(reply: JudgeReply, issue_ids: dict[str, str], human_ids: dict[str, str],
              human_bodies: dict[str, str]) -> tuple[list[IssueJudgment], list[str]]:
    """Map I*/H* ids back and enforce the label rules. Returns (judgments, errors).

    human_ids: H-label -> comment_id; human_bodies: comment_id -> comment text."""
    errors: list[str] = []
    seen: dict[str, IssueJudgment] = {}
    for item in reply.items:
        real = issue_ids.get(item.id.strip())
        if real is None:
            errors.append(f"unknown issue id {item.id!r}")
            continue
        if real in seen:
            errors.append(f"duplicate entry for {item.id}; kept the first")
            continue
        notes, matches = [], []
        for m in item.matches:
            cid = human_ids.get(m.id.strip())
            if cid is not None and quote_found(m.quote, human_bodies[cid]):
                matches.append(cid)
                continue
            # v6: the judge sometimes copies the right words but files them under a
            # neighbouring id. If the quote is in exactly one comment, that is the one it
            # meant; move the match there (the verifier still has to accept the pair).
            owners = [c for c, body in human_bodies.items() if quote_found(m.quote, body)]
            if len(owners) == 1:
                notes.append(f"match {m.id} moved to {owners[0]}: quote is from that comment")
                matches.append(owners[0])
            elif cid is None:
                notes.append(f"unknown human id {m.id!r} dropped")
            else:
                notes.append(f"match {m.id} dropped: quote not in comment ({m.quote[:60]!r})")
        label = item.label
        if label != "CONFIRMED" and matches:
            notes.append(f"matches on a {label} issue dropped")
            matches = []
        if label == "CONFIRMED" and not matches:
            notes.append("CONFIRMED without a valid match -> PLAUSIBLE")
            label = "PLAUSIBLE"
        seen[real] = IssueJudgment(issue_id=real, label=label, matches=tuple(dict.fromkeys(matches)),
                                   reason=item.reason, notes=tuple(notes))
    return list(seen.values()), errors


def merge_samples(samples: list[dict[str, IssueJudgment]], ids: list[str]) -> dict[str, IssueJudgment]:
    """Pool matches across proposer samples; label, reason from the first sample that has
    the issue. Matches are unverified at this point: the verifier is the precision gate."""
    out: dict[str, IssueJudgment] = {}
    for iid in ids:
        present = [sm[iid] for sm in samples if iid in sm]
        if not present:
            out[iid] = IssueJudgment(issue_id=iid, label="UNJUDGED")
            continue
        base = present[0]
        matches = tuple(dict.fromkeys(m for p in present for m in p.matches))
        notes = tuple(f"s{k}: {n}" for k, p in enumerate(present, 1) for n in p.notes)
        out[iid] = base.model_copy(update={
            "label": "CONFIRMED" if matches else base.label, "matches": matches, "notes": notes,
            "sample_labels": tuple(p.label for p in present)})
    return out


# --------------------------------------------------------------------------- verifier

VERIFY_SYSTEM = """\
You check one proposed match between a human code-review comment and an issue raised by an \
automated reviewer on the same pull request.

They match only if the issue raises the same underlying concern as the human comment: it is \
about the same code and would lead to the same kind of code change. Wording and level of \
detail may differ, and one may be broader than the other, as long as the core concern is \
the same. If the human comment asks for several changes, the issue matches when it asks for \
one of them; it does not need to cover all of them.

They do not match if they only share a file, function, line or topic; if the issue is \
about a different aspect of the code the human commented on; or if one is generic advice \
(e.g. "add tests") and the other a specific request.

The human comment's concern is what its text asks for. The code shown with it only shows \
where it was written.

First state what change the human asks for, then what change the issue asks for, then \
decide."""


class VerifyReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    human_asks: str = Field(description="One sentence: the change the human comment asks for.")
    issue_asks: str = Field(description="One sentence: the change the issue asks for.")
    same_change: bool


def verify_messages(c: HumanComment, i: Issue) -> list[dict]:
    user = "\n\n".join(["## Human review comment", _render_human("Human comment", c),
                         "## Automated issue", _render_issue("Issue", i)])
    return [{"role": "system", "content": VERIFY_SYSTEM}, {"role": "user", "content": user}]


def verify_pair(client, model: str, c: HumanComment, i: Issue, tags: dict) -> tuple[Verification, float]:
    """The message holds only this pair's text, so the same pair gets the same cached verdict
    in every condition and every rerun."""
    try:
        r = client.call(model, verify_messages(c, i), run_id=VERIFY_RUN_ID, schema=VerifyReply,
                        max_tokens=VERIFY_MAX_TOKENS, tags={**tags, "node": "verify"})
    except LLMError:
        return Verification(comment_id=c.comment_id, same_change=None), 0.0
    v = r.parsed
    return Verification(comment_id=c.comment_id, same_change=v.same_change,
                        human_asks=v.human_asks, issue_asks=v.issue_asks), r.cost_usd


def apply_verifications(j: IssueJudgment, verdicts: list[Verification]) -> IssueJudgment:
    kept = tuple(v.comment_id for v in verdicts if v.same_change)
    notes = list(j.notes)
    notes += [f"verifier call failed for {v.comment_id}; not counted" for v in verdicts
              if v.same_change is None]
    label = j.label
    if not kept:
        # Fall back to what the samples said about correctness (PLAUSIBLE or FABRICATED).
        label = next((l for l in j.sample_labels if l != "CONFIRMED"), "PLAUSIBLE")
        notes.append(f"no proposed match survived verification -> {label}")
    return j.model_copy(update={"label": label, "matches": kept, "proposed": j.matches,
                                "verifications": tuple(verdicts), "notes": tuple(notes)})


# --------------------------------------------------------------------------- main entry


def judge_pr(client, model: str, record: PRRecord, worktree: Path,
             issues: list[Issue]) -> dict:
    """Judge one PR's issues. Returns a JSON-ready row for judgments.jsonl."""
    comments = list(record.truth.comments)
    ordered = blind_order(issues)
    ref = build_reference(record.input, worktree, ordered, comments)
    row = {"task_id": record.input.task_id, "judge_model": model, "judge_version": JUDGE_VERSION,
           "n_issues": len(issues), "n_humans": len(comments), "reference_tokens": ref.token_count,
           "missing_files": list(ref.missing_files), "cost_usd": 0.0, "input_tokens": 0,
           # used by scoring: reachable-comment subset and the evidence metric
           "relocated": ref.relocated,
           "evidence": {k: {"found": e.found, "in_diff": e.in_diff} for k, e in ref.evidence.items()},
           "judgments": [], "errors": []}
    if not issues:
        return row  # nothing to label; recall is 0 for this PR, no call needed

    issue_ids = {f"I{k}": i.id for k, i in enumerate(ordered, 1)}
    human_ids = {f"H{k}": c.comment_id for k, c in enumerate(comments, 1)}
    bodies = {c.comment_id: c.body for c in comments}
    messages = judge_messages(record, ref, ordered, comments)
    tags = {"task_id": record.input.task_id, "node": "judge", "judge_version": JUDGE_VERSION}

    # Stage 1: two independent proposer samples (different run_id = fresh sample). Their
    # matches are pooled, so a match either sample sees reaches the verifier; labels come
    # from the first sample. A third call only if some issue is missing from both.
    samples: list[dict[str, IssueJudgment]] = []
    for k, run_id in enumerate(SAMPLE_RUN_IDS):
        if k == 2 and all(any(i.id in sm for sm in samples) for i in ordered):
            break  # retry slot: only used if some issue is still missing from every sample
        try:
            r = client.call(model, messages, run_id=run_id, schema=JudgeReply,
                            max_tokens=MAX_TOKENS, tags={**tags, "sample": run_id})
        except LLMError as e:
            row["errors"].append(f"{run_id}: {e}")
            continue
        row["cost_usd"] += r.cost_usd
        row["input_tokens"] += r.input_tokens
        got, errs = normalise(r.parsed, issue_ids, human_ids, bodies)
        row["errors"] += [f"{run_id}: {e}" for e in errs]
        samples.append({j.issue_id: j for j in got})

    judged = merge_samples(samples, [i.id for i in ordered])
    both = [i.id for i in ordered if sum(i.id in sm for sm in samples[:2]) == 2]
    row["sample_agreement"] = (sum(samples[0][x].label == samples[1][x].label for x in both)
                               / len(both)) if both else None

    # Stage 2: verify every proposed pair independently.
    by_issue = {i.id: i for i in ordered}
    by_comment = {c.comment_id: c for c in comments}
    for iid, j in list(judged.items()):
        if not j.matches:
            continue
        verdicts = []
        for cid in j.matches:
            v, cost = verify_pair(client, model, by_comment[cid], by_issue[iid], tags)
            row["cost_usd"] += cost
            if v.same_change is None:
                row["errors"].append(f"verify {iid} x {cid} failed")
            verdicts.append(v)
        judged[iid] = apply_verifications(j, verdicts)

    row["judgments"] = [judged[i.id].model_dump() for i in ordered]
    return row
