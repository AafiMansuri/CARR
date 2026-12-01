"""Every prompt in the review pipeline. Identical across conditions A/B/C.

Message layout is ordered for provider prompt caching: the part shared by all three
specialists (system message + PR header + context) comes first; the role-specific focus
comes last, so the 2nd and 3rd specialist calls reuse the cached prefix.

These texts are part of the cache key: editing one re-runs every call that uses it.
They will be frozen after dev iteration.
"""

import json

from carr.schema import Category, ContextBundle, Issue, PRInput

# --------------------------------------------------------------------------- specialists

SPECIALIST_SYSTEM = """\
You are an experienced software engineer reviewing a pull request in a Python project. \
Raise the problems a careful reviewer on this project would raise in review comments: \
bugs, risky changes, unclear code, missing tests, inconsistencies with the codebase. \
Report every concrete concern you have, including smaller ones; a later step filters weak \
claims, so do not hold back a real concern because it seems minor.

Rules:
- Every issue must point to a line in the new version of a file: a changed file, or other \
repository code shown to you.
- `evidence` must be copied exactly from the code shown to you.
- Only report issues in code you were shown. Do not guess about code you cannot see."""

ROLE_INSTRUCTIONS: dict[Category, str] = {
    "correctness": (
        "Correctness and logic. Bugs and logic errors: wrong results, unhandled edge cases "
        "(empty or None inputs, boundaries), incorrect error handling, broken control flow, "
        "concurrency problems. Also flag security or performance problems if you see them."
    ),
    "integration": (
        "Integration and contracts. How the change fits the rest of the codebase: changed "
        "signatures or behaviour that existing callers may not handle, backward-compatibility "
        "breaks, inconsistency with how similar things are done elsewhere in the repository, "
        "related code, configuration or tests that should have been updated."
    ),
    "maintainability": (
        "Maintainability and conventions. Clarity and conventions: misleading names, logic "
        "that needs a comment or documentation, duplicated or dead code, missing or weak tests "
        "for the change, typos, departures from the project's conventions."
    ),
}


def render_pr_header(pr: PRInput) -> str:
    files = "\n".join(f"- {f}" for f in pr.changed_files)
    return (f"# Pull request\nRepository: {pr.repo}\nTitle: {pr.title}\n\n"
            f"Description:\n{pr.description or '(none)'}\n\nChanged files:\n{files}")


def specialist_messages(pr: PRInput, bundle: ContextBundle, role: Category,
                        max_issues: int) -> list[dict]:
    user = (f"{render_pr_header(pr)}\n\n{bundle.render()}\n\n"
            f"# Your focus\n{ROLE_INSTRUCTIONS[role]}\n\n"
            f"Return up to {max_issues} issues, most important first. "
            f"If nothing in your focus area is wrong, return an empty list.")
    return [{"role": "system", "content": SPECIALIST_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------- consolidator

CONSOLIDATOR_SYSTEM = """\
You merge the findings of three code reviewers who looked at the same pull request. \
Group issues that describe the same underlying problem (same root cause, usually the same \
place in the code). Issues that are merely related but describe different problems stay in \
separate groups. For each group choose the one issue whose description is clearest and \
assign a severity:
- critical: likely to cause incorrect behaviour, crashes, data loss, or security problems
- moderate: a real problem that should be fixed but is not urgent
- none: style, naming, documentation, or other minor points

Every issue id must appear in exactly one group. A group may contain a single issue."""


def _issue_json(issues: list[Issue], with_evidence: bool) -> str:
    rows = []
    for i in issues:
        row = {"id": i.id, "file": i.file, "start_line": i.start_line, "end_line": i.end_line,
               "description": i.description}
        if with_evidence:
            row["evidence"] = i.evidence
        rows.append(row)
    return json.dumps(rows, indent=1, ensure_ascii=False)


def consolidator_messages(issues: list[Issue]) -> list[dict]:
    return [{"role": "system", "content": CONSOLIDATOR_SYSTEM},
            {"role": "user", "content": f"Issues:\n{_issue_json(issues, with_evidence=False)}"}]


# --------------------------------------------------------------------------- critique

CRITIQUE_SYSTEM = """\
You check code review comments before they are posted. You see the same pull request and \
code context the reviewers saw, plus their issues. For each issue decide whether the claim \
is supported by the code shown:
- keep: the code shown supports the claim (the problem is visible, or clearly follows from it)
- drop: the evidence is not in the code shown, the claim contradicts the code, or it depends \
on code the reviewer could not see

Judge only whether the claim is supported, not whether it is important. A minor but correct \
issue must be kept. Give a one-sentence reason for every decision."""


def critique_messages(pr: PRInput, bundle: ContextBundle, issues: list[Issue]) -> list[dict]:
    user = (f"{render_pr_header(pr)}\n\n{bundle.render()}\n\n"
            f"# Review issues to check\n{_issue_json(issues, with_evidence=True)}")
    return [{"role": "system", "content": CRITIQUE_SYSTEM}, {"role": "user", "content": user}]
