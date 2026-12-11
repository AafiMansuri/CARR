"""Core data types shared by every part of CARR.

Three groups:
  1. Data in   - PRInput, HumanComment, GroundTruth, PRRecord
  2. Context   - Snippet, RetrievalStats, ContextBundle
  3. Issues    - IssueDraft (LLM output), Issue (pipeline record)

All models are frozen (read-only). Graph nodes never mutate an object; they build a
new one (e.g. `issue.model_copy(update={...})`). This matches how LangGraph state
updates work: a node returns new values, it does not edit old ones in place.

Container fields use tuples, not lists, because `frozen=True` only blocks attribute
reassignment; a list inside a frozen model could still be appended to.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Difficulty = Literal["Type1_Direct", "Type2_Contextual", "Type3_Latent_Candidate"]
Condition = Literal["A", "B", "C", "O"]  # O: oracle-context diagnostic (dev only), not a condition
Category = Literal["correctness", "integration", "maintainability"]
Severity = Literal["none", "moderate", "critical"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- #
# 1. Data in
# --------------------------------------------------------------------------- #


class PRInput(_Frozen):
    """Everything the review pipeline is allowed to know about a PR.

    The graph accepts only this type, so ground truth and the difficulty label
    cannot leak into prompts. `task_id` and `base_commit` are for bookkeeping and
    repo access; the prompt builder does not render them.
    """

    task_id: str
    repo: str
    title: str
    description: str  # cleaned by the loader; may be empty
    base_commit: str
    diff: str
    changed_files: tuple[str, ...]


class HumanComment(_Frozen):
    """One ground-truth reviewer comment (from annotations/*_human.json)."""

    comment_id: str
    body: str
    file: str
    # GitHub's position in the PR's *latest* version; null when the comment is outdated
    # (the line no longer exists after later commits; ~70% of dev comments).
    line: int | None
    is_in_diff: bool
    # The code the reviewer saw when commenting; the comment is on its last line. The only
    # faithful record for outdated comments, so the judge is shown its tail.
    diff_hunk: str = ""


class GroundTruth(_Frozen):
    """The answer key for one PR. Read only by evaluation code."""

    difficulty: Difficulty
    comments: tuple[HumanComment, ...]


class PRRecord(_Frozen):
    """A full dataset row. Lives outside the graph; the runner splits it up:
    `.input` goes into the graph, `.truth` goes to evaluation."""

    input: PRInput
    truth: GroundTruth
    repo_clone_url: str


# --------------------------------------------------------------------------- #
# 2. Context
# --------------------------------------------------------------------------- #


class Snippet(_Frozen):
    """One unit of extra context beyond the diff. Lines are 1-indexed, inclusive."""

    path: str
    start_line: int
    end_line: int
    text: str
    source: str  # B: rule name ("enclosing_function", "caller", ...); C: "agent"
    reason: str = ""  # C: the agent's stated reason. For analysis only, never rendered.


class RetrievalStats(_Frozen):
    """Cost of *gathering* context (exploration). Zero for A and B.
    Kept separate from ContextBundle.token_count, which is what reviewers *see*."""

    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class ContextBundle(_Frozen):
    """The single interface between a context condition and the reviewers.

    `diff` is required, so every condition always includes the full diff.
    `render()` is the only way the bundle becomes prompt text, for every condition.
    """

    condition: Condition
    diff: str
    snippets: tuple[Snippet, ...] = ()
    token_count: int  # o200k_base count of render(); the "budget" in H4
    retrieval: RetrievalStats = RetrievalStats()
    # How the bundle was built (B: tokens/units per layer, what didn't fit). Never rendered;
    # for analysis only, e.g. to show B really adds context.
    build_stats: dict = {}

    def render(self) -> str:
        parts = ["## Diff", "```diff", self.diff.rstrip("\n"), "```"]
        if self.snippets:
            parts.append("\n## Additional context from the repository (after the PR)")
            for s in self.snippets:
                # Deliberately omit `source` and `reason`: B would show rule names and
                # C would show the agent's reasoning, making formatting differ by condition.
                parts += [f"\n### {s.path} (lines {s.start_line}-{s.end_line})",
                          "```python", s.text.rstrip("\n"), "```"]
        return "\n".join(parts)


# --------------------------------------------------------------------------- #
# 3. Issues
# --------------------------------------------------------------------------- #


class IssueDraft(BaseModel):
    """What a specialist LLM returns. Its JSON schema is sent for structured output,
    so it holds only what the LLM alone can provide. Not frozen: it's a parsing
    target, converted to an Issue immediately."""

    model_config = ConfigDict(extra="forbid")

    file: str = Field(description="Repo-relative path of the file the issue is in.")
    start_line: int = Field(description="Line number in the new version of the file.")
    end_line: int | None = Field(None, description="Last line, if the issue spans several lines.")
    description: str = Field(description="What is wrong and why it matters.")
    evidence: str = Field(description="The exact code (quoted from the context) that shows the problem.")

    @model_validator(mode="after")
    def _normalise_range(self) -> "IssueDraft":
        # LLMs sometimes emit end_line < start_line or end == start; treat both as a single line.
        if self.end_line is not None and self.end_line <= self.start_line:
            self.end_line = None
        return self


class Issue(_Frozen):
    """A review issue as the pipeline carries it. `category` is set by code (from the
    specialist that produced it), `severity` by the consolidator."""

    id: str  # e.g. "correctness-3"; stable, used by matching
    category: Category
    file: str
    start_line: int
    end_line: int | None = None
    description: str
    evidence: str
    severity: Severity | None = None
    sources: tuple[Category, ...]  # specialists that raised it (several after merging)

    @classmethod
    def from_draft(cls, draft: IssueDraft, category: Category, index: int) -> "Issue":
        return cls(id=f"{category}-{index}", category=category, sources=(category,),
                   **draft.model_dump())
