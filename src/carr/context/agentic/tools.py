"""Condition C's repository tools: what the retrieval agent can do, and how results look to it.

Design rules (they matter more than the code):
  - Read-only, and confined to the PR's worktree (the repo *after* the PR). `safe_path`
    blocks '../' escapes; nothing here writes a file or runs anything but `git grep`.
  - Deterministic: same worktree + same arguments -> same text. The worktree is fingerprinted
    (repos.py), so a cached agent run replays exactly.
  - Results are plain text written for a model: line-numbered, with a header saying what
    was shown and an explicit note when output was cut, plus how to get the rest.
  - Errors are *results*, not exceptions ("Error: ..."). The agent reads them and can try
    again; the loop never crashes because the model passed a bad path or regex.
  - The agent never writes context text itself. `add_context` takes a file and a line range
    and code copies the lines, so the reviewers can't be shown hallucinated code.

Six tools. `find_references` and `get_imports` from the roadmap are left out on purpose:
they are `search_code` on a name and `read_file` on the top of a file, and overlapping
tools make the model's choice harder without adding anything it can't already do.
"""

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from carr.context.static_expansion import PyFile, Repo, _def_pattern, _start, shown_lines
from carr.schema import Snippet
from carr.tokens import count_tokens

SEARCH_MAX_HITS = 40
SEARCH_LINE_CHARS = 160
READ_MAX_LINES = 200
LIST_MAX_ENTRIES = 100
DEFINITION_MAX = 10
DIFF_COVERED = 0.8   # same rule as B: a range the diff already shows (>= 80%) is refused


# --------------------------------------------------------------------------- tool arguments
# Each tool's arguments are a pydantic model; its JSON schema (with these descriptions) is
# what the model sees. Descriptions are part of the prompt: they say when to use the tool.


class SearchCode(BaseModel):
    """Search the repository's files for text (like grep). Returns matching lines as
    path:line: text. Use it to find where a function, class, variable or string is used."""
    pattern: str = Field(description="Text to search for. Literal unless regex is true.")
    path: str | None = Field(None, description="Only search this file or directory, e.g. 'src/pkg'.")
    regex: bool = Field(False, description="Treat pattern as a POSIX extended regex "
                                           "(use [[:space:]], not \\s; no \\b).")


class FindDefinition(BaseModel):
    """Find where a Python function or class is defined. Returns path:start-end and the
    signature for each definition with that name."""
    name: str = Field(description="Function, method or class name, without module prefix, e.g. 'parse_args'.")


class ReadFile(BaseModel):
    """Read lines of a file, with line numbers (at most 200 lines per call)."""
    path: str = Field(description="Repo-relative path.")
    start_line: int = Field(1, description="First line to show (1-based).")
    end_line: int | None = Field(None, description="Last line to show; default: start_line + 199.")


class ListDir(BaseModel):
    """List the files and subdirectories of a directory."""
    path: str = Field(".", description="Repo-relative directory; '.' is the repository root.")


class AddContext(BaseModel):
    """Add a range of lines from a file to the context the reviewers will see. The code is
    copied from the repository exactly. Ranges the diff already shows are refused; ranges
    that overlap an earlier one are merged. Returns the remaining token budget."""
    path: str = Field(description="Repo-relative path.")
    start_line: int = Field(description="First line (1-based, inclusive).")
    end_line: int = Field(description="Last line (inclusive).")
    reason: str = Field(description="One sentence: why reviewers need this code.")


class Finish(BaseModel):
    """End retrieval. Call this when the reviewers have the context they need (adding
    nothing is fine if the diff is self-contained)."""
    rationale: str = Field(description="One or two sentences: what you added and why it is enough.")


TOOL_ARGS: dict[str, type[BaseModel]] = {
    "search_code": SearchCode, "find_definition": FindDefinition, "read_file": ReadFile,
    "list_dir": ListDir, "add_context": AddContext, "finish": Finish}


def _clean(schema: dict) -> dict:
    """Drop pydantic's 'title' keys: noise in the prompt, no information."""
    if isinstance(schema, dict):
        return {k: _clean(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_clean(v) for v in schema]
    return schema


def tool_specs() -> list[dict]:
    """OpenAI-format function specs: name + description (the class docstring) + schema."""
    return [{"type": "function",
             "function": {"name": name, "description": " ".join(model.__doc__.split()),
                          "parameters": _clean(model.model_json_schema())}}
            for name, model in TOOL_ARGS.items()]


# --------------------------------------------------------------------------- selection


@dataclass(frozen=True)
class Selection:
    """One range the agent added. Kept in graph state; turned into Snippets at the end."""
    path: str
    start: int
    end: int
    reason: str


def snippet_text(lines: list[str], s: Selection) -> str:
    return "\n".join(lines[s.start - 1:s.end])


def render_cost(path: str, start: int, end: int, text: str) -> int:
    """Tokens this snippet adds to ContextBundle.render() (same format as B's packer)."""
    return count_tokens(f"\n### {path} (lines {start}-{end})\n```python\n{text}\n```")


# --------------------------------------------------------------------------- the tools


@dataclass
class RepoTools:
    root: Path
    diff: str
    budget: int
    _lines: dict[str, list[str] | None] = field(default_factory=dict)

    def __post_init__(self):
        self.root = self.root.resolve()
        self.repo = Repo(self.root)          # B's helper: parsed .py files + git grep
        self.shown = shown_lines(self.diff)  # new-side lines the diff already shows

    # ---------------------------------------------------------------- helpers
    def safe_path(self, rel: str) -> Path | None:
        p = (self.root / rel.strip().lstrip("/")).resolve()
        return p if p.is_relative_to(self.root) and ".git" not in p.relative_to(self.root).parts else None

    def lines(self, rel: str) -> list[str] | None:
        """File lines, or None if missing, a directory, outside the repo, or binary."""
        rel = rel.strip().lstrip("/")
        if rel not in self._lines:
            p = self.safe_path(rel)
            text = None
            if p is not None and p.is_file():
                raw = p.read_bytes()
                text = None if b"\0" in raw[:8000] else raw.decode(errors="replace")
            self._lines[rel] = None if text is None else text.splitlines()
        return self._lines[rel]

    def _missing(self, rel: str) -> str:
        """Error text for a bad path, with a hint when the name exists elsewhere."""
        name = Path(rel).name
        hint = ""
        if name:
            r = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard",
                                f"*{name}"], cwd=self.root, capture_output=True, text=True)
            near = r.stdout.split()[:3]
            if near:
                hint = f" Did you mean: {', '.join(near)}?"
        return f"Error: no readable file '{rel}' in the repository (after the PR).{hint}"

    # ---------------------------------------------------------------- read-only tools
    def search_code(self, a: SearchCode) -> str:
        if not a.pattern.strip():
            return "Error: empty pattern."
        spec = "."
        if a.path:
            p = self.safe_path(a.path)
            if p is None or not p.exists():
                return self._missing(a.path)
            spec = str(p.relative_to(self.root)) or "."
        args = ["git", "grep", "-n", "-I", "--untracked", "-E" if a.regex else "-F",
                "-e", a.pattern, "--", spec]
        r = subprocess.run(args, cwd=self.root, capture_output=True, text=True)
        if r.returncode == 1:
            return f"No matches for {a.pattern!r}" + (f" in {a.path}." if a.path else ".")
        if r.returncode != 0:
            return (f"Error: search failed ({r.stderr.strip()[:200]}). If regex is true, use "
                    "POSIX ERE ([[:space:]] instead of \\s, no \\b), or set regex false.")
        hits = r.stdout.splitlines()
        shown = [h if len(h) <= SEARCH_LINE_CHARS else h[:SEARCH_LINE_CHARS] + " ..."
                 for h in hits[:SEARCH_MAX_HITS]]
        head = f"{len(hits)} matching lines" + (f" (first {SEARCH_MAX_HITS} shown; narrow "
                                                f"the search with path or a longer pattern)"
                                                if len(hits) > SEARCH_MAX_HITS else "")
        return head + ":\n" + "\n".join(shown)

    def find_definition(self, a: FindDefinition) -> str:
        name = a.name.strip().split(".")[-1]
        if not name.isidentifier():
            return f"Error: {a.name!r} is not a Python name."
        hits = self.repo.grep(_def_pattern(name), regex=True)
        if not hits:
            return f"No definition of {name!r} found in .py files (it may be imported from a library)."
        out = []
        for path, ln in hits[:DEFINITION_MAX]:
            f: PyFile | None = self.repo.py(path)
            node = next((d for d in f.defs() if d.lineno == ln and getattr(d, "name", "") == name),
                        None) if f else None
            if node is None:
                out.append(f"{path}:{ln}")
                continue
            start = _start(node)
            sig = f.lines[node.lineno - 1].strip()
            out.append(f"{path}:{start}-{node.end_lineno}  {sig}")
        more = f"\n({len(hits) - DEFINITION_MAX} more not shown)" if len(hits) > DEFINITION_MAX else ""
        return f"{len(hits)} definition(s) of {name!r}:\n" + "\n".join(out) + more

    def read_file(self, a: ReadFile) -> str:
        lines = self.lines(a.path)
        if lines is None:
            return self._missing(a.path)
        n = len(lines)
        if n == 0:
            return f"{a.path} is empty."
        start = max(1, a.start_line)
        if start > n:
            return f"Error: {a.path} has only {n} lines."
        end = min(n, a.end_line or start + READ_MAX_LINES - 1, start + READ_MAX_LINES - 1)
        if end < start:
            return "Error: end_line is before start_line."
        width = len(str(end))
        # Mark lines the reviewers already see in the diff, so the agent spends its budget on
        # code they don't have (and doesn't try to add_context the diff itself).
        in_diff = self.shown.get(a.path.strip().lstrip("/"), set())
        body = "\n".join(f"{k:>{width}}{'*' if k in in_diff else ' '}| {lines[k - 1]}"
                         for k in range(start, end + 1))
        marked = any(k in in_diff for k in range(start, end + 1))
        tail = (f"\n... ({n - end} more lines; call read_file with start_line={end + 1})"
                if end < n else "")
        note = " [* = line already shown to reviewers in the diff]" if marked else ""
        return f"{a.path} (lines {start}-{end} of {n}){note}:\n{body}{tail}"

    def list_dir(self, a: ListDir) -> str:
        p = self.safe_path(a.path)
        if p is None or not p.is_dir():
            return f"Error: '{a.path}' is not a directory in the repository."
        entries = sorted(e.name + ("/" if e.is_dir() else "") for e in os.scandir(p)
                         if e.name != ".git")
        more = f"\n... ({len(entries) - LIST_MAX_ENTRIES} more)" if len(entries) > LIST_MAX_ENTRIES else ""
        return f"{a.path} ({len(entries)} entries):\n" + "\n".join(entries[:LIST_MAX_ENTRIES]) + more

    # ---------------------------------------------------------------- selection tool
    def add_context(self, a: AddContext, selected: list[Selection]) -> tuple[list[Selection], int, str]:
        """Pure with respect to graph state: takes the current selection, returns the new one,
        the tokens it uses, and the message for the agent. Nothing is stored on self."""
        used = self.used(selected)
        rel = a.path.strip().lstrip("/")
        lines = self.lines(rel)
        if lines is None:
            return selected, used, self._missing(a.path)
        n = len(lines)
        if not (1 <= a.start_line <= a.end_line <= n):
            return selected, used, (f"Error: invalid range {a.start_line}-{a.end_line}; "
                                    f"{rel} has {n} lines and start_line must be <= end_line.")
        rng = set(range(a.start_line, a.end_line + 1))
        if len(rng & self.shown.get(rel, set())) >= DIFF_COVERED * len(rng):
            return selected, used, (f"Not added: the diff already shows most of {rel} lines "
                                    f"{a.start_line}-{a.end_line}. Budget left: {self.budget - used}.")
        new = Selection(rel, a.start_line, a.end_line, a.reason.strip())
        # merge with every overlapping or adjacent earlier range in the same file
        keep, merged = [], new
        for s in selected:
            if s.path == rel and s.start <= merged.end + 1 and merged.start <= s.end + 1:
                merged = Selection(rel, min(s.start, merged.start), max(s.end, merged.end),
                                   "; ".join(r for r in (s.reason, merged.reason) if r))
            else:
                keep.append(s)
        candidate = sorted([*keep, merged], key=lambda s: (s.path, s.start))
        new_used = self.used(candidate)
        if new_used > self.budget:
            return selected, used, (f"Not added: {rel} lines {a.start_line}-{a.end_line} would use "
                                    f"{new_used - used} tokens but only {self.budget - used} are left. "
                                    f"Choose a smaller range.")
        note = (f" (merged with an overlapping range into lines {merged.start}-{merged.end})"
                if (merged.start, merged.end) != (new.start, new.end) else "")
        return candidate, new_used, (f"Added {rel} lines {a.start_line}-{a.end_line}{note}: "
                                     f"{new_used - used} tokens. Budget left: {self.budget - new_used} "
                                     f"of {self.budget}.")

    def used(self, selected: list[Selection]) -> int:
        return sum(render_cost(s.path, s.start, s.end, snippet_text(self.lines(s.path), s))
                   for s in selected)

    def snippets(self, selected: list[Selection]) -> tuple[Snippet, ...]:
        return tuple(Snippet(path=s.path, start_line=s.start, end_line=s.end,
                             text=snippet_text(self.lines(s.path), s), source="agent", reason=s.reason)
                     for s in sorted(selected, key=lambda s: (s.path, s.start)))

    # ---------------------------------------------------------------- dispatch
    def run(self, name: str, arguments: str, selected: list[Selection]) -> tuple[list[Selection], str, bool]:
        """Execute one tool call from the model. Returns (selection, result text, ok).
        Bad JSON, unknown tools and invalid arguments come back as error text."""
        model = TOOL_ARGS.get(name)
        if model is None:
            return selected, f"Error: unknown tool {name!r}. Available: {', '.join(TOOL_ARGS)}.", False
        try:
            args = model.model_validate(json.loads(arguments or "{}"))
        except (json.JSONDecodeError, ValidationError) as e:
            return selected, f"Error: invalid arguments for {name}: {str(e)[:300]}", False
        if name == "add_context":
            selected, _, msg = self.add_context(args, selected)
            return selected, msg, msg.startswith("Added")
        if name == "finish":
            return selected, "Retrieval finished.", True
        msg = getattr(self, name)(args)
        return selected, msg, not msg.startswith("Error")
