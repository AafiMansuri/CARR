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
  - The agent never writes context text itself. It picks a function/class or a line range
    and code copies the lines, so the reviewers can't be shown hallucinated code.

C v2 (Dec 2): exploration and selection are separate phases (agent.py). The exploration
tools are below; `add_context` is no longer a tool but the code the selection step uses
(`apply_picks`). Two structural tools were added because v1 traces spent ~75% of reads on
whole changed files just to find their way around:
  outline(path)       every def/class with its line range: the map of a file in one call
  find_callers(name)  call sites, each with the function it sits in
`find_references` and `get_imports` from the roadmap stay out: they are `find_callers` /
`search_code` on a name and `read_file` on the top of a file.
"""

import ast

import json
import os
import re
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


class Outline(BaseModel):
    """List every function, class and method in a Python file with its line range and
    signature, marking the ones the PR changed. Use it instead of reading a whole file to
    see its structure."""
    path: str = Field(description="Repo-relative path of a .py file.")


class FindCallers(BaseModel):
    """Find where a function, method or class is called, excluding its definitions. Each
    call site is shown with the function it sits in and that function's line range."""
    name: str = Field(description="Function, method or class name, e.g. 'save' or 'Store.save'.")
    path: str | None = Field(None, description="Only search this file or directory.")


class AddContext(BaseModel):
    """Internal (not a tool in C v2): one range to add, used by apply_picks."""
    path: str = Field(description="Repo-relative path.")
    start_line: int = Field(description="First line (1-based, inclusive).")
    end_line: int = Field(description="Last line (inclusive).")
    reason: str = Field(description="One sentence: why reviewers need this code.")


class Finish(BaseModel):
    """End exploration. Call this when you have found the code the reviewers need (or found
    that the diff is self-contained). You then choose what to give them."""
    rationale: str = Field(description="One or two sentences: what you found.")


TOOL_ARGS: dict[str, type[BaseModel]] = {
    "search_code": SearchCode, "find_definition": FindDefinition, "find_callers": FindCallers,
    "outline": Outline, "read_file": ReadFile, "list_dir": ListDir, "finish": Finish}


# --------------------------------------------------------------------------- selection step schema


class Pick(BaseModel):
    """One piece of code for the reviewers. Give `symbol` for a whole function/class/method
    (preferred), or start_line/end_line for a range."""
    path: str = Field(description="Repo-relative path.")
    symbol: str | None = Field(None, description="Function, class or method, e.g. 'save' or "
                                                 "'Store.save'. Leave empty to use a line range.")
    start_line: int | None = Field(None, description="First line, if no symbol.")
    end_line: int | None = Field(None, description="Last line, if no symbol.")
    reason: str = Field(description="One sentence: why reviewers need this code.")


class SelectReply(BaseModel):
    picks: list[Pick] = Field(description="Most important first. Empty if the diff is enough.")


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


def qualified_defs(f: PyFile) -> list[tuple[str, ast.AST, int]]:
    """(qualified name, node, depth) for every def/class, in file order: 'Store', 'Store.save'."""
    out = []

    def walk(node, prefix, depth):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}{child.name}"
                out.append((q, child, depth))
                walk(child, q + ".", depth + 1)
            else:
                walk(child, prefix, depth)
    walk(f.tree, "", 0)
    return out


CALLERS_MAX = 30
OUTLINE_MAX = 150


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
        # code they don't have (and doesn't pick the diff itself).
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

    def outline(self, a: Outline) -> str:
        rel = a.path.strip().lstrip("/")
        if self.lines(rel) is None:
            return self._missing(a.path)
        f = self.repo.py(rel)
        if f is None:
            return f"Error: {rel} is not a parseable Python file; use read_file."
        defs = qualified_defs(f)
        if not defs:
            return f"{rel} ({len(f.lines)} lines): no functions or classes."
        changed = self.shown.get(rel, set())
        rows = []
        for q, d, depth in defs[:OUTLINE_MAX]:
            start = _start(d)
            mark = "  [changed by the PR]" if changed & set(range(start, d.end_lineno + 1)) else ""
            rows.append(f"{'  ' * depth}{start}-{d.end_lineno}  {f.lines[d.lineno - 1].strip()}{mark}")
        more = f"\n... ({len(defs) - OUTLINE_MAX} more)" if len(defs) > OUTLINE_MAX else ""
        return f"{rel} ({len(f.lines)} lines), {len(defs)} definitions:\n" + "\n".join(rows) + more

    def enclosing(self, path: str, line: int) -> tuple[str, int, int] | None:
        """Innermost def/class containing a line: (qualified name, start, end)."""
        f = self.repo.py(path)
        if f is None:
            return None
        best = None
        for q, d, _ in qualified_defs(f):
            if _start(d) <= line <= d.end_lineno:
                best = (q, _start(d), d.end_lineno)   # later = deeper (file order)
        return best

    def find_callers(self, a: FindCallers) -> str:
        name = a.name.strip().split(".")[-1]
        if not name.isidentifier():
            return f"Error: {a.name!r} is not a Python name."
        pattern = rf"(^|[^A-Za-z0-9_]){name}[[:space:]]*\("
        spec = "*.py"
        if a.path:
            p = self.safe_path(a.path)
            if p is None or not p.exists():
                return self._missing(a.path)
            spec = str(p.relative_to(self.root))
        r = subprocess.run(["git", "grep", "-n", "-I", "--untracked", "-E", "-e", pattern, "--", spec],
                           cwd=self.root, capture_output=True, text=True)
        hits = []
        for h in r.stdout.splitlines():
            path, ln, text = h.split(":", 2)
            if not path.endswith(".py") or re.match(rf"\s*(async\s+)?(def|class)\s+{name}\b", text):
                continue
            hits.append((path, int(ln), text.strip()))
        if not hits:
            return f"No calls to {name!r} found" + (f" in {a.path}." if a.path else ".")
        hits.sort(key=lambda h: ("test" in h[0], h[0], h[1]))   # non-test code first
        rows = []
        for path, ln, text in hits[:CALLERS_MAX]:
            enc = self.enclosing(path, ln)
            where = f"in {enc[0]} ({enc[1]}-{enc[2]})" if enc else "at module level"
            text = text if len(text) <= 120 else text[:120] + " ..."
            rows.append(f"{path}:{ln}  {where}: {text}")
        more = (f"\n... ({len(hits) - CALLERS_MAX} more; narrow with path)"
                if len(hits) > CALLERS_MAX else "")
        return f"{len(hits)} call site(s) of {name!r}:\n" + "\n".join(rows) + more

    # ---------------------------------------------------------------- selection (phase 2)
    def resolve_pick(self, p: Pick) -> tuple[int, int] | str:
        """A pick -> (start, end), or an error string. A symbol wins over line numbers."""
        rel = p.path.strip().lstrip("/")
        lines = self.lines(rel)
        if lines is None:
            return f"no readable file {rel}"
        if p.symbol:
            f = self.repo.py(rel)
            want = p.symbol.strip()
            defs = qualified_defs(f) if f else []
            exact = [d for q, d, _ in defs if q == want]
            tail = [d for q, d, _ in defs if q.split(".")[-1] == want.split(".")[-1]]
            found = exact or (tail if len(tail) == 1 else [])
            if found:
                return _start(found[0]), found[0].end_lineno
            if p.start_line is None:
                return f"symbol {want!r} not found (or ambiguous) in {rel}"
        if p.start_line is None:
            return "neither symbol nor start_line given"
        end = p.end_line if p.end_line is not None else p.start_line
        return p.start_line, min(end, len(lines))

    def apply_picks(self, picks: list[Pick]) -> tuple[list[Selection], list[dict]]:
        """Add picks in order (most important first) under the add_context rules: real code
        only, nothing the diff shows, overlaps merged, budget enforced. A pick that doesn't
        fit is skipped and later, smaller ones still get a chance."""
        selected: list[Selection] = []
        log = []
        for p in picks:
            rng = self.resolve_pick(p)
            if isinstance(rng, str):
                log.append({"pick": p.model_dump(), "ok": False, "result": rng})
                continue
            selected, _, msg = self.add_context(
                AddContext(path=p.path, start_line=rng[0], end_line=rng[1], reason=p.reason), selected)
            log.append({"pick": p.model_dump(), "lines": list(rng), "ok": msg.startswith("Added"),
                        "result": msg})
        return selected, log

    # ---------------------------------------------------------------- range rules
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
    def run(self, name: str, arguments: str) -> tuple[str, bool]:
        """Execute one exploration tool call from the model. Returns (result text, ok).
        Bad JSON, unknown tools and invalid arguments come back as error text."""
        model = TOOL_ARGS.get(name)
        if model is None:
            return f"Error: unknown tool {name!r}. Available: {', '.join(TOOL_ARGS)}.", False
        try:
            args = model.model_validate(json.loads(arguments or "{}"))
        except (json.JSONDecodeError, ValidationError) as e:
            return f"Error: invalid arguments for {name}: {str(e)[:300]}", False
        if name == "finish":
            return "Exploration finished.", True
        msg = getattr(self, name)(args)
        return msg, not msg.startswith("Error")
