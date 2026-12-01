"""Condition B: static expansion. A fixed rule (no LLM) adds repository code to the full diff.

What a careful engineer opens by reflex, in priority order:
  1. enclosing   the whole function/method around each changed region (final version), so
                 the change is seen in one piece instead of +/- fragments
  2. callee      definitions of repo functions/classes *called from the changed lines*:
                 "what does the thing I call actually do?"
  3. caller      call sites of changed functions, in files that plausibly use them:
                 "who breaks if this changes?"

Units are added whole (never cut mid-function), up to BUDGET_TOKENS of extra context, in two
passes: first each layer gets a share of the budget, then leftovers go to whatever was
skipped (see _Packer). Units the diff already shows are dropped. The diff itself is never
cut (unlike SWE-PRBench's released configs, where added layers displaced it).

Dec 1 dry run on dev, before any LLM call: with strict layer priority, enclosing functions
took 88% of added tokens and 13/24 PRs got no callers, mostly re-showing diff content. The
shares and the diff-coverage filter fix that.

Deliberate simplifications (state in the report):
  - Name-based resolution with Python `ast` + `git grep`, not type analysis: `x.save()`
    resolves to any `def save`, filtered by the rules below; ambiguous names are skipped.
  - Only .py files are expanded.
Roadmap deviation (approved Dec 1): callee definitions replace "direct imports of changed
files", which would pull in whole modules, mostly irrelevant.
"""

import ast
import builtins
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

from carr.schema import ContextBundle, PRInput, Snippet
from carr.tokens import count_tokens

BUDGET_TOKENS = 6000         # extra context on top of the full diff (locked Dec 1)
ENCLOSING_MAX_LINES = 120    # longer functions / classes: header + window around the changes
ENCLOSING_WINDOW = 20
CALLEE_MAX_LINES = 60        # longer definitions: header + docstring only
CALLER_MAX_LINES = 40        # longer enclosing function of a call site: window instead
CALLER_WINDOW = 10
CALLERS_PER_FUNCTION = 3
MIN_NAME_LEN = 4             # shorter names (get, run) match too much to be useful
HEADER_MAX_LINES = 6
LAYERS = ("enclosing", "callee", "caller")
# Pass-1 share of the budget per layer; pass 2 lets any layer use what others left.
LAYER_SHARES = {"enclosing": 0.5, "callee": 0.25, "caller": 0.25}
DIFF_COVERED = 0.8           # a unit with >= 80% of its lines already in the diff is dropped

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_BUILTINS = set(dir(builtins))
_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
# CPython bug: ast.parse from several threads at once can raise "AST constructor recursion
# depth mismatch" (seen Dec 1 with the 8-worker runner). Parsing is serialised; it's fast.
_AST_LOCK = threading.Lock()


# --------------------------------------------------------------------------- parsing helpers


def changed_lines(diff: str) -> dict[str, set[int]]:
    """New-side line numbers touched by the diff, per file (a deletion marks the line where
    it happened). Deleted files are skipped: there is no final version to expand."""
    out: dict[str, set[int]] = {}
    path, n = None, 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
            continue
        if line.startswith(("--- ", "diff --git", "index ")):
            continue
        m = _HUNK.match(line)
        if m:
            n = int(m.group(1))
            continue
        if path is None:
            continue
        if line.startswith("+"):
            out.setdefault(path, set()).add(n)
            n += 1
        elif line.startswith("-"):
            out.setdefault(path, set()).add(max(n, 1))
        elif line.startswith(" "):
            n += 1
    return out


def shown_lines(diff: str) -> dict[str, set[int]]:
    """New-side lines the diff already shows the reviewer (added + context lines)."""
    out: dict[str, set[int]] = {}
    path, n = None, 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
            continue
        if line.startswith(("--- ", "diff --git", "index ")):
            continue
        m = _HUNK.match(line)
        if m:
            n = int(m.group(1))
            continue
        if path is not None and line[:1] in ("+", " "):
            out.setdefault(path, set()).add(n)
            n += 1
    return out


@dataclass
class PyFile:
    path: str
    lines: list[str]
    tree: ast.Module

    def defs(self) -> list[ast.AST]:
        return [d for d in ast.walk(self.tree) if isinstance(d, _DEF_TYPES)]

    def innermost(self, line: int) -> ast.AST | None:
        best = None
        for d in self.defs():
            if _start(d) <= line <= d.end_lineno and (best is None or d.lineno >= best.lineno):
                best = d
        return best


def _start(d: ast.AST) -> int:
    """First line of a definition, including decorators."""
    return min([d.lineno, *(x.lineno for x in getattr(d, "decorator_list", []))])


def _header_end(d: ast.AST) -> int:
    first_body = d.body[0].lineno if getattr(d, "body", None) else d.lineno
    return min(max(first_body - 1, d.lineno), _start(d) + HEADER_MAX_LINES - 1)


class Repo:
    """Lazy, cached access to the worktree's Python files."""

    def __init__(self, root: Path):
        self.root = root
        self._files: dict[str, PyFile | None] = {}

    def py(self, rel: str) -> PyFile | None:
        if rel not in self._files:
            p = self.root / rel
            try:
                src = p.read_text(errors="replace") if rel.endswith(".py") and p.is_file() else None
                if src is None:
                    self._files[rel] = None
                else:
                    with _AST_LOCK:
                        tree = ast.parse(src)
                    self._files[rel] = PyFile(rel, src.splitlines(), tree)
            except (SyntaxError, ValueError):
                self._files[rel] = None
        return self._files[rel]

    def grep(self, pattern: str, *, word: bool = False, regex: bool = False) -> list[tuple[str, int]]:
        args = ["git", "grep", "-n", "-I", "--untracked"]
        args += ["-w"] if word else []
        args += ["-E"] if regex else ["-F"]
        r = subprocess.run([*args, "-e", pattern, "--", "*.py"], cwd=self.root,
                           capture_output=True, text=True)
        out = []
        for hit in r.stdout.splitlines():
            path, ln, _ = hit.split(":", 2)
            out.append((path, int(ln)))
        return out


# --------------------------------------------------------------------------- candidates


@dataclass(frozen=True)
class Unit:
    path: str
    start: int
    end: int
    source: str   # layer name
    reason: str   # e.g. "callee of foo" (analysis only, never rendered)


def _unit_for(f: PyFile, d: ast.AST, around: set[int], max_lines: int, window: int,
              source: str, reason: str) -> list[Unit]:
    """Whole definition if short enough, else its header plus a window around `around`."""
    s, e = _start(d), d.end_lineno
    if e - s + 1 <= max_lines:
        return [Unit(f.path, s, e, source, reason)]
    lo, hi = max(min(around) - window, s), min(max(around) + window, e)
    units = [Unit(f.path, lo, hi, source, reason)]
    if lo > _header_end(d):
        units.insert(0, Unit(f.path, s, _header_end(d), source, reason + " (header)"))
    return units


def enclosing_units(repo: Repo, changed: dict[str, set[int]]) -> tuple[list[Unit], list[tuple[PyFile, ast.AST]]]:
    units, changed_defs = [], []
    for path, lines in changed.items():
        f = repo.py(path)
        if f is None:
            continue
        groups: dict[int, tuple[ast.AST, set[int]]] = {}
        for ln in sorted(lines):
            d = f.innermost(ln)
            if d is not None:
                groups.setdefault(id(d), (d, set()))[1].add(ln)
        for d, around in sorted(groups.values(), key=lambda x: x[0].lineno):
            units += _unit_for(f, d, around, ENCLOSING_MAX_LINES, ENCLOSING_WINDOW,
                               "enclosing", f"encloses changed lines in {d.name}")
            if not isinstance(d, ast.ClassDef):
                changed_defs.append((f, d))
    return units, changed_defs


def _called_names(f: PyFile, lines: set[int]) -> list[str]:
    names = []
    for node in ast.walk(f.tree):
        if isinstance(node, ast.Call) and any(node.lineno <= ln <= node.end_lineno for ln in lines):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if name and name not in _BUILTINS and len(name) >= MIN_NAME_LEN:
                names.append((node.lineno, name))
    return list(dict.fromkeys(n for _, n in sorted(names)))


def _module_names(path: str) -> set[str]:
    """Ways another file might refer to this module in an import: 'a.b.c' and 'c'."""
    mod = path[:-3].replace("/", ".")
    if mod.endswith(".__init__"):
        mod = mod[: -len(".__init__")]
    parts = mod.split(".")
    return {mod, parts[-1]} | ({".".join(parts[1:])} if len(parts) > 1 else set())


def _imports_of(f: PyFile) -> set[str]:
    out = set()
    for node in ast.walk(f.tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
            out |= {f"{node.module}.{a.name}" for a in node.names}
    return out


def _def_pattern(name: str) -> str:
    """POSIX ERE for `git grep -E` (no \\s or \\b on macOS git): a def/class line for `name`."""
    return rf"^[[:space:]]*(async[[:space:]]+)?(def|class)[[:space:]]+{re.escape(name)}([^A-Za-z0-9_]|$)"


def callee_units(repo: Repo, changed: dict[str, set[int]]) -> list[Unit]:
    units = []
    for path, lines in changed.items():
        f = repo.py(path)
        if f is None:
            continue
        own_imports = _imports_of(f)
        for name in _called_names(f, lines):
            hits = []
            for p, ln in repo.grep(_def_pattern(name), regex=True):
                g = repo.py(p)
                d = next((d for d in g.defs() if d.lineno == ln and d.name == name), None) if g else None
                if d is not None:
                    hits.append((g, d))
            if not hits:
                continue  # not defined in this repo (library or builtin)
            same = [h for h in hits if h[0].path == path]
            imported = [h for h in hits if _module_names(h[0].path) & own_imports]
            pick = same or imported or (hits if len(hits) == 1 else [])
            if len(pick) != 1:
                continue  # ambiguous: several definitions and nothing to choose between them
            g, d = pick[0]
            if g.path == path and any(_start(d) <= ln <= d.end_lineno for ln in lines):
                continue  # the callee is itself changed: already an enclosing unit
            s, e = _start(d), d.end_lineno
            if e - s + 1 > CALLEE_MAX_LINES:
                body0 = d.body[0] if d.body else None
                doc = isinstance(body0, ast.Expr) and isinstance(getattr(body0, "value", None), ast.Constant)
                e = body0.end_lineno if doc else _header_end(d)
            units.append(Unit(g.path, s, e, "callee", f"called from changed code in {path}"))
    return units


def _is_test(path: str) -> bool:
    return any(p.startswith("test") for p in Path(path).parts)


def caller_units(repo: Repo, changed_defs: list[tuple[PyFile, ast.AST]]) -> list[Unit]:
    units = []
    for f, d in changed_defs:
        name = d.name
        if name.startswith("__") or len(name) < MIN_NAME_LEN:
            continue
        mods = _module_names(f.path)
        sites = []
        for path, ln in repo.grep(name, word=True):
            if path == f.path and _start(d) <= ln <= d.end_lineno:
                continue  # inside the changed function itself
            g = repo.py(path)
            if g is None or re.match(rf"\s*(async\s+)?(def|class)\s+{re.escape(name)}\b", g.lines[ln - 1]):
                continue  # a definition, not a use
            if path != f.path and not (mods & _imports_of(g)) and not any(m in g.lines[ln - 1] for m in mods):
                continue  # file doesn't import the changed module: likely another `name`
            sites.append((path, ln, g))
        sites.sort(key=lambda s: (_is_test(s[0]), s[0], s[1]))  # non-test first, then stable
        seen_defs = set()
        for path, ln, g in sites:
            if len(seen_defs) >= CALLERS_PER_FUNCTION:
                break
            outer = g.innermost(ln)
            key = (path, outer.lineno if outer else ln)
            if key in seen_defs:
                continue
            seen_defs.add(key)
            reason = f"calls changed {name}"
            if outer is not None:
                units += _unit_for(g, outer, {ln}, CALLER_MAX_LINES, CALLER_WINDOW, "caller", reason)
            else:
                units.append(Unit(path, max(ln - CALLER_WINDOW, 1),
                                  min(ln + CALLER_WINDOW, len(g.lines)), "caller", reason))
    return units


# --------------------------------------------------------------------------- budget


@dataclass
class _Packer:
    """Fills the budget in two passes.

    Pass 1: each layer may use up to its share (LAYER_SHARES) of the budget, so an early,
    large layer (enclosing functions) cannot starve callers and callees.
    Pass 2: whatever pass 1 skipped is offered again, in the same priority order, against
    the remaining total, so budget a layer didn't need is not wasted.
    Units the diff already shows (>= DIFF_COVERED of their lines) are dropped: they repeat
    the diff and cost tokens without adding information."""

    repo: Repo
    budget: int
    shown: dict[str, set[int]]
    chosen: list[Unit] = field(default_factory=list)
    used: int = 0
    layer_used: dict = field(default_factory=lambda: {l: 0 for l in LAYERS})
    stats: dict = field(default_factory=lambda: {l: {"candidates": 0, "added": 0, "tokens": 0,
                                                     "skipped_budget": 0, "duplicate": 0,
                                                     "in_diff": 0} for l in LAYERS})

    def cost(self, u: Unit) -> int:
        return count_tokens(_render(self.repo, u))

    def _fits(self, u: Unit, extra: int, layer_cap: int | None) -> bool:
        if self.used + extra > self.budget:
            return False
        return layer_cap is None or self.layer_used[u.source] + extra <= layer_cap

    def _take(self, u: Unit, extra: int) -> None:
        self.used += extra
        self.layer_used[u.source] += extra
        self.stats[u.source]["added"] += 1
        self.stats[u.source]["tokens"] += extra

    def screen(self, u: Unit) -> bool:
        """First look at a unit: count it, drop it if the diff already shows it."""
        st = self.stats[u.source]
        st["candidates"] += 1
        lines = set(range(u.start, u.end + 1))
        if len(lines & self.shown.get(u.path, set())) >= DIFF_COVERED * len(lines):
            st["in_diff"] += 1
            return False
        return True

    def offer(self, u: Unit, layer_cap: int | None) -> bool:
        """True if handled (added, merged, or a duplicate); False if it didn't fit."""
        for k, c in enumerate(self.chosen):
            if c.path == u.path and u.start <= c.end and c.start <= u.end:  # overlaps
                if c.start <= u.start and u.end <= c.end:
                    self.stats[u.source]["duplicate"] += 1
                    return True
                merged = Unit(c.path, min(c.start, u.start), max(c.end, u.end), c.source, c.reason)
                extra = self.cost(merged) - self.cost(c)
                if not self._fits(u, extra, layer_cap):
                    return False
                self.chosen[k] = merged
                self._take(u, extra)
                return True
        extra = self.cost(u)
        if not self._fits(u, extra, layer_cap):
            return False
        self.chosen.append(u)
        self._take(u, extra)
        return True

    def pack(self, units: list[Unit]) -> None:
        units = [u for u in units if self.screen(u)]
        caps = {l: int(self.budget * LAYER_SHARES[l]) for l in LAYERS}
        skipped = [u for u in units if not self.offer(u, caps[u.source])]
        for u in skipped:
            if not self.offer(u, None):
                self.stats[u.source]["skipped_budget"] += 1


def _render(repo: Repo, u: Unit) -> str:
    """Same text ContextBundle.render() produces for this snippet, so the budget is exact."""
    f = repo.py(u.path)
    text = "\n".join(f.lines[u.start - 1:u.end])
    return f"\n### {u.path} (lines {u.start}-{u.end})\n```python\n{text}\n```"


def build_static(pr: PRInput, worktree: Path, budget: int = BUDGET_TOKENS) -> ContextBundle:
    repo = Repo(worktree)
    changed = {p: ls for p, ls in changed_lines(pr.diff).items() if p.endswith(".py")}
    enclosing, changed_defs = enclosing_units(repo, changed)
    packer = _Packer(repo, budget, shown_lines(pr.diff))
    packer.pack([*enclosing, *callee_units(repo, changed), *caller_units(repo, changed_defs)])

    chosen = sorted(packer.chosen, key=lambda u: (u.path, u.start))
    snippets = tuple(Snippet(path=u.path, start_line=u.start, end_line=u.end,
                             text="\n".join(repo.py(u.path).lines[u.start - 1:u.end]),
                             source=u.source, reason=u.reason) for u in chosen)
    draft = ContextBundle(condition="B", diff=pr.diff, snippets=snippets, token_count=0,
                          build_stats={"budget": budget, "used": packer.used, "layers": packer.stats})
    return draft.model_copy(update={"token_count": count_tokens(draft.render())})
