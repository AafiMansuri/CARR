# CARR: Context-Aware Retrieval for Review

**Does letting an LLM agent search the codebase make AI code review better?**

CARR is a LangGraph pipeline for reviewing GitHub pull requests, built as an experiment. It compares three ways of giving an LLM reviewer context (the diff only, code added by fixed rules, and an agent that searches the repository itself) and scores each review against the comments real human reviewers left on the same pull requests.

> **Key finding.** On 61 held-out pull requests, extra context (fixed rules or an agent) made no detectable difference to how many human review comments the reviewer found. The agent cost 4× more per PR. The reviewer usually looked at the right code but raised a different concern, and two runs of the same setup shared fewer than half of their catches, which points to the reviewer's judgment, not its context, as the bottleneck.

[![CARR poster](poster/carr_poster_preview.jpg)](poster/carr_poster.jpg)

---

## Contents

- [Abstract](#abstract)
- [The question](#the-question)
- [How it works](#how-it-works)
- [Evaluation](#evaluation)
- [Results](#results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Running it](#running-it)
- [Status and next steps](#status-and-next-steps)

## Abstract

CARR (Context-Aware Retrieval for Review) asks whether letting an LLM agent search a codebase improves pull request review. I built a LangGraph pipeline in which only the context step changes: (A) the diff alone, (B) extra code chosen by fixed rules, like callers, and (C) a ReAct agent that explores the repository with read-only tools, under the same 6,000-token budget. The reviewer (DeepSeek V3.1) and prompts stay identical. A three-step LLM judge scores reviews against human review comments from SWE-PRBench: it shortlists matches, confirms them, and fact-checks each issue. On 61 held-out test PRs, all setups caught about 8 to 9% of human comments, with no statistically significant difference, while the agent cost four times more. About 30% of AI issues contained a false claim in every setup, and two runs of the same setup shared fewer than half their catches, suggesting the reviewer, not its context, is the bottleneck.

## The question

LLM code reviewers are usually given only the **diff**: the lines a pull request changes. Many human review comments depend on code outside the diff, such as the callers of a changed function. Review tools increasingly add repository context, but there is little controlled evidence on which code to add, or whether it helps at all.

CARR tests three setups. **Only the context step changes**; the reviewer model, prompts and every later step are identical.

| Setup | Context given to the reviewer |
|---|---|
| **A · Diff only** | PR title, description and diff |
| **B · Static context** | A, plus code picked by fixed rules: enclosing functions, callees and callers of the changed code (up to 6k tokens) |
| **C · Agentic retrieval** | A, plus code chosen by a ReAct agent that searches the repository with tools (up to 6k tokens) |

**Prediction.** SWE-PRBench labels each PR by where the code that justifies its review comments lives. If context matters, B and C should beat A on Types 2 and 3.

| Type | Code needed to justify the comment | Expected to help |
|---|---|---|
| 1 · In the diff | The changed lines alone | A is enough |
| 2 · Same file | Unchanged code in the edited file | B and C |
| 3 · Other files | Code in other files of the repo | C most |

## How it works

### Review pipeline

The pipeline is a LangGraph `StateGraph`. The context step builds a context bundle; three specialist reviewers run in parallel (fan-out) and their issues are merged (fan-in), deduplicated and critiqued. The same model, DeepSeek V3.1, runs every LLM step in every setup.

```mermaid
flowchart LR
    PR[Pull request] --> CTX
    subgraph CTX[Context step: the only part that varies]
        A[A · diff only]
        B[B · static rules]
        C[C · agent]
    end
    CTX --> R1[Correctness reviewer]
    CTX --> R2[Integration reviewer]
    CTX --> R3[Maintainability reviewer]
    R1 --> M[Consolidate]
    R2 --> M
    R3 --> M
    M --> K[Critique]
    K --> OUT[Review: ~13 issues per PR]
    OUT -.-> J[LLM judge vs. human comments]
```

### Setup C: an explore-then-select agent

Setup C is its own LangGraph subgraph. The agent calls read-only tools in a ReAct loop, then a separate select step reads the whole exploration log and ranks what to keep. Rules such as "no code the diff already shows" and the 6,000-token budget are enforced in code, not in the prompt.

```mermaid
flowchart LR
    IN[PR + diff] --> AG[agent: LLM chooses tool calls]
    AG -->|tool calls| T[tools: run on the repo]
    T -->|next turn| AG
    T -->|finish or 10 turns| S[select: rank code found]
    AG -.->|reply without a tool call| S
    S --> BUN[bundle: no diff lines, ≤ 6k tokens]
```

Tools: `outline`, `find_callers`, `find_definition`, `search_code`, `read_file`, `list_dir`, `finish`.

Example on a dev PR in falcon ("add `on_request()` as a default responder"):

```text
# explore                                    # select
t1-2  outline(routing/compiled.py,            ✓ create_method_not_allowed
              routing/util.py)                ✓ create_default_options
t3    read_file(routing/util.py)              ✓ map_http_methods
t4    find_definition(create_method_not_allowed)    (unchanged part of a changed fn)
t5-10 read_file(responders.py, hooks.py, tests/…)   ✗ set_default_responders
── 10-turn cap reached ──                             (diff already shows it)
                                              bundle: 927 of 6,000 tokens
```

The agent finds relevant code, but hits the 10-turn cap and uses a fraction of its budget. Across the 61 test PRs, every run hit the turn cap.

## Evaluation

**Data.** The Python subset of [SWE-PRBench](https://huggingface.co/datasets/foundry-ai/swe-prbench): real pull requests from open-source projects, with the comments human reviewers left as the answer key. Everything was built and tuned on a **dev set of 24 PRs**; the **test set of 61 PRs (251 human comments)** was run once, at the end, from a tagged commit.

**Scoring: an LLM judge in 3 steps.** The judge decides which human comments the AI review caught, and whether the AI's issues are true. It comes from a different model family (OpenAI) than the reviewer.

1. **Shortlist:** for each AI issue, list human comments that might be about the same thing (GPT-5-mini).
2. **Confirm:** keep only pairs that ask for the same change. This gives **recall** (GPT-5.1).
3. **Fact-check:** flag AI issues that make a false claim about the code (GPT-5.4-mini). The judge sees the diff plus the code around each issue's location and around any code it quotes, built the same way in every setup. A claim that depends on code the judge cannot see counts as unverifiable, not false, so setup C is not penalised for using extra context.

**Judge validation.** An earlier version matched many unrelated comments (only 30% of its matches held up), so it was rebuilt. Targets were set before the final judge was tested.

| Judge check | Result | Target |
|---|---|---|
| Matches confirmed by independent annotators (held-out items) | 0.73 | ≥ 0.75 |
| Agreement on false claims, Cohen's κ (held-out items) | 0.55 | ≥ 0.60 |
| Reworded comments still matched (synthetic test) | 0.87 | ≥ 0.80 |
| Unrelated issues wrongly matched (synthetic test, lower is better) | 0.06 | none |

The judge is just under two of its targets, so recall may be slightly overstated in every setup.

## Results

### Recall is flat across setups

![Recall by difficulty type](figures/test/recall_by_type.png)

Recall is the share of human comments the AI review also raised. Error bars are 95% bootstrap confidence intervals; paired differences (B−A, C−A, C−B) are bootstrapped over PRs. **No difference is statistically significant on any type, so the prediction did not hold.** A Type 2 gain seen on the dev set (B−A +0.078) did not replicate on test.

| Test set (61 PRs) | A · diff only | B · static | C · agent |
|---|---|---|---|
| Recall (all comments) | 0.080 | 0.092 | 0.080 |
| Recall, Type 1 · In the diff | 0.049 | 0.098 | 0.098 |
| Recall, Type 2 · Same file | 0.101 | 0.101 | 0.079 |
| Recall, Type 3 · Other files | 0.056 | 0.070 | 0.070 |
| Issues with a false claim | 0.319 | 0.298 | 0.308 |
| Reviewer cost per PR | $0.011 | $0.014 | $0.045 |

### The agent costs 4× more for the same result

![Reviewer cost and context size](figures/test/cost.png)

B and C send similar amounts of context to the reviewer (the diff plus up to 6k tokens), but C pays for its exploration turns.

### What limits the reviewer

- **Right place, different concern.** For 65% of human comments, the AI review raised an issue within 10 lines of the same spot, but it raised the same concern only about 10% of the time. The reviewer finds the right code and says something different about it.
- **Fabrication does not depend on context.** About 30% of AI issues contain a false claim in every setup; more correct code in the prompt does not stop invented claims.
- **The reviewer is inconsistent.** Running setup A twice with identical inputs (dev set), the two runs shared fewer than half of their catches. A and C differ by about that much, so C's effect is within run-to-run noise. B overlaps less with the other runs, a hint that static context changes *which* comments are caught while recall stays flat.

![Run-to-run overlap](figures/dev/noise_floor.png)

Each row compares two runs; the bar is the share of caught comments that both runs caught. A′ is a second run of setup A with identical inputs, so A vs A′ is the noise floor. One repeat with about 15 catches per run makes this a rough estimate.

These results are consistent with recent benchmarks that also found extra context does not reliably help LLM reviewers (SWE-PRBench; SWR-Bench).

## Limitations

- **One sample per setup.** Each setup was run once on test; the rerun shows that run-to-run variation is large.
- **One reviewer model** (DeepSeek V3.1). Other model families may use context differently.
- **The judge is an LLM**, validated against LLM annotators rather than humans, and just under two of its pre-set targets.
- **Many human comments are unreachable.** About 60% sit on code that no longer exists in the final version of the PR, which caps achievable recall.
- **Statistical power.** With 61 PRs, differences smaller than about ±3.5 recall points cannot be ruled out.

## Repository layout

```text
src/carr/
  context/        the context step: diff_only.py (A), static_expansion.py (B), agentic/ (C: agent.py, tools.py)
  review/         the LangGraph review pipeline (graph.py) and prompts
  eval/           LLM judge (judge.py), reference code for the judge, evidence checks, metrics
  llm/            OpenRouter client with disk cache, provider pinning and a cost ledger; model registry
  data/           dataset loader and per-PR git worktrees
scripts/          run, judge, score, compare, figures, judge validation, diagnostics
configs/          one YAML file per run (setup, model, split)
data/splits/      frozen dev / test / smoke PR lists
figures/          result charts (dev and test)
poster/           M2 poster source (poster.html, render.sh) and video script
docs/roadmap.md   plan, locked design decisions and dated results
tests/            unit tests (pytest)
```

## Running it

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), git, ripgrep, and an [OpenRouter](https://openrouter.ai) API key.

```bash
uv sync
echo "OPENROUTER_API_KEY=sk-or-..." > .env

# Download the dataset (first run) and build per-PR worktrees
uv run python scripts/prepare_repos.py --split smoke
uv run python scripts/prepare_repos.py --split dev

# Review, judge and score one setup on the dev set
uv run python scripts/run_experiment.py configs/dev_A_deepseek.yaml
uv run python scripts/judge_run.py results/dev_A_deepseek
uv run python scripts/score.py results/dev_A_deepseek

# Compare two setups (paired bootstrap over PRs) and draw the figures
uv run python scripts/compare.py results/dev_A_deepseek results/dev_C_deepseek
uv run python scripts/make_figures.py --split dev

uv run pytest -q
```

**Human-in-the-loop demo.** `scripts/review_pr.py` reviews one PR and pauses before posting (LangGraph `interrupt` with a checkpointer): approve, reject or edit each issue in the terminal, and the paused run resumes with your decisions. On a dev PR that was already reviewed, every LLM call is a cache hit, so it's free:

```bash
uv run python scripts/review_pr.py agents__3524
```

The experiment runs never use this node (`build_graph(condition, hitl=False)` is the default).

**Tracing with LangSmith (optional).** Add these lines to `.env`:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=carr
```

Each reviewed PR then appears as one trace named `review <task_id>`, tagged with its setup and split. The trace shows the graph nodes, the three parallel specialists, C's explore and select subgraph, every LLM call (messages, reply, tokens, cost, cache hit) and every tool call the agent made. LangGraph traces the nodes itself. LLM and tool calls are wrapped in [`carr/tracing.py`](src/carr/tracing.py), because they go through our own client and tool loop. Tracing is off by default and never changes results. Replaying a finished run with tracing on costs nothing, because every call is served from the cache. Without LangSmith, the same information is in the JSONL files: `llm_calls.jsonl` and `reviews.jsonl` per run, which `scripts/show_trace.py` and `scripts/trace_comments.py` print.

`configs/smoke_A_debug.yaml` runs a cheap model on a few PRs to check the setup end to end. Every LLM call is cached by its full request, so re-running a finished experiment is free. Scripts refuse to touch the test split without `--allow-test`, to keep the held-out set untouched while iterating.

Full reproduction notes will be added at code freeze (Dec 10).

## Status and next steps

- **Upper-bound test:** give the reviewer the exact code the human reviewers commented on. If recall stays low, retrieval is not the bottleneck.
- **Error analysis:** categorise missed and false issues.
