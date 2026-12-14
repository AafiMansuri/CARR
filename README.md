# CARR: Context-Aware Retrieval for Review

**Does letting an LLM agent search the codebase make AI code review better?**

CARR is a LangGraph pipeline for reviewing GitHub pull requests, built as an experiment. It compares three ways of giving an LLM reviewer context (the diff only, code added by fixed rules, and an agent that searches the repository itself) and scores each review against the comments real human reviewers left on the same pull requests.

> **Key finding.** On 61 held-out pull requests, extra context (fixed rules or an agent) made no detectable difference to how many human review comments the reviewer found. The agent cost 4× more per PR. Neither perfect (oracle) context nor doubling the agent's turn limit raised recall. The reviewer usually looked at the right code but raised a different concern, and two runs of the same setup shared fewer than half of their catches, which points to the reviewer's judgment, not its context, as the bottleneck.

📄 **Final report:** [CARR_Project_Report.pdf](CARR_Project_Report.pdf) (NeurIPS format, 12 pages)

[![CARR poster](poster/carr_poster_preview.jpg)](poster/carr_poster.jpg)

---

## Contents

- [Abstract](#abstract)
- [The question](#the-question)
- [How it works](#how-it-works)
- [Evaluation](#evaluation)
- [Results](#results)
- [What was controlled](#what-was-controlled)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Running it](#running-it)
- [Reproducing the results](#reproducing-the-results)
- [Status and future work](#status-and-future-work)

## Abstract

CARR (Context-Aware Retrieval for Review) asks whether letting an LLM agent search a codebase improves pull request review. I built a LangGraph pipeline in which only the context step changes: (A) the diff alone, (B) extra code chosen by fixed rules, like callers, and (C) a ReAct agent that explores the repository with read-only tools, under the same 6,000-token budget. The reviewer (DeepSeek V3.1) and prompts stay identical. A three-step LLM judge scores reviews against human review comments from SWE-PRBench: it shortlists matches, confirms them, and fact-checks each issue. On 61 held-out test PRs, all setups caught about 8 to 9% of human comments, with no statistically significant difference, while the agent cost four times more. Diagnostics point away from retrieval: oracle context (the code around every human comment) did not raise recall, doubling the agent's turn limit did not help, two runs of the same setup shared only 41% of their catches, and most missed comments had an AI issue nearby that raised a different concern. About 30% of AI issues contained a false claim in every setup. The bottleneck is what the reviewer chooses to say, not what it can see.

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

![CARR pipeline](figures/report/architecture.png)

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

![Reviewer cost per PR](figures/report/cost.png)

B and C send similar amounts of context to the reviewer (mean bundles of 6,747 and 6,501 tokens, against 3,772 for A), and their review step costs about the same. C also pays for its exploration turns (hatched), which are 68% of its cost.

### What limits the reviewer

- **Right place, different concern.** For about 62–65% of reachable human comments, the AI review raised an issue within 10 lines of the same spot, but it raised the same concern only about 10% of the time. The reviewer finds the right code and says something different about it.
- **Fabrication does not depend on context.** About 30% of AI issues contain a false claim in every setup; more correct code in the prompt does not stop invented claims.
- **The reviewer is inconsistent.** Running setup A twice with identical inputs (dev set), the two runs shared only 41% of their catches. Pairs of different setups share 19–36%, so context changes *which* comments are caught somewhat more than resampling does, but not *how many*.

![Run-to-run overlap](figures/dev/noise_floor.png)

Each row compares two runs; the bar is the share of caught comments that both runs caught. A′ is a second run of setup A with identical inputs, so A vs A′ is the noise floor. One repeat with about 15 catches per run makes this a rough estimate.

### Diagnostics after the test run

These checks were run after the test results were in. None of them changed the pipeline.

- **Perfect retrieval does not help (dev set).** A diagnostic setup "O" gives the reviewer the code around each spot the human reviewers commented on. It is built from the answer key, so no real system could do this. Reachable recall went from 0.109 (A) to only 0.125 (O); the paired difference is +0.016 [−0.085, +0.100]. If missing context were the bottleneck, O would have shown a clear jump.
- **What the human comments are.** Each comment was labelled once, from the comment and its code only: style 73, design 57, docs 35, bug 34, question 28, tests 9, praise 7, other 8 (test set). Restricted to *catchable* comments (code still exists, asks for a change, not written by a bot), recall is 0.14 / 0.14 / 0.09 for A / B / C.
- **Where catchable comments are lost.** The judge first shortlists AI issues on the same *topic* as a human comment, then confirms only those asking for the same *change*. The largest group of misses (37–46%) is **same place, different topic**: an AI issue within 10 lines, about something else (say, the human asks for a clearer name while the AI warns the line can fail on `None`). Then **no AI issue within 10 lines** (25–28%) and **same topic, different fix** (9–11%). Merging and critique lose very little. The oracle mostly turns "no issue nearby" into "same place, different topic".

![Where catchable comments are lost](figures/report/loss_stages.png)

- **The agent rarely fetched the commented code, and more turns did not help.** C's bundle contained the exact line a human commented on for 16 of 93 reachable test comments, against 41 for B. It used `find_callers` in only 43 of 871 tool calls. A 20-turn dev run (earlier agent version, earlier judge) added 2.3× the code at 2.5× the retrieval cost with no recall gain (0.157 vs 0.152), and its bundles shared only 20% of their lines with the 10-turn run's (none at all for 8 of 24 PRs). With the oracle, the commented code was in hand for 19 of 20 dev Type 3 comments, and recall still moved only from 1 to 2 of 20. Weak retrieval is real, but it is not the main reason recall is flat.
- **Projects review for different things.** Comment kinds depend strongly on the repository (χ² = 116, 44 d.f., p < 0.0001): spyder's comments are 60% style, pipecat's 38% design. The specialists apply the same priorities everywhere.
- **Pipeline limits.** Specialists hit their 8-issue cap on about 95% of PRs, so a context-inspired issue must displace another. The critique removes only 5.5–8.6% of issues while about 30% make a false claim, because claims are checked only in the judge.

Unlike the SWE-PRBench paper, where all eight models scored *lower* as more context was added ([arXiv 2603.26130](https://arxiv.org/abs/2603.26130)), added context here neither helped nor hurt, likely because every setup still sees the full diff.

### Why the result is null

| Possible explanation | Evidence | Verdict |
|---|---|---|
| Setups differ in more than context | Only the context step varies; B and C share one budget; all see the full diff | Ruled out by design |
| The judge hides real differences | Same reference context for every setup; judge-free location proxy is also flat (0.62 / 0.61 / 0.65) | Unlikely |
| Retrieval fetched the wrong code | Oracle context (63 of 64 reachable comments covered) gained only +0.016 | Minor |
| The agent ran out of turns | 20 turns: 2.3× code, 2.5× cost, no recall gain | Unlikely |
| Reviewer chooses different concerns | 37–46% of catchable comments lost as "same place, different topic" | Main factor |
| Run-to-run variation | A vs A′ overlap 0.41, close to between-setup overlap 0.19–0.36 | Main factor |
| Too few PRs | 95% CI half-width ≈ 0.034 for C−A | Small effects not excluded |
| Issue cap and unchecked claims | Cap hit on ~95% of PRs; ~30% of issues make a false claim | Possible, not tested |

## What was controlled

| | |
|---|---|
| **Held fixed** | Reviewer model, provider and temperature; specialist prompts and the 8-issue cap; consolidation and critique; PR header and full diff in every setup; 6,000-token extra budget for B and C; judge models, prompts and reference context; data splits, bot filter, reachability rule |
| **Varied** | Who chooses the extra code: nobody (A), fixed rules (B) or an agent (C) |
| **Measured, not controlled** | Sampling variation at temperature 0; judge error; repository-specific review priorities; stale ground truth (63% of test comments unreachable) |
| **Not tested** | Other reviewer models; repeated runs per setup on test; retrieval during the review; other agent tools (git history, running tests); budgets above 6,000 tokens; human judges |

## Limitations

- **One sample per setup.** Each setup was run once on test; the rerun shows that run-to-run variation is large.
- **One reviewer model** (DeepSeek V3.1). Other model families may use context differently.
- **The judge is an LLM**, validated against LLM annotators rather than humans, and just under two of its pre-set targets.
- **Many human comments are unreachable.** About 63% sit on code that no longer exists in the final version of the PR, which caps achievable recall.
- **Statistical power.** With 61 PRs, differences smaller than about ±3.5 recall points cannot be ruled out.
- **Setup C is one agent design, not agentic retrieval in general.** It hit its 10-turn cap on every test PR, used under half its token budget, and retrieved before reviewing, so the reviewers could not ask for more. A 20-turn dev run added more code but no recall (earlier agent version, earlier judge). Retrieval driven by the review itself, a stronger tool-using model, or tools such as git history were not tested.
- **The oracle is a dev-set estimate** (24 PRs, 64 reachable comments), so it rules out large gains from better retrieval, not small ones.
- **Post-hoc diagnostics.** The taxonomy, coverage and repository analyses were designed after the test results. They explain the null result but were not pre-registered; nothing in the pipeline was changed because of them.

## Repository layout

```text
src/carr/
  context/        the context step: diff_only.py (A), static_expansion.py (B), agentic/ (C: agent.py, tools.py)
  review/         the LangGraph review pipeline (graph.py) and prompts
  eval/           LLM judge (judge.py), reference code for the judge, evidence checks, metrics
  context/oracle.py  diagnostic "O": code around the human comments (dev only, from the answer key)
  llm/            OpenRouter client with disk cache, provider pinning and a cost ledger; model registry
  data/           dataset loader and per-PR git worktrees
  tracing.py      optional LangSmith tracing of LLM and tool calls
scripts/          run, judge, score, compare, figures, judge validation, diagnostics
configs/          one YAML file per run (setup, model, split)
results/          committed outputs of the final runs (reviews, judgments, LLM-call logs) and analyses
data/splits/      frozen dev / test / smoke PR lists
figures/          result charts: dev/ and test/ (make_figures.py), report/ (report_figures.py)
CARR_Project_Report.pdf  final M3 report
poster/           M2 poster source (poster.html, render.sh) and images
docs/roadmap.md   plan, locked design decisions and dated results
tests/            unit tests (pytest)
```

## Running it

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), git, ripgrep, and an [OpenRouter](https://openrouter.ai) API key. Dependencies are pinned in `uv.lock`; `requirements.txt` is the same set for pip (`pip install -r requirements.txt && pip install -e .`).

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

## Reproducing the results

**Level 1: re-score and re-analyse (free, about 2 minutes, no API key).** The final runs' outputs are committed in `results/`: every review, every judge decision and every LLM call's log. From those, every number and figure in this README and the [report](CARR_Project_Report.pdf) can be recomputed:

```bash
uv sync
uv run python scripts/prepare_repos.py --data-only          # pinned dataset only (37 MB)

for r in dev_A_deepseek dev_A_r1_deepseek dev_B_deepseek dev_C_deepseek dev_O_deepseek; do
  uv run python scripts/score.py results/$r; done
for r in test_A_deepseek test_B_deepseek test_C_deepseek; do
  uv run python scripts/score.py results/$r --allow-test; done
```

| Result | Command (add `--allow-test` for test runs) |
|---|---|
| Recall, fabrication, cost per setup | `score.py results/<run>` → `metrics_judge-v7.json` |
| Paired differences with 95% CIs | `compare.py results/test_A_deepseek results/test_C_deepseek` |
| Figures | `make_figures.py --split test`; add `--poster` for the poster versions |
| Noise floor (A vs A′) | `overlap.py dev_A_deepseek dev_A_r1_deepseek dev_B_deepseek dev_C_deepseek` |
| Oracle upper bound | `compare.py results/dev_A_deepseek results/dev_O_deepseek` |
| Comment kinds, catchable recall, where comments are lost | `comment_taxonomy.py analyse` |
| Did the bundle contain the commented code? | `coverage_by_type.py` |
| Report figures (pipeline, recall, cost, noise floor, loss stages) | `report_figures.py` → `figures/report/` |
| Judge validation on held-out items | `heldout_agreement.py`; synthetic control in `results/judge_control/` |
| One PR, comment by comment, or the agent's trace | `trace_comments.py results/<run> <task_id>`, `show_trace.py results/dev_C_deepseek <task_id>` |

These steps were checked from a clean copy of the repo, without an API key or cache; they reproduce the committed metrics exactly.

**Level 2: re-run everything (paid, about $37 and 4 hours).** Needs the OpenRouter key and the cloned repositories (`prepare_repos.py --split dev --split test`, about 6 GB). For each config in `configs/`: `run_experiment.py` → `judge_run.py` → `score.py`, adding `--allow-test` for the test configs. The LLM cache is not committed, so every call is live. DeepSeek V3.1 at temperature 0 is **not** deterministic on this provider (two identical dev runs shared 41% of catches), so a re-run gives different individual reviews; the conclusions should hold, the exact numbers will not. Each run's `meta.json` records the git commit it ran from; the test runs ran from tag `m2`.

## Status and future work

Complete. Code frozen on Dec 10, 2026; final report submitted Dec 14, 2026 ([CARR_Project_Report.pdf](CARR_Project_Report.pdf)). The LaTeX source is not in the repo; every table and figure in it is regenerated from `results/` by the scripts above.

Future work suggested by the diagnostics:

- **Retrieval inside the review.** Let reviewers call tools when they suspect an issue, instead of collecting context first.
- **A reviewer that matches what humans comment on.** Most losses are "right code, different topic", so the bigger lever is what the reviewer chooses to say, not what it sees.
- **Review history as context.** What reviewers comment on differs strongly by repository: spyder's comments are 60% style, pipecat's 38% design (χ² test over 12 repos, p < 0.0001). The reviewer uses the same priorities everywhere. A fourth setup, "D", could show it review comments from earlier PRs in the same repo, so it learns what that project cares about. Only the context step would change. To avoid leakage, it must use only PRs merged before the one under review, which means pulling history from the GitHub API, since SWE-PRBench does not include it. (Suggested by a classmate at the M2 poster session.)
- **More samples per setup.** Pooling several runs, or allowing more issues per PR, would show whether recall is limited by the 8-issue cap per specialist.
- **A stronger reviewer model,** and moving the judge's fact-check into the pipeline to filter false claims before posting.
