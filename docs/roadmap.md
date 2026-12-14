# Agentic Context Retrieval for LLM Code Review

CS 6180 Final Project (Solo) | Applied Research

---

## 1. Project Description

### What this project is about

AI code review tools are now common, but they share a hard problem: **how much of the repository should the reviewer see?** A pull request (PR) diff alone often lacks the context needed to spot real bugs, such as a function signature change that breaks a caller in another file. Dumping the whole repository into the prompt is expensive and, as recent work shows, can actually make models worse because the extra code dilutes their attention.

This project builds an agentic PR review pipeline in LangGraph and uses it as an **experimental instrument** to answer one question: does letting an agent decide what context to fetch produce better reviews than giving it a fixed amount of context?

### The core idea in plain terms

Imagine three equally skilled reviewers:

| Reviewer | What they see | Analogy |
|---|---|---|
| A: Diff only | Only the changed lines | Reading a PR notification email |
| B: Static context | Changed files plus imports and callers, chosen by a fixed rule | Being handed a pre-assembled packet |
| C: Agentic retrieval | Whatever the agent decides to look up with tools | Sitting at a laptop with the repo open |

The pipeline plays all three roles. **Everything else stays identical**: the model, the prompts, the specialist reviewers, the consolidation step. The only thing that changes is how context is gathered. That single controlled variable is what makes this research rather than a demo.

### Why it matters

Prior work (SWE-PRBench, 2026) found that adding structured static context to LLM reviewers lowered performance compared with diff-only review, and explicitly called for testing retrieval-based approaches. This project tests that gap directly. Whatever the outcome, it answers a practical engineering question for anyone building AI review tools: is agentic exploration worth its cost?

### Research question

> For LLM-based pull request review, does agentic, on-demand context retrieval improve issue detection over diff-only and static context, and does it avoid the degradation that static context causes? How do these effects differ by PR difficulty type, that is, by where the evidence for the PR's reviewable issues lives (in the diff, elsewhere in the same file, or in dependent files)?

### Hypotheses

- **H1.** Agentic retrieval detects more human-flagged issues than diff-only review, with the largest gain on Type 3 (latent, cross-file) PRs.
- **H2.** Static context performs no better than diff-only overall, while agentic retrieval avoids this degradation. Unlike prior work, our diff-only baseline shows the *full* diff (see Section 9), so this tests whether the degradation persists when added context does not displace diff content.
- **H3.** Agentic retrieval produces fewer fabricated comments than static context. (Hypothesised mechanism: the reviewer sees less irrelevant code. We report context size alongside fabrication rate, but this design cannot establish the mechanism causally.)
- **H4.** When agentic retrieval is capped to the same *bundle* token budget as static context (tokens the reviewers see), its advantage shrinks but does not disappear. Exploration tokens spent by the agent are reported separately as cost.

Negative results on any hypothesis are valid findings and will be reported with the same rigor.

### What we compare and measure

**Compared:** three context conditions (A, B, C) across two LLMs, on the same set of real PRs.

**Measured for every condition:**

| Metric | Meaning |
|---|---|
| Recall | Share of human-flagged issues the pipeline also caught |
| Fabrication rate | Share of pipeline comments that are false or reference code that does not exist |
| Plausible-extra rate | Share of pipeline comments that are correct but not in the human review |
| Strict and lenient precision | Confirmed / total, and (confirmed + plausible) / total |
| Cost | Tokens, tool calls, latency, and dollar cost per review |

**Broken down by PR difficulty type** (primary; the dataset labels each *PR*, not each comment):

- **Type1_Direct:** evidence is in the changed lines
- **Type2_Contextual:** evidence is in surrounding unchanged code in the same file
- **Type3_Latent_Candidate:** evidence is in files that import or depend on the changed files (a heuristic label; the "Candidate" suffix is the dataset's)

**Secondary breakdown, per comment:** recall on human comments with `is_in_diff = true` vs. `false`.

**Reporting note:** the test split oversamples Types 2 and 3 relative to the natural Python distribution, so per-type results lead. Any overall number is also reported reweighted to the natural type mix.

**Supporting analyses:**

- Budget-matched comparison (C capped to B's token budget)
- Cross-model consistency (does the pattern hold for both models?)
- Error taxonomy of misses and fabrications per condition
- Optional: multiple specialist agents vs. a single generalist reviewer

### Scope

**In scope**

- Python PRs from SWE-PRBench, using human review comments as ground truth
- Three context conditions with an otherwise fixed pipeline
- Two reviewer models and one fixed judge model
- Quantitative metrics plus qualitative error analysis

**Out of scope**

- Fine-tuning any model
- Languages other than Python
- Evaluating severity labels against ground truth (human comments carry no severity)
- Evaluating the human-in-the-loop step or the web interface
- Automatic merging in any real repository

---

## 2. System Overview

```
PR record (diff, base SHA, metadata)
        |
        v
[Context Builder]  <-- the ONLY component that changes between conditions
   A: diff only
   B: static expansion (ast import graph + callers, budget capped)
   C: agentic retrieval (ReAct agent with repo tools, capped)
        |
        v  ContextBundle
[Parallel Specialist Reviewers]
   correctness | integration | maintainability
        |
        v  list[Issue] per specialist
[Consolidator]  dedupe, merge, assign severity
        |
        v
[Self-Critique]  single pass: remove unsupported claims, flag misses
        |
        v
Final list[Issue]  -->  [Judge + Matching]  -->  Metrics   (evaluation path)
        |
        v
[Human-in-the-Loop review]  (product path)
   - Human sees the final review comment
   - Issues found: human edits or approves the comment before it is posted
   - No issues found: human approves, with the option to merge the PR
```

**Key design decision:** agentic retrieval runs as a separate "retrieve, then review" phase that outputs the same `ContextBundle` type as conditions A and B. This keeps the reviewers identical across conditions. A variant where reviewers fetch files mid-review is listed as future work.

**Controlled-variable details:**
- Every `ContextBundle` always contains the full diff. B and C only *add* context on top of it.
- The condition C retrieval agent uses the same model as the reviewers in that run, so the model is not a second variable.

---

## 3. Tool Stack

| Layer | Tool | Notes |
|---|---|---|
| Environment | Python 3.11+, `uv` | Lockfile for reproducibility |
| Orchestration | LangGraph | Parallel fan-out, subgraphs, `interrupt` for HITL |
| LLM access | OpenRouter via an OpenAI-compatible client | Pin providers per model, log the serving provider |
| Data | Hugging Face `datasets` | SWE-PRBench, Python subset |
| Repo access | `git` (subprocess or GitPython) | Blobless clone once per repo; one `git worktree` per PR at base + diff applied |
| Code analysis | Python `ast`, `ripgrep` | Jedi or tree-sitter only if needed |
| Schemas and config | Pydantic, YAML | One `Issue` schema used everywhere |
| Caching | `diskcache` or SQLite | Cache every LLM call by (model, prompt, params) |
| Tracing | LangSmith or JSONL logs | Required for error analysis |
| Evaluation | `sentence-transformers`, `scipy`, `pandas`, `numpy` | Matching, metrics, bootstrap CIs |
| Plots | matplotlib or seaborn | |
| Report | Overleaf, NeurIPS template | |
| Dev assistant | Claude Code | See Section 6 |

### Suggested repo structure

```
CARR/
├── README.md
├── docs/roadmap.md
├── pyproject.toml / requirements.txt
├── configs/                  # one YAML per experiment run
├── data/splits/              # frozen dev/test PR id lists
├── src/carr/
│   ├── schema.py             # Issue, ContextBundle, PRRecord
│   ├── data/                 # loader, repo cache, splits
│   ├── llm/                  # OpenRouter client, cache, cost tracking
│   ├── context/              # diff_only, static_expansion, agentic/
│   ├── review/               # specialists, consolidator, critique, graph
│   └── eval/                 # judge, matching, metrics, bootstrap
├── scripts/                  # run_experiment, evaluate, make_figures
├── results/                  # outputs + config per run
└── notebooks/                # exploration and analysis only
```

---

## 4. Roadmap

This is applied research, so the plan below is **adjustable**: stages can overlap, be reordered, or be cut when evidence or time says so. Each stage has a goal, tasks, and a "done when" check as guidance, not a gate. Record significant deviations (and why) in the AI-use log or a short decisions log.

### Invariants (non-negotiable)

These protect the validity of the results. Breaking one means rerunning affected experiments.

1. **Only the context step varies** between conditions A, B, and C. Model, prompts, specialists, consolidator, and critique are identical.
2. **The test set is never used while iterating.** All development, prompt tuning, and debugging happens on the dev set.
3. **Locked decisions (Section 5) do not change after runs start.** If one must change, rerun everything it affects.
4. **The judge never sees condition-specific context.** It gets the same fixed reference context for every condition.

### Schedule

| Dates (2026) | Work | Milestone |
|---|---|---|
| Nov 22–23 | Stage 0. Dataset verification is the gate | |
| Nov 24–26 | Stage 1 + condition A pipeline (Thanksgiving Nov 26) | |
| Nov 27–29 | Judge, matching, metrics, condition B, small judge check | |
| Nov 30–Dec 2 | Condition C, dev runs, trace reading | |
| Dec 2–4 | Judge v7 (pair sheet showed v6 over-matches: precision 3/10), re-judge dev, test-set run (one model) | |
| Dec 4–6 | Figures, video + poster | **M2: Sun Dec 6, 5pm MST** (moved from Fri Dec 4) |
| Dec 5–10 | Stage 5 (full judge validation, HITL node, second model or repeats), then freeze | Code freeze ~Dec 10 |
| Dec 10–14 | Writing | **M3: Mon Dec 14, 5pm MST** |

**Cut list, in order** (cut from the top if behind):
1. Stage 7 interface (already out of the course plan)
2. Specialist-vs-generalist ablation
3. Repeated runs (keep one run, rely on bootstrap CIs over PRs)
4. Full `ast` index for condition B (keep the `ripgrep`-based version)
5. Second reviewer model (last resort, since it weakens the cross-model claim)

### Stage 0: Validate and Set Up

**Goal:** remove the risks that could break the plan before investing in it.

**Tasks**
- Read the SWE-PRBench dataset card. Confirm license, field names, and how human comments and difficulty types are stored.
- **Gate:** confirm whether the dataset labels *where the evidence lives* (in-diff / same-file / cross-file). If its "difficulty types" mean something else, decide now how to get Type 1/2/3 labels (self-labelling, heuristic from comment file paths, etc.), because the key figure depends on it.
- Check whether human comments are already filtered to actionable review issues, or include questions, nits, "LGTM", and replies in a thread.
- Filter to Python records and count PRs per difficulty type. Confirm there are enough for a ~20/80 dev/test split; resize if not.
- Clone 3 sample repos and check out their base SHAs to confirm they still exist and work.
- Create an OpenRouter key. For each candidate model, run one tool-calling request and one structured-output (JSON) request.
- Run one PR through a throwaway review prompt. Record input and output tokens and extrapolate a cost estimate for the full experiment.
- Initialize the repo with `uv` and the folder structure.

**Done when:** data loads and checks out, candidate models support tool calling, and a cost estimate exists.

---

### Stage 1: Data and Harness Foundation

**Goal:** build the plumbing once so it never needs attention again.

**Tasks**
- **Schemas** (`schema.py`):
  - `PRRecord`: id, repo, base SHA, diff, difficulty type, human comments
  - `Issue`: file, line, category, severity, description, evidence
  - `ContextBundle`: text, files included, token count, retrieval trace
- **Loader and splits:** load the Python subset and drop PRs with zero ground-truth comments. Test set = the 61 Python PRs (after bot-comment removal) in the paper's `eval_100` split (see Section 9). Dev set = ~20–25 PRs drawn, stratified by type with a fixed seed, from the remaining 174. Save both id lists to `data/splits/`. The split is frozen from this point on.
- **Prompt hygiene:** no prompt may contain the PR's difficulty label or any ground-truth field.
- **Repo cache:** clone each repo once (blobless) and provide `checkout(pr) -> worktree_path`, a per-PR worktree at the base commit with the PR diff applied. Rebuild on any machine with `scripts/prepare_repos.py`.
- **LLM layer:** an OpenRouter client with provider pinning, a disk cache, retries, and per-call logging of tokens, cost, latency, and serving provider. The cache key must include a `run_id`/repeat index as well as (model, prompt, params), otherwise repeated runs silently return cached outputs.
- **Run config:** YAML specifying model, condition, budget caps, and seed. Every run writes its config and git commit hash next to its outputs.

**Done when:** a script loops over the dev PRs and, for each one, returns the diff, a checked-out repo path, and a cached LLM response.

---

### Stage 2: Baseline Reviewer and Evaluation

**Goal:** produce a trustworthy number for the weakest condition. This is the most important stage, since everything after it is a comparison against this baseline.

**Tasks**

*Reviewer pipeline (LangGraph)*
- Context node implementing condition A (diff only), returning a `ContextBundle`.
- Three specialist nodes (correctness and logic; integration and contracts; maintainability and conventions) running in parallel, each returning `list[Issue]` via structured output. Security and performance concerns are folded into the correctness specialist's instructions. Roles were chosen from the topic distribution of human comments in the non-test pool (~20% correctness, ~15% design/maintainability, ~6% API/compat, ~5% performance, ~1% security; keyword heuristic, Nov 25). Disclose this in the report.
- Consolidator node: merge duplicates across specialists and assign severity (none, moderate, critical).
- Self-critique node: one pass that removes claims not supported by the context.
- *(Deferred to after M2)* HITL node using LangGraph `interrupt`: the human sees the final comment and can edit or approve it. If no issues were found, the human can approve and merge. Evaluation always scores output before the human step, so deferring this does not affect any metric. When added, an `eval_mode` flag skips the interrupt for batch runs.
- Keep prompts simple and readable. They will be frozen, not perfected.

*Evaluation*
- **Ground truth filtering:** adopt the dataset's filtered annotations (`annotations/*_human.json`: initiating comments only, ≥10 words, references specific code behaviour, not pure praise). Do not use the raw `human_review_comments` field in `prs.jsonl`, which includes replies.
- **Judge rubric:** start from SWE-PRBench's published `RUBRIC.md` (κ=0.75 in the paper) and extend it with the PLAUSIBLE category, rather than designing from scratch.
- **Judge:** given a fixed reference context, the human comments, and one pipeline issue, output CONFIRMED, PLAUSIBLE, or FABRICATED plus the id of the matched human comment if any. Use one fixed judge model, ideally from a different family than the reviewer models.
  - The reference context is the **same for every condition** (e.g., the diff, the full changed files at the base SHA, plus any file a claim cites). Giving the judge only the diff would mark correct cross-file claims from B and C as fabricated, biasing results toward H2/H3.
- **Matching:** enforce one-to-one matches between pipeline issues and human comments using judge confirmations, with embedding similarity as a tie-breaker (`scipy.optimize.linear_sum_assignment`).
- **Judge validation, in two passes:**
  - *Before M2:* hand-label ~15 stratified pairs as a sanity check. Catch gross rubric failures early.
  - *After M2:* extend to ~30+ pairs and compute Cohen's kappa. Aim for at least 0.6. If agreement is low, revise the rubric and re-judge (judging is cheap compared with reviewing, since the reviews are cached).
  - **Sheet (Dec 2):** `scripts/make_labelling_sheet.py` → `results/labelling/` (blind; 48 dev items from A, B, C v2: 12 per judge label, 4 per label × condition, plus 12 "judge MISSED but an issue within 5 lines" comments; tuning PRs excluded; items interleaved so the first 16 are the sanity batch). Scored by `scripts/label_agreement.py`.
  - **Revised split (Dec 2):** judging FABRICATED needs expertise in unfamiliar repos, so the human check covers **matching** only: `scripts/make_pair_sheet.py` → `results/labelling/pairs.md` (30 blind yes/no pairs: 15 judge-matched, 9 judge-missed closest issues, 6 verifier-rejected; scored by `scripts/pair_agreement.py`). Correctness (PLAUSIBLE vs FABRICATED) on the 48-item sheet is labelled by Claude as a second, different-family LLM annotator and reported as such; no expert human check of FABRICATED (stated as a limitation). Pair-sheet pass criteria (PROPOSED): match precision (judge-matched → human Y) ≥ 75%; Cohen's kappa ≥ 0.6; if > 50% of judge-missed pairs are Y, report recall with a correction.
  - **Pair-sheet result (Dec 2):** labelled by the project author **with an AI assistant** (comments were often cryptic or phrased as questions), so this is an AI-assisted annotation, not independent human validation, and is reported as such. Judge-matched → Y 3/10 (+5 unsure); judge-missed → Y 0/15; kappa 0.34. Fails the proposed criteria: judge v6 over-matches on same file/function/topic. Spot check by Claude of 5 rejected judge matches agreed with all 5 N answers. Next: judge v7 (stricter verifier).
  - **Correctness check (Dec 2):** a fresh Claude subagent (blind: no results/, no judge code) labelled the 36 issue items P/F by checking claims in the worktrees (`results/labelling/claude_labels.csv`). Judge FABRICATED → F 12/12; judge PLAUSIBLE → F 9/12; judge CONFIRMED → F 7/12. Kappa 0.25 on judge-P/F items. The judge under-calls FABRICATED (it can't verify claims outside its reference context); prevalence-reweighted F rate ~0.6-0.8 vs judge's 0.14-0.17 (4 items per cell, very noisy). Two spot checks by the main session (items 13, 48) agreed with F. Second annotator is Claude; same-family issue if the pair-sheet assistant was also Claude.
  - **Pass criteria for the 48-item sheet (PROPOSED Dec 2, to confirm before labelling):**
    - Sanity batch (first 16): stop and fix the judge before test runs if ≥ 4 are clear judge errors.
    - Full set: Cohen's kappa ≥ 0.6 on the 3-way label; judge CONFIRMED agreed (same comment named) ≥ 75%; judge FABRICATED agreed ≥ 60%.
    - Missed matches: if > 50% of the comment items are real matches, judge recall is too low; report recall with that correction alongside the raw figure.
    - On failure: revise the rubric or move to a stronger judge (roadmap budget allows ~$31), then re-judge every run. Both labeller and judge disagreements are reported, not hidden.
- **Metrics script:** recall, strict and lenient precision, fabrication rate, issues per PR, tokens, tool calls, cost, all broken down by difficulty type.

**Done when:** diff-only metrics exist for the dev set and the small judge sanity check shows no gross failures. (Full kappa follows after M2.)

---

### Stage 3: Context Conditions

**Goal:** implement conditions B and C so they differ from A only in the context step.

**Tasks**

*Condition B: Static expansion*
- Build a Python `ast` index per repo: definitions, imports, and call sites.
- Include, in priority order: the diff, the enclosing function or class of each changed line, direct imports of changed files, and callers of changed functions (found via `ripgrep`).
- Apply a fixed token budget. Never truncate in the middle of a function; drop whole units instead.

*Condition C: Agentic retrieval*
- ReAct subgraph with tools:
  - `read_file(path, start_line, end_line)`
  - `search_symbol(name)`: where a function or class is defined
  - `find_references(name)`: where it is used
  - `list_dir(path)`
  - `get_imports(path)`
  - `finish(selected_snippets, rationale)`: ends retrieval and returns the bundle
- Hard caps on tool calls and tokens. Without caps, cost becomes an uncontrolled variable.
- Log every tool call with its arguments, result size, and the agent's stated reason.

*Checks*
- Run all three conditions on the dev set only.
- Read ~5 retrieval traces by hand. Confirm the agent opens sensible files and stops at reasonable points.

**Done when:** all three conditions run end to end on the dev set, and the traces look sensible.

---

### Stage 4: Preliminary Experiment (M2 Progress Presentation)

**Goal:** first real results on the test set, packaged for the M2 milestone.

**Tasks**
- Run all three conditions on the test set with one model.
- Produce the first figures:
  - Recall and fabrication rate by condition
  - Recall by condition × difficulty type (the key figure)
  - Cost per review by condition
- Prepare the M2 video (3–4 minutes) and poster: research question, architecture diagram, preliminary results, remaining plan. Focus on results, not a demo. Label results as preliminary (single run, judge validation in progress).
- **Test-set hygiene:** snapshot the exact code and prompts used for M2 (git tag `m2`). After M2, any change must be justified by dev-set observations, and the report states that M2 numbers came before the freeze.

- **M2 test results (Dec 3; code at tag `m2`; 61 test PRs; DeepSeek V3.1 reviewer; judge v7).** Run dirs `results/test_{A,B,C}_deepseek`, comparisons in `results/_logs/compare_test_*.txt`, figures in `figures/test/`. Spend $14.70 (project $31.55). `git dirty=True` in the run metadata = untracked test configs and the matplotlib dependency added mid-run; no pipeline code changed after the tag.
  - Recall: A 0.080, B 0.092, C 0.080; reachable A 0.129, B 0.140, C 0.107. Fabrication: A 0.319, B 0.298, C 0.308. Type 2 (contextual): A 0.101, B 0.101, C 0.079.
  - Paired bootstrap: no difference excludes 0 on any metric. Largest: B−A Type 1 +0.049 [0.000, +0.143]; C−A Type 2 −0.022 [−0.061, +0.015]; C−B evidence_found −0.019 (P=0.04, CI touches 0).
  - The dev Type 2 effect (B−A +0.078, C−A +0.062, CIs excluding 0) did **not** replicate: it was a small-count dev result (2 vs 7 matches of 64).
  - Reviewer cost/PR: A $0.011, B $0.014, C $0.045; mean bundle tokens A 3,772, B 6,747, C 6,501.
  - Correction: the true project spend after the test runs was $36.53 (the $31.55 figure was read before the C judge finished).
- **Post-test diagnostics (Dec 3–4, exploratory, nothing tuned).** Free checks on the test outputs: judge-free location proxy is flat across A/B/C (k=10: 0.62/0.61/0.65), so the null is not a judge artifact; issues per PR are equal (13.0/13.4/13.6); reviewers place an issue within 10 lines of ~65% of reachable comments but match the concern for ~10% ("right place, wrong concern"); C's agent hit the turn cap on 61/61 test PRs; C's bundle covers the commented line for 16/93 reachable comments vs B 41/93 (partly by design: C may not pick diff code, and most comments are on changed lines). Power: C−A overall CI half-width ≈0.034. Subgroups (diff size, single/multi-file, type, in/out-of-diff, comment kind): none excludes 0 except short comments (one borderline of ~15, expected by chance).
- **Noise floor (Dec 4, dev).** A rerun with `repeat: 1` (`results/dev_A_r1_deepseek`, $2.47). Outputs at T=0 on SiliconFlow were **not** identical to the original (the Stage 0 determinism finding no longer holds). Overlap of caught comments (`scripts/overlap.py`): A vs A′ 0.41; A vs C 0.32, A′ vs C 0.36; A vs B 0.22, A′ vs B 0.25; B vs C 0.19. Recall A 0.096 vs A′ 0.079 (gap −0.017, larger than A vs C −0.006); Type 3 0.083 vs 0.042 from rerunning alone. Reading: the reviewer is inconsistent run to run; C's difference from A is within the noise floor; B's may be slightly beyond it, but one repeat with ~15 catches per run is a rough estimate. Limitation for M3: one sample per condition; differences of a few points in recall (and 2× swings within a difficulty type) occur by chance.

**Done when:** M2 is submitted with real numbers, even if they are surprising or negative.

---

### Stage 5: Full Experiment and Analysis

**Goal:** turn preliminary numbers into defensible findings.

**Tasks**
- **Oracle-context upper bound (Dec 7, dev; diagnostic "O", not a condition).** `src/carr/context/oracle.py`, `results/dev_O_deepseek`, $2.45. Bundle = enclosing function (B's rule and limits) around each reachable human comment, diff lines allowed, same 6k budget; built by the runner from ground truth, passed to the graph via RunContext, refused on test. Covers 63/64 reachable dev comments (1 file missing); mean 781 extra tokens (B ~3k, C ~2.7k). Result: reachable recall O 0.125 vs A 0.109 / A′ 0.125 / B 0.172 / C 0.094; O−A +0.016 [−0.085, +0.100], O−C +0.031 [−0.058, +0.114]; all-comment recall 0.096 = A. Location proxy (k=10) rises to 0.75 (A 0.61), so the oracle moves issues next to the commented code, but matched concerns don't rise. Overlap O vs A 0.21, vs A′ 0.24 (below the A/A′ floor 0.41). Reading: even perfect retrieval does not raise recall for this reviewer; retrieval is not the bottleneck. Caveat: 24 PRs, 64 reachable comments, wide CIs; one run.
- **Comment traces (Dec 7, dev).** `scripts/trace_comments.py` follows each human comment through drafts → merge → critique → judge shortlist → verifier. Two PRs (dagster__33235, chia-blockchain__20351, setup A), 20 comments: 9 code gone (incl. 3 bot comments fixed before the final version), 2 no nearby issue, 6 nearby issue not shortlisted (different topic), 1 verifier "different change", 0 lost to merge/critique, 2 caught. Many human comments are readability/design suggestions, questions or praise, not defects; the reviewer sees the PR's final version, so issues humans flagged on earlier revisions may already be fixed. Basis for the error taxonomy.
- **Comment taxonomy (Dec 7; dev + test comments, test read with the author's OK, nothing tuned).** `scripts/comment_taxonomy.py`, `results/taxonomy/`. Each human comment labelled once (GPT-5.4-mini, comment + code hunk only, no AI output; $0.45): kind, actionable, automated. Blind spot-check (30 items, independent Claude annotator): actionable 27/30 (κ 0.73), automated 30/30, kind 21/30 (design/style/question boundaries fuzzy, so per-kind numbers are approximate). Test comments: style 73, design 57, docs 35, bug 34, question 28, tests 9, praise 7, other 8; actionable 208/251. "Catchable" = reachable + actionable + not automated (test 65, dev 41). Catchable recall, test: A 0.138, B 0.138, C 0.092; dev: A 0.098, A′ 0.122, B 0.195, C 0.098, O 0.073 — barely above reachable recall, so uncatchable comments do NOT explain the low numbers (my pre-analysis guess of 15–25% was wrong). Code-gone comments are still matched 5–9% of the time (the concern can survive in the final code), so "unreachable" is not "uncatchable". Where catchable comments are lost (test, A/B/C): nearby issue on a different topic, never shortlisted, 37–46%; no AI issue within 10 lines 25–28%; verifier "different change" 9–11%; merge or critique 6–14%; caught 9–14%. Oracle (dev) cuts "no nearby issue" (A 39% → O 22%) but shifts it to "different topic" (34% → 49%): perfect context moves the reviewer to the right code without making it raise the human's concern. Valid (non-false) AI issues per PR ≈ 9 in every setup.
- **Human-in-the-loop node (Dec 7; demo, not part of the experiment).** `build_graph(condition, hitl=True, checkpointer=...)` adds `human_review` after critique: it calls `interrupt()` with the issues that would be posted; `Command(resume={"decisions": {...}, "edits": {...}})` on the same thread continues the run (no decision = approve; an edit replaces the text). The default graph (hitl=False) is unchanged, so no experiment run is affected. `scripts/review_pr.py` is a terminal demo (cache hits on dev PRs, free). Tests: pause/resume, decisions applied, checkpointer required, default graph has no human_review node.
- **LangSmith tracing (Dec 9; instrumentation, no effect on results).** Opt-in via `LANGSMITH_TRACING=true` + key in `.env`. LangGraph traces nodes/subgraphs itself; `LLMClient.call` is wrapped with `@traceable(run_type="llm")` (messages, reply, tokens, cost, cache hit) and C's tool calls with `@traceable(run_type="tool")` (`carr/tracing.py`), since both bypass LangChain. One trace per PR (`review <task_id>`, tags condition/split). Tracing off = plain function call: cache keys, outputs and spend unchanged. Tests use a capturing fake client (nesting, tool spans, off sends nothing); conftest forces tracing off. Correction to post-test notes: C v2 has `find_callers` and `outline`; on test the agent used them 43 and 174 of 871 calls (`list_dir` 35), so it rarely looked for call sites.
- **Code freeze (Dec 10).** Final run outputs committed (`results/<run>/` reviews, judgments, LLM-call logs for dev A/A′/B/C/O and test A/B/C; taxonomy labels; judge-control results), ~18 MB. `prepare_repos.py --data-only`; `scripts/coverage_by_type.py`; `requirements.txt` (uv export). README: post-test diagnostics, C limitations, two-level reproduction notes, future work. Free path checked from a clean copy (no key, no cache): score/compare/overlap/taxonomy/coverage/heldout reproduce the committed metrics byte for byte. Full re-run ≈ $37, ~4 h, not deterministic. Citation check: SWE-PRBench (arXiv 2603.26130) confirms all 8 models degrade with more context; SWR-Bench (2509.01494) does NOT compare agent vs diff-only, so it is no longer cited for that.
- **M3 report (Dec 14).** NeurIPS 2026 preprint format, 12 pages incl. refs and appendix; final PDF at `CARR_Project_Report.pdf`, LaTeX source kept locally in `report/` (gitignored). Report figures from `scripts/report_figures.py` (`figures/report/`). Added for the report (free, from existing outputs): 20-turn dev run (C v1, judge v6) vs 10-turn v1: 2.3× code, 2.5× retrieval cost, recall 0.157 vs 0.152; bundle line overlap 0.20 (8/24 PRs none); a controls table (fixed / varied / uncontrolled / untested) and an explanations table for the null result. README synced with the report.
- Finish judge validation (full kappa) and the HITL `interrupt` node.
- Add the second reviewer model (different family or size).
- ~~Run 2–3 repeats per condition~~ Dropped (Nov 27): temperature 0 on a deterministic pinned provider makes repeats identical. Uncertainty comes from paired bootstrap over PRs.
- **Statistics:** paired bootstrap confidence intervals over PRs, since all conditions see the same PRs.
- **Budget-matched run:** cap condition C at condition B's average token budget and compare.
- **Error taxonomy:** sample misses and fabrications per condition and label each one, for example:
  - Never fetched the relevant file
  - Fetched it but missed the issue
  - Invented code or behavior
  - Correct but too vague to match
- *(Cut unless well ahead)* Ablation: specialists vs. a single generalist reviewer.
- **Freeze** all code and prompts before the final runs used in the report.

**Done when:** every claim planned for the report has a table or figure behind it.

---

### Stage 6: Write-Up and Packaging (M3 Final Deliverable)

**Goal:** a report and repo someone else could reproduce.

**Tasks**
- Report in the NeurIPS template (7–12 pages): introduction, literature review (at least 7 references), methodology, results and discussion, conclusion and future work.
- Include the architecture diagram, main results table, condition × type figure, cost figure, and error taxonomy table.
- README: project overview, code structure, setup, and a single command to reproduce the evaluation.
- Pinned `requirements.txt`.
- AI-tool disclosure, as required by the syllabus.

**Done when:** the report is submitted and a fresh clone of the repo can rerun the evaluation.

---

### Stage 7 (Post-course): Interface

Out of the course plan. A good post-course portfolio addition.

**Tasks**
- FastAPI service wrapping `review(pr)`, with endpoints to submit a PR link, fetch results, and approve or edit comments (backed by the LangGraph `interrupt`).
- Next.js frontend: PR summary, issues grouped by severity, inline edit, approve, and a merge option behind the human approval gate.
- Containerize with Docker for a one-command demo.

---

## 5. Decisions to Lock Early

Lock these by the end of Stage 1. Changing them mid-experiment invalidates earlier runs.

- Two reviewer models and their pinned providers (the first is needed by Stage 1; the second can be locked before Stage 5). Record each model's training cutoff because of contamination risk (Section 9)
- Judge model and the judge's reference-context rule
- ~~Dev/test split~~ **Locked (Nov 22):** test = Python PRs in `eval_100` with ≥1 human ground-truth comment after bot removal (61); dev = 24 PRs, seed 6180, mirroring the test type mix (re-frozen Nov 25 after the bot filter)
- ~~Ground-truth filtering rule~~ **Locked (Nov 22):** the dataset's filtered annotation files
- Size cap for very large diffs in condition A (exclude or drop whole files), set from the Stage 0 cost estimate
- Token and tool-call caps for conditions B and C, with "budget" defined as bundle tokens seen by reviewers
  - **B locked (Dec 1):** 6,000 tokens of extra context on top of the full diff. Layers: enclosing function, callee definitions (replaces "direct imports", which pulled in whole modules), callers (max 3 per changed function). Pass-1 shares 50/25/25, pass 2 fills leftovers; units ≥80% already shown by the diff are dropped. Reason: a dev dry run with strict priority gave 88% of tokens to enclosing functions and no callers in 13/24 PRs. C is capped to B's mean bundle for H4.
  - **C locked (Dec 1):** same 6,000-token extra budget as B (equal-budget B vs C is the primary comparison; a looser-cap C is the H4 variant, if time allows — H4 wording to be revised accordingly). ReAct subgraph (`context/agentic/`), same model as reviewers, max 10 agent turns, max 5 calls per turn. Six read-only tools: `search_code`, `find_definition`, `read_file` (200 lines/call, marks lines the diff shows with `*`), `list_dir`, `add_context` (code copies the lines; refuses ≥80%-in-diff ranges and over-budget additions; merges overlaps), `finish`. Errors are returned as tool results. A status line after every turn (turn count, ranges added, budget left; a nudge at half-time if nothing was added). Two prompt iterations on 4 dev PRs (Dec 1): v1 explored for all 10 turns and added 0–1 snippets; v2 (pace + add as you go) still tried to add diff code; v3 (diff-line marks, half-time nudge). DeepSeek V3.1 never issued parallel tool calls, so 10 turns = 10 calls in practice. A 20-turn dev run (Dec 1) added 2× the code at 2.5× the retrieval cost with no recall gain; cap stays 10.
  - **C v2 LOCKED (Dec 2; 10 turns, 6K budget); replaces the above:** v1 traces showed the agent behaving like a reviewer, not a retriever (73–78% of reads on already-changed files, ~10% of budget used, first add at turn ~8 of 10). Two changes, chosen on these process metrics, *not* on dev recall: (1) explore and select are separate phases: the ReAct loop only explores, then one structured `select` call reads the exploration log and returns picks (a symbol or a line range, most important first), which code resolves under the old `add_context` rules; (2) structural tools `outline(path)` and `find_callers(name)` added, `add_context` removed as a tool. Process metrics are the acceptance check; dev recall is reported only.
- **Judge v7 held-out result (Dec 3; `scripts/make_heldout.py`, `scripts/heldout_agreement.py`; fresh sample drawn after the lock, excluding all tuning items; two fresh blind Claude agents).** Matching: precision 8/11 = 0.73 (bar 0.75: **marginal fail**), 0/9 rejections were real matches, kappa 0.71; precision by condition A 3/4, B 2/3, C 3/4. Correctness: kappa 0.55 (bar 0.6: **marginal fail**; tuning was 0.79, the expected optimism), agreement 0.78, F found 17/23, P kept 11/13. v6 for comparison (tuning labels): precision 3/10, correctness kappa 0.25. Paraphrase control: hit 86.9% (pass), decoy false match 6.2%. Not retuned: the held-out set is spent. Reporting: v7 numbers with these validation figures; recall is an upper bound (precision ~0.73), the fabrication rate a lower bound (v7 misses ~1 in 4 fabrications).
- **Judge v6 (Dec 1, before any test run):** from a synthetic paraphrase/decoy control on dev (`scripts/judge_control.py`; 160 comments): quotes filed under the wrong comment id are moved to the one comment that contains them, and the verifier accepts an issue covering one of several requests. Paraphrase hit 84.4% → 89.4%, decoy false match 9.4% → 10.6% (accept rule set beforehand: hits up, false matches up by ≤ 2 points). Dev A and B re-judged.
- **Judge v7 LOCKED (Dec 2, before any test run; supersedes v6).** Why: v6 over-matched (pair sheet: 3/10 decided judge matches agreed) and under-called FABRICATED (blind Claude labels: 9/12 of its PLAUSIBLE issues had a false claim; kappa 0.25). Changes: (1) separate per-issue claim check (`check_issue`): the model lists the issue's claims and marks each correct / false / unverifiable against the diff and ±30-line excerpts of this issue's locations; code labels FABRICATED if any is false; a verified match still makes it CONFIRMED (rubric) and the check is stored for it too. (2) Per-stage models (`JUDGE_SETUPS["judge-v7"]`): proposer gpt-5-mini (low, unchanged, cached), verifier gpt-5.1 (low), checker gpt-5.4-mini (medium); all OpenAI, different family from reviewers and annotators. Chosen on the tuning labels (`scripts/judge_tune.py`, 4 candidates): checker kappa 0.79 (25/28 F found, 8/8 P kept), verifier precision 3/4, kappa 0.83 (only 3 Y pairs: fragile; best-of-4 on the same items, so optimistic). Pass bar (agreed Dec 2): verifier precision ≥ 75%, correctness kappa ≥ 0.6, paraphrase hit ≥ 80%; the **reported** figures come from a fresh held-out sample labelled blind by a new Claude agent after this lock. No human validation (stated as a limitation; the author's pair labels were Claude-assisted). Must redo: all dev judgments (A, B, C v2) and the control; reviews unchanged. Results files: `judgments_judge-v7.jsonl` (v6 files keep the name `gpt-5-mini-low`). Cost estimate: dev re-judge ~$13, control ~$4, test later ~$37 incl. reviews; project total ~$64.
- **Snippet header fix (Dec 1):** `ContextBundle.render()` said "(base commit)" but snippets are post-PR code; now "(after the PR)". Dev B re-run.
- **Specialist prompt rule (Dec 1, before any test run):** issues may point to "a changed file, or other repository code shown to you" (was: changed file only), for all conditions. Dev-A re-run with it; old dev-A archived in `results/_archive/`.
- ~~Temperature/sampling and repeats~~ **Locked (Nov 27):** temperature 0, one run per model × condition. Reason: SiliconFlow output was identical across runs at T=0 (Stage 0), so repeats would cost money without adding information. Limitation: results reflect greedy decoding, not sampled behaviour. **Update (Dec 4):** a dev rerun of A at T=0 gave different outputs (same provider), so runs are not deterministic; the lock itself is unchanged (no runs need redoing), but single-run noise must be reported (see Stage 4 noise floor).
- Metric definitions
- Tracing approach (LangSmith or JSONL)
- Reasoning/"thinking" settings for every model (off or a fixed budget), since reasoning tokens are billed as output

### API budget (set Nov 22)

**Hard cap: $100 for the whole project. Target: $50–80.** Enforced with an OpenRouter key spending limit and a cost check in our LLM layer.

Planned spend (estimated before measurement; the Stage 0 throwaway review replaces these numbers):

| Item | Estimate |
|---|---|
| Plumbing and debugging on a very cheap model (results never reported) | ~$1 |
| Dev runs on the primary reviewer (3 passes × 22 PRs × 3 conditions) | ~$6 |
| Test, primary reviewer, 3 conditions × 1 run (T=0) | ~$7 |
| Budget-matched condition C (primary, 1 run) | ~$3 |
| Test, second reviewer, 3 conditions × 1 run | ~$10 |
| Judge, batched (one call per PR-condition), cheap judge model | ~$8 |
| **Total (with 1.3× buffer)** | **~$33 (~$43)** |

Upgrading to a stronger judge (e.g., `gpt-5.1`) if the cheap one fails validation adds ~$31, for ~$83 with buffer: still under the cap. The M2 slice is ~$19 (~$24 with buffer).

**Budget rules**
- Every batch run prints a cost estimate first and aborts if cumulative spend would pass the cap.
- Condition C's agent cap is 10 tool turns (agent cost grows faster than linearly with turns).
- Repeats: none (temperature 0, locked Nov 27). Budget saved goes to judge headroom.
- Judge all of one PR-condition's issues in a single call; validate that this doesn't hurt agreement.

---

## 6. Working With Claude Code

**Ownership split**
- **I own:** experimental design, schemas, graph structure, judge rubric, metric definitions, interpretation of results.
- **Claude Code helps with:** loaders, caching, CLI scripts, plotting, FastAPI wiring, refactoring.

**Practices**
- A local, untracked `CLAUDE.md` gives Claude Code the research question, the invariants from Section 4, the current status, and working preferences. The invariants themselves are recorded in this roadmap.
- Review every diff before accepting it. For core pieces (retrieval agent, judge, matching), either write them myself and have Claude Code review, or have it explain the code line by line.
- Keep a running AI-use log: what was generated, what I changed, and why. This supports the syllabus disclosure requirement.

---

## 7. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Base SHAs missing or repos deleted | Validate in Stage 0; drop affected PRs and report the count |
| API cost higher than expected | Cache every call, use the cheaper model for iteration, estimate cost in Stage 0 |
| Judge unreliable | Validate against hand labels; revise the rubric before scaling up |
| Too few cross-file (Type 3) PRs | Report confidence intervals honestly; optionally add a small synthetic cross-file bug set |
| OpenRouter provider variability | Pin providers, log the serving provider for every call |
| Agent loops or overspends | Hard caps on tool calls and tokens, with a forced `finish` |
| Scope creep into UI work | Interface is Stage 7 only, after results are frozen |

---

## 8. References to Start From

- SWE-PRBench: Benchmarking AI Code Review Quality Against Pull Request Feedback (2026)
- AACR-Bench: Automatic Code Review with Holistic Repository-Level Context
- SWR-Bench: Benchmarking and Studying LLM-based Code Review (2025)
- CodeFuse-CR-Bench: Comprehensiveness-aware Benchmark for End-to-End Code Review (2025)
- ContextCRBench: Benchmarking LLMs for Fine-Grained Code Review with Enriched Context (2025)
- SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (2024)
- Agentless: Demystifying LLM-based Software Engineering Agents (2024)
- Lost in the Middle: How Language Models Use Long Contexts (2023/2024)
- ReAct: Synergizing Reasoning and Acting in Language Models (2023)
- Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (2023)

---

## 9. Stage 0 Findings: SWE-PRBench (Nov 22)

Source: `foundry-ai/swe-prbench` on Hugging Face, CC BY 4.0, pipeline v0.4.1. Cite Kumar (2026), arXiv 2603.26130.

**Python subset**
- 242 PRs from 42 repos; 238 usable after dropping 4 with zero ground-truth comments.
- Difficulty (per PR): Type1_Direct 158, Type2_Contextual 48, Type3_Latent_Candidate 32 (usable PRs).
- 1,190 ground-truth comments, median 3 per PR. 230 of them are not on diff lines (`is_in_diff = false`).
- Merged Sep 2025 – Feb 2026.

**Test split (locked):** originally 64 Python PRs from `eval_100` (T1 20 / T2 26 / T3 18, 262 comments); 61 after bot-comment removal (T1 18 / T2 26 / T3 17, 251 comments). Chosen over a custom split for comparability with the paper, an independent pre-made selection, and maximum Type 3 coverage. Dev pool: 174 PRs (T1 138 / T2 22 / T3 14).

**Findings that shaped the design**
1. **Difficulty is per PR, not per comment.** Within Type 3 PRs, ~80% of comments are on diff lines. Per comment, only `is_in_diff` is available; same-file vs. cross-file cannot be derived automatically because GitHub review comments attach to changed files. Hence the primary breakdown is by PR type.
2. **The paper's diff-only config does not show the full diff.** config_A is capped at ~2K tokens, while Python diffs have median ~4K, p90 ~10K, and max ~49K tokens (chars/4 estimate). In 45 of the 67 Python eval PRs, config_A shows only part of the diff (e.g., `agents__4155`: 3 of 27 files). Configs B and C add layers at nearly the same budget, so added context likely displaces diff content. Unverified against the paper text; treat as a hypothesis, and check the paper before citing it in the report.
3. **The paper's prompts include the difficulty label** (`difficulty=Type2_Contextual` in the config_A summary). Our prompts never include it.
4. **Contamination risk:** PRs are recent, so models trained after Feb 2026 may have seen them. Prefer earlier cutoffs or record cutoffs and discuss as a limitation.
5. **Repo concentration:** `pipecat-ai/pipecat` is 15 of 61 test PRs. Add a repo-level robustness check (repo-clustered bootstrap or leave-pipecat-out).
6. **Dev/test repo overlap:** 22 of 27 test repos also appear in the dev pool. Repo-disjoint splitting is impractical; noted as a minor limitation since nothing is trained.

**Optional extra condition (cut list):** the paper's frozen config_A/B/C contexts exist for every PR. Running them through our pipeline and judge would directly replicate their degradation result at the cost of reviewer calls only.

**Model checks (Nov 22).** DeepSeek V3.1, Gemini 2.5 Flash, and gpt-5-mini all passed: tool call → tool result → final answer, and strict JSON-schema output. Thinking was fully disabled in every case (`reasoning_tokens = 0`) using OpenRouter's `reasoning` parameter: `{"enabled": false}` (DeepSeek), `{"max_tokens": 0}` (Gemini), `{"effort": "minimal"}` (gpt-5-mini). Total cost of checks: $0.002.
- Without pinning, DeepSeek was served by two providers on consecutive calls (CoreWeave, DeepInfra). Endpoints differ in quantization: DeepInfra fp4 ($0.25/$0.95), SiliconFlow fp8 ($0.27/$1.00), CoreWeave fp8 ($0.50/$1.50). Pin one with `allow_fallbacks: false`.

**Throwaway review (`ragas__2474`, dev pool, diff-only, single generalist prompt).**
- Real input tokens are 1.07× (DeepSeek) to 1.25× (Gemini) the chars/4 estimate, within the 1.3× used for budgeting.
- Output was tiny: 71 tokens / 1 issue (DeepSeek), 5 tokens / 0 issues (Gemini). Output cost is lower than budgeted, but this is a **recall warning**: a terse "do not speculate" prompt produces very few comments. Prompt design in Stage 2 must balance recall against fabrication, and the number of issues per PR becomes something to track.
- Cost: ~$0.0014–0.0018 per diff-only reviewer call on a ~5K-token diff, consistent with the budget model.

**DeepSeek provider decision (Nov 25): pin SiliconFlow (fp8), `allow_fallbacks: false`.** 5× tool call + 5× JSON review of `ragas__2474` per provider, identical prompt:
- SiliconFlow (fp8): 10/10 OK, median 31s on the 5K-token review, **identical output count on all 5 runs** (10 issues), $0.011.
- DeepInfra (fp4): 10/10 OK, median 12s, **output varied at temperature 0** (10, 10, 13, 13, 13 issues), $0.008.
- Rationale: DeepSeek V3-family weights are natively FP8, so fp8 serving is the model as released. fp4 risks degradation that may compound over multi-turn tool use, which would bias against condition C specifically. Determinism also helps reproducibility. Cost: slower, so batch runs need concurrency (~8 parallel calls).
- Fallback: DeepInfra, but only switch *before* test-set runs; switching after means rerunning everything.

**Ground-truth quality findings (Nov 25)**
- **Bot comments in "human" ground truth:** 37 comments by AI review bots (almost all `gemini-code-assist`): 2.6% of non-test, 5.0% of test comments. **Decision: removed** by an authorship rule (`carr.data.loader.is_bot_comment`), fixed before any results. 3 test PRs (espnet__6248, 6352, 6356) had only bot comments and dropped out: test 64 → 61 PRs, 262 → 251 comments. Dev was re-sampled (4 PRs changed). Disclose in the report; counting used test ground truth, which is acceptable for an outcome-independent cleaning rule.
- **Ground truth refers partly to code changed after review:** for 66% of in-diff comments (497/756, non-test), the commented line no longer appears verbatim in the final diff (`diff_patch` is the PR's final state). Exact-match heuristic, so an overestimate. Affects all conditions equally but caps recall and adds noise. **Decision:** report recall on all comments *and* on the subset whose commented line is still present in the final diff (robustness analysis). Reconstructing review-time code via the GitHub API (`original_commit_id`) is future work.

**Repo cache (Nov 25):** 85/85 dev+test PRs prepared (30 repos; ~1.5 GB clones, ~4 GB worktrees). Working tree = base commit + PR diff (decision: line numbers match the diff's new side, human comments, and `Issue.start_line`). Two needed fallbacks, recorded in `worktrees/<task_id>.ready.json`: `kedro__5107` (test) has 3 PNGs in an abbreviated binary format that can't be applied, so they are skipped; `pipecat__2932` (dev) has a `CHANGELOG.md` hunk whose original text isn't in the repo history, so that hunk is rejected (allowed only for non-Python files). Reviewers always see the full original diff.
