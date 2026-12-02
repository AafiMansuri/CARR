"""Print what condition C's retrieval agent did for one PR (or a summary over the run). Free.

  uv run python scripts/show_trace.py results/dev_C_deepseek agents__3524
  uv run python scripts/show_trace.py results/dev_C_deepseek            # one line per PR

Reads the trace stored in reviews.jsonl (bundle.build_stats.trace): every turn's text, every
tool call with its arguments and the start of its result, and the final selection.
"""

import json
import sys
from collections import Counter
from pathlib import Path


def summary(rows: list[dict]) -> None:
    """One line per PR, then the process metrics C's design is judged by (judge-free)."""
    from carr.data.loader import load_records
    recs = load_records()
    stops, tools, m = Counter(), Counter(), Counter()
    print(f"{'task':28s} {'stop':14s} turns calls  used/budget snippets  retrieval$")
    for r in rows:
        b = r["bundle"]
        st = b["build_stats"]
        changed = set(recs[r["task_id"]].input.changed_files)
        stops[st["stop"]] += 1
        for t in st["trace"]:
            if "tool" in t:
                tools[t["tool"]] += 1
                if t["tool"] == "read_file":
                    try:   # the model's raw arguments; may be invalid JSON (that call errored)
                        path = json.loads(t["args"] or "{}").get("path", "").lstrip("/")
                    except json.JSONDecodeError:
                        path = ""
                    m["reads"] += 1
                    m["reads_changed"] += path in changed
            if "pick" in t:
                m["picks"] += 1
                m["picks_ok"] += t["ok"]
        m["used"] += st["used"]
        m["budget"] += st["budget"]
        m["other_files"] += len({s["path"] for s in b.get("snippets", []) if s["path"] not in changed})
        m["empty"] += b["n_snippets"] == 0
        print(f"{r['task_id']:28s} {st['stop']:14s} {st['turns']:5d} {b['retrieval']['tool_calls']:5d}"
              f"  {st['used']:5d}/{st['budget']:<5d} {b['n_snippets']:8d}  {b['retrieval']['cost_usd']:.4f}")
    n = len(rows)
    print(f"\nstop reasons {dict(stops)} | tool use {dict(tools.most_common())}")
    print(f"budget used {m['used'] / max(1, m['budget']):.0%} | reads on changed files "
          f"{m['reads_changed']}/{m['reads']} | other-file snippets {m['other_files'] / n:.1f}/PR | "
          f"PRs with no context {m['empty']} | picks accepted {m['picks_ok']}/{m['picks']}")
    print(f"mean turns {sum(r['bundle']['build_stats']['turns'] for r in rows) / n:.1f}, "
          f"mean bundle tokens {sum(r['bundle']['token_count'] for r in rows) / n:.0f}, "
          f"retrieval cost ${sum(r['bundle']['retrieval']['cost_usd'] for r in rows):.3f}")


def one(r: dict) -> None:
    b = r["bundle"]
    st = b["build_stats"]
    print(f"# {r['task_id']}  stop={st['stop']}  turns={st['turns']}  "
          f"added {st['used']}/{st['budget']} tokens  retrieval ${b['retrieval']['cost_usd']:.4f}\n")
    turn = None
    for t in st["trace"]:
        if t["turn"] != turn:
            turn = t["turn"]
            print(f"--- turn {turn}")
        if "pick" in t:
            p = t["pick"]
            what = p["symbol"] or f"lines {p['start_line']}-{p['end_line']}"
            print(f"  [{'ok ' if t['ok'] else 'ERR'}] pick {p['path']} {what}: {t['result'][:150]}")
        elif "thought" in t:
            print(f"  thought: {t['thought']}")
        elif "error" in t:
            print(f"  LLM ERROR: {t['error']}")
        else:
            mark = "ok " if t["ok"] else "ERR"
            res = t["result"].replace("\n", "\n        | ")
            print(f"  [{mark}] {t['tool']}({t['args']})\n        | {res}"
                  + (" ..." if t["result_chars"] > len(t["result"]) else ""))
    print("\n--- selected")
    for s in b.get("snippets", []):
        print(f"  {s['path']}:{s['start_line']}-{s['end_line']}  ({s['reason']})")


def main() -> None:
    run = Path(sys.argv[1])
    rows = [json.loads(l) for l in open(run / "reviews.jsonl")]
    if len(sys.argv) > 2:
        one(next(r for r in rows if r["task_id"] == sys.argv[2]))
    else:
        summary(rows)


if __name__ == "__main__":
    main()
