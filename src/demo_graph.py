"""הדגמות הגרף (אבן דרך 2): ארבעת המסלולים, עצירה וחידוש, שתי שיחות – עם קובץ עקבות לכל אחד.

הרצה:  python -m src.demo_graph            (מודל מדומה, בלי מפתח)
       python -m src.demo_graph --real     (Gemini, אם מוגדר GEMINI_API_KEY)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List

from langgraph.types import Command

from .agent import Decision, MockModel, get_model
from .graph import build_graph, mermaid, run
from .tools import CampusDB

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "docs" / "traces"
DEMO_TODAY = dt.date(2026, 12, 1)
FULL_REQ = 'תאם חדר ל־40 סטודנטים ב־15/12 בין 10:00–12:00 עם מקרן ו־2 מיקרופונים, תקציב עד 800 ש"ח'


class LoopingModel:
    """MOCK: מודל שתמיד מבקש עוד כלי – להדגמת מיצוי תקציב הצעדים."""
    name = "LoopingModel (mock)"

    def decide(self, ctx, tools):
        return Decision(kind="tool_call", tool="recall_notes", args={"query": "העדפות"})


def _model(real: bool):
    return get_model(use_real=True) if real else MockModel(today=DEMO_TODAY)


def _show(label: str, r: Dict[str, Any]) -> None:
    print(f"\n--- {label} ---")
    for t in r["trace"]:
        bits = [t["node"]]
        if "decision" in t:
            d = t["decision"]
            bits.append(f"decision={d.get('kind')}" + (f":{d['tool']}" if d.get("tool") else ""))
        if "result" in t:
            res = t["result"]
            bits.append(f"{res['tool']} -> {res['status']}"
                        + (f" ({res['error_type']})" if res.get("error_type") else "")
                        + f" attempts={res['attempts']}")
        if "steps" in t and t["node"] == "model":
            pass
        if t["node"] == "__interrupt__":
            bits.append(f"INTERRUPT[{t['value']['type']}]")
        if t.get("stop_reason"):
            bits.append(f"stop_reason={t['stop_reason']}")
        print("  " + " | ".join(bits))
    print(f"  => status={r['status']} steps={r['steps']}\n  => {r['reply'][:110]}")


def _save(name: str, records: List[Dict[str, Any]], out: Path | None) -> None:
    if not out:
        return
    out.mkdir(parents=True, exist_ok=True)
    with open(out / name, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _records(label: str, r: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"run": label, "thread_id": r["thread_id"], "seq": i, **t} for i, t in enumerate(r["trace"])] + \
           [{"run": label, "thread_id": r["thread_id"], "result_status": r["status"], "reply": r["reply"]}]


def path_success(real=False, out: Path | None = TRACES):
    g = build_graph(_model(real))
    r1 = run(g, "path1", "u_coordinator", FULL_REQ)
    _show("Path 1a: success – proposal (interrupt for approval)", r1)
    r2 = run(g, "path1", "u_coordinator", Command(resume="כן, מאשר"))
    _show("Path 1b: resume with approval -> reservation", r2)
    _save("m2_path1_success.jsonl", _records("propose", r1) + _records("approve", r2), out)
    return r1, r2


def path_missing_info(real=False, out: Path | None = TRACES):
    g = build_graph(_model(real))
    r1 = run(g, "path2", "u_coordinator", "אני צריך חדר לסדנה בשבוע הבא עם מקרן")
    _show("Path 2a: missing info -> interrupt (clarify)", r1)
    r2 = run(g, "path2", "u_coordinator",
             Command(resume='ב־15/12 בין 12:00–14:00, 30 משתתפים, תקציב 600 ש"ח'))
    _show("Path 2b: resume with the missing details", r2)
    _save("m2_path2_missing_info.jsonl", _records("clarify", r1) + _records("resume", r2), out)
    return r1, r2


def path_transient(real=False, out: Path | None = TRACES):
    g1 = build_graph(_model(real), db=CampusDB(faults={"search_rooms": ["503"]}))
    r1 = run(g1, "path3-recovered", "u_coordinator", FULL_REQ)
    _show("Path 3a: transient 503 once -> retry -> success", r1)
    g2 = build_graph(_model(real), db=CampusDB(faults={"search_rooms": ["always_503"]}))
    r2 = run(g2, "path3-exhausted", "u_coordinator", FULL_REQ)
    _show("Path 3b: transient 503 always -> 2 retries -> controlled stop", r2)
    _save("m2_path3_transient.jsonl", _records("recovered", r1) + _records("exhausted", r2), out)
    return r1, r2


def path_step_budget(out: Path | None = TRACES):
    g = build_graph(LoopingModel())
    r = run(g, "path4", "u_coordinator", "שלום")
    _show("Path 4: step budget exhausted (MAX_STEPS=8)", r)
    _save("m2_path4_step_budget.jsonl", _records("budget", r), out)
    return r


def checkpointer_demo(real=False, out: Path | None = TRACES):
    """עצירה וחידוש עם thread_id, ושתי שיחות נפרדות על אותו checkpointer."""
    g = build_graph(_model(real))
    recs: List[Dict[str, Any]] = []
    ra = run(g, "thread-A", "alice", "אני צריך חדר לסדנה בשבוע הבא עם מקרן")
    rb = run(g, "thread-B", "bob", 'תאם חדר ל־20 איש ב־17/12 בין 14:00–16:00, תקציב עד 300 ש"ח')
    snap_a = g.get_state({"configurable": {"thread_id": "thread-A", "user_id": "alice"}})
    print(f"\n--- checkpointer: thread-A paused at {snap_a.next}, turn={snap_a.values['turn']}, "
          f"checkpoints={len(list(g.get_state_history({'configurable': {'thread_id': 'thread-A'}})))} ---")
    rb2 = run(g, "thread-B", "bob", Command(resume="כן"))
    ra2 = run(g, "thread-A", "alice", Command(resume='ב־15/12 בין 12:00–14:00, 30 משתתפים, תקציב 600 ש"ח'))
    for label, r in (("A: paused", ra), ("B: proposal", rb), ("B: approved", rb2), ("A: resumed", ra2)):
        _show(f"Two threads – {label}", r)
        recs += _records(label, r)
    _save("m2_checkpointer_two_threads.jsonl", recs, out)
    return ra, rb, rb2, ra2


def write_mermaid(out: Path = ROOT / "docs" / "graph.mmd") -> str:
    m = mermaid(build_graph(MockModel(today=DEMO_TODAY)))
    out.write_text(m, encoding="utf-8")
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    path_success(a.real)
    path_missing_info(a.real)
    path_transient(a.real)
    path_step_budget()
    checkpointer_demo(a.real)
    write_mermaid()


if __name__ == "__main__":
    main()
