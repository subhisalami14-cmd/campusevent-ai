"""עזרים להדגמה חיה במחברת: פלט קצר וקריא לכל ריצה של הגרף (בלי JSON גולמי ובלי subprocess).

    from src.live import new_graph, show, paths_summary
    g = new_graph()
    show(run(g, "demo-1", "u_demo", "תאם חדר ..."))
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

from langgraph.types import Command

from .agent import MockModel
from .demo_graph import LoopingModel
from .graph import build_graph, run
from .tools import CampusDB

DEMO_TODAY = dt.date(2026, 12, 1)   # תאריך קבוע: ההדגמה זהה בכל הרצה
FULL_REQ = 'תאם חדר ל־40 סטודנטים ב־15/12 בין 10:00–12:00 עם מקרן ו־2 מיקרופונים, תקציב עד 800 ש"ח'
MISSING_REQ = "אני צריך חדר לסדנה בשבוע הבא עם מקרן"
MISSING_ANSWER = 'ב־15/12 בין 12:00–14:00, 30 משתתפים, תקציב 600 ש"ח'


def new_graph(faults: Optional[Dict[str, List[str]]] = None, model: Any = None):
    """גרף חדש עם מודל מדומה ושירות מדומה (אפשר להזריק כשלים, למשל {'search_rooms': ['always_503']})."""
    return build_graph(model or MockModel(today=DEMO_TODAY), db=CampusDB(faults=faults))


def flow(trace: List[Dict[str, Any]]) -> str:
    """רצף הצמתים בשורה אחת: intake → model → tools(search_rooms ✓) → ..."""
    parts = []
    for t in trace:
        n = t["node"]
        if n == "tools":
            r = t["result"]
            mark = "✓" if r["status"] == "ok" else f"✗ {r.get('error_type')}"
            extra = f", {r['attempts']} ניסיונות" if r.get("attempts", 1) > 1 else ""
            parts.append(f"tools({r['tool']} {mark}{extra})")
        elif n == "__interrupt__":
            parts.append(f"⏸ interrupt[{t['value']['type']}]")
        elif n == "stop":
            parts.append(f"stop[{t.get('stop_reason')}]")
        else:
            parts.append(n)
    return " → ".join(parts)


def show(r: Dict[str, Any], title: str = "") -> None:
    """מדפיס תקציר של ריצה: רצף הצמתים, סטטוס, צעדים ותשובה."""
    if title:
        print(f"▶ {title}")
    print("  צמתים :", flow(r["trace"]))
    print(f"  סטטוס : {r['status']}   | צעדי מודל: {r['steps']}")
    if r.get("interrupt") and r["interrupt"].get("proposal"):
        p = r["interrupt"]["proposal"]
        print(f"  הצעה  : {p['room_name']}, {p['date']} {p['start_hour']}:00–{p['end_hour']}:00, "
              f"{p['total_cost']:.0f} ש\"ח מתוך {p['budget']:.0f}")
    print("  תשובה :", r["reply"])
    print()


def paths_summary() -> List[Dict[str, Any]]:
    """מריץ את ארבעת המסלולים ומדפיס שורה אחת לכל מסלול."""
    rows = []
    g = new_graph()
    a = run(g, "p1", "u", FULL_REQ)
    b = run(g, "p1", "u", Command(resume="כן"))
    rows.append(("1. הצלחה", f"{flow(a['trace'])} … resume('כן') → {flow(b['trace'])}", b["reply"]))
    g = new_graph()
    a = run(g, "p2", "u", MISSING_REQ)
    rows.append(("2. מידע חסר", flow(a["trace"]), a["reply"]))
    g = new_graph(faults={"search_rooms": ["503"]})
    a = run(g, "p3a", "u", FULL_REQ)
    rows.append(("3א. כשל זמני → הצלחה", flow(a["trace"]), "ממשיך להצעה"))
    g = new_graph(faults={"search_rooms": ["always_503"]})
    a = run(g, "p3b", "u", FULL_REQ)
    rows.append(("3ב. כשל זמני → עצירה", flow(a["trace"]), a["reply"]))
    g = build_graph(LoopingModel())
    a = run(g, "p4", "u", "שלום")
    rows.append(("4. מיצוי תקציב", f"model ↔ tools × {a['steps']} → stop[max_steps]", a["reply"]))
    for name, f, reply in rows:
        print(f"■ {name}\n    {f}\n    ⇒ {reply}\n")
    return [{"path": n, "flow": f, "reply": r} for n, f, r in rows]
