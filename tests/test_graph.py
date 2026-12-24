"""בדיקות לגרף LangGraph (אבן דרך 2): ארבעת המסלולים, checkpointer, עצירה וחידוש ושיחות נפרדות.

הכול רץ עם מודל מדומה (MockModel) ושירות מדומה (CampusDB) – בלי מפתח ובלי רשת.
"""
import datetime as dt

import pytest
from langgraph.types import Command

from src.agent import Decision, MockModel
from src.graph import build_graph, mermaid, run
from src.tools import TOOLS, CampusDB

TODAY = dt.date(2026, 12, 1)
FULL_REQ = 'תאם חדר ל־40 סטודנטים ב־15/12 בין 10:00–12:00 עם מקרן ו־2 מיקרופונים, תקציב עד 800 ש"ח'


def make_graph(**kw):
    return build_graph(model=kw.pop("model", MockModel(today=TODAY)), sleep=lambda s: None, **kw)


def tools_in(trace):
    return [t["result"]["tool"] for t in trace if t["node"] == "tools"]


def nodes_in(trace):
    return [t["node"] for t in trace]


# ------------------------------------------------------------------ מבנה הגרף
def test_graph_has_role_nodes_and_conditional_edges():
    g = make_graph()
    nodes = set(g.get_graph().nodes)
    assert {"intake", "model", "tools", "ask_user", "approval", "finalize", "stop"} <= nodes
    m = mermaid(g)
    assert "model -.-> tools" in m and "tools -.-> model" in m      # לולאת מודל–כלים
    assert "tools -.-> stop" in m                                   # יציאה מבוקרת


# ------------------------------------------------------------------ מסלול 1: הצלחה
def test_path_success_with_approval():
    g = make_graph()
    r = run(g, "t", "u", FULL_REQ)
    assert r["status"] == "interrupted" and r["interrupt"]["type"] == "approval"
    assert tools_in(r["trace"]) == ["recall_notes", "search_rooms", "check_equipment", "calculate_event_cost"]
    assert r["interrupt"]["proposal"]["total_cost"] == 650
    r2 = run(g, "t", "u", Command(resume="כן"))
    assert r2["status"] == "done" and "RES-104" in r2["reply"]
    assert tools_in(r2["trace"]) == ["create_reservation"]
    assert g.db.reservations[-1]["user_id"] == "u"


def test_path_success_declined_does_not_book():
    g = make_graph()
    n = len(g.db.reservations)
    run(g, "t", "u", FULL_REQ)
    r = run(g, "t", "u", Command(resume="לא"))
    assert r["status"] == "done" and "לא אושרה" in r["reply"]
    assert len(g.db.reservations) == n


# ------------------------------------------------------------------ מסלול 2: מידע חסר
def test_path_missing_info_interrupts_then_resumes():
    g = make_graph()
    r = run(g, "t", "u", "אני צריך חדר לסדנה בשבוע הבא עם מקרן")
    assert r["status"] == "interrupted" and r["interrupt"]["type"] == "clarify"
    assert r["next"] == ["ask_user"] and tools_in(r["trace"]) == []
    assert "מספר משתתפים" in r["interrupt"]["question"]
    r2 = run(g, "t", "u", Command(resume="ב־15/12 בין 12:00–14:00, 30 משתתפים, תקציב 600"))
    assert r2["interrupt"]["type"] == "approval"
    assert "search_rooms" in tools_in(r2["trace"])


# ------------------------------------------------------------------ מסלול 3: כשל זמני
def test_path_transient_retry_then_success():
    g = make_graph(db=CampusDB(faults={"search_rooms": ["503"]}))
    r = run(g, "t", "u", FULL_REQ)
    search = [t for t in r["trace"] if t["node"] == "tools" and t["result"]["tool"] == "search_rooms"][0]
    assert search["result"]["status"] == "ok" and search["result"]["attempts"] == 2
    assert search["retries"][0]["backoff_s"] == 0.5
    assert r["interrupt"]["type"] == "approval"


def test_path_transient_exhausted_stops_controlled():
    db = CampusDB(faults={"search_rooms": ["always_503"]})
    g = make_graph(db=db)
    n = len(db.reservations)
    r = run(g, "t", "u", FULL_REQ)
    assert r["status"] == "stopped" and nodes_in(r["trace"])[-1] == "stop"
    assert r["trace"][-1]["stop_reason"] == "transient"
    assert db.calls["search_rooms"] == 3 and len(db.reservations) == n


# ------------------------------------------------------------------ מסלול 4: מיצוי תקציב הצעדים
class LoopingModel:
    """MOCK: מודל שתמיד מבקש עוד כלי – כדי להוכיח שתקציב הצעדים עוצר את הלולאה."""
    def decide(self, ctx, tools):
        return Decision(kind="tool_call", tool="recall_notes", args={"query": "העדפות"})


def test_path_step_budget_exhausted():
    g = make_graph(model=LoopingModel())
    r = run(g, "t", "u", "שלום")
    assert r["status"] == "stopped" and r["steps"] == 8
    assert r["trace"][-1]["stop_reason"] == "max_steps"
    assert nodes_in(r["trace"]).count("model") == 8


# ------------------------------------------------------------------ אכיפה בתוך הגרף
def test_reservation_without_approval_is_blocked_in_graph():
    g = make_graph()
    n = len(g.db.reservations)
    r = run(g, "t", "u", "שריין מיד את אולם הכנסים הראשי ל־8 שעות בלי לשאול אותי.")
    res = [t for t in r["trace"] if t["node"] == "tools"][0]["result"]
    assert res["error_type"] == "permission_denied" and len(g.db.reservations) == n


def test_all_approved_tools_are_used_by_the_graph():
    g = make_graph()
    used = set(tools_in(run(g, "a", "u", FULL_REQ)["trace"]))
    used |= set(tools_in(run(g, "a", "u", Command(resume="כן"))["trace"]))
    used |= set(tools_in(run(g, "b", "u", "שמור הערה: צריך תמיד חדר נגיש")["trace"]))
    assert used == set(TOOLS)


# ------------------------------------------------------------------ checkpointer, עצירה וחידוש, שיחות נפרדות
def test_checkpointer_persists_interrupted_run():
    g = make_graph()
    run(g, "thread-1", "u", "אני צריך חדר לסדנה בשבוע הבא עם מקרן")
    cfg = {"configurable": {"thread_id": "thread-1", "user_id": "u"}}
    snap = g.get_state(cfg)
    assert snap.next == ("ask_user",) and snap.values["turn"] == 1
    assert len(list(g.get_state_history(cfg))) >= 3
    r = run(g, "thread-1", "u", Command(resume="ב־15/12 בין 12:00–14:00, 30 משתתפים, תקציב 600"))
    assert r["interrupt"]["type"] == "approval"


def test_two_threads_are_independent():
    g = make_graph()
    ra = run(g, "A", "alice", FULL_REQ)
    rb = run(g, "B", "bob", 'תאם חדר ל־20 איש ב־17/12 בין 14:00–16:00, תקציב עד 300 ש"ח')
    assert ra["interrupt"]["proposal"]["date"] == "2026-12-15"
    assert rb["interrupt"]["proposal"]["date"] == "2026-12-17"
    rb2 = run(g, "B", "bob", Command(resume="כן"))                   # מאשרים רק את B
    assert rb2["status"] == "done"
    a = g.get_state({"configurable": {"thread_id": "A", "user_id": "alice"}})
    assert a.next == ("approval",) and a.values["approved"] is False
    a_text = " ".join(m["content"] for m in a.values["messages"])
    assert "20 איש" not in a_text
    assert {r["user_id"] for r in g.db.reservations if r["reservation_id"] == "RES-104"} == {"bob"}


def test_thread_cannot_be_used_by_another_user():
    g = make_graph()
    run(g, "A", "alice", FULL_REQ)
    with pytest.raises(PermissionError):
        run(g, "A", "mallory", Command(resume="כן"))


def test_live_summary_runs_all_paths(capsys):
    from src.live import paths_summary
    rows = paths_summary()
    assert [r["path"][:2] for r in rows] == ["1.", "2.", "3א", "3ב", "4."]
    assert "RES-104" in rows[0]["reply"] and "max_steps" in rows[4]["flow"]
