"""CampusEvent AI – הסוכן כגרף LangGraph (אבן דרך 2).

אותה לוגיקה של אבן דרך 1 (הכלים, run_tool, המודל המדומה והאכיפה בקוד), אבל הלולאה
היא עכשיו StateGraph: צומת לכל תפקיד, קשתות מותנות, לולאת מודל–כלים, תקציב צעדים,
עצירה לקלט אנושי (interrupt) וחידוש (Command(resume=...)) עם checkpointer לפי thread_id.

הצמתים:
  intake    – פותח תור חדש: מוסיף את הודעת המשתמש ומאפס את מונה הצעדים
  model     – המודל מחליט על הצעד הבא (קריאה לכלי / הבהרה / הצעה / תשובה)
  tools     – הקוד מבצע את הכלי דרך run_tool (אימות, הרשאות, timeout, retry)
  ask_user  – interrupt: חסר מידע -> עוצרים ומחכים לקלט, ואז חוזרים למודל
  approval  – interrupt: הצעה מוכנה -> עוצרים לאישור; האישור מזוהה בקוד
  finalize  – תשובה סופית
  stop      – עצירה מבוקרת: כשל זמני אחרי ניסיונות חוזרים, כשל קבוע, או מיצוי תקציב הצעדים

מי מחליט מה (כמו באבן דרך 1): המודל בוחר כלי וארגומנטים; הקוד מחליט אם מותר.
user_id מגיע מ-config (הסשן), לא מה-State ולא מהמודל.
"""
from __future__ import annotations

import json
import operator
import time
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agent import STOP_MESSAGES, YES, Decision, MockModel
from .state import MAX_STEPS, AgentState, Message, NoteStore, build_context, context_size
from .tools import CampusDB, ToolContext, list_contracts, run_tool

RESET = -1  # ערך מיוחד שמאפס את מונה הצעדים


def steps_reducer(current: int, update: int) -> int:
    """Reducer למונה הצעדים: מוסיף צעדים, ו-RESET מאפס בתחילת תור."""
    if update == RESET:
        return 0
    return (current or 0) + update


class GraphState(TypedDict, total=False):
    # צבירה (Reducers): הודעות נוספות לסוף; צעדים מצטברים עם אפשרות איפוס
    messages: Annotated[List[Dict[str, Any]], operator.add]
    steps: Annotated[int, steps_reducer]
    # שדות שנדרסים בכל עדכון
    user_text: str                      # הקלט שמתחיל תור
    turn: int
    decision: Optional[Dict[str, Any]]  # ההחלטה האחרונה של המודל
    last_result: Optional[Dict[str, Any]]
    pending_proposal: Optional[Dict[str, Any]]
    approved: bool                      # נקבע רק בצומת approval, מתגובת המשתמש
    stop_reason: Optional[str]
    owner: str                          # המשתמש שפתח את השיחה (נקבע בקוד מה-config)
    status: str                         # running / done / stopped
    reply: str


def _msg(role: str, content: str, turn: int, **extra: Any) -> Dict[str, Any]:
    m = {"role": role, "content": content, "turn": turn}
    m.update({k: v for k, v in extra.items() if v is not None})
    return m


def _user_id(config: Dict[str, Any]) -> str:
    uid = (config or {}).get("configurable", {}).get("user_id")
    if not uid:
        raise ValueError("user_id must be provided in config['configurable'] (from the session)")
    return uid


def _check_owner(state: Dict[str, Any], config: Dict[str, Any]) -> str:
    """שיחה שייכת למשתמש אחד: משתמש אחר עם אותו thread_id נחסם."""
    uid = _user_id(config)
    owner = state.get("owner")
    if owner and owner != uid:
        raise PermissionError("thread belongs to a different user")
    return uid


def build_graph(model: Any = None, db: Optional[CampusDB] = None, notes: Optional[NoteStore] = None,
                strategy: Literal["full", "reduced"] = "reduced", max_steps: int = MAX_STEPS,
                sleep: Callable[[float], None] = time.sleep, checkpointer: Any = None):
    """בונה ומקמפל את הגרף. model/db/notes מוזרקים (ברירת מחדל: מדומים)."""
    model = model or MockModel()
    db = db or CampusDB()
    notes = notes or NoteStore()
    contracts = list_contracts()

    # ------------------------------------------------------------------ צמתים
    def intake(state: GraphState, config) -> Dict[str, Any]:
        uid = _check_owner(state, config)
        turn = (state.get("turn") or 0) + 1
        text = state["user_text"]
        return {"turn": turn, "owner": uid, "steps": RESET, "status": "running", "approved": False,
                "stop_reason": None, "decision": None, "last_result": None, "reply": "",
                "messages": [_msg("user", text, turn)]}

    def model_node(state: GraphState, config) -> Dict[str, Any]:
        uid = _user_id(config)
        snap = AgentState(thread_id="graph", user_id=uid, turn=state["turn"],
                          messages=[Message(**m) for m in state.get("messages", [])])
        ctx = build_context(snap, notes.all_for(uid), strategy)
        d: Decision = model.decide(ctx, contracts)
        out: Dict[str, Any] = {"decision": d.model_dump(), "steps": 1}
        if d.kind == "tool_call":
            out["messages"] = [_msg("assistant", f"[tool_call] {d.tool}", state["turn"],
                                    tool_call={"name": d.tool, "args": d.args})]
        out["decision"]["context"] = context_size(ctx)
        return out

    def tools_node(state: GraphState, config) -> Dict[str, Any]:
        d = state["decision"]
        tctx = ToolContext(user_id=_user_id(config), db=db, notes=notes,
                           user_approved=bool(state.get("approved")), sleep=sleep)
        result = run_tool(d["tool"], d.get("args") or {}, tctx).model_dump()
        result["retries"] = tctx.retry_log
        out: Dict[str, Any] = {"last_result": result,
                               "messages": [_msg("tool", json.dumps(result, ensure_ascii=False),
                                                 state["turn"], data=result)]}
        if d["tool"] == "create_reservation":
            out["approved"] = False                      # אישור חד-פעמי
            if result["status"] == "ok":
                out["pending_proposal"] = None
        return out

    def ask_user(state: GraphState, config) -> Dict[str, Any]:
        _check_owner(state, config)
        question = state["decision"]["text"]
        answer = interrupt({"type": "clarify", "question": question})
        t = state["turn"]
        # קלט אנושי חדש => תקציב הצעדים מתחיל מחדש
        return {"steps": RESET, "messages": [_msg("assistant", question, t, data={"kind": "clarify"}),
                             _msg("user", str(answer), t)]}

    def approval(state: GraphState, config) -> Dict[str, Any]:
        _check_owner(state, config)
        d = state["decision"]
        answer = interrupt({"type": "approval", "question": d["text"], "proposal": d["proposal"]})
        granted = bool(YES.match(str(answer)))           # הקוד מזהה את האישור
        t = state["turn"]
        return {"pending_proposal": d["proposal"], "approved": granted, "steps": RESET,
                "messages": [_msg("assistant", d["text"], t,
                                  data={"kind": "propose", "proposal": d["proposal"]}),
                             _msg("user", str(answer), t)]}

    def finalize(state: GraphState) -> Dict[str, Any]:
        d = state.get("decision") or {}
        if d.get("kind") == "propose" and not state.get("approved"):
            text = "ההצעה לא אושרה, ולכן לא בוצע שריון."
        else:
            text = d.get("text", "")
        return {"reply": text, "status": "done",
                "messages": [_msg("assistant", text, state["turn"], data={"kind": "final"})]}

    def stop(state: GraphState) -> Dict[str, Any]:
        r = state.get("last_result") or {}
        if state.get("steps", 0) >= max_steps and r.get("error_type") not in ("transient", "timeout", "permanent"):
            reason = "max_steps"
            text = f"הגעתי למגבלת הצעדים ({max_steps}) בלי להשלים את הבקשה. לא בוצעה הזמנה."
        elif r.get("error_type") == "permanent":
            reason = "permanent"
            text = f"תקלה קבועה בשירות ({r.get('message')}). לא בוצעה הזמנה."
        else:
            reason = "transient"
            text = STOP_MESSAGES.get(r.get("tool", ""), "שירות חיצוני אינו זמין כעת. לא בוצעה הזמנה.")
        return {"reply": text, "status": "stopped", "stop_reason": reason,
                "messages": [_msg("assistant", text, state["turn"], data={"kind": "stopped"})]}

    # ------------------------------------------------------------------ קשתות מותנות
    def route_after_model(state: GraphState) -> str:
        kind = state["decision"]["kind"]
        if kind == "tool_call":
            return "tools"
        if kind == "clarify":
            return "ask_user"
        if kind == "propose":
            return "approval"
        return "finalize"

    def route_after_tools(state: GraphState) -> str:
        r = state["last_result"]
        if r["status"] == "error" and r.get("error_type") in ("transient", "timeout", "permanent"):
            return "stop"                                # כשל אחרי ניסיונות חוזרים / קבוע
        if state.get("steps", 0) >= max_steps:
            return "stop"                                # מיצוי תקציב הצעדים
        return "model"                                   # לולאת מודל–כלים

    def route_after_human(state: GraphState) -> str:
        if state.get("steps", 0) >= max_steps:
            return "stop"
        return "model"

    def route_after_approval(state: GraphState) -> str:
        return route_after_human(state) if state.get("approved") else "finalize"

    g = StateGraph(GraphState)
    g.add_node("intake", intake)
    g.add_node("model", model_node)
    g.add_node("tools", tools_node)
    g.add_node("ask_user", ask_user)
    g.add_node("approval", approval)
    g.add_node("finalize", finalize)
    g.add_node("stop", stop)
    g.add_edge(START, "intake")
    g.add_edge("intake", "model")
    g.add_conditional_edges("model", route_after_model,
                            {"tools": "tools", "ask_user": "ask_user", "approval": "approval", "finalize": "finalize"})
    g.add_conditional_edges("tools", route_after_tools, {"model": "model", "stop": "stop"})
    g.add_conditional_edges("ask_user", route_after_human, {"model": "model", "stop": "stop"})
    g.add_conditional_edges("approval", route_after_approval,
                            {"model": "model", "finalize": "finalize", "stop": "stop"})
    g.add_edge("finalize", END)
    g.add_edge("stop", END)
    graph = g.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
    graph.db, graph.notes = db, notes     # לגישה בבדיקות ובהדגמות
    return graph


# ---------------------------------------------------------------------- עזרי הרצה
def _summarize(node: str, update: Dict[str, Any]) -> Dict[str, Any]:
    """תקציר קריא של שינוי המצב שכל צומת ביצע (לקובצי העקבות)."""
    s: Dict[str, Any] = {"node": node}
    if not isinstance(update, dict):
        return s
    if "decision" in update and update["decision"]:
        d = update["decision"]
        s["decision"] = {k: d[k] for k in ("kind", "tool", "args") if d.get(k)}
        s["context"] = d.get("context")
    if "last_result" in update and update["last_result"]:
        r = update["last_result"]
        s["result"] = {k: r.get(k) for k in ("tool", "status", "error_type", "attempts")}
        if r.get("retries"):
            s["retries"] = r["retries"]
        if r.get("data"):
            s["data_keys"] = sorted(r["data"])[:6]
    for k in ("steps", "approved", "status", "stop_reason", "turn", "pending_proposal"):
        if k in update:
            s[k] = update[k]
    if update.get("reply"):
        s["reply"] = update["reply"]
    if update.get("messages"):
        s["messages_added"] = [m["role"] for m in update["messages"]]
    return s


def run(graph, thread_id: str, user_id: str, payload: Any) -> Dict[str, Any]:
    """מריץ את הגרף עד סיום או עד interrupt, ומחזיר תשובה + עקבות.
    payload: טקסט של משתמש (תור חדש) או Command(resume=...) להמשך אחרי interrupt."""
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    inp = payload if isinstance(payload, Command) else {"user_text": payload}
    trace: List[Dict[str, Any]] = []
    pending = None
    for chunk in graph.stream(inp, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                pending = update[0].value
                trace.append({"node": "__interrupt__", "value": pending})
            else:
                trace.append(_summarize(node, update))
    snap = graph.get_state(config)
    values = snap.values
    return {"thread_id": thread_id, "status": "interrupted" if pending else values.get("status"),
            "interrupt": pending, "reply": values.get("reply", "") if not pending else pending["question"],
            "next": list(snap.next), "steps": values.get("steps", 0), "trace": trace}


def mermaid(graph) -> str:
    return graph.get_graph().draw_mermaid()
