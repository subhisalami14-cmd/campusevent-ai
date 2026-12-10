# CampusEvent AI – אבן דרך 2: הסוכן כגרף LangGraph

**מגישים:** ראיד אבו דבוס, סובחי סלאמה | קורס סוכני AI, המכללה האקדמית עמק יזרעאל, תשפ"ז סמסטר א'

סוכן לתיאום חדרים, ציוד אורקולי **ובקרת תקציב** לאירועי קמפוס. באבן דרך 2 הלולאה מאבן דרך 1 הומרה ל-`StateGraph` של LangGraph: צומת לכל תפקיד, קשתות מותנות, לולאת מודל–כלים, תקציב צעדים, עצירה לקלט אנושי (`interrupt`) וחידוש (`Command(resume=...)`) עם checkpointer לפי `thread_id`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/subhisalami14-cmd/campusevent-ai/blob/main/notebooks/campusevent_ai.ipynb)

## הרצה ב-Google Colab (הדרך הנבדקת)
1. פותחים את המחברת דרך הכפתור למעלה.
2. **Runtime → Run all.** המחברת משכפלת את המאגר, מתקינה את `requirements.txt`, מריצה את כל הבדיקות, מציגה את תרשים הגרף ומריצה את ארבעת המסלולים עם העקבות.
3. ברירת המחדל היא **מודל מדומה**, בלי מפתח. למודל אמיתי: מוסיפים `GEMINI_API_KEY` ב-Colab Secrets ומריצים את התא האחרון.

## הרצה מקומית
```bash
git clone https://github.com/subhisalami14-cmd/campusevent-ai.git
cd campusevent-ai
pip install -r requirements.txt
pytest                      # כל הבדיקות (כולל 4 מסלולי הגרף), פקודה אחת, בלי רשת ובלי מפתח
python -m src.demo_graph    # 4 המסלולים + עצירה וחידוש + שתי שיחות; עקבות ב-docs/traces/m2_*.jsonl
python -m src.demo          # הדגמות אבן דרך 1 (הלולאה הידנית)
```

## הגרף
```mermaid
graph TD;
	__start__([start]) --> intake;
	intake --> model;
	model -.->|tool_call| tools;
	model -.->|clarify| ask_user;
	model -.->|propose| approval;
	model -.->|final| finalize;
	tools -.->|ok / שגיאה רגילה| model;
	tools -.->|כשל זמני אחרי 2 ניסיונות, כשל קבוע, 8 צעדים| stop;
	ask_user -.->|interrupt + resume| model;
	approval -.->|אושר| model;
	approval -.->|לא אושר| finalize;
	finalize --> __end__([end]);
	stop --> __end__;
```
תיאור מלא והשוואה ללולאה מאבן דרך 1: [`docs/milestone2.md`](docs/milestone2.md). התרשים שנוצר אוטומטית מהקוד: [`docs/graph.mmd`](docs/graph.mmd).

## מבנה המאגר
```
src/
  graph.py       הגרף: GraphState (TypedDict + Reducers), צמתים, קשתות מותנות, interrupt, checkpointer
  demo_graph.py  ארבעת המסלולים + עצירה וחידוש + שתי שיחות, עם קובצי עקבות
  tools.py       הכלים, החוזים, אימות, הרשאות, timeout וניסיונות חוזרים (משותף לשתי אבני הדרך)
  state.py       AgentState, NoteStore, build_context (משותף)
  agent.py       MockModel, GeminiModel, והלולאה הידנית מאבן דרך 1 (נשמרת להשוואה)
  demo.py        הדגמות אבן דרך 1
  data/          נתונים סינתטיים (15 חדרים, מלאי ציוד, יומן התחלתי)
tests/
  test_graph.py  ארבעת המסלולים, checkpointer, עצירה וחידוש, שיחות נפרדות
  test_tools.py, test_state.py, test_agent.py   בדיקות אבן דרך 1
notebooks/       המחברת (אחת)
docs/
  milestone2.md         תיעוד אבן דרך 2 והשוואה
  progress_report.md    דוח התקדמות
  ai_usage.md           נספח שימוש ב-AI
  milestone1.md         תיעוד אבן דרך 1
  traces/               קובצי עקבות (m2_* לאבן דרך 2)
```

## רכיבים מדומים (מסומנים במפורש)
| רכיב | מה הוא מדמה | איפה |
|---|---|---|
| `CampusDB` | שירות יומן הקמפוס ומלאי הציוד, כולל הזרקת כשלים (503, timeout, כשל קבוע) | `src/tools.py` |
| `MockModel` | מודל שפה – מבוסס כללים, מחליט רק לפי ההקשר שהועבר אליו | `src/agent.py` |
| `LoopingModel` | מודל "תקוע" שמבקש כלי שוב ושוב – להדגמת מיצוי תקציב הצעדים | `src/demo_graph.py`, `tests/test_graph.py` |

כל הנתונים סינתטיים. אין במאגר מפתחות API, סיסמאות או מידע אישי.
