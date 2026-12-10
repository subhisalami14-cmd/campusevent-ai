# CampusEvent AI – תיעוד אבן דרך 2: הסוכן כגרף LangGraph
**מגישים:** ראיד אבו דבוס, סובחי סלאמה | קורס סוכני AI, תשפ"ז סמסטר א'

הלוגיקה של אבן דרך 1 רצה עכשיו כ-`StateGraph` (קובץ `src/graph.py`). הכלים, `run_tool`, האכיפה בקוד והמודל המדומה לא השתנו. מה שהשתנה הוא הלולאה עצמה.

## 1. הגרף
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
התרשים המלא שנוצר מהקוד (`graph.get_graph().draw_mermaid()`) שמור ב-`docs/graph.mmd`.

| צומת | תפקיד |
|---|---|
| `intake` | פותח תור: מוסיף את הודעת המשתמש, מאפס את מונה הצעדים, בודק שהשיחה שייכת למשתמש |
| `model` | המודל מחליט על הצעד הבא, לפי ההקשר המצומצם (`build_context`) |
| `tools` | הקוד מבצע את הכלי דרך `run_tool`: אימות, הרשאות, timeout וניסיונות חוזרים |
| `ask_user` | `interrupt` כשחסר מידע; ממשיך עם `Command(resume=...)` וחוזר למודל |
| `approval` | `interrupt` להצעה; האישור מזוהה **בקוד** מתגובת המשתמש ונשמר ב-`approved` |
| `finalize` | תשובה סופית |
| `stop` | עצירה מבוקרת, עם `stop_reason`: `transient`, `permanent` או `max_steps` |

**כל ששת הכלים שבהצעה משולבים** בצומת `tools`, והבדיקה `test_all_approved_tools_are_used_by_the_graph` מוודאת שכולם מופעלים בפועל.

## 2. ה-State וה-Reducers
`GraphState` מוגדר כ-`TypedDict`. רוב השדות נדרסים בכל עדכון. ל-Reducer יש צורך רק בשני מקומות, שבהם הצבירה נדרשת:

- `messages`: `operator.add`. כל צומת מחזיר רק את ההודעות החדשות שלו, וה-Reducer מוסיף אותן לסוף. ככה ההיסטוריה נצברת בין התורות דרך ה-checkpointer.
- `steps`: Reducer משלנו (`steps_reducer`). כל קריאה למודל מוסיפה 1, והערך `RESET` מאפס את המונה. המונה מתאפס בתחילת תור ואחרי כל קלט אנושי (`ask_user`, `approval`), כך שתקציב 8 הצעדים מגביל כל קטע של עבודה אוטומטית בין שני קלטים של המשתמש.

`user_id` **לא נמצא ב-State**. הוא מגיע מ-`config["configurable"]` (הסשן), והמודל לא יכול לשנות אותו. השדה `owner` נקבע בקוד בפתיחת השיחה, וחוסם שימוש באותו `thread_id` על ידי משתמש אחר.

## 3. ארבעת המסלולים
כל מסלול נבדק ב-`tests/test_graph.py`, וקובץ העקבות שלו נמצא ב-`docs/traces/`. העקבות נאספים מ-`graph.stream(stream_mode="updates")`: לכל צומת נרשם מה הוא שינה במצב.

| מסלול | מה קורה (מהרצה אמיתית עם המודל המדומה) | בדיקה | עקבות |
|---|---|---|---|
| 1. הצלחה | 4 כלים, הצעה של אולם 204 ב-650 ש"ח ו-`interrupt` לאישור. אחרי `resume("כן")`: `create_reservation` ← RES-104 | `test_path_success_with_approval`, `test_path_success_declined_does_not_book` | `m2_path1_success.jsonl` |
| 2. מידע חסר | 0 כלים, `interrupt` מסוג clarify, הצומת הבא `ask_user`. אחרי `resume` עם הפרטים: 4 כלים והצעה | `test_path_missing_info_interrupts_then_resumes` | `m2_path2_missing_info.jsonl` |
| 3. כשל זמני | 503 פעם אחת: ניסיון חוזר אחרי 0.5 שניות, הצלחה (`attempts=2`). 503 קבוע: 3 קריאות ואז `stop` עם `stop_reason=transient` | `test_path_transient_retry_then_success`, `test_path_transient_exhausted_stops_controlled` | `m2_path3_transient.jsonl` |
| 4. מיצוי תקציב | מודל "תקוע" (מדומה) מבקש כלי שוב ושוב: 8 קריאות למודל ואז `stop` עם `stop_reason=max_steps` | `test_path_step_budget_exhausted` | `m2_path4_step_budget.jsonl` |

## 4. Checkpointer, עצירה וחידוש ושתי שיחות
הגרף מקומפל עם `InMemorySaver`, וכל ריצה מזוהה ב-`thread_id`. בהדגמה (`m2_checkpointer_two_threads.jsonl`):

1. שיחה A (alice) נעצרת ב-`ask_user`. ה-checkpointer שומר 4 נקודות ביניים, ו-`get_state` מחזיר שהצומת הבא הוא `ask_user`.
2. בינתיים שיחה B (bob) מקבלת הצעה, ומאושרת: RES-104 נרשם על bob.
3. שיחה A ממשיכה מאותה נקודה עם `Command(resume=...)`, ומגיעה להצעה משלה. האישור של B לא השפיע עליה.

הבדיקות: `test_checkpointer_persists_interrupted_run`, `test_two_threads_are_independent`, `test_thread_cannot_be_used_by_another_user`.

## 5. השוואה ללולאה הידנית (אבן דרך 1, שיעור 4)
**מה השתנה:**
- לולאת ה-`while` ב-`Agent.run_turn` הפכה לצמתים ולקשתות מותנות.
- תנאי העצירה, שהיו מפוזרים בגוף הלולאה, הם עכשיו פונקציות ניתוב קצרות.
- `StateStore` הידני הוחלף ב-checkpointer.
- הבהרה ואישור כבר לא מסיימים את התור. הם עוצרים אותו ב-`interrupt` וממשיכים מאותה נקודה.

**מה התפשט:** העצירה והחידוש, ההיסטוריה של כל שיחה (`get_state_history`) והתרשים הגיעו כמעט בחינם. כל צומת קטן וניתן לבדיקה בנפרד.

**מה הסתבך:**
- **צומת עם `interrupt` רץ מההתחלה בכל חידוש.** לכן אסור לשים בו פעולה עם תופעות לוואי לפני ה-`interrupt`.
- **`user_id` עבר ל-`config`.** כך הוא לא חלק מהמצב שהמודל משפיע עליו.
- **איפוס מונה הצעדים דרש Reducer משלנו.**
- **הבדיקות דורשות `Command(resume=...)`.**

**החלטה שהשארנו:** הניסיונות החוזרים נשארו בתוך `run_tool` ולא הפכו לקשת בגרף. ככה כלל "אין ניסיון חוזר על כתיבה" נאכף במקום אחד, וכל ניסיון נראה בעקבות בשדה `retries`.

## 6. מגבלות
- **המודל המדומה:** `MockModel` מבוסס כללים.
- **המתאם ל-Gemini:** כלול בקוד ונבנה בהצלחה, אבל **לא הורץ** מול מודל אמיתי.
- **ה-checkpointer בזיכרון בלבד:** הוא לא נשמר בין הרצות של התהליך.
