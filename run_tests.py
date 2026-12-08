"""מריץ שאלות בדיקה על המערכת ושומר תשובות ומקורות ב-TEST_RESULTS.md."""

import sys

from rag import BASE_DIR, CHAT_MODEL, NO_ANSWER, SongsRAG, friendly_error

OUTPUT_PATH = BASE_DIR / "TEST_RESULTS.md"

HASHIVENU = "Hashivenu.txt"
KOL_DODI = "Kol_Dodi.txt"
VILU_FINU = "V'ilu_Finu.txt"
VSHAVU = "V'shavu_Vanim.txt"
YEHUDI = "yehudi_af_peam_lo_levad.txt"

# כל רשימה היא שיחה אחת. לכל שאלה: הקבצים שחייבים להופיע במקורות,
# או None אם התשובה אינה במאגר והמערכת צריכה לומר זאת.
CONVERSATIONS = [
    [("על מה מדבר השיר השיבנו?", {HASHIVENU})],
    [
        ("אילו שירים יש לקובי ברומר?", {KOL_DODI, YEHUDI}),
        ("ומה הפזמון של כל אחד?", {KOL_DODI, YEHUDI}),
    ],
    [("באיזה שיר מסופר על אמא שמתפללת על ילדיה?", {VSHAVU})],
    [("איזה שיר אומר שאי אפשר להודות מספיק?", {VILU_FINU})],
    [("כמה שירים יש במאגר?", set())],
    [("באיזו שנה נכתב השיר קול דודי?", None)],
    [("מהי בירת צרפת?", None)],
]


def check(answer, sources, expected):
    if expected is None:
        return answer == NO_ANSWER
    found = {doc["file_name"] for doc in sources}
    return answer != NO_ANSWER and expected <= found


def describe_expected(expected):
    if expected is None:
        return "המערכת אומרת שאין לה מספיק מידע"
    if not expected:
        return "תשובה מתוך רשימת השירים, ללא קטע מסוים"
    return "מקורות: " + ", ".join(sorted(expected))


def main():
    rag = SongsRAG()
    sections, passed, total = [], 0, 0

    for conversation in CONVERSATIONS:
        history = []
        for question, expected in conversation:
            answer, sources = rag.ask(question, history)
            total += 1
            success = check(answer, sources, expected)
            passed += success

            lines = [f"## {total}. {question}", ""]
            if history:
                lines += ["*שאלת המשך לשאלה הקודמת.*", ""]
            lines += ["**תשובה:**", ""]
            lines += [f"> {line}" for line in answer.splitlines()]
            lines += ["", "**מקורות:**", ""]
            lines += [
                f"- `{d['file_name']}`, {d['section']}: \"{d['text'].splitlines()[0]}...\""
                for d in sources
            ] or ["- אין"]
            lines += [
                "",
                f"**צפוי:** {describe_expected(expected)}",
                "",
                f"**בדיקה אוטומטית:** {'✅ עבר' if success else '❌ לא עבר'}",
            ]
            sections.append("\n".join(lines))
            print(f"{total}. {'OK' if success else 'FAILED'}")

            history += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]

    intro = (
        "# תוצאות הבדיקות\n\n"
        f"הקובץ נוצר בהרצת `python run_tests.py` עם המודל `{CHAT_MODEL}`.\n\n"
        f"**עברו {passed} מתוך {total} בדיקות.** הבדיקה האוטומטית בודקת את "
        "המקורות ואת הסירוב לענות, לא את ניסוח התשובה."
    )
    OUTPUT_PATH.write_text("\n\n".join([intro, *sections]) + "\n", encoding="utf-8")
    print(f"{passed}/{total} -> {OUTPUT_PATH.name}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(friendly_error(error))
