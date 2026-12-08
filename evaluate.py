"""בונוס: השוואה בין שתי שיטות חלוקה. שומר את התוצאות ב-EVALUATION.md."""

import sys

from llama_index.core import VectorStoreIndex
from llama_index.core.utils import get_tokenizer

from rag import (
    BASE_DIR,
    EMBEDDING_MODEL,
    create_embed_model,
    friendly_error,
    load_songs,
    split_by_stanza,
    split_whole_songs,
)

OUTPUT_PATH = BASE_DIR / "EVALUATION.md"
TOP_K = 3

# שאלות לפי תוכן, בלי שם השיר, והקובץ שבו נמצאת התשובה.
QUESTIONS = [
    ("אמא שמתפללת ובוכה על ילדיה", "V'shavu_Vanim.txt"),
    ("אנשים שעזבו את ביתם ויצאו לגלות", "V'shavu_Vanim.txt"),
    ("אי אפשר להודות מספיק לבורא", "V'ilu_Finu.txt"),
    ("שירה כמו הים והגלים", "V'ilu_Finu.txt"),
    ("מישהו בא לפתוח אבל מי שדפק כבר הלך", "Kol_Dodi.txt"),
    ("להתגבר על מכשולים", "yehudi_af_peam_lo_levad.txt"),
    ("ילדים שקוראים לאבא ומבקשים גאולה", "yehudi_af_peam_lo_levad.txt"),
    ("בקשה לחזור ולחדש את הימים כמו פעם", "Hashivenu.txt"),
]


def evaluate(nodes, embed_model, count_tokens):
    retriever = VectorStoreIndex(nodes, embed_model=embed_model).as_retriever(
        similarity_top_k=TOP_K
    )
    ranks, tokens = [], 0
    for question, expected in QUESTIONS:
        results = retriever.retrieve(question)
        files = [r.node.metadata["file_name"] for r in results]
        ranks.append(files.index(expected) + 1 if expected in files else None)
        tokens += sum(count_tokens(r.node.get_content()) for r in results)

    total = len(QUESTIONS)
    return {
        "chunks": len(nodes),
        "hit1": sum(rank == 1 for rank in ranks) / total,
        "hit": sum(rank is not None for rank in ranks) / total,
        "mrr": sum(1 / rank for rank in ranks if rank) / total,
        "tokens": tokens / total,
        "ranks": ranks,
    }


def main():
    embed_model = create_embed_model()
    tokenizer = get_tokenizer()
    songs = load_songs()

    def run(nodes):
        return evaluate(nodes, embed_model, lambda text: len(tokenizer(text)))

    whole, stanza = run(split_whole_songs(songs)), run(split_by_stanza(songs))

    rows = [
        ("מספר מקטעים", "chunks", "{}"),
        ("Hit@1", "hit1", "{:.0%}"),
        (f"Hit@{TOP_K}", "hit", "{:.0%}"),
        (f"MRR@{TOP_K}", "mrr", "{:.2f}"),
        ("טוקנים ממוצעים לשאלה (בקירוב)", "tokens", "{:.0f}"),
    ]
    lines = [
        "# השוואה בין שיטות חלוקה",
        "",
        f"הקובץ נוצר בהרצת `python evaluate.py` עם `{EMBEDDING_MODEL}`, "
        f"על {len(QUESTIONS)} שאלות ו-{TOP_K} מקטעים לכל שאלה.",
        "",
        "| מדד | שיר שלם | לפי בתים |",
        "|---|---|---|",
        *(
            f"| {name} | {fmt.format(whole[key])} | {fmt.format(stanza[key])} |"
            for name, key, fmt in rows
        ),
        "",
        "- **Hit@1:** בכמה מהשאלות השיר הנכון היה במקום הראשון.",
        f"- **Hit@{TOP_K}:** בכמה מהשאלות הוא הופיע בין {TOP_K} התוצאות.",
        "- **MRR:** ציון לפי המיקום של השיר הנכון. 1 הוא הציון הגבוה ביותר.",
        "",
        "## מיקום השיר הנכון בכל שאלה",
        "",
        "| שאלה | שיר צפוי | שיר שלם | לפי בתים |",
        "|---|---|---|---|",
        *(
            f"| {question} | `{expected}` | {a or 'לא נמצא'} | {b or 'לא נמצא'} |"
            for (question, expected), a, b in zip(
                QUESTIONS, whole["ranks"], stanza["ranks"]
            )
        ),
        "",
        "המאגר ומספר השאלות קטנים, ולכן התוצאות הן אינדיקציה בלבד.",
    ]
    OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {OUTPUT_PATH.name}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(friendly_error(error))
