"""ממשק המשתמש של העוזר למאגר השירים (Streamlit)."""

import html
import logging
import warnings

# מציגים בטרמינל רק שגיאות אמיתיות.
logging.basicConfig(level=logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import streamlit as st

from rag import (
    CHAT_MODEL,
    MAX_QUESTION_LENGTH,
    SongsRAG,
    friendly_error,
    index_is_outdated,
    list_song_files,
    load_songs,
)

AVATARS = {
    "user": ":material/person:",
    "assistant": ":material/music_note:",
}


@st.cache_resource(show_spinner="המאגר נטען...")
def get_rag():
    return SongsRAG()


# =========================================================
# עיצוב ורכיבי תצוגה
# =========================================================

# הצבעים והגופנים מוגדרים ב-.streamlit/config.toml.
# כאן נמצאים רק כיווניות מימין לשמאל והתאמות קטנות.
CSS = """
<style>
[data-testid="stMainBlockContainer"],
[data-testid="stSidebarContent"],
[data-testid="stBottomBlockContainer"],
[data-testid="stPopoverBody"] { direction: rtl; text-align: right; }

[data-testid="stMarkdown"],
[data-testid="stMarkdown"] *,
[data-testid="stHeading"],
[data-testid="stHeading"] *,
[data-testid="stText"],
[data-testid="stCaptionContainer"],
[data-testid="stExpander"] summary * { text-align: right; }

h1 { font-size: 2.4rem !important; }
[data-testid="stMainBlockContainer"] { max-width: 46rem; padding-top: 4rem; }
[data-testid="stBottomBlockContainer"] { max-width: 46rem; }
[data-testid="stChatInputTextArea"] { direction: rtl; text-align: right; }

[data-testid="stChatMessage"] {
    padding: 1rem;
    border-radius: 0.75rem;
    background: #e3ece8;
}
[data-testid="stChatMessage"]:has(.assistant-marker) {
    background: #ffffff;
    border: 1px solid #d5dfdb;
}
[data-testid="stElementContainer"]:has(.assistant-marker) { display: none; }

.excerpt {
    line-height: 1.7;
    max-height: 16rem;
    overflow-y: auto;
    padding-bottom: 1rem;
}
</style>
"""


def show_message(msg):
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        if msg["role"] == "assistant":
            st.markdown(
                '<span class="assistant-marker"></span>',
                unsafe_allow_html=True,
            )
        # שני רווחים לפני ירידת שורה שומרים על שורות השיר ב-Markdown.
        st.markdown(msg["content"].replace("\n", "  \n"))
        show_sources(msg.get("sources", []))


def show_sources(sources):
    """שם כל מקור, ובלחיצה - הקטע שעליו נשענה התשובה."""
    for doc in sources:
        title = f"{doc['title']}, {doc['section']} ({doc['file_name']})"
        with st.expander(title, icon=":material/description:"):
            excerpt = html.escape(doc["text"]).replace("\n", "<br>")
            st.markdown(
                f'<div class="excerpt">{excerpt}</div>',
                unsafe_allow_html=True,
            )


def show_welcome(songs):
    """שאלות לדוגמה במסך הפתיחה. מחזיר את השאלה שנבחרה, אם נבחרה."""
    suggestions = ["כמה שירים יש במאגר?", "אילו שירים עוסקים בתקווה?"]
    if songs:
        suggestions.insert(0, f"על מה מדבר השיר {songs[0].title}?")

    st.markdown("**אפשר להתחיל מכאן:**")
    for suggestion in suggestions:
        if st.button(suggestion, width="stretch"):
            return suggestion
    return None


def show_sidebar(song_files, songs, rag):
    with st.sidebar:
        st.subheader("המאגר")
        st.markdown(
            f"{len(songs)} שירים, {rag.collection.count()} קטעים לחיפוש"
        )
        if song_files and index_is_outdated(song_files):
            st.warning(
                "קובצי השירים השתנו מאז שהמאגר נבנה. "
                "כדי שהתשובות יתבססו על הגרסה העדכנית, יש לבנות מחדש.",
                icon=":material/sync_problem:",
            )
        if song_files:
            with st.expander("רשימת השירים"):
                for song in songs:
                    st.text(f"{song.title} - {song.artist}")

        if st.button(
            "שיחה חדשה", icon=":material/add_comment:", width="stretch"
        ):
            st.session_state.messages = []
            st.rerun()

        with st.popover(
            "בנייה מחדש", icon=":material/refresh:", width="stretch"
        ):
            st.write(
                "יש לבנות מחדש אחרי הוספה או שינוי של שירים. "
                "הפעולה שולחת שוב את כל השירים ל-OpenAI ומוחקת את השיחה."
            )
            if st.button("בניית המאגר מחדש", type="primary"):
                if not song_files:
                    st.error("תיקיית השירים ריקה, ולכן המאגר לא נמחק.")
                else:
                    rag.delete_index()
                    get_rag.clear()
                    st.session_state.messages = []
                    st.rerun()

        st.caption(f"מודל תשובות: {CHAT_MODEL}")


# =========================================================
# האפליקציה
# =========================================================

def main():
    st.set_page_config(
        page_title="העוזר למאגר השירים",
        page_icon=":material/music_note:",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("העוזר למאגר השירים", anchor=False)
    st.markdown("תשובות מתוך השירים שבמאגר, עם הקטע שעליו כל תשובה נשענת.")

    st.session_state.setdefault("messages", [])

    try:
        rag = get_rag()
    except Exception as e:
        logging.exception("אתחול המערכת נכשל")
        st.error(f"שגיאה באתחול המערכת: {friendly_error(e)}")
        st.stop()

    song_files = list_song_files()
    songs = load_songs()
    show_sidebar(song_files, songs, rag)

    for msg in st.session_state.messages:
        show_message(msg)

    question = st.chat_input(
        "מה לחפש בשירים?", max_chars=MAX_QUESTION_LENGTH
    )

    if not st.session_state.messages and not question:
        welcome = st.empty()
        with welcome.container():
            question = show_welcome(songs)
        if question:
            welcome.empty()

    question = (question or "").strip()
    if not question:
        return

    history = st.session_state.messages.copy()
    user_message = {"role": "user", "content": question}
    show_message(user_message)

    try:
        with st.spinner("מחפש תשובה בשירים..."):
            answer, sources = rag.ask(question, history)
    except Exception as e:
        # השאלה לא נשמרת בהיסטוריה, ואפשר פשוט לשלוח אותה שוב.
        logging.exception("יצירת התשובה נכשלה")
        st.error(friendly_error(e))
        return

    assistant_message = {
        "role": "assistant",
        "content": answer,
        "sources": sources,
    }
    st.session_state.messages += [user_message, assistant_message]
    st.rerun()


main()
