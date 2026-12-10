"""Streamlit chat interface for Student Guide AI."""
import streamlit as st

from config import APP_TITLE, GENERATION_ERROR, MAX_HISTORY_TURNS
from rag_pipeline import answer_question, startup_status

SUGGESTED_PROMPTS = [
    ("🎓 شروط التخرج", "ما هي شروط التخرج ونظام الساعات المعتمدة؟"),
    ("📊 المعدل التراكمي", "كيف يتم حساب المعدل التراكمي (GPA) والتقديرات؟"),
    ("📝 التسجيل والحذف", "ما هي قواعد التسجيل والحذف والإضافة للمقررات؟"),
    ("📅 الحضور والغياب", "ما هي لائحة الحضور والغياب والإنذار الأكاديمي؟"),
]


def inject_styles() -> None:
    """Apply ChatGPT/Claude-inspired dark ocean palette styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --bg-primary: #142128;
            --bg-sidebar: #0e181e;
            --bg-elevated: #192a34;
            --ocean-deep: #064b76;
            --cerulean: #2e83b9;
            --ice-blue: #bce2fa;
            --text-primary: #eef7fd;
            --text-muted: #8fb4cb;
            --border-subtle: rgba(188, 226, 250, 0.12);
            --border-accent: rgba(46, 131, 185, 0.45);
        }

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', 'Cairo', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: var(--bg-primary);
            color: var(--text-primary);
        }

        .stApp {
            background: radial-gradient(circle at 50% 0%, rgba(6, 75, 118, 0.24) 0%, var(--bg-primary) 55%);
        }

        /* Hide default Streamlit chrome clutter while keeping sidebar toggle */
        #MainMenu, footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(20, 33, 40, 0.72);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid var(--border-subtle);
        }

        .block-container {
            max-width: 48rem;
            padding-top: 3.4rem;
            padding-bottom: 6.5rem;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-subtle);
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }

        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.25rem 0 0.85rem;
        }
        .sidebar-logo {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, var(--ocean-deep), var(--cerulean));
            border: 1px solid rgba(188, 226, 250, 0.28);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.15rem;
            box-shadow: 0 4px 14px rgba(6, 75, 118, 0.45);
        }
        .sidebar-title {
            font-weight: 700;
            font-size: 1.02rem;
            color: var(--text-primary);
            line-height: 1.2;
        }
        .sidebar-subtitle {
            font-size: 0.75rem;
            color: var(--text-muted);
        }

        /* Sidebar buttons */
        [data-testid="stSidebar"] .stButton > button {
            background: linear-gradient(135deg, rgba(6, 75, 118, 0.65), rgba(46, 131, 185, 0.32));
            color: var(--ice-blue);
            border: 1px solid var(--border-accent);
            border-radius: 12px;
            padding: 0.6rem 0.9rem;
            font-weight: 600;
            font-size: 0.88rem;
            transition: all 0.2s ease;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background: linear-gradient(135deg, var(--ocean-deep), var(--cerulean));
            color: #ffffff;
            border-color: var(--ice-blue);
            transform: translateY(-1px);
            box-shadow: 0 4px 14px rgba(46, 131, 185, 0.35);
        }

        .sidebar-card {
            background: rgba(25, 42, 52, 0.65);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-top: 0.85rem;
            font-size: 0.84rem;
            line-height: 1.7;
            color: #cde6f6;
            direction: rtl;
            text-align: right;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(6, 75, 118, 0.35);
            border: 1px solid var(--border-subtle);
            border-radius: 999px;
            padding: 0.3rem 0.7rem;
            font-size: 0.74rem;
            color: var(--ice-blue);
            margin-bottom: 0.4rem;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--cerulean);
            box-shadow: 0 0 8px var(--ice-blue);
        }

        /* Top model pill (ChatGPT / Claude style) */
        .top-pill-wrap {
            display: flex;
            justify-content: center;
            margin-bottom: 1.25rem;
        }
        .top-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(25, 42, 52, 0.85);
            border: 1px solid var(--border-subtle);
            border-radius: 999px;
            padding: 0.38rem 0.95rem;
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--ice-blue);
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22);
        }
        .top-pill span.badge {
            background: rgba(46, 131, 185, 0.22);
            color: var(--ice-blue);
            border: 1px solid rgba(188, 226, 250, 0.25);
            border-radius: 999px;
            padding: 0.1rem 0.5rem;
            font-size: 0.7rem;
            font-weight: 600;
        }

        /* Empty-state Hero (Claude / ChatGPT landing) */
        .hero-empty {
            text-align: center;
            padding: 2.2rem 1rem 1.4rem;
        }
        .hero-emblem {
            width: 56px;
            height: 56px;
            margin: 0 auto 1.1rem;
            border-radius: 16px;
            background: linear-gradient(135deg, var(--ocean-deep), var(--cerulean));
            border: 1px solid rgba(188, 226, 250, 0.35);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.75rem;
            box-shadow: 0 10px 28px rgba(6, 75, 118, 0.5);
        }
        .hero-empty h1 {
            font-size: 1.95rem;
            font-weight: 700;
            margin: 0 0 0.5rem;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #ffffff 0%, var(--ice-blue) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-empty p {
            color: var(--text-muted);
            font-size: 0.96rem;
            max-width: 34rem;
            margin: 0 auto;
            line-height: 1.75;
        }

        /* Suggestion prompt cards */
        .main-suggestions .stButton > button {
            background: rgba(25, 42, 52, 0.72);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 0.85rem 1rem;
            color: var(--text-primary);
            text-align: right;
            direction: rtl;
            font-size: 0.88rem;
            font-weight: 500;
            line-height: 1.5;
            min-height: 4.4rem;
            transition: all 0.18s ease;
        }
        .main-suggestions .stButton > button:hover {
            background: rgba(6, 75, 118, 0.45);
            border-color: var(--cerulean);
            color: var(--ice-blue);
            transform: translateY(-2px);
            box-shadow: 0 6px 18px rgba(6, 75, 118, 0.32);
        }

        /* Chat messages (ChatGPT / Claude clean stream) */
        [data-testid="stChatMessage"] {
            background: transparent;
            padding: 0.95rem 0.4rem;
            border-radius: 16px;
            gap: 0.85rem;
        }

        /* User message bubble */
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background: linear-gradient(135deg, rgba(6, 75, 118, 0.58), rgba(6, 75, 118, 0.38));
            border: 1px solid rgba(46, 131, 185, 0.35);
            padding: 0.95rem 1.15rem;
            margin: 0.4rem 0 0.8rem;
        }

        /* Assistant message flat editorial style */
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
            background: rgba(25, 42, 52, 0.32);
            border: 1px solid rgba(188, 226, 250, 0.07);
            padding: 1.05rem 1.15rem;
            margin: 0.25rem 0 0.85rem;
        }

        [data-testid="chatAvatarIcon-user"] {
            background-color: var(--ocean-deep) !important;
            color: var(--ice-blue) !important;
            border: 1px solid rgba(188, 226, 250, 0.3);
        }
        [data-testid="chatAvatarIcon-assistant"] {
            background: linear-gradient(135deg, var(--cerulean), var(--ocean-deep)) !important;
            color: #ffffff !important;
            border: 1px solid rgba(188, 226, 250, 0.35);
        }

        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
            unicode-bidi: plaintext;
            text-align: start;
            line-height: 1.85;
            font-size: 0.97rem;
            color: var(--text-primary);
        }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] a {
            color: var(--ice-blue);
            text-decoration-color: var(--cerulean);
        }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] code {
            background: rgba(6, 75, 118, 0.45);
            color: var(--ice-blue);
            border-radius: 6px;
            padding: 0.12rem 0.38rem;
        }

        /* Floating pill chat input */
        [data-testid="stBottom"] {
            background: linear-gradient(180deg, rgba(20, 33, 40, 0) 0%, var(--bg-primary) 35%);
            padding-top: 1rem;
        }
        [data-testid="stChatInput"] {
            background-color: var(--bg-elevated);
            border: 1px solid var(--border-accent);
            border-radius: 24px;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.38);
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: var(--ice-blue);
            box-shadow: 0 0 0 2px rgba(46, 131, 185, 0.35), 0 8px 28px rgba(0, 0, 0, 0.42);
        }
        [data-testid="stChatInput"] textarea {
            color: var(--text-primary);
            font-size: 0.96rem;
        }
        [data-testid="stChatInput"] button {
            background-color: var(--cerulean);
            color: #ffffff;
            border-radius: 50%;
            transition: background-color 0.15s ease, transform 0.15s ease;
        }
        [data-testid="stChatInput"] button:hover {
            background-color: var(--ice-blue);
            color: var(--bg-primary);
            transform: scale(1.04);
        }

        /* Footer */
        .app-footer {
            text-align: center;
            color: var(--text-muted);
            font-size: 0.74rem;
            padding: 1.5rem 0 0.5rem;
            opacity: 0.85;
        }

        @media (max-width: 640px) {
            .hero-empty h1 { font-size: 1.55rem; }
            .block-container { padding-top: 3rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Render the ChatGPT/Claude-style collapsible sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-logo">🎓</div>
                <div>
                    <div class="sidebar-title">Student Guide AI</div>
                    <div class="sidebar-subtitle">Beni Suef National University</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("＋  محادثة جديدة / New Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pop("pending_prompt", None)
            st.rerun()

        st.markdown(
            """
            <div class="sidebar-card">
                اسأل عن اللوائح الدراسية، التسجيل، الأقسام، المقررات، التقديرات، وشروط التخرج.
                <br><br>
                <span style="color:#8fb4cb;font-size:0.78rem;">
                    الإجابات مستخرجة من دليل الطالب الرسمي مع ذكر أرقام الصفحات.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown(
            '<div class="status-pill"><span class="status-dot"></span>حالة النظام · System Status</div>',
            unsafe_allow_html=True,
        )
        st.caption(startup_status())


def render_empty_state() -> None:
    """Render centered welcome hero and clickable prompt cards when chat is empty."""
    st.markdown(
        """
        <div class="hero-empty">
            <div class="hero-emblem">🎓</div>
            <h1>أهلاً بك في Student Guide AI</h1>
            <p>
                المساعد الذكي لدليل الطالب بجامعة بني سويف الأهلية.<br>
                اختر سؤالاً للبدء أو اكتب استفسارك بالأسفل.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="main-suggestions">', unsafe_allow_html=True)
    col1, col2 = st.columns(2, gap="small")
    for idx, (label, question) in enumerate(SUGGESTED_PROMPTS):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            if st.button(f"{label}\n\n{question}", key=f"suggest_{idx}", use_container_width=True):
                st.session_state.pending_prompt = question
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def build_history(messages: list[dict]) -> list[dict]:
    """Convert flat chat messages into question/answer turn pairs."""
    history = []
    pending = None
    for item in messages:
        if item["role"] == "user":
            pending = item["content"]
        elif item["role"] == "assistant" and pending:
            history.append({"question": pending, "answer": item["content"]})
            pending = None
    return history


def handle_prompt(prompt: str) -> None:
    """Append user prompt, query RAG pipeline, and display assistant reply."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = build_history(st.session_state.messages[:-1])

    with st.chat_message("assistant"):
        try:
            with st.spinner("جاري البحث في دليل الطالب وتحضير الإجابة... / Finding an answer..."):
                answer, _, _ = answer_question(prompt, history[-MAX_HISTORY_TURNS:])
            st.markdown(answer)
        except Exception as exc:
            st.error(f"{GENERATION_ERROR}\n\n`{type(exc).__name__}: {exc}`")
            answer = f"{GENERATION_ERROR}\n\n`{type(exc).__name__}: {exc}`"

    st.session_state.messages.append({"role": "assistant", "content": answer})


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🎓", layout="centered")
    inject_styles()
    render_sidebar()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.markdown(
        '<div class="top-pill-wrap"><div class="top-pill">🎓 Student Guide AI <span class="badge">BSNU</span></div></div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.messages:
        render_empty_state()
    else:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    pending_prompt = st.session_state.pop("pending_prompt", None)
    user_input = st.chat_input("اكتب سؤالك هنا... Ask your question")
    prompt = pending_prompt or user_input

    if prompt:
        cleaned = prompt.strip()
        if cleaned:
            handle_prompt(cleaned)

    st.markdown(
        '<div class="app-footer">Student Guide AI Assistant · Under the Supervision of Dr. Wafaa · © 2026</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
