"""Streamlit chat interface for Student Guide AI."""
import streamlit as st

from config import APP_TITLE, GENERATION_ERROR, MAX_HISTORY_TURNS
from rag_pipeline import answer_question, startup_status


st.set_page_config(page_title=APP_TITLE, page_icon="🎓", layout="centered")

st.markdown("""
<style>
    .stApp { background: #17191d; color: #f4f4f4; }
    [data-testid="stSidebar"] { background: #202329; }
    .hero { text-align:center; padding: 1.2rem 0 .3rem; }
    .hero .eyebrow { color:#d6b56d; letter-spacing:.22em; font-size:.75rem; font-weight:700; }
    .hero h1 { margin:.35rem 0; }
    .welcome { background:#22262c; border:1px solid #343941; border-radius:14px;
        padding:1rem 1.2rem; margin:.7rem 0 1.2rem; text-align:center; }
    [data-testid="stChatMessage"] { border-radius:12px; }
    .rtl { direction:rtl; text-align:right; line-height:1.9; }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        unicode-bidi: plaintext; text-align: start; line-height: 1.8;
    }
    @media (max-width: 640px) { .hero h1 {font-size:1.8rem;} }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🎓 Student Guide AI")
    st.caption("Beni Suef National University")
    if st.button("＋  محادثة جديدة / Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown("اسأل عن اللوائح الدراسية، التسجيل، الأقسام، المقررات، التقديرات، وشروط التخرج.")
    st.divider()
    st.markdown("**حالة النظام**")
    st.caption(startup_status())

st.markdown('<div class="hero"><div class="eyebrow">UNIVERSITY AI ASSISTANT</div><h1>Student Guide <span style="color:#d6b56d">AI</span></h1><div>Your Smart Academic Assistant</div></div>', unsafe_allow_html=True)
st.markdown('<div class="welcome"><b>Welcome to Your Academic Assistant 👋</b><br><span class="rtl">أهلاً بيك في المساعد الذكي لدليل الطالب بجامعة بني سويف الأهلية.<br>الإجابات تعتمد على دليل الطالب المتاح، مع ذكر أرقام الصفحات.</span></div>', unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("اكتب سؤالك هنا... Ask your question")
if prompt:
    prompt = prompt.strip()
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history = []
        prior = st.session_state.messages[:-1]
        pending = None
        for item in prior:
            if item["role"] == "user":
                pending = item["content"]
            elif item["role"] == "assistant" and pending:
                history.append({"question": pending, "answer": item["content"]})
                pending = None
        with st.chat_message("assistant"):
            try:
                with st.spinner("جاري البحث في دليل الطالب وتحضير الإجابة... / Finding an answer..."):
                    answer, _, _ = answer_question(prompt, history[-MAX_HISTORY_TURNS:])
                st.markdown(answer)
            except Exception as exc:
                st.error(f"{GENERATION_ERROR}\n\n`{type(exc).__name__}: {exc}`")
                answer = f"{GENERATION_ERROR}\n\n`{type(exc).__name__}: {exc}`"
        st.session_state.messages.append({"role": "assistant", "content": answer})

st.markdown("<div style='text-align:center;color:#8a8f98;font-size:.75rem;padding:2rem 0'>Student Guide AI Assistant · Under the Supervision of Dr. Wafaa · © 2026</div>", unsafe_allow_html=True)
