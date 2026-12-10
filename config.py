"""Project configuration for Student Guide AI."""
import os
from pathlib import Path


def _setting(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is not None:
        return value
    try:
        import streamlit as st
        return str(st.secrets.get(name, default))
    except (ImportError, FileNotFoundError, RuntimeError):
        return default


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(os.getenv("CHROMA_DB_PATH", str(DATA_DIR / "chroma_db")))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "student_guide")

API_BASE_URL = _setting(
    "API_BASE_URL", "https://crawlers-childlike-affecting.ngrok-free.dev"
).rstrip("/")
QWEN_15B_ENDPOINT = f"{API_BASE_URL}/qwen-1.5b/generate"
QWEN_3B_ENDPOINT = f"{API_BASE_URL}/qwen-3b/generate"
BGE_EMBEDDINGS_ENDPOINT = f"{API_BASE_URL}/bge-m3/embeddings"
API_CONNECT_TIMEOUT = float(_setting("API_CONNECT_TIMEOUT", "10"))
API_READ_TIMEOUT = float(_setting("API_READ_TIMEOUT", "120"))
EMBEDDING_DIMENSION = int(_setting("EMBEDDING_DIMENSION", "1024"))
GENERATION_MODEL = _setting("GENERATION_MODEL", "qwen-3b").strip().lower()

TOP_K = 3
MAX_DISTANCE = 0.5
MAX_NEW_TOKENS = int(_setting("MAX_NEW_TOKENS", "320"))
GENERATION_TEMPERATURE = float(_setting("GENERATION_TEMPERATURE", "0.2"))
MAX_HISTORY_TURNS = 5

APP_TITLE = "Student Guide AI Assistant"
NOT_FOUND_ANSWER = "المعلومة دي مش موجودة في دليل الطالب المتاح."
GENERATION_ERROR = "حدث خطأ أثناء معالجة السؤال. حاول مرة أخرى."

SYSTEM_INSTRUCTIONS = """
أنت مساعد متخصص في دليل الطالب بجامعة بني سويف الأهلية.

التعليمات الأساسية:
- أجب اعتمادًا على السياق المسترجع فقط.
- استخدم تاريخ المحادثة لفهم الأسئلة المرتبطة بالمحادثة الحالية.
- لا تستخدم أي معلومات من خارج السياق.
- أجب بنفس لغة السؤال.
- إذا لم تجد الإجابة في السياق، قل حرفيًا:
المعلومة دي مش موجودة في دليل الطالب المتاح.

دقة الإجابة واكتمالها:
- اقرأ جميع أجزاء السياق قبل كتابة الإجابة.
- اجمع المعلومات المتعلقة بالسؤال من جميع المقاطع المسترجعة.
- إذا كانت الإجابة موزعة على أكثر من مقطع، ادمج المقاطع في إجابة واحدة متكاملة.
- لا تضف معلومات غير موجودة في السياق.
- لا تخلط بين رؤية ورسالة وأهداف الكلية ورؤية ورسالة وأهداف البرامج الأكاديمية.
- إذا كان السؤال عن الكلية، لا تستخدم معلومات تخص برنامجًا أكاديميًا إلا إذا كان السؤال يطلب ذلك.
- اذكر أرقام الصفحات التي تدعم الإجابة.
- لا تكرر الإجابة أو تكتب معلومات غير مرتبطة بالسؤال.
"""
