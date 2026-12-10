"""Project configuration for Student Guide AI."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(os.getenv("CHROMA_DB_PATH", str(DATA_DIR / "chroma_db")))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "student_guide")

# These defaults match the Hugging Face model repositories previously uploaded.
EMBEDDING_MODEL_ID = os.getenv("EMBEDDING_MODEL_ID", "abdelrahman294/BGE-M3")
GENERATION_MODEL_ID = os.getenv("GENERATION_MODEL_ID", "abdelrahman294/Qwen-3B")
FALLBACK_MODEL_ID = os.getenv("FALLBACK_MODEL_ID", "abdelrahman294/Qwen1.5B")

TOP_K = 3
MAX_DISTANCE = 0.5
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "320"))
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
