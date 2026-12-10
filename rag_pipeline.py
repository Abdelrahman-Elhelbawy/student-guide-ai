"""ChromaDB retrieval and API-backed grounded answer generation."""
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import streamlit as st

from config import (
    DB_PATH,
    COLLECTION_NAME,
    TOP_K,
    MAX_DISTANCE,
    MAX_NEW_TOKENS,
    GENERATION_TEMPERATURE,
    GENERATION_MODEL,
    EMBEDDING_DIMENSION,
    NOT_FOUND_ANSWER,
    SYSTEM_INSTRUCTIONS,
)
from api_client import embed_texts, generate


SIMPLE_QUESTION_KEYWORDS = (
    "كم", "كام", "متى", "امتى", "أين", "فين", "ما هو", "ما هي",
    "هل يوجد", "هل يمكن", "الحد الأدنى", "الحد الأقصى",
    "عدد الساعات", "كم ساعة", "كم سنة", "ما النسبة",
    "how many", "how much", "when", "where", "what is",
    "credit hours", "number of hours",
)
COMPLEX_QUESTION_KEYWORDS = (
    "اشرح", "وضح", "بالتفصيل", "كيف", "كيفية", "الشروط",
    "المتطلبات", "قارن", "الفرق بين", "رؤية", "رسالة",
    "أهداف", "الخطة الدراسية", "نظام الدراسة", "شروط التخرج",
    "مشروع التخرج", "التدريب الميداني", "explain", "compare",
    "requirements", "difference",
)
COLLEGE_KEYWORDS = ("الكلية", "كلية")
PROGRAM_KEYWORDS = ("رسالة البرنامج", "رؤية البرنامج", "البرنامج")

@st.cache_resource
def load_collection():
    db_file = Path(DB_PATH) / "chroma.sqlite3"
    if not db_file.exists():
        raise FileNotFoundError(
            f"لم يتم العثور على قاعدة البيانات: {db_file}. "
            "تأكد من وجود data/chroma_db/chroma.sqlite3 داخل Space."
        )

    _db_client = chromadb.PersistentClient(path=str(DB_PATH))
    _collection = _db_client.get_collection(name=COLLECTION_NAME)
    dimension = getattr(_collection, "dimension", None)
    if dimension is not None and dimension != EMBEDDING_DIMENSION:
        raise ValueError(
            f"ChromaDB dimension is {dimension}, but configured BGE-M3 dimension is "
            f"{EMBEDDING_DIMENSION}. The stored collection was left unchanged."
        )
    count = _collection.count()
    if count == 0:
        raise ValueError(f"ChromaDB collection '{COLLECTION_NAME}' is empty.")
    print(f"ChromaDB ready: {COLLECTION_NAME} ({count} chunks)", flush=True)
    return _collection


def determine_top_k(question: str) -> int:
    q = question.strip().lower()
    if any(word in q for word in COMPLEX_QUESTION_KEYWORDS):
        return 3
    if any(word in q for word in SIMPLE_QUESTION_KEYWORDS):
        return 1
    return TOP_K


@st.cache_data(show_spinner=False, max_entries=256)
def create_query_embedding(question: str) -> list[float]:
    # The same BGE-M3 API is used for the collection's document vectors.
    # Preserve the prior normalize_embeddings=True query behavior locally.
    vector = np.asarray(embed_texts([question])[0], dtype=np.float32)
    if vector.ndim != 1 or vector.size != EMBEDDING_DIMENSION or not np.isfinite(vector).all():
        raise RuntimeError("تعذر إنشاء embedding صالح للسؤال.")
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise RuntimeError("أعادت خدمة BGE-M3 embedding صفريًا غير صالح.")
    vector /= norm
    return vector.tolist()


def filter_college_context(question: str, contexts: list[dict[str, Any]]):
    if not any(word in question for word in COLLEGE_KEYWORDS):
        return contexts
    return [
        item for item in contexts
        if not any(keyword in item["text"] for keyword in PROGRAM_KEYWORDS)
    ]


def retrieve_context(question: str) -> list[dict[str, Any]]:
    collection = load_collection()
    count = collection.count()
    if count == 0:
        return []

    query_embedding = create_query_embedding(question)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(determine_top_k(question), count),
        include=["documents", "metadatas", "distances"],
    )

    documents = (results.get("documents") or [[]])[0] or []
    metadatas = (results.get("metadatas") or [[]])[0] or []
    distances = (results.get("distances") or [[]])[0] or []

    contexts = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        if not document or not document.strip():
            continue
        distance = float(distance)
        if distance <= MAX_DISTANCE:
            metadata = metadata or {}
            contexts.append({
                "text": document,
                "page": metadata.get("page", "غير محددة"),
                "distance": distance,
            })

    return filter_college_context(question, contexts)


def _format_history(history: list[dict[str, str]]) -> str:
    return "\n".join(
        f"User: {turn['question']}\nAssistant: {turn['answer']}"
        for turn in (history or [])[-5:]
    )


def _build_prompt(question: str, search_question: str,
                   contexts: list[dict[str, Any]],
                  history: list[dict[str, str]]) -> str:
    context_text = "\n\n".join(
        f"[Page {item['page']}]\n{item['text']}" for item in contexts
    )
    user_prompt = (
        f"Conversation History:\n{_format_history(history) or 'لا توجد محادثة سابقة.'}\n\n"
        f"Search Question:\n{search_question}\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Current Question:\n{question}\n\n"
        "أجب اعتمادًا على السياق المسترجع فقط."
    )
    return (
        f"<|im_start|>system\n{SYSTEM_INSTRUCTIONS}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def generate_answer(question: str, search_question: str,
                    contexts: list[dict[str, Any]],
                    history: list[dict[str, str]]) -> str:
    prompt = _build_prompt(question, search_question, contexts, history)
    return generate(
        prompt=prompt,
        model=GENERATION_MODEL,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=GENERATION_TEMPERATURE,
    )


def answer_question(question: str, history: list[dict[str, str]]):
    # Keep the retrieval query simple and grounded. Recent turns are supplied to
    # the answer model to resolve follow-up references without an extra GPU call.
    search_question = question
    contexts = retrieve_context(search_question)

    if not contexts:
        return NOT_FOUND_ANSWER, [], search_question

    answer = generate_answer(
        question=question,
        search_question=search_question,
        contexts=contexts,
        history=history,
    )
    pages = sorted(
        {str(item["page"]) for item in contexts if item.get("page") is not None},
        key=lambda value: int(value) if value.isdigit() else value,
    )
    if pages:
        answer += "\n\n**المصادر:** الصفحات " + "، ".join(pages)
    return answer, contexts, search_question


def startup_status() -> str:
    try:
        collection = load_collection()
        from model_loader import get_model_status
        status = get_model_status()
        return (
            f"ChromaDB: ready ({collection.count()} chunks)\n\n"
            f"Embedding: {status['embedding_model']}\n\n"
            f"Generation: {status['generation_model']}\n"
            f"Inference: {status['device']}"
        )
    except Exception as exc:
        return f"Database status: ERROR — {type(exc).__name__}: {exc}"
