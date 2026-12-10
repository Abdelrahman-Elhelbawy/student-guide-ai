"""HTTP clients for the hosted Qwen generation and BGE-M3 APIs."""
from typing import Any

import requests

from config import (
    API_CONNECT_TIMEOUT,
    API_READ_TIMEOUT,
    BGE_EMBEDDINGS_ENDPOINT,
    EMBEDDING_DIMENSION,
    QWEN_15B_ENDPOINT,
    QWEN_3B_ENDPOINT,
)


class ModelAPIError(RuntimeError):
    """A safe, user-displayable error returned by a model API call."""


def _post_json(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests.post(
            endpoint,
            json=payload,
            timeout=(API_CONNECT_TIMEOUT, API_READ_TIMEOUT),
        )
    except requests.Timeout as exc:
        raise ModelAPIError(
            "انتهت مهلة الاتصال بخدمة النماذج. قد تكون جلسة Colab متوقفة؛ حاول مرة أخرى لاحقًا."
        ) from exc
    except requests.ConnectionError as exc:
        raise ModelAPIError(
            "تعذر الاتصال بخدمة النماذج عبر ngrok. تحقق من أن جلسة Colab وواجهة API تعملان."
        ) from exc
    except requests.RequestException as exc:
        raise ModelAPIError("تعذر إرسال الطلب إلى خدمة النماذج.") from exc

    if not response.ok:
        raise ModelAPIError(
            f"خدمة النماذج أعادت خطأ HTTP {response.status_code}. حاول مرة أخرى لاحقًا."
        )
    try:
        body = response.json()
    except ValueError as exc:
        raise ModelAPIError("أعادت خدمة النماذج استجابة غير صالحة (ليست JSON).") from exc
    if not isinstance(body, dict):
        raise ModelAPIError("أعادت خدمة النماذج استجابة بصيغة غير متوقعة.")
    return body


def generate(prompt: str, model: str, max_new_tokens: int, temperature: float) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Generation prompt must not be empty.")
    if max_new_tokens < 1 or not 0 <= temperature <= 2:
        raise ValueError("Invalid generation parameters.")
    endpoint_by_model = {
        "qwen-1.5b": QWEN_15B_ENDPOINT,
        "qwen-3b": QWEN_3B_ENDPOINT,
    }
    endpoint = endpoint_by_model.get(model.strip().lower())
    if endpoint is None:
        raise ValueError("GENERATION_MODEL must be 'qwen-1.5b' or 'qwen-3b'.")

    body = _post_json(endpoint, {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
    })
    answer = body.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ModelAPIError("لم تُرجع خدمة التوليد إجابة نصية صالحة.")
    return answer.strip()


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Embedding input must contain non-empty strings.")
    body = _post_json(BGE_EMBEDDINGS_ENDPOINT, {"texts": texts})
    vectors = body.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise ModelAPIError("أعادت خدمة BGE-M3 عددًا غير متوقع من المتجهات.")
    validated: list[list[float]] = []
    for vector in vectors:
        if not isinstance(vector, list) or not vector:
            raise ModelAPIError("أعادت خدمة BGE-M3 متجهًا فارغًا أو غير صالح.")
        try:
            validated.append([float(value) for value in vector])
        except (TypeError, ValueError) as exc:
            raise ModelAPIError("أعادت خدمة BGE-M3 قيم embedding غير رقمية.") from exc
    dimensions = {len(vector) for vector in validated}
    if len(dimensions) != 1 or next(iter(dimensions)) != EMBEDDING_DIMENSION:
        raise ModelAPIError("أعادت خدمة BGE-M3 متجهات بأبعاد مختلفة.")
    return validated
