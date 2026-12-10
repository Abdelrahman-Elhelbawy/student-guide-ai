"""Compatibility status helpers; model weights are hosted behind HTTP APIs."""
from config import GENERATION_MODEL


def get_model_status():
    return {
        "embedding_model": "BGE-M3 API",
        "generation_model": GENERATION_MODEL,
        "device": "remote API",
    }
