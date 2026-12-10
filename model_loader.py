"""Cached, hardware-aware loading for the embedding and generation models."""
import os
import gc

import streamlit as st
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import EMBEDDING_MODEL_ID, GENERATION_MODEL_ID, FALLBACK_MODEL_ID


def _hf_token():
    token = os.getenv("HF_TOKEN")
    if token:
        return token
    try:
        return st.secrets.get("HF_TOKEN")
    except (FileNotFoundError, RuntimeError):
        return None


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner="Loading BGE-M3 embeddings...")
def get_embedding_model():
    device = _device()
    try:
        model = SentenceTransformer(
            EMBEDDING_MODEL_ID, device=device, token=_hf_token(), trust_remote_code=True
        )
    except Exception as exc:
        if not _hf_token() and ("gated" in str(exc).lower() or "401" in str(exc) or "403" in str(exc)):
            raise RuntimeError("This Hugging Face model is private. Add HF_TOKEN to Streamlit Secrets or the HF_TOKEN environment variable.") from exc
        raise
    model.eval()
    return model


def _load_causal_model(repo_id: str):
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(
        repo_id, token=_hf_token(), trust_remote_code=True
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"low_cpu_mem_usage": True, "token": _hf_token(), "trust_remote_code": True}
    if device == "cuda":
        kwargs["torch_dtype"] = torch.float16
    else:
        kwargs["torch_dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(repo_id, **kwargs)
    model.to(device)
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner="Loading Qwen language model...")
def get_generation_model():
    try:
        tokenizer, model = _load_causal_model(GENERATION_MODEL_ID)
        return tokenizer, model, GENERATION_MODEL_ID
    except Exception as primary_error:
        # Release any partially initialized primary model before trying fallback.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            tokenizer, model = _load_causal_model(FALLBACK_MODEL_ID)
            return tokenizer, model, FALLBACK_MODEL_ID
        except Exception as fallback_error:
            if not _hf_token() and any(code in str(primary_error) + str(fallback_error) for code in ("401", "403")):
                raise RuntimeError("A Hugging Face model is private. Add HF_TOKEN to Streamlit Secrets or the HF_TOKEN environment variable.") from fallback_error
            raise RuntimeError(
                f"Could not load the primary model ({primary_error}) or fallback ({fallback_error})."
            ) from fallback_error


def get_model_status():
    return {
        "embedding_model": EMBEDDING_MODEL_ID,
        "generation_model": GENERATION_MODEL_ID,
        "device": _device(),
    }
