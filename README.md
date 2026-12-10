# Student Guide AI

A Streamlit chat assistant for the Beni Suef National University student guide. It keeps the persisted `student_guide` ChromaDB collection and uses hosted Qwen and BGE-M3 APIs for inference.

## Project structure

```text
.
├── api_client.py              # HTTP clients for Qwen and BGE-M3
├── app.py
├── config.py
├── model_loader.py             # API status compatibility helper; loads no weights
├── rag_pipeline.py
├── requirements.txt
└── data/
    ├── chroma_db/              # Existing persisted database; retain all files
    └── دليل الطالب.pdf
```

The existing ChromaDB collection is 1,024-dimensional and uses cosine distance. Its configuration and the previous application code identify its vectors as BGE-M3 embeddings. This app does not modify or re-embed the collection. Query embeddings are requested from BGE-M3 and L2-normalized as before. The document indexing script is not part of this repository, so its preprocessing cannot be independently confirmed here; the external embeddings service must use the same BGE-M3 model and document preprocessing used to create the stored vectors.

## API configuration

Defaults are configured in `config.py`:

```python
API_BASE_URL = "https://crawlers-childlike-affecting.ngrok-free.dev"
QWEN_15B_ENDPOINT = f"{API_BASE_URL}/qwen-1.5b/generate"
QWEN_3B_ENDPOINT = f"{API_BASE_URL}/qwen-3b/generate"
BGE_EMBEDDINGS_ENDPOINT = f"{API_BASE_URL}/bge-m3/embeddings"
```

`API_BASE_URL` may be overridden with an environment variable. Optional settings are `GENERATION_MODEL` (`qwen-3b` by default, or `qwen-1.5b`), `EMBEDDING_DIMENSION` (defaults to `1024`), `MAX_NEW_TOKENS`, `GENERATION_TEMPERATURE`, `API_CONNECT_TIMEOUT`, and `API_READ_TIMEOUT`. No API credentials are hardcoded. If the hosted API requires authentication later, add a secret-backed header in `api_client.py` and keep the key in Streamlit Secrets.

## Run locally

Python 3.10–3.12 is recommended:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

No Hugging Face token or local model weights are needed. Ensure the Colab API is running and the ngrok URL points to the active session.

## Deploy to Streamlit Community Cloud

1. Push the project to GitHub, including the complete `data/chroma_db` directory and PDF. If Git LFS is used, confirm its objects are uploaded and resolve to real files.
2. Create the Streamlit Community Cloud app from the repository, choose the branch, and set the main file to `app.py`.
3. Under **Settings → Secrets**, add optional overrides only when needed:

   ```toml
   API_BASE_URL = "https://crawlers-childlike-affecting.ngrok-free.dev"
   GENERATION_MODEL = "qwen-3b"
   ```

   Environment variables also work for these settings. The base URL above is the default, so no configuration is required unless it changes. Do not put API keys in source control.

4. Deploy. Streamlit installs the small runtime dependency set from `requirements.txt`; Qwen and BGE-M3 weights remain on the remote Colab service.

The Colab runtime and ngrok tunnel must stay available. When they stop, the app reports a clear connection or timeout error. Generation calls are not automatically retried.

## RAG flow

For each question, the app requests a BGE-M3 embedding for the raw query, checks it is finite and 1,024-dimensional, L2-normalizes it, and searches the existing cosine-distance collection. The current top-K, filtering, context, page citations, prompt instructions, and recent conversation history remain in place. It sends the assembled Qwen chat prompt to the configured Qwen endpoint and displays the returned `answer`.
