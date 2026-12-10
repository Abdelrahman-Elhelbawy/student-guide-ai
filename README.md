# Student Guide AI

A Streamlit chat assistant for the Beni Suef National University student guide. The application uses the existing persisted ChromaDB collection (`student_guide`), BGE-M3 query embeddings, Qwen 3B generation, and Qwen 1.5B fallback.

## Project structure

```text
.
├── app.py
├── config.py
├── model_loader.py
├── rag_pipeline.py
├── requirements.txt
├── data/
│   ├── chroma_db/             # Existing persisted database; retain all files
│   └── دليل الطالب.pdf         # Knowledge source
└── .streamlit/
    └── secrets.toml.example
```

The app never rebuilds the collection or regenerates stored vectors. `chromadb==1.5.9` is pinned to match the database. BGE-M3 and generation models, plus the Chroma client/collection, are cached for the Streamlit process.

## Run locally

Python 3.10–3.12 is recommended. From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

If the Hugging Face repositories are private, provide a read token using either:

```bash
export HF_TOKEN="hf_..."      # Windows PowerShell: $env:HF_TOKEN="hf_..."
```

Or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set the token there. Do not commit the populated secrets file. Start the application with:

```bash
streamlit run app.py
```

Optional environment variables include `CHROMA_DB_PATH`, `CHROMA_COLLECTION`, `EMBEDDING_MODEL_ID`, `GENERATION_MODEL_ID`, `FALLBACK_MODEL_ID`, and `MAX_NEW_TOKENS`.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository, including the complete existing `data/chroma_db` directory and the PDF. Check that Git LFS objects are fully uploaded and resolve to real files in GitHub; database pointer files cannot be opened by Chroma.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from the repository, select the branch, and set the main file path to `app.py`.
3. In the app's **Settings → Secrets**, add:

   ```toml
   HF_TOKEN = "hf_your_read_token"
   ```

   Add this only if model access requires authentication. The token must be allowed to read the embedding, primary, and fallback model repositories. Keep it out of source control.
4. Deploy. Cloud installs dependencies from `requirements.txt` and starts `streamlit run app.py`.

## Hardware notes

The app detects CUDA and uses it when available; otherwise it loads models on CPU. Streamlit Community Cloud commonly has no GPU. BGE-M3 plus a 3B model can exceed the memory available on a small instance, and CPU inference can be slow. The 1.5B model is attempted if loading Qwen 3B fails, but it still requires substantial memory. If deployment runs out of memory, use a host with more RAM or a GPU; this project does not change the model architecture or quantize weights.

The app shows database status in the sidebar. Answers use the existing retrieval rules and report source page numbers. Arabic and English questions are supported, with right-aligned Arabic welcome text.
