# Indian Legal Rights RAG Assistant

A Streamlit RAG app for uploading Indian legal PDFs, indexing chunks into Elasticsearch, and asking questions against the indexed documents with local Hugging Face models.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and fill in your credentials:

```powershell
Copy-Item .env.example .env
```

4. Run the app:

```powershell
streamlit run app.py
```

## Environment Variables

- `ELASTIC_CLOUD_ID`: Elastic Cloud deployment ID.
- `ELASTIC_API_KEY`: Elasticsearch API key.
- `ES_INDEX`: Elasticsearch index name. Defaults to `indian_law`.
- `HF_TOKEN`: Optional Hugging Face token for `test_hf.py`.

## Notes

- `.env`, the local virtual environment, chat history, Python caches, and large local PDFs are ignored by Git.
- The generated answers are informational only and are not legal advice.
