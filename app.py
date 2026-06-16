import os
import io
from typing import List, Dict

import streamlit as st
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from pypdf import PdfReader
import textwrap

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

import logging

# ---------- Logging setup ----------
# Configure root logger only once
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

logger = logging.getLogger("rag_app")


def ui_log(message: str, level: str = "info"):
    """
    Log to terminal + append to Streamlit debug log (visible in UI).
    Does NOT log secrets (be careful what you pass).
    """
    if level.lower() == "debug":
        logger.debug(message)
    elif level.lower() == "warning":
        logger.warning(message)
    elif level.lower() == "error":
        logger.error(message)
    else:
        logger.info(message)

    if "debug_logs" in st.session_state:
        st.session_state["debug_logs"].append(message)


# ---------- Load environment variables ----------
load_dotenv()

DEFAULT_ES_INDEX = os.getenv("ES_INDEX", "indian_law")
LOCAL_LLM_MODEL_ID = "google/flan-t5-base"  # free, no token needed

# ---------- Streamlit page config ----------
st.set_page_config(
    page_title="Indian Legal Rights Assistant (RAG, Local LLM)",
    layout="wide"
)

# Ensure debug log container exists
if "debug_logs" not in st.session_state:
    st.session_state["debug_logs"] = []

st.title("Indian Legal Rights Assistant (RAG, Local LLM)")
st.caption(
    "Upload PDFs of Indian legal content, index them into Elasticsearch, and ask questions. "
    "This runs the language model locally (no paid API). "
    "This is NOT legal advice; always consult a qualified lawyer for specific cases."
)

# ---------- Sidebar: configuration ----------
with st.sidebar:
    st.markdown("## 📄 Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.success(f"{len(uploaded_files)} document(s) uploaded")

    st.divider()

    st.markdown("### ⚙️ Settings")
    st.markdown("### Elasticsearch")
    cloud_id = st.text_input(
        "Elastic Cloud ID",
        value=os.getenv("ELASTIC_CLOUD_ID", ""),
        type="password",
        help="From Elastic Cloud UI > Hosted deployment > Manage."
    )
    api_key = st.text_input(
        "Elastic API key",
        value=os.getenv("ELASTIC_API_KEY", ""),
        type="password",
        help="Create in Kibana > Stack Management > API keys."
    )
    es_index = st.text_input(
        "Elasticsearch index name",
        value=DEFAULT_ES_INDEX,
        help="All uploaded chunks will be stored here and never deleted by this app."
    )

    st.divider()

    st.markdown("### Settings")
    temperature = st.slider("LLM temperature", 0.0, 1.0, 0.2, 0.05)
    k_results = st.slider("Number of retrieved chunks", 1, 10, 5)

    # Optional: log level control
    log_level = st.selectbox(
        "Log level (console + debug panel)",
        options=["INFO", "DEBUG", "WARNING", "ERROR"],
        index=0,
    )
    logger.setLevel(getattr(logging, log_level))

    st.markdown("---")
    st.markdown(
        "**Index schema note:**\n"
        "- Field `embedding` must be `dense_vector` with `dims: 1024` (for BAAI/bge-m3).\n"
        "- This app will create the index with the correct mapping if it does not exist."
    )

# ---------- Cached resources ----------

@st.cache_resource(show_spinner="Connecting to Elasticsearch...")
def get_es_client(cloud_id: str, api_key: str) -> Elasticsearch:
    if not cloud_id or not api_key:
        raise ValueError("Elastic Cloud ID and API key are required.")
    ui_log("Connecting to Elasticsearch with provided Cloud ID and API key.")
    es = Elasticsearch(cloud_id=cloud_id, api_key=api_key)
    info = es.info()
    ui_log(f"Connected to Elasticsearch cluster: {info['cluster_name']} (version {info['version']['number']})")
    return es

@st.cache_resource(show_spinner="Loading embedding model (BAAI/bge-m3)...")
def get_embedding_model() -> SentenceTransformer:
    ui_log("Loading embedding model 'BAAI/bge-m3' (this may take a while on first run).")
    model = SentenceTransformer("BAAI/bge-m3")
    ui_log("Embedding model loaded.")
    return model

@st.cache_resource(show_spinner="Loading local LLM (TinyLlama)...")
# def get_local_llm_pipeline():
#     """
#     Load a small chat model locally using transformers.
#     This downloads TinyLlama the first time, then uses cache.
#     """
#     model_id = LOCAL_LLM_MODEL_ID
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     ui_log(f"Loading local LLM '{model_id}' on device: {device}")

#     tokenizer = AutoTokenizer.from_pretrained(model_id)
#     ui_log("Tokenizer loaded.")

#     model = AutoModelForCausalLM.from_pretrained(
#         model_id,
#         torch_dtype=torch.float16 if device == "cuda" else torch.float32,
#     )
#     model.to(device)
#     ui_log("LLM model loaded and moved to device.")

#     pipe = pipeline(
#         "text-generation",
#         model=model,
#         tokenizer=tokenizer,
#         device=0 if device == "cuda" else -1,
#     )
#     ui_log("Text-generation pipeline created.")
#     return pipe

@st.cache_resource(show_spinner="Loading local LLM (Flan-T5)...")
def get_local_llm():
    ui_log(f"Loading local LLM '{LOCAL_LLM_MODEL_ID}' on CPU")

    tokenizer = AutoTokenizer.from_pretrained(LOCAL_LLM_MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(LOCAL_LLM_MODEL_ID)

    model.eval()
    torch.set_grad_enabled(False)

    ui_log("Local LLM loaded successfully.")
    return tokenizer, model

# ---------- ES index management ----------

def ensure_index(es: Elasticsearch, index_name: str):
    if es.indices.exists(index=index_name):
        ui_log(f"Index '{index_name}' already exists.")
        return
    ui_log(f"Creating index '{index_name}' with dense_vector mapping.")
    body = {
        "mappings": {
            "properties": {
                "text": {"type": "text"},
                "source": {"type": "keyword"},
                "section": {"type": "keyword"},
                "embedding": {
                    "type": "dense_vector",
                    "dims": 1024,
                    "index": True,
                    "similarity": "cosine"
                }
            }
        }
    }
    es.indices.create(index=index_name, body=body)
    ui_log(f"Index '{index_name}' created.")

# ---------- Embeddings ----------

def embed_text(model: SentenceTransformer, text: str) -> List[float]:
    ui_log(f"Embedding text of length {len(text)} characters.")
    vec = model.encode(text, normalize_embeddings=True)
    ui_log(f"Generated embedding of dimension {len(vec)}.")
    return vec.tolist()

# ---------- PDF processing ----------

def extract_text_from_pdf(uploaded_file) -> str:
    """Extract text from a Streamlit UploadedFile (PDF)."""
    ui_log(f"Extracting text from uploaded PDF: {uploaded_file.name}")
    try:
        pdf_reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    except Exception as e:
        ui_log(f"Failed to read PDF {uploaded_file.name}: {e}", level="error")
        raise RuntimeError(f"Failed to read PDF {uploaded_file.name}: {e}")

    pages_text = []
    for i, page in enumerate(pdf_reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            ui_log(f"Error extracting text from page {i} of {uploaded_file.name}: {e}", level="warning")
            text = ""
        if text.strip():
            pages_text.append(f"[Page {i}]\n{text}")

    full_text = "\n\n".join(pages_text)
    ui_log(f"Extracted text length from {uploaded_file.name}: {len(full_text)} characters across {len(pages_text)} pages with content.")
    return full_text

def chunk_text(text: str, max_chars: int = 600, overlap: int = 100) -> List[str]:
    """Simple paragraph-based chunking with optional character overlap."""
    ui_log(f"Chunking text of length {len(text)} with max_chars={max_chars}, overlap={overlap}.")
    text = text.replace("\r", " ")
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    ui_log(f"Identified {len(paragraphs)} non-empty paragraphs.")
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = (current + " " + para).strip()
        else:
            if current:
                chunks.append(current)
            if len(para) > max_chars:
                for wrap in textwrap.wrap(para, max_chars):
                    chunks.append(wrap)
                current = ""
            else:
                current = para

    if current:
        chunks.append(current)

    if overlap > 0 and len(chunks) > 1:
        overlapped = []
        for i, ch in enumerate(chunks):
            if i == 0:
                overlapped.append(ch)
            else:
                prev = chunks[i - 1]
                tail = prev[-overlap:]
                overlapped.append((tail + " " + ch).strip())
        chunks = overlapped

    ui_log(f"Created {len(chunks)} chunks from text.")
    return chunks

def index_pdf(
    es: Elasticsearch,
    embed_model: SentenceTransformer,
    index_name: str,
    uploaded_file
) -> int:
    """Extract, chunk, embed and index a single PDF. Returns number of chunks indexed."""
    ui_log(f"Indexing PDF '{uploaded_file.name}' into index '{index_name}'.")
    raw_text = extract_text_from_pdf(uploaded_file)
    if not raw_text.strip():
        ui_log(f"No text found in PDF {uploaded_file.name}; skipping.", level="warning")
        return 0

    chunks = chunk_text(raw_text)
    if not chunks:
        ui_log(f"No chunks produced from PDF {uploaded_file.name}; skipping.", level="warning")
        return 0

    actions = []
    for idx, chunk in enumerate(chunks, start=1):
        vec = embed_text(embed_model, chunk)
        doc = {
            "text": chunk,
            "source": uploaded_file.name,
            "section": f"chunk-{idx}",
            "embedding": vec
        }
        actions.append({"index": {"_index": index_name}})
        actions.append(doc)

    ui_log(f"Bulk indexing {len(chunks)} chunks from '{uploaded_file.name}'.")
    resp = es.bulk(body=actions, refresh="wait_for")
    if resp.get("errors"):
        ui_log(f"Errors occurred during bulk indexing of '{uploaded_file.name}': {resp}", level="error")
    else:
        ui_log(f"Successfully indexed {len(chunks)} chunks from '{uploaded_file.name}'.")
    return len(chunks)

# ---------- Retrieval & RAG ----------

def retrieve_docs(
    es: Elasticsearch,
    embed_model: SentenceTransformer,
    index_name: str,
    question: str,
    k: int = 5
) -> List[Dict]:
    ui_log(f"Retrieving documents for question: {question!r} (k={k}).")
    query_vec = embed_text(embed_model, question)

    resp = es.search(
        index=index_name,
        knn={
            "field": "embedding",
            "query_vector": query_vec,
            "k": k,
            "num_candidates": max(k * 5, 50),
        },
        _source=["text", "source", "section"]
    )

    hits = resp.get("hits", {}).get("hits", [])
    ui_log(f"Elasticsearch returned {len(hits)} hits for the query.")
    return [h["_source"] for h in hits]

def build_rag_prompt(question: str, docs: List[Dict]) -> str:
    context_blocks = []

    for d in docs:
        context_blocks.append(d.get("text", ""))

    context = "\n\n".join(context_blocks)

    prompt = f"""
You are a legal information assistant.

TASK:
Summarize or answer the user's question using ONLY the information in the CONTEXT section.
Do NOT repeat instructions.
Do NOT include warnings or disclaimers unless explicitly asked.
If the answer is not present in the context, say: "I don't know based on the provided documents."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
    return prompt.strip()


# def call_local_llm(
#     llm_pipe,
#     question: str,
#     docs: List[Dict],
#     temperature: float = 0.2,
#     max_tokens: int = 256
# ) -> str:
#     """
#     Call the local TinyLlama model via transformers.pipeline.
#     """
#     ui_log("Preparing to call local LLM with retrieved context.")
#     prompt = build_rag_prompt(question, docs)

#     ui_log(
#         f"Calling local LLM. Prompt length: {len(prompt)} characters, "
#         f"max_new_tokens={max_tokens}, temperature={temperature}."
#     )
#     outputs = llm_pipe(
#         prompt,
#         max_new_tokens=max_tokens,
#         temperature=temperature,
#         do_sample=True,
#         top_p=0.9,
#         repetition_penalty=1.1,
#     )

#     text = outputs[0]["generated_text"]
#     if text.startswith(prompt):
#         text = text[len(prompt):]
#     ui_log(f"Local LLM generation complete. Answer length: {len(text)} characters.")
#     return text.strip()

def call_local_llm(
    tokenizer,
    model,
    question: str,
    docs: List[Dict],
    max_tokens: int = 256
) -> str:
    ui_log("Preparing prompt for local LLM.")
    prompt = build_rag_prompt(question, docs)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        min_new_tokens=50,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    ui_log("Local LLM generation complete.")
    bad_phrases = [
    "always treat your answer",
    "use only the provided documents",
    "this is not legal advice",
    "based only on these documents"
    ]

    cleaned = answer
    for phrase in bad_phrases:
        cleaned = cleaned.replace(phrase, "")

    return cleaned.strip()



def answer_question(
    es: Elasticsearch,
    embed_model: SentenceTransformer,
    tokenizer,
    model,
    index_name: str,
    question: str,
    k: int,
    temperature: float
):
    ui_log(f"Answering question: {question!r}")
    docs = retrieve_docs(es, embed_model, index_name, question, k=k)
    if not docs:
        ui_log("No relevant documents retrieved; returning fallback message.", level="warning")
        return (
            "I could not find any relevant legal documents in the database for this question. "
            "Please upload PDFs and try again.",
            []
        )

    # answer = call_local_llm(
    #     llm_pipe,
    #     question,
    #     docs,
    #     temperature=temperature,
    #     max_tokens=256
    # )
    answer = call_local_llm(
    tokenizer,
    model,
    question,
    docs,
    max_tokens=256
)

    ui_log("Answer generated successfully.")
    return answer, docs

# ---------- UI: PDF upload & indexing ----------

st.markdown("### 1. Upload PDFs to build your knowledge base")

if st.button("Index uploaded PDFs into Elasticsearch"):
    ui_log("User clicked 'Index uploaded PDFs into Elasticsearch'.")
    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
        ui_log("No PDFs uploaded; index step aborted.", level="warning")
    elif not cloud_id or not api_key:
        st.error("Please provide Elastic Cloud ID and API key in the sidebar.")
        ui_log("Missing Elastic Cloud ID or API key.", level="error")
    else:
        try:
            es_client = get_es_client(cloud_id, api_key)
        except Exception as e:
            st.error(f"Failed to connect to Elasticsearch: {e}")
            ui_log(f"Failed to connect to Elasticsearch: {e}", level="error")
            st.stop()

        try:
            embed_model = get_embedding_model()
        except Exception as e:
            st.error(f"Failed to load embedding model: {e}")
            ui_log(f"Failed to load embedding model: {e}", level="error")
            st.stop()

        with st.spinner("Creating index (if needed) and indexing PDFs..."):
            try:
                ensure_index(es_client, es_index)
                total_chunks = 0
                for f in uploaded_files:
                    try:
                        n_chunks = index_pdf(es_client, embed_model, es_index, f)
                        total_chunks += n_chunks
                    except Exception as e:
                        st.error(f"Error indexing {f.name}: {e}")
                        ui_log(f"Error indexing {f.name}: {e}", level="error")
                st.success(
                    f"Indexed {len(uploaded_files)} PDF(s), {total_chunks} text chunk(s) "
                    f"into index '{es_index}'. Data is stored permanently unless you "
                    f"manually delete it from Elasticsearch."
                )
                ui_log(
                    f"Indexing complete. {len(uploaded_files)} PDFs, {total_chunks} chunks "
                    f"stored in index '{es_index}'."
                )
            except Exception as e:
                st.error(f"Error during indexing: {e}")
                ui_log(f"Unexpected error during indexing: {e}", level="error")

st.markdown("---")

# ---------- UI: Question answering ----------

st.markdown("### 2. Ask questions about your uploaded legal documents")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_area(
    "Your question",
    height=120,
    placeholder="Example: What rights do I have if I am arrested by the police in India?"
)

if st.button("Get answer", type="primary"):
    ui_log(f"User clicked 'Get answer' with question: {question!r}")
    if not question.strip():
        st.warning("Please enter a question.")
        ui_log("Empty question submitted; aborting.", level="warning")
    elif not cloud_id or not api_key:
        st.error("Please provide Elastic Cloud ID and API key in the sidebar.")
        ui_log("Missing Elastic Cloud ID or API key when answering question.", level="error")
    else:
        try:
            es_client = get_es_client(cloud_id, api_key)
        except Exception as e:
            st.error(f"Failed to connect to Elasticsearch: {e}")
            ui_log(f"Failed to connect to Elasticsearch: {e}", level="error")
            st.stop()

        try:
            embed_model = get_embedding_model()
        except Exception as e:
            st.error(f"Failed to load embedding model: {e}")
            ui_log(f"Failed to load embedding model: {e}", level="error")
            st.stop()

        try:
            tokenizer, model = get_local_llm()
        except Exception as e:
            st.error(f"Failed to load local LLM: {e}")
            ui_log(f"Failed to load local LLM: {e}", level="error")
            st.stop()

        with st.spinner("Retrieving documents and generating answer..."):
            try:
                # answer, docs = answer_question(
                #     es_client,
                #     embed_model,
                #     llm_pipe,
                #     es_index,
                #     question,
                #     k=k_results,
                #     temperature=temperature
                # )
                answer, docs = answer_question(
                    es_client,
                    embed_model,
                    tokenizer,
                    model,
                    es_index,
                    question,
                    k=k_results,
                    temperature=temperature
                )

            except Exception as e:
                st.error(f"Error during retrieval or generation: {e}")
                ui_log(f"Error during retrieval or generation: {e}", level="error")
                st.stop()

        st.subheader("Answer")
        st.write(answer)
        st.info(
            "This answer is generated by a local AI model based on your uploaded documents. "
            "It is general information only and not legal advice."
        )

        if docs:
            st.subheader("Sources used")
            for i, d in enumerate(docs, start=1):
                with st.expander(f"[{i}] {d.get('source','Unknown')} - {d.get('section','')}"):
                    st.write(d.get("text", ""))

        st.session_state.history.append(
            {"question": question, "answer": answer, "docs": docs}
        )

# ---------- Conversation history ----------
if st.session_state.history:
    st.markdown("---")
    st.subheader("Previous questions (this session)")
    for i, item in enumerate(reversed(st.session_state.history), start=1):
        with st.expander(f"Q{i}: {item['question'][:80]}{'...' if len(item['question']) > 80 else ''}"):
            st.markdown("**Question:**")
            st.write(item["question"])
            st.markdown("**Answer:**")
            st.write(item["answer"])
            if item["docs"]:
                st.markdown("**Sources:**")
                for j, d in enumerate(item["docs"], start=1):
                    st.markdown(f"- [{j}] {d.get('source','Unknown')} {d.get('section','')}")

# ---------- Debug log panel ----------
st.markdown("---")
with st.expander("Debug log (this session)"):
    st.write(f"Log level: {log_level}")
    for line in st.session_state["debug_logs"]:
        st.text(line)
