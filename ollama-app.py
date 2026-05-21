import math
from pathlib import Path

import ollama
import streamlit as st


DATASET_PATH = Path("23CS178_Tharun.pdf")
EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"
SUPPORTED_EXTENSIONS = {".txt", ".pdf"}
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def load_text_file(path):
    with path.open("r", encoding="utf-8") as file:
        return chunk_text(file.read())


def load_pdf_file(path):
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise ImportError(
            "PDF support requires pypdf. Install it with: pip install pypdf"
        ) from error

    reader = PdfReader(path)
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            for chunk in chunk_text(text):
                chunks.append(f"Page {page_number}: {chunk}")

    return chunks


def load_dataset_file(path):
    extension = path.suffix.lower()

    if extension == ".txt":
        return load_text_file(path)

    if extension == ".pdf":
        return load_pdf_file(path)

    return []


@st.cache_data(show_spinner=False)
def load_dataset(dataset_path):
    path = Path(dataset_path)

    if not path.exists():
        return []

    if path.is_file():
        return load_dataset_file(path)

    chunks = []
    for file_path in sorted(path.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            chunks.extend(load_dataset_file(file_path))

    return chunks


def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot_product / (norm_a * norm_b)


@st.cache_resource(show_spinner="Creating vector database with Ollama...")
def build_vector_database(dataset):
    vector_database = []

    for chunk in dataset:
        try:
            embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)["embeddings"][0]
            vector_database.append((chunk, embedding))
        except ollama.ResponseError as error:
            if "input length exceeds the context length" not in str(error):
                raise

            for smaller_chunk in chunk_text(chunk, chunk_size=600, overlap=75):
                embedding = ollama.embed(model=EMBEDDING_MODEL, input=smaller_chunk)["embeddings"][0]
                vector_database.append((smaller_chunk, embedding))

    return vector_database


def retrieve(query, vector_database, top_n):
    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)["embeddings"][0]
    similarities = []

    for chunk, embedding in vector_database:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))

    similarities.sort(key=lambda item: item[1], reverse=True)
    return similarities[:top_n]


def stream_answer(query, retrieved_knowledge):
    instruction_prompt = f"""You are a helpful chatbot.
Use only the following pieces of context to answer the question. Do not make up any new information:
{chr(10).join(f" - {chunk}" for chunk, _ in retrieved_knowledge)}
"""

    stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {"role": "system", "content": instruction_prompt},
            {"role": "user", "content": query},
        ],
        stream=True,
    )

    for chunk in stream:
        yield chunk["message"]["content"]


st.set_page_config(page_title="Ollama Dataset Chatbot", layout="centered")

st.title("Ollama Dataset Chatbot")
st.write("Ask a question and the app will answer using your text or PDF dataset.")

with st.sidebar:
    st.header("Dataset")
    dataset_path = st.text_input("Dataset path", value=str(DATASET_PATH))

try:
    dataset = load_dataset(dataset_path)
except Exception as error:
    st.error("Could not load the dataset.")
    st.exception(error)
    st.stop()

with st.sidebar:
    st.header("Settings")
    top_n = st.slider("Context chunks", min_value=1, max_value=8, value=3)
    st.caption(f"Loaded chunks: {len(dataset)}")
    st.caption(f"Embedding model: {EMBEDDING_MODEL}")
    st.caption(f"Chat model: {LANGUAGE_MODEL}")

if not dataset:
    st.error(f"No supported dataset content found in {dataset_path}.")
    st.stop()

query = st.text_input("Ask a question", placeholder="What is this document about?")
ask = st.button("Ask Ollama", type="primary", use_container_width=True)

if ask:
    if not query.strip():
        st.warning("Please enter a question first.")
        st.stop()

    try:
        vector_database = build_vector_database(tuple(dataset))
        retrieved_knowledge = retrieve(query.strip(), vector_database, top_n)
    except Exception as error:
        st.error("Could not connect to Ollama or build embeddings.")
        st.exception(error)
        st.stop()

    st.subheader("Answer")

    try:
        response = st.write_stream(stream_answer(query.strip(), retrieved_knowledge))
    except Exception as error:
        st.error("Ollama could not generate a response.")
        st.exception(error)
        st.stop()

    st.session_state["last_response"] = response

    with st.expander("Retrieved context", expanded=False):
        for chunk, similarity in retrieved_knowledge:
            st.markdown(f"- `{similarity:.2f}` {chunk}")
