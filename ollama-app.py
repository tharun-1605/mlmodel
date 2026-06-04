import math
import pickle
import sys
from hashlib import sha256
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ORIGINAL_SYS_PATH = sys.path[:]
sys.path = [
    item for item in sys.path
    if item not in ("", ".", str(APP_DIR))
]

import ollama
import streamlit as st

sys.path = ORIGINAL_SYS_PATH


DEFAULT_DATASET_PATHS = (
    Path("supreme_court_judgments"),
    Path("250882_english_01042024_0.pdf"),
    Path("250883_english_01042024.pdf"),
    Path("250884_2_english_01042024.pdf"),
)
DATASET_PATH = "\n".join(str(path) for path in DEFAULT_DATASET_PATHS)
EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".csv", ".json", ".jsonl", ".xlsx", ".xls"}
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
VECTOR_CACHE_PATH = Path(".ollama_vector_cache.pkl")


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
    local_threading = sys.modules.get("threading")
    if local_threading and Path(getattr(local_threading, "__file__", "")) == APP_DIR / "threading.py":
        del sys.modules["threading"]

    original_sys_path = sys.path[:]
    try:
        sys.path = [
            item for item in sys.path
            if item not in ("", ".", str(APP_DIR))
        ]
        try:
            from pypdf import PdfReader
        except ImportError:
            from PyPDF2 import PdfReader
    except ImportError as error:
        raise ImportError(
            "PDF support requires pypdf or PyPDF2. Install it with: pip install pypdf"
        ) from error
    finally:
        sys.path = original_sys_path

    reader = PdfReader(path)
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            for chunk in chunk_text(text):
                chunks.append(f"{path.name} page {page_number}: {chunk}")

    return chunks


def flatten_record(record, prefix=""):
    values = []

    if isinstance(record, dict):
        for key, value in record.items():
            label = f"{prefix}{key}".strip()
            values.extend(flatten_record(value, prefix=f"{label}: "))
    elif isinstance(record, list):
        for index, value in enumerate(record, start=1):
            values.extend(flatten_record(value, prefix=f"{prefix}{index}: "))
    elif record is not None:
        value = str(record).strip()
        if value:
            values.append(f"{prefix}{value}" if prefix else value)

    return values


def load_tabular_file(path):
    try:
        import pandas as pd
    except ImportError as error:
        raise ImportError(
            "CSV/Excel support requires pandas. Install it with: pip install pandas"
        ) from error

    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        frame = pd.read_excel(path)

    chunks = []
    for row_number, row in frame.fillna("").iterrows():
        row_text = " | ".join(
            f"{column}: {value}"
            for column, value in row.items()
            if str(value).strip()
        )
        if row_text:
            chunks.append(f"{path.name} row {row_number + 1}: {row_text}")

    return chunks


def load_json_file(path):
    import json

    chunks = []

    with path.open("r", encoding="utf-8") as file:
        if path.suffix.lower() == ".jsonl":
            for line_number, line in enumerate(file, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                text = " | ".join(flatten_record(record))
                if text:
                    chunks.append(f"{path.name} line {line_number}: {text}")
            return chunks

        data = json.load(file)

    records = data if isinstance(data, list) else [data]
    for index, record in enumerate(records, start=1):
        text = " | ".join(flatten_record(record))
        if text:
            chunks.append(f"{path.name} item {index}: {text}")

    return chunks


def load_dataset_file(path):
    extension = path.suffix.lower()

    if extension == ".txt":
        return load_text_file(path)

    if extension == ".pdf":
        return load_pdf_file(path)

    if extension in {".csv", ".xlsx", ".xls"}:
        return load_tabular_file(path)

    if extension in {".json", ".jsonl"}:
        return load_json_file(path)

    return []


@st.cache_data(show_spinner=False)
def load_dataset(dataset_path, max_files=None):
    dataset_paths = parse_dataset_paths(dataset_path)

    if not dataset_paths:
        return []

    chunks = []
    scanned_files = 0

    for path in dataset_paths:
        if max_files is not None and scanned_files >= max_files:
            break

        if not path.exists():
            continue

        if path.is_file():
            file_chunks = load_dataset_file(path)
            if file_chunks:
                chunks.extend(file_chunks)
                scanned_files += 1
            continue

        file_paths = [
            file_path
            for file_path in sorted(path.rglob("*"))
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        for file_path in file_paths:
            if max_files is not None and scanned_files >= max_files:
                break
            file_chunks = load_dataset_file(file_path)
            if file_chunks:
                chunks.extend(file_chunks)
                scanned_files += 1

    return chunks


def parse_dataset_paths(dataset_path):
    if isinstance(dataset_path, (str, Path)):
        raw_paths = str(dataset_path).replace(",", "\n").splitlines()
    else:
        raw_paths = dataset_path

    paths = []
    seen = set()

    for raw_path in raw_paths:
        path_text = str(raw_path).strip()
        if not path_text:
            continue

        path = Path(path_text)
        key = str(path)
        if key not in seen:
            paths.append(path)
            seen.add(key)

    return paths


def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot_product / (norm_a * norm_b)


def get_embedding_cache_key(chunk):
    return sha256(f"{EMBEDDING_MODEL}\0{chunk}".encode("utf-8")).hexdigest()


def load_embedding_cache():
    if not VECTOR_CACHE_PATH.exists():
        return {}

    try:
        with VECTOR_CACHE_PATH.open("rb") as file:
            cache = pickle.load(file)
    except (OSError, pickle.PickleError, EOFError):
        return {}

    if isinstance(cache, dict):
        return cache

    return {}


def save_embedding_cache(cache):
    with VECTOR_CACHE_PATH.open("wb") as file:
        pickle.dump(cache, file)


def build_vector_database(dataset):
    selected_chunks = list(dataset)
    vector_database = []
    embedding_cache = load_embedding_cache()
    missing_chunks = [
        chunk
        for chunk in selected_chunks
        if get_embedding_cache_key(chunk) not in embedding_cache
    ]

    status = st.empty()
    progress = st.progress(0) if missing_chunks else None

    for index, chunk in enumerate(missing_chunks, start=1):
        status.write(f"Creating embeddings with Ollama: {index}/{len(missing_chunks)}")
        try:
            embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)["embeddings"][0]
            embedding_cache[get_embedding_cache_key(chunk)] = embedding
        except ollama.ResponseError as error:
            if "input length exceeds the context length" not in str(error):
                raise

            for smaller_chunk in chunk_text(chunk, chunk_size=600, overlap=75):
                embedding = ollama.embed(model=EMBEDDING_MODEL, input=smaller_chunk)["embeddings"][0]
                embedding_cache[get_embedding_cache_key(smaller_chunk)] = embedding

        if progress:
            progress.progress(index / len(missing_chunks))

    if missing_chunks:
        save_embedding_cache(embedding_cache)
        status.empty()
        if progress:
            progress.empty()

    for chunk in selected_chunks:
        embedding = embedding_cache.get(get_embedding_cache_key(chunk))
        if embedding is not None:
            vector_database.append((chunk, embedding))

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
    instruction_prompt = f"""You are an Indian criminal-law assistant for a Streamlit app.
The user will describe an incident or crime. Use only the context below to identify the closest matching legal provision.
Do not invent section numbers, punishments, fines, or legal facts that are not supported by the context.
If the context is insufficient, say that clearly and list the closest possible matches from the context.

Answer in this format:
Crime identified: <short crime name>
IPC section: <section number and title, or "Not found in dataset">
Punishment: <imprisonment/death/life/term details, or "Not found in dataset">
Fine: <fine amount/rule, "May also be liable to fine", "No fine mentioned", or "Not found in dataset">
Reason: <one or two sentences linking the user's facts to the section>
Important note: This is informational only, not legal advice.

Context:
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


st.set_page_config(page_title="Crime Law Finder", layout="centered")

st.title("Crime Law Finder")
st.write("Describe a crime and the app will search your law dataset for the IPC section, punishment, and fine.")

with st.sidebar:
    st.header("Law Dataset")
    dataset_path = st.text_area(
        "Dataset paths",
        value=DATASET_PATH,
        height=110,
    )
    max_files = st.number_input(
        "Max files to load (0 for all)",
        min_value=0,
        value=10,
        step=10,
    )

max_files_param = None if max_files == 0 else max_files

try:
    dataset = load_dataset(dataset_path, max_files=max_files_param)
except Exception as error:
    st.error("Could not load the dataset.")
    st.exception(error)
    st.stop()

with st.sidebar:
    st.header("Settings")
    top_n = st.slider("Context chunks", min_value=1, max_value=10, value=5)
    st.caption(f"Loaded chunks: {len(dataset)}")
    st.caption(f"Chunks used for search: {len(dataset)}")
    st.caption(f"Embedding model: {EMBEDDING_MODEL}")
    st.caption(f"Chat model: {LANGUAGE_MODEL}")

if not dataset:
    st.error(f"No supported dataset content found in {dataset_path}.")
    st.stop()

query = st.text_area(
    "Describe the crime",
    placeholder="Example: A person intentionally causes death by stabbing another person.",
    height=120,
)
ask = st.button("Ask Ollama", type="primary", use_container_width=True)

if ask:
    if not query.strip():
        st.warning("Please enter a question first.")
        st.stop()

    try:
        with st.spinner("Creating or loading vector database with Ollama..."):
            vector_database = build_vector_database(tuple(dataset))

        if not vector_database:
            st.error("No text chunks could be embedded from the selected dataset.")
            st.stop()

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
