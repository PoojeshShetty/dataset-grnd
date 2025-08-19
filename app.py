# app.py
import os
import io
import pickle
import sqlite3
from datetime import datetime
from typing import List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# Vector index
import faiss

# Mistral embeddings
from mistralai import Mistral

# ----------------- Config -----------------
DB_PATH = "datasets.sqlite"
DATASET_DIR = "datasets"
INDEX_DIR = "indexes"
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

EMBED_MODEL = "mistral-embed"
BATCH_SIZE = 64           # embedding batch size to reduce API round-trips
TOP_K = 5                 # how many neighbors to retrieve

# ----------------- Mistral Client -----------------
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    st.warning("MISTRAL_API_KEY not set. Set it in your shell before running.")
client = Mistral(api_key=MISTRAL_API_KEY) if MISTRAL_API_KEY else None

# ----------------- SQLite Helpers -----------------
def init_db():
    conn = sqlite3.connect("datasets.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS datasets
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  name TEXT UNIQUE, 
                  path TEXT, 
                  indexed INTEGER DEFAULT 0)''')
    conn.commit()
    conn.close()

def add_dataset(name, path):
    conn = sqlite3.connect("datasets.db")
    c = conn.cursor()
    # Insert dataset only if not already present
    c.execute("INSERT OR IGNORE INTO datasets (name, path, indexed) VALUES (?, ?, 0)", (name, path))
    conn.commit()
    conn.close()

def mark_indexed(name):
    conn = sqlite3.connect("datasets.db")
    c = conn.cursor()
    c.execute("UPDATE datasets SET indexed = 1 WHERE name = ?", (name,))
    conn.commit()
    conn.close()

def get_datasets():
    conn = sqlite3.connect("datasets.db")
    c = conn.cursor()
    c.execute("SELECT name FROM datasets")
    rows = c.fetchall()
    conn.close()
    return [r[0] for r in rows]

def get_dataset_info(name):
    conn = sqlite3.connect("datasets.db")
    c = conn.cursor()
    c.execute("SELECT path, indexed FROM datasets WHERE name = ?", (name,))
    row = c.fetchone()
    conn.close()
    return row

def save_metadata(file_name, file_path, file_type, task_type, index_path=None, meta_path=None):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO datasets (file_name, file_path, file_type, task_type, index_path, meta_path, uploaded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (file_name, file_path, file_type, task_type, index_path, meta_path, datetime.now().isoformat()))
    conn.commit()
    dataset_id = cur.lastrowid
    conn.close()
    return dataset_id

def update_index_paths(dataset_id, index_path, meta_path):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        UPDATE datasets
        SET index_path = ?, meta_path = ?
        WHERE id = ?
    """, (index_path, meta_path, dataset_id))
    conn.commit()
    conn.close()

def list_datasets():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT id, file_name, task_type, uploaded_at, index_path IS NOT NULL as has_index
        FROM datasets ORDER BY uploaded_at DESC
    """)
    rows = cur.fetchall()
    conn.close()
    return rows

def get_dataset_row(dataset_id):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT id, file_name, file_path, file_type, task_type, index_path, meta_path
        FROM datasets WHERE id = ?
    """, (dataset_id,))
    row = cur.fetchone()
    conn.close()
    return row

# ----------------- Embedding Helpers -----------------
def embed_batch(texts: List[str]) -> np.ndarray:
    """
    Batch embedding with Mistral. Returns float32 numpy array shape (N, D).
    """
    if not client:
        raise RuntimeError("Mistral client not initialized (missing API key).")

    # Mistral embeddings API accepts a list of strings via 'inputs'
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        inputs=texts
    )
    # Extract embeddings in original order
    vecs = [item.embedding for item in resp.data]
    return np.array(vecs, dtype=np.float32)

def build_index_for_file(file_path: str, file_type: str) -> Tuple[faiss.IndexFlatIP, dict]:
    """
    Build a FAISS Inner Product index (with normalized vectors -> cosine similarity).
    Returns the index and a metadata dict: {'row_indices': [int, ...]}.
    """
    # Load dataset minimally
    if file_type.lower() == "csv":
        df = pd.read_csv(file_path)
    elif file_type.lower() == "json":
        df = pd.read_json(file_path)
    else:
        df = pd.read_excel(file_path)

    required = {"input", "context", "expected_output"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    # Prepare combined text; you can adjust to trim/normalize for token savings
    combined_series = (df["input"].fillna("").astype(str) + " || " +
                       df["context"].fillna("").astype(str))

    # Embed in batches
    all_vecs = []
    row_indices = []
    progress = st.progress(0, text="Embedding dataset...")
    total = len(combined_series)
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        batch = combined_series.iloc[start:end].tolist()
        vecs = embed_batch(batch)
        # Normalize for cosine similarity (use Inner Product index)
        faiss.normalize_L2(vecs)
        all_vecs.append(vecs)
        row_indices.extend(list(range(start, end)))
        progress.progress(end / total, text=f"Embedding {end}/{total}")

    progress.empty()
    mat = np.vstack(all_vecs) if all_vecs else np.zeros((0, 1024), dtype=np.float32)
    dim = mat.shape[1] if mat.size else 1024

    index = faiss.IndexFlatIP(dim)
    if mat.shape[0] > 0:
        index.add(mat)

    meta = {"row_indices": row_indices}
    return index, meta

def save_index(index: faiss.IndexFlatIP, meta: dict, dataset_id: int) -> Tuple[str, str]:
    index_path = os.path.join(INDEX_DIR, f"{dataset_id}.faiss")
    meta_path = os.path.join(INDEX_DIR, f"{dataset_id}.meta.pkl")
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    return index_path, meta_path

def load_index_and_meta(index_path: str, meta_path: str) -> Tuple[faiss.IndexFlatIP, dict]:
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta

# ----------------- Retrieval -----------------
def query_dataset(dataset_id: int, q_input: str, q_context: str, top_k: int = TOP_K):
    row = get_dataset_row(dataset_id)
    if not row:
        raise ValueError("Dataset not found")
    _, file_name, file_path, file_type, _, index_path, meta_path = row
    if not index_path or not meta_path or not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise ValueError("Index not built yet for this dataset")

    # Load index + meta
    index, meta = load_index_and_meta(index_path, meta_path)

    # Embed and normalize query
    q_text = f"{q_input} || {q_context}"
    q_vec = embed_batch([q_text])
    faiss.normalize_L2(q_vec)

    # Search
    distances, ids = index.search(q_vec, top_k)  # (1, top_k)
    ids = ids[0].tolist()
    dists = distances[0].tolist()

    # Map vector ids -> row indices in the file
    row_indices = [meta["row_indices"][i] for i in ids if i != -1]

    # Load file + fetch rows (POC: simple iloc; for huge CSV consider pyarrow / row offsets)
    if file_type.lower() == "csv":
        df = pd.read_csv(file_path)
    elif file_type.lower() == "json":
        df = pd.read_json(file_path)
    else:
        df = pd.read_excel(file_path)

    results = []
    for ridx, score in zip(row_indices, dists):
        if ridx < 0 or ridx >= len(df):
            continue
        row = df.iloc[ridx]
        results.append({
            "row_index": ridx,
            "similarity": float(score),
            "input": str(row.get("input", "")),
            "context": str(row.get("context", "")),
            "expected_output": str(row.get("expected_output", "")),
        })

    return results

# ----------------- Streamlit UI -----------------
st.title("🧪 Ground Truth Retrieval POC (Files on Disk + FAISS + Mistral Embeddings)")
init_db()

st.header("1) Upload & Register Dataset")
uploaded_file = st.file_uploader("Upload dataset", type=["csv", "json", "xlsx"])
task_type = st.selectbox("Task Type / Category", ["text-to-sql", "user-story", "general"])

if uploaded_file is not None:
    save_path = os.path.join(DATASET_DIR, uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    file_ext = uploaded_file.name.split(".")[-1].lower()
    dataset_id = save_metadata(uploaded_file.name, save_path, file_ext, task_type)
    st.success(f"✅ Registered dataset #{dataset_id}: {uploaded_file.name}")

    # Optional: immediately build index after upload
    if st.button("⚙️ Build/Refresh Embedding Index for this Dataset"):
        try:
            with st.spinner("Building vector index with Mistral embeddings..."):
                index, meta = build_index_for_file(save_path, file_ext)
                index_path, meta_path = save_index(index, meta, dataset_id)
                update_index_paths(dataset_id, index_path, meta_path)
            st.success("✅ Index built and saved!")
        except Exception as e:
            st.error(f"Index build failed: {e}")

st.divider()

st.header("2) Existing Datasets")
rows = list_datasets()
if rows:
    df_list = pd.DataFrame(rows, columns=["ID", "File Name", "Task", "Uploaded At", "Has Index"])
    st.dataframe(df_list, use_container_width=True)
else:
    st.info("No datasets yet.")

st.divider()

st.header("3) Query for Ground Truth")
ds_id = st.selectbox("Choose dataset", [r[0] for r in rows] if rows else [])
query_input = st.text_area("Query Input", placeholder="e.g., Get total sales for Q1")
query_context = st.text_area("Query Context", placeholder="e.g., SQL Query")
k = st.slider("Top-K", min_value=1, max_value=20, value=TOP_K)

col1, col2 = st.columns(2)
with col1:
    if st.button("🔍 Search"):
        if not ds_id:
            st.warning("Please select a dataset with a built index.")
        elif not query_input.strip() and not query_context.strip():
            st.warning("Please provide input/context for the query.")
        else:
            try:
                with st.spinner("Searching..."):
                    results = query_dataset(ds_id, query_input.strip(), query_context.strip(), top_k=k)
                if not results:
                    st.info("No close matches found (consider building index or checking content).")
                else:
                    st.write("### Candidate Ground Truths")
                    out_df = pd.DataFrame(results)
                    st.dataframe(out_df, use_container_width=True)
                    st.success("Pick the best match above as your ground truth.")
            except Exception as e:
                st.error(f"Search failed: {e}")
# with col2:
#     # convenience: (re)build index for selected dataset
#     if st.button("⚙️ (Re)Build Index for Selected Dataset"):
#         if not ds_id:
#             st.warning("Select a dataset first.")
#         else:
#             try:
#                 row = get_dataset_row(ds_id)
#                 _, file_name, file_path, file_type, _, _, _ = row
#                 with st.spinner("Building vector index with Mistral embeddings..."):
#                     index, meta = build_index_for_file(file_path, file_type)
#                     index_path, meta_path = save_index(index, meta, ds_id)
#                     update_index_paths(ds_id, index_path, meta_path)
#                 st.success("✅ Index built and saved!")
#             except Exception as e:
#                 st.error(f"Index build failed: {e}")
