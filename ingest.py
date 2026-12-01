"""
ingest.py
=========
Script untuk mengindeks seluruh dokumen di folder ./data/ ke vector store lokal.
Menggunakan Hierarchical Chunking (parent-child) untuk kualitas retrieval lebih baik.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.storage.docstore import SimpleDocumentStore

load_dotenv()

# ============================================================
# Konfigurasi Model
# ============================================================
def setup_models():
    """Setup LLM dan Embedding. Prioritas Gemini, fallback embedding lokal."""
    api_key = os.getenv("GOOGLE_API_KEY")
    use_local = os.getenv("USE_LOCAL_EMBEDDING", "false").lower() == "true"

    if api_key and not use_local:
        try:
            from llama_index.embeddings.gemini import GeminiEmbedding
            Settings.embed_model = GeminiEmbedding(
                model_name="models/embedding-001",
                api_key=api_key,
            )
            print("[INFO] Menggunakan Gemini Embedding")
        except Exception as e:
            print(f"[WARN] Gemini Embedding gagal: {e}. Fallback ke lokal.")
            use_local = True

    if use_local or not api_key:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        print("[INFO] Menggunakan embedding lokal BAAI/bge-m3")
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-m3",
            device="cpu",
            embed_batch_size=8,
        )

    if api_key:
        from llama_index.llms.gemini import Gemini
        model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.0-flash")
        Settings.llm = Gemini(model=model_name, api_key=api_key)
        print(f"[INFO] Menggunakan Gemini LLM: {model_name}")
    else:
        raise ValueError(
            "GOOGLE_API_KEY tidak ditemukan. "
            "Buat file .env dan isi GOOGLE_API_KEY untuk menjalankan sistem."
        )


# ============================================================
# Ekstraksi Metadata Otomatis dari Path Folder
# ============================================================
def extract_metadata(file_path: str) -> dict:
    """
    Ambil kategori dari struktur folder: data/<kategori>/<file>
    dan simpan file_name.
    """
    path = Path(file_path)
    parts = path.parts

    category = "unknown"
    if "data" in parts:
        idx = parts.index("data")
        if idx + 1 < len(parts):
            category = parts[idx + 1]

    return {
        "category": category,
        "file_name": path.name,
        "file_path": str(path),
    }


def ingest(data_dir: str = "./data", persist_dir: str = "./storage"):
    """
    Baca semua dokumen, buat hierarchical nodes, indeks leaf nodes,
    dan simpan ke storage persisten.
    """
    setup_models()

    print(f"[INFO] Membaca dokumen dari: {data_dir}")
    reader = SimpleDirectoryReader(
        input_dir=data_dir,
        recursive=True,
        required_exts=[".txt", ".md", ".pdf", ".docx"],
        file_metadata=extract_metadata,
    )
    documents = reader.load_data()

    if not documents:
        print("[ERROR] Tidak ada dokumen ditemukan.")
        return

    print(f"[INFO] Ditemukan {len(documents)} dokumen.")
    for doc in documents:
        print(f"  - {doc.metadata.get('category')} / {doc.metadata.get('file_name')}")

    # ============================================================
    # Hierarchical Chunking (Optimasi)
    # chunk_sizes: parent besar → medium → leaf kecil
    # ============================================================
    print("[INFO] Membuat hierarchical nodes (1024 → 512 → 256)...")
    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[1024, 512, 256],
        chunk_overlap=32,
    )
    all_nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(all_nodes)

    print(f"[INFO] Total nodes: {len(all_nodes)} | Leaf nodes (yang di-index): {len(leaf_nodes)}")

    # Simpan SEMUA nodes ke docstore (dibutuhkan AutoMergingRetriever)
    docstore = SimpleDocumentStore()
    docstore.add_documents(all_nodes)

    storage_context = StorageContext.from_defaults(docstore=docstore)

    print("[INFO] Membuat index dari leaf nodes...")
    index = VectorStoreIndex(leaf_nodes, storage_context=storage_context)

    # Persist
    os.makedirs(persist_dir, exist_ok=True)
    index.storage_context.persist(persist_dir=persist_dir)
    print(f"[OK] Index hierarchical berhasil disimpan ke: {persist_dir}")
    print("[TIP] Gunakan AutoMergingRetriever saat query untuk hasil terbaik.")


if __name__ == "__main__":
    ingest()
