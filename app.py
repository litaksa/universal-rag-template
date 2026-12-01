"""
app.py
======
Mode CLI interaktif untuk Universal Multi-Category RAG.
Menggunakan Hierarchical Chunking + AutoMergingRetriever.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
    Settings,
)
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.core.prompts import PromptTemplate
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.query_engine import RetrieverQueryEngine

load_dotenv()

# ============================================================
# Prompt Anti-Halusinasi Ketat
# ============================================================
STRICT_QA_PROMPT = PromptTemplate(
    """Konteks informasi berikut diambil dari dokumen internal perusahaan:

---------------------
{context_str}
---------------------

Instruksi ketat:
- Jawab HANYA berdasarkan konteks di atas.
- Jangan menambahkan informasi dari pengetahuan umum atau luar konteks.
- Jika informasi yang diminta tidak tersedia dalam konteks, jawab dengan tepat:
  "Informasi tidak tersedia dalam dokumen yang diberikan."
- Jawaban harus ringkas, akurat, dan profesional.

Pertanyaan: {query_str}
Jawaban:"""
)


def setup_models():
    """Setup model sama seperti di ingest.py"""
    api_key = os.getenv("GOOGLE_API_KEY")
    use_local = os.getenv("USE_LOCAL_EMBEDDING", "false").lower() == "true"

    if api_key and not use_local:
        try:
            from llama_index.embeddings.gemini import GeminiEmbedding
            Settings.embed_model = GeminiEmbedding(
                model_name="models/embedding-001",
                api_key=api_key,
            )
        except Exception:
            use_local = True

    if use_local or not api_key:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-m3",
            device="cpu",
        )

    if not api_key:
        print("[ERROR] GOOGLE_API_KEY tidak ditemukan di .env")
        sys.exit(1)

    from llama_index.llms.gemini import Gemini
    model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.0-flash")
    Settings.llm = Gemini(model=model_name, api_key=api_key)


def load_index(persist_dir: str = "./storage"):
    """Load index yang sudah di-persist."""
    if not Path(persist_dir).exists():
        print(f"[ERROR] Folder storage tidak ditemukan: {persist_dir}")
        print("Jalankan terlebih dahulu: python ingest.py")
        sys.exit(1)

    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    index = load_index_from_storage(storage_context)
    return index, storage_context


def get_available_categories(index) -> list:
    """Ambil daftar kategori unik dari dokumen yang terindeks."""
    categories = set()
    try:
        for doc_id in index.docstore.docs:
            meta = index.docstore.docs[doc_id].metadata
            if "category" in meta:
                categories.add(meta["category"])
    except Exception:
        pass
    return sorted(list(categories)) if categories else ["compliance", "support", "finance"]


def query_with_filter(index, storage_context, question: str, category: str = "all"):
    """Lakukan query dengan AutoMergingRetriever + filter kategori."""
    filters = None
    if category and category.lower() != "all":
        filters = MetadataFilters(
            filters=[ExactMatchFilter(key="category", value=category)]
        )

    # Base retriever dari leaf nodes
    base_retriever = index.as_retriever(
        similarity_top_k=6,
        filters=filters,
    )

    # Auto-merging: gabungkan child menjadi parent jika cukup banyak yang match
    retriever = AutoMergingRetriever(
        base_retriever,
        storage_context,
        simple_ratio_thresh=0.4,  # lebih agresif merge
        verbose=False,
    )

    query_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        text_qa_template=STRICT_QA_PROMPT,
    )

    response = query_engine.query(question)

    sources = []
    for node in response.source_nodes:
        meta = node.metadata or {}
        sources.append({
            "file_name": meta.get("file_name", "unknown"),
            "category": meta.get("category", "unknown"),
            "score": round(node.score, 4) if node.score else None,
            "text_snippet": node.text[:200] + "..." if len(node.text) > 200 else node.text,
        })

    return str(response), sources


def main():
    print("=" * 60)
    print("  Universal Multi-Category RAG - Mode CLI")
    print("  (Hierarchical Chunking + Auto-Merging)")
    print("=" * 60)

    setup_models()
    index, storage_context = load_index()

    categories = get_available_categories(index)
    print(f"\nKategori tersedia: {', '.join(categories)}")
    print("Ketik 'all' untuk mencari di semua kategori.")
    print("Ketik 'exit' atau 'quit' untuk keluar.\n")

    while True:
        try:
            category = input("Filter kategori (all / compliance / support / finance): ").strip()
            if not category:
                category = "all"

            question = input("Pertanyaan Anda: ").strip()
            if question.lower() in ("exit", "quit", "keluar"):
                print("Sampai jumpa!")
                break

            if not question:
                continue

            print("\n[Mencari...]")
            answer, sources = query_with_filter(index, storage_context, question, category)

            print("\n" + "=" * 60)
            print("JAWABAN:")
            print(answer)
            print("\nSUMBER:")
            if sources:
                for i, src in enumerate(sources, 1):
                    print(f"  {i}. [{src['category']}] {src['file_name']} "
                          f"(skor: {src['score']})")
            else:
                print("  Tidak ada sumber yang ditemukan.")
            print("=" * 60 + "\n")

        except KeyboardInterrupt:
            print("\nSampai jumpa!")
            break
        except Exception as e:
            print(f"[ERROR] {e}\n")


if __name__ == "__main__":
    main()
