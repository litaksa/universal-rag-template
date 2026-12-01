"""
api.py
======
FastAPI server ringan untuk Universal Multi-Category RAG.
Menggunakan Hierarchical Chunking + AutoMergingRetriever.
"""

import os
from pathlib import Path
from typing import Optional, List
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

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
# Prompt Anti-Halusinasi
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

# ============================================================
# Models Pydantic
# ============================================================
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Pertanyaan pengguna")
    category: Optional[str] = Field(
        default="all",
        description="Filter kategori: compliance, support, finance, atau all",
    )
    top_k: int = Field(default=6, ge=1, le=12)


class SourceItem(BaseModel):
    file_name: str
    category: str
    score: Optional[float]
    text_snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    category_filter: str


# ============================================================
# Setup Model & Index (di-load sekali saat startup)
# ============================================================
def setup_models():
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
        raise RuntimeError("GOOGLE_API_KEY tidak ditemukan. Isi di file .env")

    from llama_index.llms.gemini import Gemini
    model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.0-flash")
    Settings.llm = Gemini(model=model_name, api_key=api_key)


def load_index():
    persist_dir = "./storage"
    if not Path(persist_dir).exists():
        raise RuntimeError(
            "Folder storage tidak ditemukan. Jalankan 'python ingest.py' terlebih dahulu."
        )
    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    index = load_index_from_storage(storage_context)
    return index, storage_context


# Inisialisasi saat startup
setup_models()
INDEX, STORAGE_CONTEXT = load_index()

# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(
    title="Universal Multi-Category RAG API",
    description="API untuk query dokumen multi-kategori dengan anti-halusinasi (Hierarchical + Auto-Merging)",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_path = Path("./frontend")
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


@app.get("/")
async def root():
    index_file = frontend_path / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "message": "Universal Multi-Category RAG API",
        "docs": "/docs",
        "endpoint": "POST /query",
    }


@app.get("/health")
async def health():
    return {"status": "ok", "index_loaded": INDEX is not None}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Endpoint utama untuk bertanya ke dokumen (dengan Auto-Merging)."""
    try:
        filters = None
        cat = (req.category or "all").lower()
        if cat != "all":
            filters = MetadataFilters(
                filters=[ExactMatchFilter(key="category", value=cat)]
            )

        base_retriever = INDEX.as_retriever(
            similarity_top_k=req.top_k,
            filters=filters,
        )

        retriever = AutoMergingRetriever(
            base_retriever,
            STORAGE_CONTEXT,
            simple_ratio_thresh=0.4,
            verbose=False,
        )

        query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            text_qa_template=STRICT_QA_PROMPT,
        )

        response = query_engine.query(req.question)

        sources = []
        for node in response.source_nodes:
            meta = node.metadata or {}
            snippet = node.text[:300] + "..." if len(node.text) > 300 else node.text
            sources.append(SourceItem(
                file_name=meta.get("file_name", "unknown"),
                category=meta.get("category", "unknown"),
                score=round(node.score, 4) if node.score is not None else None,
                text_snippet=snippet,
            ))

        return QueryResponse(
            answer=str(response),
            sources=sources,
            category_filter=cat,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
