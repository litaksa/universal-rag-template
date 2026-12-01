# Universal Multi-Category RAG

Sistem **Retrieval-Augmented Generation (RAG)** multi-kategori yang modular, siap pakai, dan anti-halusinasi.

Dibangun dengan **LlamaIndex** + **Gemini** (dengan opsi embedding lokal `BAAI/bge-m3`), penyimpanan vector lokal persisten, CLI interaktif, dan FastAPI.

## Fitur Utama

- **Auto-Metadata Tagging**: Kategori otomatis diambil dari nama subfolder di `./data/<kategori>/`
- **Hierarchical Chunking + Auto-Merging**: Chunk kecil untuk presisi retrieval, parent chunk untuk konteks lengkap (optimasi kualitas jawaban)
- **Strict Anti-Hallucination**: LLM dipaksa menjawab hanya dari konteks dokumen
- **Metadata Filtering**: Filter berdasarkan kategori (`compliance`, `support`, `finance`, atau `all`)
- **Sitasi Sumber**: Setiap jawaban menampilkan nama file, kategori, dan skor kemiripan
- **Dual Mode**: CLI interaktif + FastAPI endpoint
- **Web Interface**: Frontend modern siap deploy ke Vercel

## Arsitektur

```
data/<kategori>/*.txt
        │
        ▼
   ingest.py  ──►  Hierarchical Nodes (1024/512/256)  ──►  ./storage/
        │              (leaf di-index, semua node di docstore)
        ├── app.py / api.py
        │      └── AutoMergingRetriever (gabung child → parent otomatis)
        └── frontend/ (Vercel / browser)
```

## Instalasi Cepat

```bash
# 1. Clone / masuk ke folder proyek
cd universal-rag-template

# 2. Buat virtual environment
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows

# 3. Install dependensi
pip install -r requirements.txt

# 4. Setup API key
cp .env.example .env
# Edit .env dan isi GOOGLE_API_KEY Anda
# (dapatkan di https://aistudio.google.com/apikey)

# 5. Indeks dokumen
python ingest.py

# 6. Jalankan CLI
python app.py

# ATAU jalankan API + Web UI
python api.py
# Buka http://localhost:8000
```

## Menambah Kategori / File Baru

1. Buat folder baru di `./data/`, contoh: `./data/hr/`
2. Masukkan file `.txt`, `.md`, `.pdf`, atau `.docx`
3. Jalankan ulang:
   ```bash
   python ingest.py
   ```
4. Kategori baru otomatis terdeteksi dan bisa difilter.

## Endpoint API

**POST** `/query`

```json
{
  "question": "Apa SLA rekonsiliasi data?",
  "category": "compliance",
  "top_k": 4
}
```

Response:

```json
{
  "answer": "...",
  "sources": [
    {
      "file_name": "sop_kepatuhan_data.txt",
      "category": "compliance",
      "score": 0.82,
      "text_snippet": "..."
    }
  ],
  "category_filter": "compliance"
}
```

## Deploy ke Vercel (Frontend)

1. Push repo ini ke GitHub
2. Di Vercel, import project
3. Set **Root Directory** ke `frontend`
4. Deploy
5. Di UI, isi URL API backend Anda (Railway / Render / server sendiri)

> **Catatan**: Backend FastAPI + LlamaIndex membutuhkan persistent disk dan runtime Python yang lebih berat. Disarankan deploy backend di Railway, Render, atau Fly.io. Frontend statis cocok di Vercel.

## Opsi Embedding Lokal (Tanpa Biaya API Embedding)

Di `.env`:

```env
USE_LOCAL_EMBEDDING=true
```

Sistem akan memakai `BAAI/bge-m3` secara lokal. LLM tetap membutuhkan `GOOGLE_API_KEY`.

## Struktur Folder

```
universal-rag-template/
├── data/
│   ├── compliance/
│   ├── support/
│   └── finance/
├── frontend/          # Web UI (siap Vercel)
├── storage/           # Vector store (gitignored)
├── ingest.py
├── app.py
├── api.py
├── requirements.txt
├── .env.example
└── README.md
```

## Lisensi

MIT
