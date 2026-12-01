#!/bin/bash
# setup_and_push.sh
# Jalankan script ini di dalam folder universal-rag-template
# untuk init, commit, dan push ke GitHub menggunakan GitHub CLI.

set -e

echo "=========================================="
echo "  Setup & Push Universal RAG Template"
echo "=========================================="

# Cek apakah sudah di dalam folder yang benar
if [ ! -f "ingest.py" ]; then
  echo "[ERROR] Script ini harus dijalankan di dalam folder universal-rag-template"
  exit 1
fi

# Inisialisasi git jika belum
if [ ! -d ".git" ]; then
  echo "[INFO] Inisialisasi git repository..."
  git init
  git branch -M main
fi

# Tambahkan semua file
git add .

# Commit
echo "[INFO] Membuat commit..."
git commit -m "feat: Universal Multi-Category RAG template (LlamaIndex + Gemini + FastAPI + Web UI)"

# Buat repo di GitHub dan push
echo ""
echo "Akan membuat repository baru di GitHub."
read -p "Nama repository (contoh: universal-rag-template): " REPO_NAME
read -p "Visibility (public/private) [public]: " VISIBILITY
VISIBILITY=${VISIBILITY:-public}

if [ -z "$REPO_NAME" ]; then
  REPO_NAME="universal-rag-template"
fi

echo "[INFO] Membuat repo $REPO_NAME ($VISIBILITY) dan push..."
gh repo create "$REPO_NAME" --$VISIBILITY --source=. --remote=origin --push

echo ""
echo "=========================================="
echo "  Selesai!"
echo "  Repository berhasil di-push ke GitHub."
echo "  Lanjutkan dengan menghubungkan ke Vercel"
echo "  (set Root Directory = frontend untuk UI)."
echo "=========================================="
