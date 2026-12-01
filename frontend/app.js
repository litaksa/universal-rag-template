const apiUrlInput = document.getElementById('apiUrl');
const questionInput = document.getElementById('question');
const categorySelect = document.getElementById('category');
const askBtn = document.getElementById('askBtn');
const loading = document.getElementById('loading');
const result = document.getElementById('result');
const answerEl = document.getElementById('answer');
const sourcesEl = document.getElementById('sources');
const errorEl = document.getElementById('error');

// Load saved API URL
const savedUrl = localStorage.getItem('ragApiUrl');
if (savedUrl) apiUrlInput.value = savedUrl;

apiUrlInput.addEventListener('change', () => {
  localStorage.setItem('ragApiUrl', apiUrlInput.value.trim());
});

askBtn.addEventListener('click', ask);
questionInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    ask();
  }
});

async function ask() {
  const question = questionInput.value.trim();
  const category = categorySelect.value;
  const baseUrl = apiUrlInput.value.trim().replace(/\/$/, '');

  if (!question) {
    showError('Silakan masukkan pertanyaan.');
    return;
  }

  hideError();
  result.classList.add('hidden');
  loading.classList.remove('hidden');
  askBtn.disabled = true;
  askBtn.textContent = 'Mencari...';

  try {
    const res = await fetch(`${baseUrl}/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, category, top_k: 4 }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const data = await res.json();
    displayResult(data);
  } catch (err) {
    showError(`Gagal terhubung ke API: ${err.message}\n\nPastikan backend FastAPI sudah berjalan dan URL benar.`);
  } finally {
    loading.classList.add('hidden');
    askBtn.disabled = false;
    askBtn.textContent = 'Tanya';
  }
}

function displayResult(data) {
  answerEl.textContent = data.answer || 'Tidak ada jawaban.';

  sourcesEl.innerHTML = '';
  if (data.sources && data.sources.length > 0) {
    data.sources.forEach((src, i) => {
      const card = document.createElement('div');
      card.className = 'source-card bg-slate-800 border border-slate-700 rounded-xl p-4';
      card.innerHTML = `
        <div class="flex items-center justify-between mb-1">
          <span class="font-medium text-indigo-300">${src.file_name}</span>
          <span class="text-xs px-2 py-1 bg-slate-700 rounded-full">${src.category}</span>
        </div>
        <div class="text-xs text-slate-400 mb-2">Skor kemiripan: ${src.score ?? '-'}</div>
        <p class="text-sm text-slate-300 leading-snug">${escapeHtml(src.text_snippet)}</p>
      `;
      sourcesEl.appendChild(card);
    });
  } else {
    sourcesEl.innerHTML = '<p class="text-slate-500">Tidak ada sumber yang ditemukan.</p>';
  }

  result.classList.remove('hidden');
}

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.classList.remove('hidden');
}

function hideError() {
  errorEl.classList.add('hidden');
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}
