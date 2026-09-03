const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const plusButton = document.getElementById('plusButton');
const filePill = document.getElementById('filePill');
const fileName = document.getElementById('fileName');
const statusCard = document.getElementById('statusCard');
const resultCard = document.getElementById('resultCard');
const errorCard = document.getElementById('errorCard');
const errorText = document.getElementById('errorText');
const prediction = document.getElementById('prediction');
const confidence = document.getElementById('confidence');
const probabilityBars = document.getElementById('probabilityBars');
const pointsInfo = document.getElementById('pointsInfo');
const echoInfo = document.getElementById('echoInfo');
const anotherButton = document.getElementById('anotherButton');
const retryButton = document.getElementById('retryButton');
const canvas = document.getElementById('waveCanvas');

function openPicker(e) {
  if (e) e.stopPropagation();
  fileInput.click();
}

plusButton.addEventListener('click', openPicker);
dropZone.addEventListener('click', openPicker);
dropZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') openPicker(e);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) analyzeFile(fileInput.files[0]);
});

['dragenter', 'dragover'].forEach(evt => dropZone.addEventListener(evt, (e) => {
  e.preventDefault();
  dropZone.classList.add('dragging');
}));
['dragleave', 'drop'].forEach(evt => dropZone.addEventListener(evt, (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragging');
}));
dropZone.addEventListener('drop', (e) => {
  const file = e.dataTransfer.files[0];
  if (file) analyzeFile(file);
});

function resetPanels() {
  statusCard.classList.add('hidden');
  resultCard.classList.add('hidden');
  errorCard.classList.add('hidden');
}

async function analyzeFile(file) {
  resetPanels();
  if (!file.name.toLowerCase().endsWith('.csv')) {
    showError('CSV 파일만 업로드할 수 있습니다.');
    return;
  }

  fileName.textContent = file.name;
  filePill.classList.remove('hidden');
  statusCard.classList.remove('hidden');

  const body = new FormData();
  body.append('file', file);

  try {
    const response = await fetch('/predict', { method: 'POST', body });
    const data = await response.json();
    statusCard.classList.add('hidden');
    if (!response.ok || !data.ok) throw new Error(data.error || '분석 중 오류가 발생했습니다.');
    showResult(data);
  } catch (err) {
    statusCard.classList.add('hidden');
    showError(err.message);
  }
}

function showResult(data) {
  prediction.textContent = data.prediction;
  confidence.textContent = `${data.confidence.toFixed(2)}%`;
  pointsInfo.textContent = `${data.points_used} points used`;
  echoInfo.textContent = `${data.first_echo_range[0]}–${data.first_echo_range[1]} μs`;

  probabilityBars.innerHTML = '';
  ['0%', '1%', '2%', '3%'].forEach(label => {
    const value = Number(data.probabilities[label] || 0);
    const row = document.createElement('div');
    row.className = 'bar-row';
    row.innerHTML = `
      <div class="bar-label">${label}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(0, Math.min(100, value))}%"></div></div>
      <div class="bar-value">${value.toFixed(2)}%</div>`;
    probabilityBars.appendChild(row);
  });

  drawWaveform(data.waveform || []);
  resultCard.classList.remove('hidden');
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function showError(message) {
  errorText.textContent = message;
  errorCard.classList.remove('hidden');
}

function drawWaveform(points) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const w = rect.width, h = rect.height;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = '#e1e4e8';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();

  if (points.length < 2) return;
  const xs = points.map(p => p.x), ys = points.map(p => p.y);
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const ymin = Math.min(...ys), ymax = Math.max(...ys);
  const yrange = (ymax - ymin) || 1;
  const xrange = (xmax - xmin) || 1;
  const pad = 8;

  ctx.strokeStyle = '#1e2228';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  points.forEach((p, i) => {
    const x = pad + ((p.x - xmin) / xrange) * (w - pad * 2);
    const y = pad + (1 - (p.y - ymin) / yrange) * (h - pad * 2);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function reset() {
  fileInput.value = '';
  filePill.classList.add('hidden');
  resetPanels();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

anotherButton.addEventListener('click', reset);
retryButton.addEventListener('click', () => { reset(); fileInput.click(); });
window.addEventListener('resize', () => {
  if (!resultCard.classList.contains('hidden')) {
    // 그래프 데이터는 재요청하지 않고 현재 결과 유지. 다음 분석 시 크기에 맞춰 다시 그림.
  }
});
