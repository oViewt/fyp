/* ─────────────────────────────────────────────────────────────
   MakanAI — app.js
   Handles: image selection, drag-and-drop, API call, result display
───────────────────────────────────────────────────────────── */

// ── CONFIG ─────────────────────────────────────────────────────
// Since the website lives in /website/ folder and the FastAPI
// server runs on your Mac, keep this as localhost.
// When you deploy later, you'll update this to your cloud URL.
const API_URL = 'http://127.0.0.1:8000/predict';

// ── DOM REFERENCES ──────────────────────────────────────────────
const dropZone        = document.getElementById('dropZone');
const dropZoneContent = document.getElementById('dropZoneContent');
const previewWrapper  = document.getElementById('previewWrapper');
const previewImg      = document.getElementById('previewImg');
const fileInput       = document.getElementById('fileInput');
const changeBtn       = document.getElementById('changeBtn');
const analyseBtn      = document.getElementById('analyseBtn');
const btnText         = document.getElementById('btnText');
const btnSpinner      = document.getElementById('btnSpinner');

const resultCard      = document.getElementById('resultCard');
const warningResult   = document.getElementById('warningResult');
const warningDesc     = document.getElementById('warningDesc');
const foodResult      = document.getElementById('foodResult');
const foodName        = document.getElementById('foodName');
const confidenceBar   = document.getElementById('confidenceBar');
const confidenceText  = document.getElementById('confidenceText');
const foodDesc        = document.getElementById('foodDesc');
const valCalories     = document.getElementById('valCalories');
const valCarbs        = document.getElementById('valCarbs');
const valProtein      = document.getElementById('valProtein');
const valFat          = document.getElementById('valFat');
const toast           = document.getElementById('toast');

// ── STATE ───────────────────────────────────────────────────────
let selectedFile = null;

// ── IMAGE SELECTION ─────────────────────────────────────────────
function handleFileSelect(file) {
  if (!file || !file.type.startsWith('image/')) {
    showToast('Please select an image file (JPG, PNG, WEBP).');
    return;
  }

  selectedFile = file;
  const objectUrl = URL.createObjectURL(file);
  previewImg.src = objectUrl;
  previewImg.onload = () => URL.revokeObjectURL(objectUrl); // free memory

  // Swap drop zone to preview
  dropZoneContent.classList.add('hidden');
  previewWrapper.classList.remove('hidden');

  // Enable button
  analyseBtn.disabled = false;

  // Hide previous results
  resultCard.classList.add('hidden');
}

// File input (Browse button)
fileInput.addEventListener('change', (e) => {
  handleFileSelect(e.target.files[0]);
});

// Click on drop zone triggers file input
dropZone.addEventListener('click', (e) => {
  // Don't trigger if clicking the change or browse buttons
  if (e.target === changeBtn || e.target.closest('label')) return;
  fileInput.click();
});

// Keyboard accessibility for drop zone
dropZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

// Change photo button
changeBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  resetToUploadState();
});

// ── DRAG AND DROP ───────────────────────────────────────────────
dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});

['dragleave', 'dragend'].forEach(evt => {
  dropZone.addEventListener(evt, () => dropZone.classList.remove('drag-over'));
});

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  handleFileSelect(file);
});

// ── ANALYSE BUTTON ──────────────────────────────────────────────
analyseBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  await analyseImage(selectedFile);
});

async function analyseImage(file) {
  // Set loading state
  setLoading(true);

  try {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(API_URL, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`Server error: ${response.status} ${response.statusText}`);
    }

    const data = await response.json();
    displayResult(data);

  } catch (err) {
    console.error(err);

    if (err instanceof TypeError && err.message.includes('fetch')) {
      // Network error — server likely not running
      showToast(
        'Cannot connect to the server. Make sure FastAPI is running:\n' +
        'python3 -m uvicorn api:app --host 0.0.0.0'
      );
    } else {
      showToast(`Error: ${err.message}`);
    }
  } finally {
    setLoading(false);
  }
}

// ── DISPLAY RESULT ──────────────────────────────────────────────
function displayResult(data) {
  // Show result card
  resultCard.classList.remove('hidden');

  if (data.raw_label === '00_not_food') {
    // Non-food image detected
    warningResult.classList.remove('hidden');
    foodResult.classList.add('hidden');
    warningDesc.textContent = data.nutrition?.desc || 'The system could not identify a recognised Malaysian food in this image.';
    return;
  }

  // Food recognised
  warningResult.classList.add('hidden');
  foodResult.classList.remove('hidden');

  foodName.textContent     = data.food_name;
  foodDesc.textContent     = data.nutrition?.desc || '';
  valCalories.textContent  = data.nutrition?.calories ?? '—';
  valCarbs.textContent     = data.nutrition?.carbs    ?? '—';
  valProtein.textContent   = data.nutrition?.protein  ?? '—';
  valFat.textContent       = data.nutrition?.fat      ?? '—';

  // Confidence bar — animate after a tiny delay so CSS transition fires
  const conf = data.confidence ?? 0;
  confidenceText.textContent = `${conf}%`;

  // Colour the bar based on confidence level
  if (conf >= 70) {
    confidenceBar.style.background = 'linear-gradient(90deg, #22c55e, #16a34a)';
  } else if (conf >= 40) {
    confidenceBar.style.background = 'linear-gradient(90deg, #f59e0b, #d97706)';
  } else {
    confidenceBar.style.background = 'linear-gradient(90deg, #ef4444, #dc2626)';
  }

  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      confidenceBar.style.width = `${Math.min(conf, 100)}%`;
    });
  });

  // Scroll result into view smoothly
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ── HELPERS ─────────────────────────────────────────────────────
function setLoading(isLoading) {
  analyseBtn.disabled = isLoading;
  btnText.classList.toggle('hidden', isLoading);
  btnSpinner.classList.toggle('hidden', !isLoading);
}

function resetToUploadState() {
  selectedFile = null;
  fileInput.value = '';
  previewImg.src = '';

  dropZoneContent.classList.remove('hidden');
  previewWrapper.classList.add('hidden');

  analyseBtn.disabled = true;
  resultCard.classList.add('hidden');
}

let toastTimer = null;
function showToast(message) {
  toast.textContent = message;
  toast.classList.remove('hidden');

  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.classList.add('hidden');
  }, 4000);
}
