// ============================================================
// GANTI dengan URL backend Render/Koyeb/Fly.io/Railway Anda
// Contoh: "https://kvasir-backend.onrender.com"
// Tanpa garis miring di akhir.
// ============================================================
const API_URL = "http://127.0.0.1:8000";

const ALLOWED_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".jfif"];
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB

const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const previewImage = document.getElementById("previewImage");
const predictBtn = document.getElementById("predictBtn");
const resetBtn = document.getElementById("resetBtn");
const errorBox = document.getElementById("errorBox");

const oodModeCard = document.getElementById("oodModeCard");
const oodModeTitle = document.getElementById("oodModeTitle");
const oodConfigParams = document.getElementById("oodConfigParams");
const manualThresholds = document.getElementById("manualThresholds");
const thresholdNotice = document.getElementById("thresholdNotice");
const confThreshold = document.getElementById("confThreshold");
const entThreshold = document.getElementById("entThreshold");
const confVal = document.getElementById("confVal");
const entVal = document.getElementById("entVal");

const backendStatus = document.getElementById("backendStatus");
const resultPlaceholder = document.getElementById("resultPlaceholder");
const resultContent = document.getElementById("resultContent");
const verdictBadge = document.getElementById("verdictBadge");
const resultMessage = document.getElementById("resultMessage");
const invalidHint = document.getElementById("invalidHint");
const metricsRow = document.getElementById("metricsRow");
const predClass = document.getElementById("predClass");
const predConf = document.getElementById("predConf");
const predEnt = document.getElementById("predEnt");
const oodScoresBox = document.getElementById("oodScoresBox");
const probSection = document.getElementById("probSection");
const probNote = document.getElementById("probNote");
const probBars = document.getElementById("probBars");
const gradcamSection = document.getElementById("gradcamSection");
const gradcamImage = document.getElementById("gradcamImage");

const CLASS_LABELS = {
  "esophagitis": "Esophagitis",
  "normal-cecum": "Normal-Cecum",
  "ulcerative-colitis": "Ulcerative-Colitis",
};

let selectedFile = null;
let isCalibratedMode = false;
let oodConfig = null;
let healthSynced = false;
let healthRetried = false;

// Slider live values (aktif hanya saat mode fallback)
confThreshold.addEventListener("input", () => {
  confVal.textContent = Number(confThreshold.value).toFixed(2);
});
entThreshold.addEventListener("input", () => {
  entVal.textContent = Number(entThreshold.value).toFixed(2);
});

// Sinkronisasi kartu mode OOD vs slider manual berdasarkan /health
function applyThresholdMode(healthData) {
  if (healthData?.ood_loaded && healthData?.ood_config) {
    isCalibratedMode = true;
    oodConfig = healthData.ood_config;

    manualThresholds.classList.add("hidden");
    confThreshold.disabled = true;
    entThreshold.disabled = true;

    oodModeTitle.textContent = "Mode OOD Terkalibrasi Aktif";
    oodConfigParams.innerHTML = "";

    const chips = [];
    if (oodConfig.knn_threshold !== null && oodConfig.knn_threshold !== undefined) {
      chips.push(`k-NN ≤ ${Number(oodConfig.knn_threshold).toFixed(4)}`);
    }
    if (oodConfig.energy_threshold !== null && oodConfig.energy_threshold !== undefined) {
      chips.push(`Energy ≤ ${Number(oodConfig.energy_threshold).toFixed(4)}`);
    }
    if (oodConfig.mahal_threshold !== null && oodConfig.mahal_threshold !== undefined) {
      chips.push(`Mahal ≤ ${Number(oodConfig.mahal_threshold).toFixed(4)}`);
    }
    if (Number.isFinite(Number(oodConfig.temperature))) {
      chips.push(`T = ${Number(oodConfig.temperature).toFixed(4)}`);
    }

    for (const label of chips) {
      const span = document.createElement("span");
      span.className = "ood-param-chip";
      span.textContent = label;
      oodConfigParams.appendChild(span);
    }

    oodModeCard.classList.remove("hidden");
    backendStatus.textContent = "Backend Aktif · OOD Kalibrasi";
    backendStatus.className = "status-pill ok";
  } else {
    isCalibratedMode = false;
    oodConfig = null;

    oodModeCard.classList.add("hidden");
    manualThresholds.classList.remove("hidden");
    confThreshold.disabled = false;
    entThreshold.disabled = false;
    thresholdNotice.textContent =
      "Mode fallback aktif (artefak OOD tidak dimuat). Slider manual digunakan.";

    backendStatus.textContent = "Backend Aktif · Fallback";
    backendStatus.className = "status-pill ok";
  }
}

// Cek kesehatan backend (dengan timeout 15 detik & 1x retry otomatis)
async function checkBackend() {
  backendStatus.textContent = "Memeriksa backend...";
  backendStatus.className = "status-pill checking";
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 15000);
    const res = await fetch(`${API_URL}/health`, { signal: controller.signal });
    clearTimeout(timeout);

    if (!res.ok) throw new Error("Non-OK");
    const data = await res.json();
    if (data.status === "ok" && data.model_loaded) {
      healthSynced = true;
      healthRetried = false;
      applyThresholdMode(data);
      return true;
    } else {
      healthSynced = false;
      backendStatus.textContent = "Model belum siap";
      backendStatus.className = "status-pill warn";
      thresholdNotice.textContent = "Model di backend belum siap.";
      return false;
    }
  } catch (err) {
    healthSynced = false;
    backendStatus.textContent = "Backend tidur / belum terhubung";
    backendStatus.className = "status-pill warn";
    thresholdNotice.textContent =
      "Backend belum merespons (mungkin sedang bangun 30–60 detik). Status mode OOD akan disinkronkan otomatis saat terhubung.";
    if (!healthRetried) {
      healthRetried = true;
      setTimeout(() => {
        if (!healthSynced) checkBackend();
      }, 10000);
    }
    return false;
  }
}

// Validasi file di sisi klien (ekstensi + MIME + ukuran)
function validateImageFile(file) {
  const lowerName = (file.name || "").toLowerCase();
  const extOk = ALLOWED_EXTS.some((ext) => lowerName.endsWith(ext));
  const mimeOk = Boolean(file.type && file.type.startsWith("image/"));

  if (!extOk && !mimeOk) {
    return "Format tidak didukung. Pilih file JPG, PNG, WebP, atau JFIF.";
  }
  if (file.size === 0) {
    return "File gambar kosong.";
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return "Ukuran file melebihi batas maksimal 10 MB.";
  }
  return null;
}

function clearResultPanel(placeholderHtml) {
  resultPlaceholder.innerHTML =
    placeholderHtml || "Unggah gambar lalu klik <strong>Klasifikasikan</strong>.";
  resultPlaceholder.classList.remove("hidden");
  resultContent.classList.add("hidden");
  gradcamSection.classList.add("hidden");
  gradcamImage.src = "";
  oodScoresBox.innerHTML = "";
  oodScoresBox.classList.add("hidden");
  invalidHint.classList.add("hidden");
  probSection.classList.remove("hidden", "muted");
  probNote.classList.add("hidden");
  metricsRow.classList.remove("muted");
}

// Penanganan file
function setFile(file) {
  if (!file) return;
  const validationErr = validateImageFile(file);
  if (validationErr) {
    showError(validationErr);
    return;
  }

  selectedFile = file;
  hideError();
  clearResultPanel("Gambar siap. Klik <strong>Klasifikasikan</strong> untuk memproses.");

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewImage.classList.remove("hidden");
  };
  reader.readAsDataURL(file);

  predictBtn.disabled = false;
  resetBtn.disabled = false;
}

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", (e) => {
  setFile(e.target.files[0]);
});

["dragenter", "dragover"].forEach((evt) => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((evt) => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
  });
});

dropZone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  setFile(file);
});

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function hideError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function resetUI() {
  selectedFile = null;
  fileInput.value = "";
  previewImage.src = "";
  previewImage.classList.add("hidden");
  predictBtn.disabled = true;
  resetBtn.disabled = true;
  hideError();
  clearResultPanel();
}

resetBtn.addEventListener("click", resetUI);

// Render bar probabilitas
function renderProbabilities(probs) {
  probBars.innerHTML = "";
  for (const [key, label] of Object.entries(CLASS_LABELS)) {
    const value = Number(probs[key] || 0);
    const pctNum = Math.max(0, Math.min(value * 100, 100));
    const pctText = pctNum.toFixed(2);

    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <div class="prob-head">
        <span>${label}</span>
        <span>${pctText}%</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width:${pctNum}%"></div>
      </div>
    `;
    probBars.appendChild(row);
  }
}

// Render skor OOD (k-NN & Energy) dibanding ambang batas aktif
function renderOodScores(oodScores, reason) {
  oodScoresBox.innerHTML = "";
  if (!oodScores) {
    oodScoresBox.classList.add("hidden");
    return;
  }

  const chips = [];
  const knnVal = oodScores.knn_distance;
  const knnThr = oodConfig?.knn_threshold;
  if (knnVal !== null && knnVal !== undefined && Number.isFinite(Number(knnVal))) {
    const over = knnThr !== null && knnThr !== undefined && Number(knnVal) > Number(knnThr);
    const text =
      knnThr !== null && knnThr !== undefined
        ? `k-NN: ${Number(knnVal).toFixed(4)} (batas ≤ ${Number(knnThr).toFixed(4)})`
        : `k-NN: ${Number(knnVal).toFixed(4)}`;
    chips.push({ text, cls: over || reason === "ood_knn_distance" ? "triggered" : "passed" });
  }

  const engVal = oodScores.energy;
  const engThr = oodConfig?.energy_threshold;
  if (engVal !== null && engVal !== undefined && Number.isFinite(Number(engVal))) {
    const over = engThr !== null && engThr !== undefined && Number(engVal) > Number(engThr);
    const text =
      engThr !== null && engThr !== undefined
        ? `Energy: ${Number(engVal).toFixed(4)} (batas ≤ ${Number(engThr).toFixed(4)})`
        : `Energy: ${Number(engVal).toFixed(4)}`;
    chips.push({ text, cls: over || reason === "high_energy" ? "triggered" : "passed" });
  }

  if (chips.length === 0) {
    oodScoresBox.classList.add("hidden");
    return;
  }

  for (const item of chips) {
    const span = document.createElement("span");
    span.className = `ood-score-chip ${item.cls}`;
    span.textContent = item.text;
    oodScoresBox.appendChild(span);
  }
  oodScoresBox.classList.remove("hidden");
}

// Render hasil prediksi
function renderResult(data) {
  resultPlaceholder.classList.add("hidden");
  resultContent.classList.remove("hidden");

  const accepted = data.status === "accepted";
  const isInvalid = !accepted && data.rejection_reason === "invalid_image";

  // Reset class dinamis terlebih dulu
  invalidHint.classList.add("hidden");
  metricsRow.classList.remove("muted");
  probSection.classList.remove("hidden", "muted");
  probNote.classList.add("hidden");

  resultMessage.textContent = data.message || "";

  if (accepted) {
    verdictBadge.textContent = "DITERIMA";
    verdictBadge.className = "verdict accepted";

    predClass.textContent = CLASS_LABELS[data.predicted_class] || data.predicted_class;
    predConf.textContent = `${(Number(data.confidence || 0) * 100).toFixed(2)}%`;
    predEnt.textContent = Number(data.entropy || 0).toFixed(4);

    renderOodScores(data.ood_scores, null);
    renderProbabilities(data.probabilities || {});

    if (data.gradcam_base64) {
      gradcamSection.classList.remove("hidden");
      gradcamImage.src = `data:image/jpeg;base64,${data.gradcam_base64}`;
    } else {
      gradcamSection.classList.add("hidden");
      gradcamImage.src = "";
    }
    return;
  }

  // Kondisi ditolak: gambar tidak valid (gelap/polos/terlalu kecil)
  gradcamSection.classList.add("hidden");
  gradcamImage.src = "";

  if (isInvalid) {
    verdictBadge.textContent = "DITOLAK (Gambar Tidak Valid)";
    verdictBadge.className = "verdict invalid";
    invalidHint.classList.remove("hidden");

    predClass.textContent = "-";
    predConf.textContent = "-";
    predEnt.textContent = "-";
    metricsRow.classList.add("muted");

    oodScoresBox.innerHTML = "";
    oodScoresBox.classList.add("hidden");
    probSection.classList.add("hidden");
    return;
  }

  // Kondisi ditolak: OOD / di luar domain 3 kelas
  verdictBadge.textContent = "DITOLAK (Di Luar Domain 3 Kelas)";
  verdictBadge.className = "verdict rejected";

  predClass.textContent = "-";
  predConf.textContent = `${(Number(data.confidence || 0) * 100).toFixed(2)}%`;
  predEnt.textContent = Number(data.entropy || 0).toFixed(4);
  metricsRow.classList.add("muted");

  renderOodScores(data.ood_scores, data.rejection_reason);
  renderProbabilities(data.probabilities || {});

  const tempVal = Number(data.ood_scores?.temperature ?? oodConfig?.temperature);
  const tempLabel = Number.isFinite(tempVal) && tempVal !== 1 ? ` (T = ${tempVal.toFixed(4)})` : "";
  probSection.classList.add("muted");
  probNote.textContent =
    `Skor softmax hanya ditampilkan sebagai referensi internal${tempLabel} dan ` +
    `tidak valid sebagai prediksi karena gambar ditolak oleh detektor OOD.`;
  probNote.classList.remove("hidden");
}

// Prediksi
predictBtn.addEventListener("click", async () => {
  if (!selectedFile) {
    showError("Silakan pilih gambar terlebih dahulu.");
    return;
  }

  hideError();
  predictBtn.disabled = true;
  predictBtn.textContent = healthSynced
    ? "Memproses..."
    : "Membangunkan server & memproses...";

  const formData = new FormData();
  formData.append("file", selectedFile);
  if (!isCalibratedMode) {
    formData.append("confidence_threshold", confThreshold.value);
    formData.append("entropy_threshold", entThreshold.value);
  }

  try {
    const res = await fetch(`${API_URL}/predict`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      let errDetail = `HTTP ${res.status}`;
      try {
        const errJson = await res.json();
        if (errJson.detail) errDetail = errJson.detail;
      } catch (_) {}
      throw new Error(errDetail);
    }

    const data = await res.json();

    // Sinkronkan /health dulu bila baru bangun dari cold start agar chip batas OOD lengkap sejak prediksi pertama
    if (!healthSynced) {
      await checkBackend();
    }
    renderResult(data);

    if (isCalibratedMode) {
      backendStatus.textContent = "Backend Aktif · OOD Kalibrasi";
      backendStatus.className = "status-pill ok";
    } else {
      backendStatus.textContent = "Backend Aktif · Fallback";
      backendStatus.className = "status-pill ok";
    }
  } catch (err) {
    showError(
      `Gagal memproses gambar: ${err.message}. ` +
      `Jika backend hosting gratis sedang tidur, tunggu 30–60 detik lalu coba lagi.`
    );
  } finally {
    predictBtn.disabled = !selectedFile;
    predictBtn.textContent = "Klasifikasikan";
  }
});

// Inisialisasi
checkBackend();