const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const MODE_LABELS = {
  isl: "ISL (Indian Sign)",
  asl: "ASL (American Sign)",
  universal: "Universal Gestures",
  auto: "Auto-Detect (Beta)",
};

const state = {
  signMode: localStorage.getItem("signbridge_mode") || "",
  targetLang: localStorage.getItem("signbridge_lang") || "hi",
  translateMode: localStorage.getItem("signbridge_tmode") || "auto",
  languages: [],
  englishText: "",
  translatedText: "",
  lastTokenWasLetter: false,
  mirrored: true,
  fontScale: 1.85,
  cameraRunning: false,
  stream: null,
  handLandmarker: null,
  ws: null,
  lastSentMs: 0,
  currentAudio: null,
  autoSpeakTimer: null,
  healthData: null,
  trainingActive: false,
  trainingFrames: [],
  trainingTargetCount: 25,
};

const el = {
  webcam: document.getElementById("webcam"),
  overlay: document.getElementById("overlay"),
  handBadge: document.getElementById("handBadge"),
  activeModeBadge: document.getElementById("activeModeBadge"),
  liveSignLabel: document.getElementById("liveSignLabel"),
  liveSignMeta: document.getElementById("liveSignMeta"),
  holdFill: document.getElementById("holdFill"),
  holdRingFg: document.getElementById("holdRingFg"),
  cameraEmptyState: document.getElementById("cameraEmptyState"),
  cameraToggleBtn: document.getElementById("cameraToggleBtn"),
  cameraToggleLabel: document.getElementById("cameraToggleLabel"),
  mirrorToggleBtn: document.getElementById("mirrorToggleBtn"),
  mirrorToggleLabel: document.getElementById("mirrorToggleLabel"),
  openOnboardingBtn: document.getElementById("openOnboardingBtn"),
  languageSelect: document.getElementById("languageSelect"),
  translateModeSelect: document.getElementById("translateModeSelect"),
  translatedOutput: document.getElementById("translatedOutput"),
  englishTranscript: document.getElementById("englishTranscript"),
  ttsSupportBadge: document.getElementById("ttsSupportBadge"),
  speakBtn: document.getElementById("speakBtn"),
  speakBtnLabel: document.getElementById("speakBtnLabel"),
  autoSpeakToggle: document.getElementById("autoSpeakToggle"),
  spaceBtn: document.getElementById("spaceBtn"),
  backspaceBtn: document.getElementById("backspaceBtn"),
  copyBtn: document.getElementById("copyBtn"),
  copyBtnLabel: document.getElementById("copyBtnLabel"),
  clearBtn: document.getElementById("clearBtn"),
  showScreenBtn: document.getElementById("showScreenBtn"),
  showScreenModal: document.getElementById("showScreenModal"),
  showScreenText: document.getElementById("showScreenText"),
  showScreenSub: document.getElementById("showScreenSub"),
  showScreenSpeakBtn: document.getElementById("showScreenSpeakBtn"),
  closeShowScreenBtn: document.getElementById("closeShowScreenBtn"),
  fontUpBtn: document.getElementById("fontUpBtn"),
  fontDownBtn: document.getElementById("fontDownBtn"),
  contrastBtn: document.getElementById("contrastBtn"),
  modelStatusBtn: document.getElementById("modelStatusBtn"),
  serverDot: document.getElementById("serverDot"),
  serverStatusText: document.getElementById("serverStatusText"),
  onboardingModal: document.getElementById("onboardingModal"),
  statusModal: document.getElementById("statusModal"),
  statusModalBody: document.getElementById("statusModalBody"),
  closeStatusModalBtn: document.getElementById("closeStatusModalBtn"),
  openTrainBtn: document.getElementById("openTrainBtn"),
  trainModal: document.getElementById("trainModal"),
  closeTrainModalBtn: document.getElementById("closeTrainModalBtn"),
  trainModeSelect: document.getElementById("trainModeSelect"),
  trainLabelInput: document.getElementById("trainLabelInput"),
  recordTrainBtn: document.getElementById("recordTrainBtn"),
  resetCustomBtn: document.getElementById("resetCustomBtn"),
  trainProgressFill: document.getElementById("trainProgressFill"),
  trainStatusMsg: document.getElementById("trainStatusMsg"),
  trainedSignsList: document.getElementById("trainedSignsList"),
};

const ctx = el.overlay.getContext("2d");
const frameCanvas = document.createElement("canvas");
const frameCtx = frameCanvas.getContext("2d");
const cropCanvas = document.createElement("canvas");
cropCanvas.width = 224;
cropCanvas.height = 224;
const cropCtx = cropCanvas.getContext("2d");

async function init() {
  bindUI();
  await Promise.all([loadHealth(), loadLanguages()]);

  if (!state.signMode || !MODE_LABELS[state.signMode]) {
    el.onboardingModal.hidden = false;
  } else {
    setSignMode(state.signMode);
  }
}

function bindUI() {
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setSignMode(btn.dataset.mode));
  });

  document.querySelectorAll("[data-pick-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setSignMode(btn.dataset.pickMode);
      el.onboardingModal.hidden = true;
    });
  });

  el.openOnboardingBtn.addEventListener("click", () => {
    el.onboardingModal.hidden = false;
  });

  el.cameraToggleBtn.addEventListener("click", () => {
    if (state.cameraRunning) {
      stopCamera();
    } else {
      startCamera();
    }
  });

  el.mirrorToggleBtn.addEventListener("click", () => {
    state.mirrored = !state.mirrored;
    el.webcam.classList.toggle("mirrored", state.mirrored);
    el.overlay.classList.toggle("mirrored", state.mirrored);
    el.mirrorToggleLabel.textContent = `Mirror: ${state.mirrored ? "On" : "Off"}`;
  });

  el.languageSelect.addEventListener("change", () => {
    state.targetLang = el.languageSelect.value;
    localStorage.setItem("signbridge_lang", state.targetLang);
    updateTtsBadge();
    refreshTranslation();
  });

  el.translateModeSelect.value = state.translateMode;
  el.translateModeSelect.addEventListener("change", () => {
    state.translateMode = el.translateModeSelect.value;
    localStorage.setItem("signbridge_tmode", state.translateMode);
    refreshTranslation();
  });

  el.speakBtn.addEventListener("click", () => speakCurrentText());

  el.spaceBtn.addEventListener("click", () => {
    if (state.englishText && !state.englishText.endsWith(" ")) {
      state.englishText += " ";
      state.lastTokenWasLetter = false;
      refreshTranslation();
    }
  });

  el.backspaceBtn.addEventListener("click", () => {
    if (!state.englishText) return;
    state.englishText = state.englishText.slice(0, -1);
    state.lastTokenWasLetter = false;
    refreshTranslation();
  });

  el.clearBtn.addEventListener("click", () => {
    state.englishText = "";
    state.translatedText = "";
    state.lastTokenWasLetter = false;
    renderTranscript();
  });

  el.copyBtn.addEventListener("click", async () => {
    const text = state.translatedText || state.englishText;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      const orig = el.copyBtnLabel.textContent;
      el.copyBtnLabel.textContent = "Copied";
      setTimeout(() => { el.copyBtnLabel.textContent = orig; }, 1200);
    } catch (_) {
      // Ignore clipboard errors in restricted contexts
    }
  });

  el.showScreenBtn.addEventListener("click", () => {
    syncShowScreenModal();
    el.showScreenModal.hidden = false;
  });

  el.closeShowScreenBtn.addEventListener("click", () => {
    el.showScreenModal.hidden = true;
  });

  el.showScreenSpeakBtn.addEventListener("click", () => speakCurrentText());

  document.querySelectorAll(".phrase-chip[data-phrase]").forEach((chip) => {
    chip.addEventListener("click", () => {
      appendToken(chip.dataset.phrase, true);
    });
  });

  el.fontUpBtn.addEventListener("click", () => adjustFont(0.25));
  el.fontDownBtn.addEventListener("click", () => adjustFont(-0.25));

  el.contrastBtn.addEventListener("click", () => {
    const active = document.documentElement.getAttribute("data-theme") === "high-contrast";
    document.documentElement.setAttribute("data-theme", active ? "" : "high-contrast");
    el.contrastBtn.setAttribute("aria-pressed", String(!active));
  });

  el.modelStatusBtn.addEventListener("click", async () => {
    await loadHealth();
    renderStatusModal();
    el.statusModal.hidden = false;
  });

  el.closeStatusModalBtn.addEventListener("click", () => {
    el.statusModal.hidden = true;
  });

  // Train / Calibrate modal bindings
  el.openTrainBtn.addEventListener("click", async () => {
    if (state.signMode === "isl" || state.signMode === "asl") {
      el.trainModeSelect.value = state.signMode;
    }
    el.trainModal.hidden = false;
    await loadCustomSigns();
  });

  el.closeTrainModalBtn.addEventListener("click", () => {
    state.trainingActive = false;
    el.trainModal.hidden = true;
  });

  el.trainModeSelect.addEventListener("change", () => loadCustomSigns());

  document.querySelectorAll(".train-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      el.trainLabelInput.value = btn.dataset.trainLabel || "";
    });
  });

  el.recordTrainBtn.addEventListener("click", () => startCalibrationRecording());

  el.resetCustomBtn.addEventListener("click", async () => {
    const mode = el.trainModeSelect.value;
    await fetch(`/api/custom/${mode}`, { method: "DELETE" });
    el.trainStatusMsg.textContent = `Cleared all custom ${mode.toUpperCase()} signs.`;
    await loadCustomSigns();
  });
}

function adjustFont(delta) {
  state.fontScale = Math.min(3.2, Math.max(1.2, state.fontScale + delta));
  document.documentElement.style.setProperty("--transcript-size", `${state.fontScale}rem`);
}

function setSignMode(mode) {
  state.signMode = mode;
  localStorage.setItem("signbridge_mode", mode);
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  el.activeModeBadge.textContent = MODE_LABELS[mode] || mode.toUpperCase();
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "set_mode", mode }));
  }
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    state.healthData = data;
    el.serverDot.classList.add("ready");
    el.serverStatusText.textContent = "Models Ready";
  } catch (_) {
    el.serverDot.classList.add("error");
    el.serverStatusText.textContent = "Server Offline";
  }
}

async function loadLanguages() {
  try {
    const res = await fetch("/api/languages");
    const data = await res.json();
    state.languages = data.languages || [];
    el.languageSelect.innerHTML = "";
    state.languages.forEach((lang) => {
      const opt = document.createElement("option");
      opt.value = lang.code;
      opt.textContent = `${lang.native_name} — ${lang.name}`;
      el.languageSelect.appendChild(opt);
    });
    if (state.languages.some((l) => l.code === state.targetLang)) {
      el.languageSelect.value = state.targetLang;
    } else {
      state.targetLang = "hi";
      el.languageSelect.value = "hi";
    }
    updateTtsBadge();
  } catch (_) {
    el.languageSelect.innerHTML = '<option value="en">English</option>';
  }
}

function updateTtsBadge() {
  const cfg = state.languages.find((l) => l.code === state.targetLang);
  if (!cfg) return;
  if (cfg.has_server_tts) {
    el.ttsSupportBadge.textContent = "Neural Voice Ready";
    el.ttsSupportBadge.classList.remove("warn");
  } else {
    el.ttsSupportBadge.textContent = "Text / Browser Voice";
    el.ttsSupportBadge.classList.add("warn");
  }
}

async function loadCustomSigns() {
  const mode = el.trainModeSelect.value;
  try {
    const res = await fetch(`/api/custom/${mode}`);
    const data = await res.json();
    renderCustomSigns(data.counts || {});
  } catch (_) {
    el.trainedSignsList.textContent = "Could not load custom signs.";
  }
}

function renderCustomSigns(counts) {
  const entries = Object.entries(counts);
  if (!entries.length) {
    el.trainedSignsList.textContent = "No custom signs trained yet.";
    return;
  }
  el.trainedSignsList.innerHTML = "";
  entries.sort((a, b) => a[0].localeCompare(b[0])).forEach(([label, count]) => {
    const tag = document.createElement("span");
    tag.className = "trained-tag";
    const text = document.createElement("span");
    text.textContent = `${label} (${count})`;
    const del = document.createElement("button");
    del.type = "button";
    del.title = `Delete ${label}`;
    del.textContent = "×";
    del.addEventListener("click", async () => {
      const mode = el.trainModeSelect.value;
      await fetch(`/api/custom/${mode}/${encodeURIComponent(label)}`, { method: "DELETE" });
      await loadCustomSigns();
    });
    tag.append(text, del);
    el.trainedSignsList.appendChild(tag);
  });
}

async function startCalibrationRecording() {
  const label = el.trainLabelInput.value.trim();
  if (!label) {
    el.trainStatusMsg.textContent = "Enter a sign or word label first (e.g. Hello, A, Water).";
    return;
  }
  if (!state.cameraRunning) {
    el.trainStatusMsg.textContent = "Starting camera…";
    await startCamera();
    if (!state.cameraRunning) {
      el.trainStatusMsg.textContent = "Camera is required to record training frames.";
      return;
    }
  }

  state.trainingFrames = [];
  state.trainingActive = true;
  el.recordTrainBtn.disabled = true;
  el.trainProgressFill.style.width = "0%";
  el.trainStatusMsg.textContent = `Hold "${label}" steadily in view of the camera…`;
}

async function finishCalibrationRecording() {
  state.trainingActive = false;
  const mode = el.trainModeSelect.value;
  const label = el.trainLabelInput.value.trim();
  el.trainStatusMsg.textContent = `Training "${label}" for ${mode.toUpperCase()}…`;

  try {
    const res = await fetch("/api/custom/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode,
        label,
        frames: state.trainingFrames,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      el.trainStatusMsg.textContent = data.detail || "Training failed.";
    } else {
      el.trainStatusMsg.textContent = `Trained "${data.label}" (${data.added} frames). Switch mode to ${mode.toUpperCase()} to use it immediately!`;
      renderCustomSigns(data.counts || {});
    }
  } catch (_) {
    el.trainStatusMsg.textContent = "Network error while training custom sign.";
  } finally {
    el.recordTrainBtn.disabled = false;
  }
}

async function ensureHandLandmarker() {
  if (state.handLandmarker) return state.handLandmarker;

  let visionModule;
  let wasmBase;
  try {
    visionModule = await import("/static/vendor/mediapipe/vision_bundle.mjs");
    wasmBase = "/static/vendor/mediapipe/wasm";
  } catch (_) {
    visionModule = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm");
    wasmBase = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
  }

  const { FilesetResolver, HandLandmarker } = visionModule;
  const filesetResolver = await FilesetResolver.forVisionTasks(wasmBase);

  try {
    state.handLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
      baseOptions: {
        modelAssetPath: "/models/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
  } catch (_) {
    state.handLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
      baseOptions: {
        modelAssetPath: "/models/hand_landmarker.task",
        delegate: "CPU",
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
  }
  return state.handLandmarker;
}

function connectWebSocket() {
  if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
    return;
  }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  state.ws = new WebSocket(`${proto}://${location.host}/ws/recognize`);
  state.ws.onopen = () => {
    if (state.signMode) {
      state.ws.send(JSON.stringify({ type: "set_mode", mode: state.signMode }));
    }
  };
  state.ws.onmessage = (event) => {
    const payload = JSON.parse(event.data);
    handleRecognitionMessage(payload);
  };
}

function setHoldVisual(progress) {
  const clamped = Math.max(0, Math.min(1, progress || 0));
  el.holdFill.style.width = `${Math.round(clamped * 100)}%`;
  if (el.holdRingFg) {
    const circumference = 94.25;
    el.holdRingFg.style.strokeDashoffset = String(circumference * (1 - clamped));
  }
}

function handleRecognitionMessage(msg) {
  if (msg.live_label) {
    const pct = Math.round((msg.confidence || 0) * 100);
    const tag = msg.detected_mode ? ` [${msg.detected_mode.toUpperCase()}]` : "";
    el.liveSignLabel.textContent = `${msg.live_label}${tag}`;
    el.liveSignMeta.textContent = `${pct}% confidence`;
  } else {
    el.liveSignLabel.textContent = "Listening for sign…";
    el.liveSignMeta.textContent = "Hold steady to add word";
  }

  setHoldVisual(msg.hold_progress || 0);

  if (msg.committed_token) {
    appendToken(msg.committed_token, false);
  }
}

function appendToken(token, forceSpace) {
  const clean = String(token || "").trim();
  if (!clean) return;
  const isSingleLetter = /^[A-Za-z0-9]$/.test(clean) && !forceSpace;

  if (!state.englishText) {
    state.englishText = clean;
  } else if (isSingleLetter && state.lastTokenWasLetter && !state.englishText.endsWith(" ")) {
    state.englishText += clean;
  } else {
    state.englishText = state.englishText.trimEnd() + " " + clean;
  }
  state.lastTokenWasLetter = isSingleLetter;

  refreshTranslation().then(() => {
    if (el.autoSpeakToggle.checked) {
      clearTimeout(state.autoSpeakTimer);
      state.autoSpeakTimer = setTimeout(() => speakCurrentText(), 500);
    }
  });
}

async function refreshTranslation() {
  renderTranscript();
  if (!state.englishText.trim()) {
    state.translatedText = "";
    renderTranscript();
    return;
  }

  try {
    const res = await fetch("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: state.englishText,
        target_lang: state.targetLang,
        mode: state.translateMode,
      }),
    });
    const data = await res.json();
    state.translatedText = data.translated_text || state.englishText;
    renderTranscript(data.warning);
  } catch (_) {
    state.translatedText = state.englishText;
    renderTranscript("Translation offline fallback active.");
  }
}

function renderTranscript(warning) {
  const eng = state.englishText.trim();
  el.englishTranscript.textContent = eng ? `Signed (EN): ${eng}` : "Signed (EN): —";

  const out = (state.translatedText || eng).trim();
  if (out) {
    el.translatedOutput.textContent = out;
    el.translatedOutput.classList.remove("translated-placeholder");
  } else {
    el.translatedOutput.textContent = "Your signed words will appear here…";
    el.translatedOutput.classList.add("translated-placeholder");
  }

  if (warning) {
    el.ttsSupportBadge.textContent = warning;
    el.ttsSupportBadge.classList.add("warn");
  } else {
    updateTtsBadge();
  }
  syncShowScreenModal();
}

function syncShowScreenModal() {
  const eng = state.englishText.trim();
  const out = (state.translatedText || eng).trim();
  el.showScreenText.textContent = out || "Your signed words will appear here…";
  el.showScreenSub.textContent = eng ? `Signed (EN): ${eng}` : "Signed (EN): —";
}

async function speakCurrentText() {
  const textToSpeak = (state.translatedText || state.englishText).trim();
  if (!textToSpeak) return;

  setSpeakingVisual(true);
  try {
    const res = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: textToSpeak,
        target_lang: state.targetLang,
        prefer_offline: state.translateMode === "offline",
      }),
    });

    const contentType = res.headers.get("content-type") || "";
    if (contentType.startsWith("audio/")) {
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      if (state.currentAudio) {
        state.currentAudio.pause();
      }
      const audio = new Audio(url);
      state.currentAudio = audio;
      audio.onended = () => {
        setSpeakingVisual(false);
        URL.revokeObjectURL(url);
      };
      audio.onerror = () => {
        setSpeakingVisual(false);
        URL.revokeObjectURL(url);
      };
      await audio.play();
      return;
    }

    const fallback = await res.json();
    if (fallback.mode === "browser_fallback" && "speechSynthesis" in window) {
      const utter = new SpeechSynthesisUtterance(textToSpeak);
      utter.lang = fallback.bcp47 || "en-IN";
      utter.onend = () => setSpeakingVisual(false);
      utter.onerror = () => setSpeakingVisual(false);
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(utter);
      return;
    }
    setSpeakingVisual(false);
  } catch (_) {
    if ("speechSynthesis" in window) {
      const utter = new SpeechSynthesisUtterance(textToSpeak);
      utter.onend = () => setSpeakingVisual(false);
      utter.onerror = () => setSpeakingVisual(false);
      window.speechSynthesis.speak(utter);
    } else {
      setSpeakingVisual(false);
    }
  }
}

function setSpeakingVisual(active) {
  el.speakBtn.classList.toggle("speaking", active);
  el.speakBtnLabel.textContent = active ? "Speaking Aloud…" : "Speak Aloud";
}

async function startCamera() {
  try {
    el.cameraToggleBtn.disabled = true;
    el.cameraToggleLabel.textContent = "Starting…";
    await ensureHandLandmarker();
    connectWebSocket();

    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    el.webcam.srcObject = state.stream;
    await el.webcam.play();

    el.overlay.width = el.webcam.videoWidth || 640;
    el.overlay.height = el.webcam.videoHeight || 480;

    state.cameraRunning = true;
    el.cameraEmptyState.hidden = true;
    el.cameraToggleLabel.textContent = "Stop Camera";
    el.cameraToggleBtn.disabled = false;
    requestAnimationFrame(processVideoLoop);
  } catch (err) {
    el.cameraToggleBtn.disabled = false;
    el.cameraToggleLabel.textContent = "Start Camera";
    el.handBadge.textContent = "Camera unavailable";
    el.liveSignLabel.textContent = "Allow camera access to begin";
    el.liveSignMeta.textContent = err.message || "Permission denied";
  }
}

function stopCamera() {
  state.cameraRunning = false;
  state.trainingActive = false;
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  el.webcam.srcObject = null;
  ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);
  el.cameraEmptyState.hidden = false;
  el.handBadge.textContent = "Camera Off";
  el.handBadge.classList.remove("active");
  setHoldVisual(0);
  el.cameraToggleLabel.textContent = "Start Camera";
}

function extractCrispHandCrop(handLandmarks) {
  const vw = el.webcam.videoWidth || 640;
  const vh = el.webcam.videoHeight || 480;
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (const lm of handLandmarks) {
    if (lm.x < minX) minX = lm.x;
    if (lm.x > maxX) maxX = lm.x;
    if (lm.y < minY) minY = lm.y;
    if (lm.y > maxY) maxY = lm.y;
  }
  const bw = Math.max((maxX - minX) * vw, 32);
  const bh = Math.max((maxY - minY) * vh, 32);
  const side = Math.max(bw, bh) * 1.56;
  const cx = ((minX + maxX) * 0.5) * vw;
  const cy = ((minY + maxY) * 0.5) * vh;
  const sx = Math.max(0, Math.min(vw - side, cx - side * 0.5));
  const sy = Math.max(0, Math.min(vh - side, cy - side * 0.5));
  const sSide = Math.min(side, vw - sx, vh - sy);
  if (sSide <= 4) return null;

  cropCtx.save();
  cropCtx.clearRect(0, 0, 224, 224);
  if (state.mirrored) {
    cropCtx.translate(224, 0);
    cropCtx.scale(-1, 1);
  }
  cropCtx.drawImage(el.webcam, sx, sy, sSide, sSide, 0, 0, 224, 224);
  cropCtx.restore();
  return cropCanvas.toDataURL("image/jpeg", 0.85).split(",")[1];
}

function processVideoLoop() {
  if (!state.cameraRunning || !state.handLandmarker) return;

  if (el.webcam.readyState >= 2) {
    const now = performance.now();
    const results = state.handLandmarker.detectForVideo(el.webcam, now);
    const hands = results.landmarks || [];
    const handedness = (results.handedness || []).map((h) => h[0]?.categoryName || "Unknown");

    drawHands(hands);

    if (hands.length > 0) {
      el.handBadge.textContent = hands.length === 1 ? "1 Hand Tracked" : "2 Hands Tracked";
      el.handBadge.classList.add("active");
    } else {
      el.handBadge.textContent = "Show Hands to Camera";
      el.handBadge.classList.remove("active");
      setHoldVisual(0);
    }

    if (state.trainingActive && hands.length > 0 && now - state.lastSentMs >= 65) {
      state.lastSentMs = now;
      state.trainingFrames.push(hands.map((hand) => hand.map((lm) => [lm.x, lm.y, lm.z])));
      const pct = Math.min(100, Math.round((state.trainingFrames.length / state.trainingTargetCount) * 100));
      el.trainProgressFill.style.width = `${pct}%`;
      if (state.trainingFrames.length >= state.trainingTargetCount) {
        finishCalibrationRecording();
      }
      requestAnimationFrame(processVideoLoop);
      return;
    }

    if (state.ws && state.ws.readyState === WebSocket.OPEN && now - state.lastSentMs >= 65) {
      state.lastSentMs = now;
      const mode = state.signMode || "auto";
      const payload = {
        type: "frame",
        mode,
        landmarks: hands.map((hand) => hand.map((lm) => [lm.x, lm.y, lm.z])),
        handedness,
      };
      if (hands.length > 0) {
        if (mode === "asl" || mode === "auto") {
          payload.hand_crop_b64 = extractCrispHandCrop(hands[0]);
        }
        if (mode === "universal" || mode === "auto") {
          const vw = el.webcam.videoWidth || 640;
          const vh = el.webcam.videoHeight || 480;
          const targetW = 320;
          const targetH = Math.round((vh / vw) * targetW);
          frameCanvas.width = targetW;
          frameCanvas.height = targetH;
          frameCtx.drawImage(el.webcam, 0, 0, targetW, targetH);
          payload.image_b64 = frameCanvas.toDataURL("image/jpeg", 0.72).split(",")[1];
        }
      }
      state.ws.send(JSON.stringify(payload));
    }
  }
  requestAnimationFrame(processVideoLoop);
}

function drawHands(hands) {
  ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);
  const w = el.overlay.width;
  const h = el.overlay.height;

  hands.forEach((hand) => {
    ctx.strokeStyle = "#2dd4bf";
    ctx.lineWidth = 3;
    HAND_CONNECTIONS.forEach(([a, b]) => {
      const pa = hand[a];
      const pb = hand[b];
      ctx.beginPath();
      ctx.moveTo(pa.x * w, pa.y * h);
      ctx.lineTo(pb.x * w, pb.y * h);
      ctx.stroke();
    });

    hand.forEach((pt, idx) => {
      ctx.fillStyle = idx === 0 ? "#f59e0b" : "#ffffff";
      ctx.beginPath();
      ctx.arc(pt.x * w, pt.y * h, 4.5, 0, Math.PI * 2);
      ctx.fill();
    });
  });
}

function renderStatusModal() {
  const h = state.healthData;
  if (!h) {
    el.statusModalBody.textContent = "Backend status unavailable.";
    return;
  }
  const models = h.models || {};
  const tr = h.translator || {};
  const cIsl = (models.custom_isl_classes || []).length;
  const cAsl = (models.custom_asl_classes || []).length;
  el.statusModalBody.innerHTML = `
    <strong>MediaPipe Hand Tracking:</strong> ${models.mediapipe_ready ? "Installed & Active" : "Pending"}<br/>
    <strong>ISL Pre-trained Model:</strong> ${models.isl_ready ? models.isl_detail : "Not loaded"} (${cIsl} custom)<br/>
    <strong>ASL Pre-trained Model:</strong> ${models.asl_ready ? models.asl_detail : "Not loaded"} (${cAsl} custom)<br/>
    <strong>Universal Gestures Model:</strong> ${models.universal_ready ? "MediaPipe GestureRecognizer" : "Not loaded"}<br/>
    <strong>Online Translator:</strong> ${tr.online_provider || "deep-translator"}<br/>
    <strong>Offline Translator (NLLB-200):</strong> ${tr.offline_available ? "Cached & Ready" : "Not cached"}
  `;
}

init();
