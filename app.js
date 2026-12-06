// Set to false if your Keras model already includes a Rescaling(1./255) layer
const NORMALIZE_TO_0_1 = true;

const MODEL_URL = "./model/model.json";
const LABELS_URL = "./model/labels.json";
const INFERENCE_INTERVAL_MS = 80; // ~12 FPS for smooth performance
const EMA_ALPHA = 0.35;           // Smooths frame-to-frame flicker

const video = document.getElementById("webcam");
const overlay = document.getElementById("overlay");
const overlayCtx = overlay.getContext("2d");
const statusEl = document.getElementById("status");
const errorBox = document.getElementById("error-box");
const startBtn = document.getElementById("start-btn");
const stopBtn = document.getElementById("stop-btn");
const topLabelEl = document.getElementById("top-label");
const topConfEl = document.getElementById("top-conf");
const barsContainer = document.getElementById("bars");

const cropCanvas = document.createElement("canvas");
const cropCtx = cropCanvas.getContext("2d", { willReadFrequently: true });

let emotionModel = null;
let faceDetector = null;
let labels = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"];
let inputHeight = 48;
let inputWidth = 48;
let inputChannels = 1;

let stream = null;
let running = false;
let rafId = null;
let lastInferTime = 0;
let smoothedProbs = null;
let barElements = [];

function showError(message) {
  errorBox.textContent = message;
  errorBox.style.display = "block";
}

function clearError() {
  errorBox.textContent = "";
  errorBox.style.display = "none";
}

function buildBars(classLabels) {
  barsContainer.innerHTML = "";
  barElements = classLabels.map((label) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-meta">
        <span>${label}</span>
        <span class="pct">0%</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill"></div>
      </div>
    `;
    barsContainer.appendChild(row);
    return {
      pct: row.querySelector(".pct"),
      fill: row.querySelector(".bar-fill"),
    };
  });
}

function toProbabilities(rawScores) {
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;

  for (let i = 0; i < rawScores.length; i++) {
    const v = rawScores[i];
    sum += v;
    if (v < min) min = v;
    if (v > max) max = v;
  }

  // Already softmax probabilities
  if (min >= -1e-4 && max <= 1.0001 && Math.abs(sum - 1) < 0.05) {
    return Array.from(rawScores, (v) => Math.max(0, v));
  }

  // Convert raw logits with numerically stable softmax
  const exps = Array.from(rawScores, (v) => Math.exp(v - max));
  const expSum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / expSum);
}

async function init() {
  try {
    statusEl.textContent = "Loading emotion model...";
    emotionModel = await tf.loadGraphModel(MODEL_URL);

    // Auto-detect input [batch, height, width, channels] from model.json
    const shape = emotionModel.inputs?.[0]?.shape || [null, 48, 48, 1];
    inputHeight = shape[1] > 0 ? shape[1] : 48;
    inputWidth = shape[2] > 0 ? shape[2] : 48;
    inputChannels = shape[3] > 0 ? shape[3] : 1;
    cropCanvas.width = inputWidth;
    cropCanvas.height = inputHeight;

    try {
      const res = await fetch(LABELS_URL);
      if (res.ok) labels = await res.json();
    } catch {
      // Keep default FER2013 label order
    }
    buildBars(labels);

    // Load BlazeFace if available; otherwise fall back to center guide box
    if (window.blazeface) {
      try {
        statusEl.textContent = "Loading face detector...";
        faceDetector = await window.blazeface.load();
      } catch (err) {
        console.warn("BlazeFace failed to load; using center crop fallback.", err);
      }
    }

    statusEl.textContent = `Ready (${inputWidth}x${inputHeight}x${inputChannels})`;
    startBtn.disabled = false;
  } catch (err) {
    console.error(err);
    statusEl.textContent = "Failed to load model";
    showError(
      `Could not load ${MODEL_URL}. Make sure your model files are inside the "model" folder and open this page over HTTPS (GitHub Pages) or a local web server—not file://.`
    );
  }
}

function getCenterBox(vw, vh) {
  const size = Math.round(Math.min(vw, vh) * 0.55);
  return {
    x: Math.round((vw - size) / 2),
    y: Math.round((vh - size) / 2),
    w: size,
    h: size,
    isFallback: true,
  };
}

async function detectFaceBox() {
  const vw = video.videoWidth;
  const vh = video.videoHeight;

  if (!faceDetector) return getCenterBox(vw, vh);

  try {
    const predictions = await faceDetector.estimateFaces(video, false);
    if (!predictions.length) return null;

    // Pick the largest detected face
    let best = predictions[0];
    let bestArea = 0;
    for (const p of predictions) {
      const area = (p.bottomRight[0] - p.topLeft[0]) * (p.bottomRight[1] - p.topLeft[1]);
      if (area > bestArea) {
        bestArea = area;
        best = p;
      }
    }

    const x1 = best.topLeft[0];
    const y1 = best.topLeft[1];
    const x2 = best.bottomRight[0];
    const y2 = best.bottomRight[1];

    // Expand slightly into a square crop so facial features are not squished
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const size = Math.max(x2 - x1, y2 - y1) * 1.2;

    const x = Math.max(0, Math.round(cx - size / 2));
    const y = Math.max(0, Math.round(cy - size / 2));
    const w = Math.min(vw - x, Math.round(size));
    const h = Math.min(vh - y, Math.round(size));

    if (w < 20 || h < 20) return null;
    return { x, y, w, h, isFallback: false };
  } catch {
    return getCenterBox(vw, vh);
  }
}

async function predictEmotion(box) {
  cropCtx.drawImage(
    video,
    box.x, box.y, box.w, box.h,
    0, 0, inputWidth, inputHeight
  );

  const inputTensor = tf.tidy(() => {
    let img = tf.browser.fromPixels(cropCanvas).toFloat();
    if (inputChannels === 1) {
      // Luminance grayscale conversion matching PIL/OpenCV
      const weights = tf.tensor1d([0.299, 0.587, 0.114]);
      img = img.mul(weights).sum(-1, true);
    }
    if (NORMALIZE_TO_0_1) {
      img = img.div(255.0);
    }
    return img.expandDims(0);
  });

  let rawOut = null;
  try {
    rawOut = await emotionModel.executeAsync(inputTensor);
    const outTensor = Array.isArray(rawOut) ? rawOut[0] : rawOut;
    const rawData = await outTensor.data();
    return toProbabilities(rawData);
  } finally {
    inputTensor.dispose();
    if (Array.isArray(rawOut)) {
      rawOut.forEach((t) => t.dispose());
    } else if (rawOut) {
      rawOut.dispose();
    }
  }
}

function updateUI(probs, box) {
  if (!smoothedProbs || smoothedProbs.length !== probs.length) {
    smoothedProbs = [...probs];
  } else {
    for (let i = 0; i < probs.length; i++) {
      smoothedProbs[i] = EMA_ALPHA * probs[i] + (1 - EMA_ALPHA) * smoothedProbs[i];
    }
  }

  let topIdx = 0;
  for (let i = 1; i < smoothedProbs.length; i++) {
    if (smoothedProbs[i] > smoothedProbs[topIdx]) topIdx = i;
  }

  const topName = labels[topIdx] || `Class ${topIdx}`;
  const topPct = Math.round(smoothedProbs[topIdx] * 100);
  topLabelEl.textContent = topName;
  topConfEl.textContent = `${topPct}% confidence`;

  for (let i = 0; i < barElements.length; i++) {
    const pct = Math.round((smoothedProbs[i] || 0) * 100);
    barElements[i].pct.textContent = `${pct}%`;
    barElements[i].fill.style.width = `${pct}%`;
  }

  // Draw mirrored face box so it aligns with the CSS-mirrored video
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  const drawX = overlay.width - (box.x + box.w);

  overlayCtx.strokeStyle = box.isFallback ? "#94a3b8" : "#38bdf8";
  overlayCtx.lineWidth = 3;
  overlayCtx.strokeRect(drawX, box.y, box.w, box.h);

  const tag = `${topName.toUpperCase()} ${topPct}%`;
  overlayCtx.font = "bold 16px system-ui, sans-serif";
  const textWidth = overlayCtx.measureText(tag).width;
  const labelY = Math.max(26, box.y - 8);

  overlayCtx.fillStyle = "rgba(15, 23, 42, 0.85)";
  overlayCtx.fillRect(drawX, labelY - 20, textWidth + 14, 26);
  overlayCtx.fillStyle = "#38bdf8";
  overlayCtx.fillText(tag, drawX + 7, labelY - 2);
}

async function loop(timestamp) {
  if (!running) return;

  if (video.readyState >= 2 && timestamp - lastInferTime >= INFERENCE_INTERVAL_MS) {
    lastInferTime = timestamp;

    if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) {
      overlay.width = video.videoWidth;
      overlay.height = video.videoHeight;
    }

    const box = await detectFaceBox();
    if (box) {
      try {
        const probs = await predictEmotion(box);
        updateUI(probs, box);
      } catch (err) {
        console.error("Inference error:", err);
        showError(`Inference error: ${err.message}`);
        stopCamera();
        return;
      }
    } else {
      overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
      topLabelEl.textContent = "No face";
      topConfEl.textContent = "Center your face in the frame";
    }
  }

  rafId = requestAnimationFrame(loop);
}

async function startCamera() {
  clearError();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    running = true;
    smoothedProbs = null;
    startBtn.disabled = true;
    stopBtn.disabled = false;
    statusEl.textContent = "Running";
    rafId = requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    showError("Camera access was denied or no webcam was found. Check your browser permissions.");
  }
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  startBtn.disabled = false;
  stopBtn.disabled = true;
  statusEl.textContent = "Camera stopped";
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
init();