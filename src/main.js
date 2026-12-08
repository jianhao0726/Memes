import {
  FilesetResolver,
  FaceLandmarker,
  GestureRecognizer
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

// Set to true if you also want the meme box empty when sitting neutrally
const EMPTY_ON_NEUTRAL = false;

// Edit these filenames to match your actual files in public/memes/ (extensions optional)
const MEME_VARIANTS = {
  neutral: ["neutral_1", "neutral_2", "neutral_3"]
};

// DOM elements
const video = document.getElementById("webcam");
const hudCanvas = document.getElementById("hud-canvas");
const hudCtx = hudCanvas ? hudCanvas.getContext("2d") : null;
const memeImg = document.getElementById("meme-display");
const statusLine = document.getElementById("status-line");

const toggleSkeletonBtn = document.getElementById("toggle-skeleton");
const toggleRecorderBtn = document.getElementById("toggle-recorder");
const recorderPanel = document.getElementById("recorder-panel");
const classSelect = document.getElementById("class-select");
const recordBurstBtn = document.getElementById("record-burst-btn");
const clearClassBtn = document.getElementById("clear-class-btn");
const downloadDatasetBtn = document.getElementById("download-dataset-btn");
const recorderStatus = document.getElementById("recorder-status");
const classCountsEl = document.getElementById("class-counts");

// Runtime state
let assetBase = "./public";
let faceLandmarker = null;
let gestureRecognizer = null;
let onnxSession = null;
let isInferencing = false;
let lastVideoTime = -1;
let currentMeme = null;
let lastSwitchTime = 0;
let lowConfFrames = 0;
let showHandSkeleton = true;

const SWITCH_COOLDOWN_MS = 350;
const SMOOTH_WINDOW = 5;
const CONFIDENCE_THRESHOLD = 0.6;
const predictionHistory = [];
const lastVariantByTrigger = {};

// Must match the exact 12 class IDs trained in meme_classifier.onnx
const MEME_CLASSES = [
  { id: 0,  key: "neutral",           label: "0 - Neutral (Idle)" },
  { id: 1,  key: "roll_safe",         label: "1 - Roll Safe (Thinking)" },
  { id: 2,  key: "surprised_pikachu", label: "2 - Surprised Pikachu" },
  { id: 3,  key: "home_alone",        label: "3 - Home Alone (Shocked)" },
  { id: 4,  key: "facepalm",          label: "4 - Facepalm" },
  { id: 5,  key: "thumbs_up",         label: "5 - Thumbs Up" },
  { id: 6,  key: "drake_no",          label: "6 - Drake No" },
  { id: 7,  key: "peace_sign",        label: "7 - Peace Sign" },
  { id: 8,  key: "rock_eyebrow",      label: "8 - Rock Eyebrow Raise" },
  { id: 9,  key: "sad_cat",           label: "9 - Sad / Crying Cat" },
  { id: 10, key: "shushing",          label: "10 - Shushing" },
  { id: 11, key: "mind_blown",        label: "11 - Mind Blown" }
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17]
];

// Auto-detect GitHub Pages (./public) vs local Vite (.)
async function detectAssetBase() {
  const probes = [
    { base: "./public", path: "./public/models/meme_classifier.onnx" },
    { base: ".",        path: "./models/meme_classifier.onnx" }
  ];

  for (const probe of probes) {
    try {
      const res = await fetch(probe.path, { method: "HEAD" });
      if (res.ok) return probe.base;
    } catch {
      // Try next candidate path
    }
  }
  return "./public";
}

function pickMemeFile(trigger) {
  const list = MEME_VARIANTS[trigger];
  if (!list || list.length === 0) return trigger;
  if (list.length === 1) return list[0];

  const prev = lastVariantByTrigger[trigger];
  const candidates = list.filter((name) => name !== prev);
  const pool = candidates.length > 0 ? candidates : list;
  const chosen = pool[Math.floor(Math.random() * pool.length)];
  lastVariantByTrigger[trigger] = chosen;
  return chosen;
}

// Resilient meme image loader (tries .jpg -> .png -> .jpeg -> .webp, clears if none found)
const IMAGE_EXTS = ["jpg", "png", "jpeg", "webp"];
let loadingFile = null;
let loadingExtIndex = 0;
let loadingHasExt = false;

function clearMeme() {
  currentMeme = null;
  loadingFile = null;
  if (!memeImg) return;
  memeImg.style.display = "none";
  memeImg.removeAttribute("src");
}

function loadMemeImage(trigger) {
  if (!memeImg) return;
  loadingFile = pickMemeFile(trigger);
  loadingExtIndex = 0;
  loadingHasExt = /\.[a-z0-9]+$/i.test(loadingFile);

  memeImg.src = loadingHasExt
    ? `${assetBase}/memes/${loadingFile}`
    : `${assetBase}/memes/${loadingFile}.${IMAGE_EXTS[0]}`;

  if (memeImg.complete && memeImg.naturalWidth > 0) {
    memeImg.style.display = "block";
  }
}

if (memeImg) {
  memeImg.addEventListener("load", () => {
    if (memeImg.getAttribute("src")) {
      memeImg.style.display = "block";
    }
  });

  memeImg.addEventListener("error", () => {
    if (!memeImg.getAttribute("src") || !loadingFile) return;
    if (!loadingHasExt && loadingExtIndex + 1 < IMAGE_EXTS.length) {
      loadingExtIndex += 1;
      memeImg.src = `${assetBase}/memes/${loadingFile}.${IMAGE_EXTS[loadingExtIndex]}`;
    } else {
      clearMeme();
    }
  });
}

function updateMeme(trigger, force = false) {
  const now = Date.now();
  if (
    !force &&
    (trigger === currentMeme || (currentMeme !== null && now - lastSwitchTime < SWITCH_COOLDOWN_MS))
  ) {
    return;
  }
  currentMeme = trigger;
  lastSwitchTime = now;
  loadMemeImage(trigger);
}

// Optional toolbar & dataset recorder controls
const dataset = [];
let isRecording = false;
let recordingLabel = 0;

if (toggleSkeletonBtn) {
  toggleSkeletonBtn.addEventListener("click", () => {
    showHandSkeleton = !showHandSkeleton;
    toggleSkeletonBtn.textContent = showHandSkeleton
      ? "Hide Hand Skeleton"
      : "Show Hand Skeleton";
  });
}

if (toggleRecorderBtn && recorderPanel) {
  toggleRecorderBtn.addEventListener("click", () => {
    recorderPanel.classList.toggle("hidden");
    toggleRecorderBtn.textContent = recorderPanel.classList.contains("hidden")
      ? "Record More Data (Path A)"
      : "Hide Dataset Recorder";
  });
}

function updateRecorderCounts() {
  if (!downloadDatasetBtn || !classCountsEl) return;
  const counts = new Array(MEME_CLASSES.length).fill(0);
  for (const row of dataset) counts[row.label]++;
  downloadDatasetBtn.textContent = `Download dataset.json (${dataset.length})`;
  classCountsEl.innerHTML = MEME_CLASSES.map((c) => {
    const n = counts[c.id];
    const readyClass = n >= 100 ? "ready" : "";
    return `<span class="count-pill ${readyClass}">${c.key}: ${n}</span>`;
  }).join("");
}

if (classSelect) {
  for (const c of MEME_CLASSES) {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = c.label;
    classSelect.appendChild(opt);
  }
  updateRecorderCounts();
}

if (recordBurstBtn && classSelect && recorderStatus) {
  recordBurstBtn.addEventListener("click", () => {
    if (isRecording) return;
    recordingLabel = Number(classSelect.value);
    const className = MEME_CLASSES[recordingLabel].label;

    recordBurstBtn.disabled = true;
    recorderStatus.textContent = `Get ready for "${className}"... 2`;

    setTimeout(() => {
      recorderStatus.textContent = `Get ready for "${className}"... 1`;
    }, 1000);

    setTimeout(() => {
      isRecording = true;
      recordBurstBtn.classList.add("recording");
      recordBurstBtn.textContent = "Recording...";
      recorderStatus.textContent = `RECORDING "${className}" - vary hand/head angle slightly!`;

      setTimeout(() => {
        isRecording = false;
        recordBurstBtn.disabled = false;
        recordBurstBtn.classList.remove("recording");
        recordBurstBtn.textContent = "Record 3s Burst (2s prep)";
        recorderStatus.textContent = `Saved burst for "${className}".`;
        updateRecorderCounts();
      }, 3000);
    }, 2000);
  });
}

if (clearClassBtn && classSelect && recorderStatus) {
  clearClassBtn.addEventListener("click", () => {
    const targetId = Number(classSelect.value);
    for (let i = dataset.length - 1; i >= 0; i--) {
      if (dataset[i].label === targetId) dataset.splice(i, 1);
    }
    recorderStatus.textContent = `Cleared samples for ${MEME_CLASSES[targetId].label}.`;
    updateRecorderCounts();
  });
}

if (downloadDatasetBtn && recorderStatus) {
  downloadDatasetBtn.addEventListener("click", () => {
    if (dataset.length === 0) {
      recorderStatus.textContent = "Record at least one burst before downloading.";
      return;
    }
    const blob = new Blob([JSON.stringify(dataset)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "dataset.json";
    a.click();
    URL.revokeObjectURL(url);
  });
}

// 192-float scale-invariant feature extractor matching dataset.json
function extractFeatures192(faceResult, gestureResult) {
  const vec = new Array(192).fill(0);

  if (faceResult.faceBlendshapes && faceResult.faceBlendshapes.length > 0) {
    const sorted = [...faceResult.faceBlendshapes[0].categories].sort((a, b) =>
      a.categoryName.localeCompare(b.categoryName)
    );
    for (let i = 0; i < Math.min(52, sorted.length); i++) {
      vec[i] = Number(sorted[i].score.toFixed(5));
    }
  }

  const hands = [null, null];
  if (gestureResult.landmarks && gestureResult.landmarks.length > 0) {
    for (let i = 0; i < gestureResult.landmarks.length; i++) {
      const handed = gestureResult.handedness?.[i]?.[0]?.categoryName;
      const slot = handed === "Right" ? 1 : 0;
      if (!hands[slot]) {
        hands[slot] = gestureResult.landmarks[i];
      } else if (!hands[1 - slot]) {
        hands[1 - slot] = gestureResult.landmarks[i];
      }
    }
  }

  for (let h = 0; h < 2; h++) {
    const lm = hands[h];
    if (!lm) continue;
    const wrist = lm[0];
    const midBase = lm[9];
    const scale =
      Math.hypot(midBase.x - wrist.x, midBase.y - wrist.y, midBase.z - wrist.z) || 1;

    const baseOffset = 52 + h * 63;
    for (let i = 0; i < 21; i++) {
      vec[baseOffset + i * 3 + 0] = Number(((lm[i].x - wrist.x) / scale).toFixed(5));
      vec[baseOffset + i * 3 + 1] = Number(((lm[i].y - wrist.y) / scale).toFixed(5));
      vec[baseOffset + i * 3 + 2] = Number(((lm[i].z - wrist.z) / scale).toFixed(5));
    }
  }

  vec[178] = hands[0] ? 1 : 0;
  vec[179] = hands[1] ? 1 : 0;

  const faceLm = faceResult.faceLandmarks?.[0];
  const eyeDist = faceLm
    ? Math.hypot(faceLm[33].x - faceLm[263].x, faceLm[33].y - faceLm[263].y) || 0.1
    : 0.1;
  const faceAnchors = faceLm ? [faceLm[1], faceLm[127], faceLm[356]] : null;

  for (let h = 0; h < 2; h++) {
    const lm = hands[h];
    const baseOffset = 180 + h * 6;
    if (!lm || !faceAnchors) {
      for (let k = 0; k < 6; k++) vec[baseOffset + k] = 2.0;
      continue;
    }
    const handPts = [lm[8], lm[9]];
    let idx = 0;
    for (const hp of handPts) {
      for (const fa of faceAnchors) {
        const dist = Math.hypot(hp.x - fa.x, hp.y - fa.y) / eyeDist;
        vec[baseOffset + idx++] = Number(Math.min(2.0, dist).toFixed(5));
      }
    }
  }

  return vec;
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = Array.from(logits, (v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

async function predictWithOnnx(features192) {
  const inputTensor = new ort.Tensor("float32", Float32Array.from(features192), [1, 192]);
  const outputs = await onnxSession.run({ features: inputTensor });
  const probs = softmax(outputs.logits.data);

  let bestId = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestId]) bestId = i;
  }

  predictionHistory.push(bestId);
  if (predictionHistory.length > SMOOTH_WINDOW) predictionHistory.shift();

  const counts = {};
  let stableId = bestId;
  let maxVotes = 0;
  for (const id of predictionHistory) {
    counts[id] = (counts[id] || 0) + 1;
    if (counts[id] > maxVotes) {
      maxVotes = counts[id];
      stableId = id;
    }
  }

  return {
    label: MEME_CLASSES[stableId]?.key || "neutral",
    conf: probs[stableId] || 0,
    isStable: maxVotes >= 3 && (probs[stableId] || 0) >= CONFIDENCE_THRESHOLD
  };
}

function drawHud(
  faceLandmarks,
  handLandmarksList,
  activeLabel,
  confidence,
  rawGesture,
  scores,
  modelMode
) {
  if (!hudCanvas || !hudCtx || !video) return;

  if (hudCanvas.width !== video.videoWidth || hudCanvas.height !== video.videoHeight) {
    hudCanvas.width = video.videoWidth || 640;
    hudCanvas.height = video.videoHeight || 480;
  }

  const w = hudCanvas.width;
  const h = hudCanvas.height;
  hudCtx.clearRect(0, 0, w, h);

  // Face bounding box
  if (faceLandmarks && faceLandmarks.length > 0) {
    let minX = 1, minY = 1, maxX = 0, maxY = 0;
    for (const pt of faceLandmarks) {
      if (pt.x < minX) minX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y > maxY) maxY = pt.y;
    }

    const padX = (maxX - minX) * 0.12;
    const padY = (maxY - minY) * 0.14;
    const boxX = (1 - Math.min(1, maxX + padX)) * w;
    const boxY = Math.max(0, minY - padY) * h;
    const boxW = (Math.min(1, maxX + padX) - Math.max(0, minX - padX)) * w;
    const boxH = (Math.min(1, maxY + padY) - Math.max(0, minY - padY)) * h;

    hudCtx.strokeStyle = "#39ff14";
    hudCtx.lineWidth = 3;
    hudCtx.strokeRect(boxX, boxY, boxW, boxH);
  }

  // Hand bounding boxes + 21-point skeletons
  if (handLandmarksList && handLandmarksList.length > 0) {
    for (const handLm of handLandmarksList) {
      let minX = 1, minY = 1, maxX = 0, maxY = 0;
      for (const pt of handLm) {
        if (pt.x < minX) minX = pt.x;
        if (pt.y < minY) minY = pt.y;
        if (pt.x > maxX) maxX = pt.x;
        if (pt.y > maxY) maxY = pt.y;
      }

      const pad = 0.04;
      const boxX = (1 - Math.min(1, maxX + pad)) * w;
      const boxY = Math.max(0, minY - pad) * h;
      const boxW = (Math.min(1, maxX + pad) - Math.max(0, minX - pad)) * w;
      const boxH = (Math.min(1, maxY + pad) - Math.max(0, minY - pad)) * h;

      hudCtx.strokeStyle = "#39ff14";
      hudCtx.lineWidth = 2.5;
      hudCtx.strokeRect(boxX, boxY, boxW, boxH);

      if (showHandSkeleton) {
        hudCtx.strokeStyle = "rgba(57, 255, 20, 0.75)";
        hudCtx.lineWidth = 2;
        for (const [a, b] of HAND_CONNECTIONS) {
          hudCtx.beginPath();
          hudCtx.moveTo((1 - handLm[a].x) * w, handLm[a].y * h);
          hudCtx.lineTo((1 - handLm[b].x) * w, handLm[b].y * h);
          hudCtx.stroke();
        }
        hudCtx.fillStyle = "#39ff14";
        for (const pt of handLm) {
          hudCtx.beginPath();
          hudCtx.arc((1 - pt.x) * w, pt.y * h, 3, 0, Math.PI * 2);
          hudCtx.fill();
        }
      }
    }
  }

  // Top-left HUD telemetry
  hudCtx.textBaseline = "top";
  hudCtx.shadowColor = "rgba(0, 0, 0, 0.85)";
  hudCtx.shadowBlur = 4;

  hudCtx.fillStyle = "#39ff14";
  hudCtx.font = "bold 18px ui-monospace, Menlo, monospace";
  hudCtx.fillText(activeLabel, 14, 14);
  hudCtx.fillText(confidence.toFixed(2), 14, 36);

  const metrics = [
    `engine: ${modelMode}`,
    `hands: ${handLandmarksList.length}`,
    `gesture: ${rawGesture || "none"}`,
    `smile: ${(scores.mouthSmileLeft || 0).toFixed(2)}`,
    `jaw_open: ${(scores.jawOpen || 0).toFixed(2)}`,
    `brow_up: ${(scores.browInnerUp || 0).toFixed(2)}`
  ];

  hudCtx.fillStyle = "#a3e635";
  hudCtx.font = "bold 13px ui-monospace, Menlo, monospace";
  metrics.forEach((line, idx) => {
    hudCtx.fillText(line, 14, 66 + idx * 18);
  });

  hudCtx.shadowBlur = 0;
}

async function init() {
  try {
    clearMeme();
    assetBase = await detectAssetBase();

    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    [faceLandmarker, gestureRecognizer] = await Promise.all([
      FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          delegate: "GPU"
        },
        outputFaceBlendshapes: true,
        runningMode: "VIDEO",
        numFaces: 1
      }),
      GestureRecognizer.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 2
      })
    ]);

    try {
      onnxSession = await ort.InferenceSession.create(
        `${assetBase}/models/meme_classifier.onnx`,
        { executionProviders: ["wasm"] }
      );
      if (statusLine) {
        statusLine.style.color = "#4ade80";
        statusLine.textContent = "Custom ONNX model + HUD active";
      }
    } catch (modelErr) {
      if (statusLine) {
        statusLine.style.color = "#facc15";
        statusLine.textContent = `Model missing at ${assetBase}/models/meme_classifier.onnx`;
      }
      console.warn("ONNX model failed to load:", modelErr);
    }

    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    video.addEventListener("loadeddata", () => {
      predictLoop();
    });
  } catch (err) {
    if (statusLine) {
      statusLine.style.color = "#f87171";
      statusLine.textContent = `Camera/Model Error: ${err.message}`;
    }
    console.error(err);
  }
}

async function predictLoop() {
  if (video && video.readyState >= 2 && video.currentTime !== lastVideoTime && !isInferencing) {
    isInferencing = true;
    lastVideoTime = video.currentTime;
    const now = performance.now();

    try {
      const gestureResult = gestureRecognizer.recognizeForVideo(video, now);
      const faceResult = faceLandmarker.detectForVideo(video, now);

      const faceLm = faceResult.faceLandmarks?.[0] || null;
      const handLms = gestureResult.landmarks || [];
      const rawGesture = gestureResult.gestures?.[0]?.[0]?.categoryName || null;

      const scores = {};
      if (faceResult.faceBlendshapes && faceResult.faceBlendshapes.length > 0) {
        for (const b of faceResult.faceBlendshapes[0].categories) {
          scores[b.categoryName] = b.score;
        }
      }

      const features192 = extractFeatures192(faceResult, gestureResult);

      if (isRecording && (faceLm || handLms.length > 0)) {
        dataset.push({ label: recordingLabel, features: features192 });
      }

      if (onnxSession && (faceLm || handLms.length > 0)) {
        const pred = await predictWithOnnx(features192);
        drawHud(faceLm, handLms, pred.label, pred.conf, rawGesture, scores, "ONNX");

        if (pred.isStable) {
          lowConfFrames = 0;
          if (EMPTY_ON_NEUTRAL && pred.label === "neutral") {
            clearMeme();
          } else {
            updateMeme(pred.label);
          }
        } else if (pred.conf < CONFIDENCE_THRESHOLD) {
          lowConfFrames += 1;
          if (lowConfFrames >= SMOOTH_WINDOW) {
            clearMeme();
          }
        }
      } else {
        predictionHistory.length = 0;
        lowConfFrames = 0;
        drawHud(
          faceLm,
          handLms,
          "none",
          0.0,
          rawGesture,
          scores,
          onnxSession ? "IDLE" : "WAITING_ONNX"
        );
        clearMeme();
      }
    } finally {
      isInferencing = false;
    }
  }
  requestAnimationFrame(predictLoop);
}

init();
