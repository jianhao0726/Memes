import {
  FilesetResolver,
  FaceLandmarker,
  GestureRecognizer,
  PoseLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

// Set to true if you want the meme panel blank when sitting neutrally
const EMPTY_ON_NEUTRAL = false;

// Feature size expected by the 36-class ONNX model (Face + 2 Hands + Upper Body Pose + Motion)
const FEATURE_DIM = 234;

// Supported image extensions (checked in order when no extension is specified)
const IMAGE_EXTS = ["jpg", "png", "jpeg", "webp", "gif"];

// Configure your meme filenames inside memes/ (extensions optional).
// - Use { one: [...], both: [...] } for gestures that change by hand count.
// - You can also add optional `left: [...]` and `right: [...]` pools if desired.
// - Use a plain array ["file_1", "file_2"] for face/body classes that ignore hand count.
const MEME_VARIANTS = {
  thumbs_up:          { one: ["thumbs_up_one_1"],        both: ["thumbs_up_both_1"] },
  thumbs_down:        { one: ["thumbs_down_one_1"],      both: ["thumbs_down_both_1"] },
  peace_sign:         { one: ["peace_one_1"],            both: ["peace_both_1"] },
  waving_hand:        { one: ["waving_one_1"],           both: ["waving_both_1"] },
  ok_sign:            { one: ["ok_one_1"],               both: ["ok_both_1"] },
  clapping_hands:     { both: ["clapping_1"] },
  folded_hands:       { both: ["folded_hands_1"] },
  raised_fist:        { one: ["fist_one_1"],             both: ["fist_both_1"] },
  crossed_finger:     { one: ["crossed_finger_one_1"],   both: ["crossed_finger_both_1"] },
  pointing_up:        { one: ["point_up_one_1"],         both: ["point_up_both_1"] },
  pointing_down:      { one: ["point_down_one_1"],       both: ["point_down_both_1"] },
  pointing_left:      { one: ["point_left_one_1"],       both: ["point_left_both_1"] },
  pointing_right:     { one: ["point_right_one_1"],      both: ["point_right_both_1"] },
  pointing_front:     { one: ["point_front_one_1"],      both: ["point_front_both_1"] },
  pointing_back:      { one: ["point_back_one_1"],       both: ["point_back_both_1"] },
  rock_on:            { one: ["rock_on_one_1"],          both: ["rock_on_both_1"] },
  raising_both_hands: { both: ["raising_both_hands_1"] },
  call_me:            { one: ["call_me_one_1"],          both: ["call_me_both_1"] },
  finger_heart:       { one: ["finger_heart_one_1"],     both: ["finger_heart_both_1"] },
  fuck:               { one: ["fuck_one_1"],             both: ["fuck_both_1"] },
  shushing:           { one: ["shushing_1"],             both: ["shushing_1"] },
  headache:           { one: ["headache_one_1"],         both: ["headache_both_1"] },
  neutral:            ["neutral_1"],
  smile:              ["smile_1"],
  laugh:              ["laugh_1"],
  surprise:           ["surprise_1"],
  finger_love:        { one: ["finger_love_one_1"],      both: ["finger_love_both_1"] },
  cross_arm:          { both: ["cross_arm_1"] },
  eye_roll:           ["eye_roll_1"],
  shrug:              ["shrug_1"],
  face_palm:          { one: ["face_palm_one_1"],        both: ["face_palm_both_1"] },
  open_arms:          { both: ["open_arms_1"] },
  fighting:           { one: ["fighting_one_1"],         both: ["fighting_both_1"] },
  salute:             { one: ["salute_one_1"],           both: ["salute_both_1"] },
  bow:                ["bow_1"],
  cry:                { any: ["cry_1"], one: ["cry_one_1"], both: ["cry_both_1"] }
};

// All 36 classes (IDs 0..35)
const MEME_CLASSES = [
  { id: 0,  key: "thumbs_up",          label: "01 - Thumbs Up" },
  { id: 1,  key: "thumbs_down",        label: "02 - Thumbs Down" },
  { id: 2,  key: "peace_sign",         label: "03 - Peace Sign" },
  { id: 3,  key: "waving_hand",        label: "04 - Waving Hand" },
  { id: 4,  key: "ok_sign",            label: "05 - OK Sign" },
  { id: 5,  key: "clapping_hands",     label: "06 - Clapping Hands" },
  { id: 6,  key: "folded_hands",       label: "07 - Folded Hands" },
  { id: 7,  key: "raised_fist",        label: "08 - Raised Fist" },
  { id: 8,  key: "crossed_finger",     label: "09 - Crossed Finger" },
  { id: 9,  key: "pointing_up",        label: "10 - Pointing Up" },
  { id: 10, key: "pointing_down",      label: "11 - Pointing Down" },
  { id: 11, key: "pointing_left",      label: "12 - Pointing Left" },
  { id: 12, key: "pointing_right",     label: "13 - Pointing Right" },
  { id: 13, key: "pointing_front",     label: "14 - Pointing Front" },
  { id: 14, key: "pointing_back",      label: "15 - Pointing Back" },
  { id: 15, key: "rock_on",            label: "16 - Rock On" },
  { id: 16, key: "raising_both_hands", label: "17 - Raising Both Hands" },
  { id: 17, key: "call_me",            label: "18 - Call Me" },
  { id: 18, key: "finger_heart",       label: "19 - Finger Heart" },
  { id: 19, key: "fuck",               label: "20 - Middle Finger" },
  { id: 20, key: "shushing",           label: "21 - Shushing" },
  { id: 21, key: "headache",           label: "22 - Headache (Hands on Head)" },
  { id: 22, key: "neutral",            label: "23 - Neutral Face" },
  { id: 23, key: "smile",              label: "24 - Smile" },
  { id: 24, key: "laugh",              label: "25 - Laugh" },
  { id: 25, key: "surprise",           label: "26 - Surprise (Mouth Open)" },
  { id: 26, key: "finger_love",        label: "27 - Finger Love (ILY / Heart)" },
  { id: 27, key: "cross_arm",          label: "28 - Cross Arm" },
  { id: 28, key: "eye_roll",           label: "29 - Eye Roll" },
  { id: 29, key: "shrug",              label: "30 - Shrug" },
  { id: 30, key: "face_palm",          label: "31 - Face Palm" },
  { id: 31, key: "open_arms",          label: "32 - Open Arms" },
  { id: 32, key: "fighting",           label: "33 - Fighting" },
  { id: 33, key: "salute",             label: "34 - Salute" },
  { id: 34, key: "bow",                label: "35 - Bow" },
  { id: 35, key: "cry",                label: "36 - Cry" }
];

const CLASS_ID_BY_KEY = Object.fromEntries(MEME_CLASSES.map((c) => [c.key, c.id]));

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
let assetBase = ".";
let faceLandmarker = null;
let gestureRecognizer = null;
let poseLandmarker = null;
let onnxSession = null;
let onnxInputName = "input";
let onnxOutputName = "output";
let onnxReadyForClasses = false;
let isInferencing = false;
let lastVideoTime = -1;
let lastTimestampMs = 0;
let currentMemeKey = null;
let lastSwitchTime = 0;
let lowConfFrames = 0;
let showHandSkeleton = true;
let loadRequestId = 0;

const SWITCH_COOLDOWN_MS = 350;
const SMOOTH_WINDOW = 5;
const MOTION_WINDOW = 8;
const CONFIDENCE_THRESHOLD = 0.58;
const predictionHistory = [];
const motionHistory = [];
const lastVariantByKey = {};

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17]
];

const UPPER_POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24]
];

async function detectAssetBase() {
  const candidates = [
    { base: ".",        probe: "./models/meme_classifier.onnx" },
    { base: "./public", probe: "./public/models/meme_classifier.onnx" },
    { base: ".",        probe: "./memes/neutral_1.jpg" },
    { base: "./public", probe: "./public/memes/neutral_1.jpg" }
  ];

  for (const { base, probe } of candidates) {
    try {
      const res = await fetch(probe, { method: "HEAD" });
      const contentType = res.headers.get("content-type") || "";
      // Reject SPA index.html fallbacks that return 200 OK
      if (res.ok && !contentType.includes("text/html")) {
        return base;
      }
    } catch {
      // Try next candidate
    }
  }
  return ".";
}

// Detect whether user is showing 0, 1 (left/right), or 2 hands
function detectHandMode(handLms, gestureResult) {
  if (!handLms || handLms.length === 0) return "none";
  if (handLms.length >= 2) return "both";

  const rawHanded = gestureResult.handedness?.[0]?.[0]?.categoryName;
  if (rawHanded === "Left") return "left";
  if (rawHanded === "Right") return "right";
  return "one";
}

function getBucketOrder(handMode) {
  if (handMode === "both") return ["both", "any", "one", "left", "right"];
  if (handMode === "left") return ["left", "one", "any", "both"];
  if (handMode === "right") return ["right", "one", "any", "both"];
  if (handMode === "one") return ["one", "any", "left", "right", "both"];
  return ["any", "one", "both", "left", "right"];
}

// Route class + handMode -> matching meme pool (left/right -> one -> any -> both)
function resolveMemePool(classKey, handMode) {
  const entry = MEME_VARIANTS[classKey];
  if (!entry) return { bucket: "any", pool: [classKey] };
  if (Array.isArray(entry)) return { bucket: "any", pool: entry };

  for (const bucket of getBucketOrder(handMode)) {
    if (Array.isArray(entry[bucket]) && entry[bucket].length > 0) {
      return { bucket, pool: entry[bucket] };
    }
  }
  return { bucket: "any", pool: [classKey] };
}

// Build ordered fallback filenames across buckets in case a specific variant file is missing
function getCandidateFiles(classKey, handMode) {
  const entry = MEME_VARIANTS[classKey];
  if (!entry) return [classKey];
  if (Array.isArray(entry)) return [...entry];

  const files = [];
  for (const bucket of getBucketOrder(handMode)) {
    if (Array.isArray(entry[bucket])) {
      for (const name of entry[bucket]) {
        if (!files.includes(name)) files.push(name);
      }
    }
  }
  return files.length > 0 ? files : [classKey];
}

function pickFromPool(stateKey, pool) {
  if (!pool || pool.length === 0) return null;
  if (pool.length === 1) return pool[0];

  const prev = lastVariantByKey[stateKey];
  const candidates = pool.filter((name) => name !== prev);
  const list = candidates.length > 0 ? candidates : pool;
  const chosen = list[Math.floor(Math.random() * list.length)];
  lastVariantByKey[stateKey] = chosen;
  return chosen;
}

function clearMeme() {
  loadRequestId += 1;
  currentMemeKey = null;
  if (!memeImg) return;
  memeImg.style.display = "none";
  memeImg.removeAttribute("src");
}

function loadMemeCandidates(candidates) {
  if (!memeImg || !candidates.length) return;
  const reqId = ++loadRequestId;

  // Try detected assetBase first, then alternate base if needed
  const bases = assetBase === "." ? [".", "./public"] : ["./public", "."];
  const urls = [];

  for (const base of bases) {
    for (const filename of candidates) {
      if (/\.[a-z0-9]+$/i.test(filename)) {
        urls.push(`${base}/memes/${filename}`);
      } else {
        for (const ext of IMAGE_EXTS) {
          urls.push(`${base}/memes/${filename}.${ext}`);
        }
      }
    }
  }

  let idx = 0;

  const tryNext = () => {
    if (reqId !== loadRequestId) return;
    if (idx >= urls.length) {
      console.warn("[Meme Vision] None of these meme files could be loaded:", urls);
      memeImg.style.display = "none";
      return;
    }
    memeImg.src = urls[idx++];
  };

  memeImg.onload = () => {
    if (reqId !== loadRequestId) return;
    memeImg.style.display = "block";
  };

  memeImg.onerror = () => {
    if (reqId !== loadRequestId) return;
    tryNext();
  };

  tryNext();
}

function updateMeme(classKey, handMode, force = false) {
  const { bucket, pool } = resolveMemePool(classKey, handMode);
  const stateKey = `${classKey}:${bucket}`;
  const now = Date.now();

  if (
    !force &&
    (stateKey === currentMemeKey ||
      (currentMemeKey !== null && now - lastSwitchTime < SWITCH_COOLDOWN_MS))
  ) {
    return;
  }

  currentMemeKey = stateKey;
  lastSwitchTime = now;

  const chosen = pickFromPool(stateKey, pool);
  const fallbacks = getCandidateFiles(classKey, handMode).filter((f) => f !== chosen);
  loadMemeCandidates(chosen ? [chosen, ...fallbacks] : fallbacks);
}

// Toolbar & dataset recorder controls
const dataset = [];
let isRecording = false;
let recordingLabel = 0;

if (toggleSkeletonBtn) {
  toggleSkeletonBtn.addEventListener("click", () => {
    showHandSkeleton = !showHandSkeleton;
    toggleSkeletonBtn.textContent = showHandSkeleton
      ? "Hide Skeleton"
      : "Show Skeleton";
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
    const readyClass = n >= 90 ? "ready" : "";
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
      recorderStatus.textContent = `RECORDING "${className}" - vary angle/hand slightly!`;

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

// Geometry helpers
function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function round5(v) {
  return Number((Number.isFinite(v) ? v : 0).toFixed(5));
}

// 234-float feature extractor: Face (52) + 2 Hands (126+2) + Hand-Face (12) + Upper Pose (30) + Motion (12)
function extractFeatures234(faceResult, gestureResult, poseResult) {
  const vec = new Array(FEATURE_DIM).fill(0);

  // [0..51] Face blendshapes
  if (faceResult.faceBlendshapes && faceResult.faceBlendshapes.length > 0) {
    const sorted = [...faceResult.faceBlendshapes[0].categories].sort((a, b) =>
      a.categoryName.localeCompare(b.categoryName)
    );
    for (let i = 0; i < Math.min(52, sorted.length); i++) {
      vec[i] = round5(sorted[i].score);
    }
  }

  // [52..179] Left & Right Hand 3D normalized landmarks + presence flags
  const hands = [null, null];
  if (gestureResult.landmarks && gestureResult.landmarks.length > 0) {
    for (let i = 0; i < gestureResult.landmarks.length; i++) {
      const handed = gestureResult.handedness?.[i]?.[0]?.categoryName;
      const slot = handed === "Right" ? 1 : 0;
      if (!hands[slot]) hands[slot] = gestureResult.landmarks[i];
      else if (!hands[1 - slot]) hands[1 - slot] = gestureResult.landmarks[i];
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
      vec[baseOffset + i * 3 + 0] = round5((lm[i].x - wrist.x) / scale);
      vec[baseOffset + i * 3 + 1] = round5((lm[i].y - wrist.y) / scale);
      vec[baseOffset + i * 3 + 2] = round5((lm[i].z - wrist.z) / scale);
    }
  }

  vec[178] = hands[0] ? 1 : 0;
  vec[179] = hands[1] ? 1 : 0;

  // [180..191] Hand-to-face anchor distances (nose, left temple, right temple)
  const faceLm = faceResult.faceLandmarks?.[0] || null;
  const eyeDist = faceLm ? dist2D(faceLm[33], faceLm[263]) || 0.1 : 0.1;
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
        vec[baseOffset + idx++] = round5(Math.min(2.0, dist2D(hp, fa) / eyeDist));
      }
    }
  }

  // [192..221] Upper-body PoseLandmarker (9 keypoints * 3 = 27 + presence + 2 geometry ratios)
  const poseLm = poseResult?.landmarks?.[0] || null;
  const POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24];
  if (poseLm && poseLm.length > 24) {
    const lSh = poseLm[11];
    const rSh = poseLm[12];
    const cx = (lSh.x + rSh.x) / 2;
    const cy = (lSh.y + rSh.y) / 2;
    const cz = (lSh.z + rSh.z) / 2;
    const shWidth = dist2D(lSh, rSh) || 0.2;

    let offset = 192;
    for (const idx of POSE_INDICES) {
      const p = poseLm[idx];
      vec[offset++] = round5((p.x - cx) / shWidth);
      vec[offset++] = round5((p.y - cy) / shWidth);
      vec[offset++] = round5((p.z - cz) / shWidth);
    }
    vec[219] = 1; // pose present
    // Cross-arm cue: average distance from each wrist to opposite elbow
    const crossDist =
      (dist2D(poseLm[15], poseLm[14]) + dist2D(poseLm[16], poseLm[13])) / (2 * shWidth);
    vec[220] = round5(Math.min(3.0, crossDist));
    // Shrug/Bow cue: vertical gap between nose and mid-shoulder line
    vec[221] = round5((cy - poseLm[0].y) / shWidth);
  } else {
    vec[219] = 0;
    vec[220] = 2.0;
    vec[221] = 0.6;
  }

  // [222..233] Temporal motion (waving, clapping, bow) + mouth/forehead contact distances
  const lw = hands[0]?.[0] || (poseLm ? poseLm[15] : null);
  const rw = hands[1]?.[0] || (poseLm ? poseLm[16] : null);
  const curHandDist = hands[0] && hands[1] ? dist2D(hands[0][9], hands[1][9]) : 1.0;
  const curNoseY = faceLm ? faceLm[1].y : poseLm ? poseLm[0].y : 0.5;

  motionHistory.push({
    lw: lw ? { x: lw.x, y: lw.y } : null,
    rw: rw ? { x: rw.x, y: rw.y } : null,
    handDist: curHandDist,
    noseY: curNoseY
  });
  if (motionHistory.length > MOTION_WINDOW) motionHistory.shift();

  let lwDx = 0, lwDy = 0, lwN = 0;
  let rwDx = 0, rwDy = 0, rwN = 0;
  let hdDelta = 0, minHd = curHandDist, hdN = 0;
  let noseDy = 0, noseN = 0;

  for (let i = 1; i < motionHistory.length; i++) {
    const prev = motionHistory[i - 1];
    const cur = motionHistory[i];
    if (prev.lw && cur.lw) {
      lwDx += Math.abs(cur.lw.x - prev.lw.x);
      lwDy += Math.abs(cur.lw.y - prev.lw.y);
      lwN++;
    }
    if (prev.rw && cur.rw) {
      rwDx += Math.abs(cur.rw.x - prev.rw.x);
      rwDy += Math.abs(cur.rw.y - prev.rw.y);
      rwN++;
    }
    hdDelta += Math.abs(cur.handDist - prev.handDist);
    if (cur.handDist < minHd) minHd = cur.handDist;
    hdN++;
    noseDy += cur.noseY - prev.noseY;
    noseN++;
  }

  const mLwDx = lwN ? lwDx / lwN : 0;
  const mLwDy = lwN ? lwDy / lwN : 0;
  const mRwDx = rwN ? rwDx / rwN : 0;
  const mRwDy = rwN ? rwDy / rwN : 0;

  vec[222] = round5(mLwDx);
  vec[223] = round5(mLwDy);
  vec[224] = round5(Math.hypot(mLwDx, mLwDy));
  vec[225] = round5(mRwDx);
  vec[226] = round5(mRwDy);
  vec[227] = round5(Math.hypot(mRwDx, mRwDy));
  vec[228] = round5(hdN ? hdDelta / hdN : 0);
  vec[229] = round5(Math.min(2.0, minHd));
  vec[230] = round5(noseN ? noseDy / noseN : 0);
  vec[231] = round5(curNoseY);

  // Closest index tip to lips (shushing) & closest palm to forehead (headache/salute/face_palm)
  let minMouthDist = 2.0;
  let minForeheadDist = 2.0;
  if (faceLm) {
    const lips = faceLm[13];
    const forehead = faceLm[10];
    for (const lm of hands) {
      if (!lm) continue;
      minMouthDist = Math.min(minMouthDist, dist2D(lm[8], lips) / eyeDist);
      minForeheadDist = Math.min(minForeheadDist, dist2D(lm[9], forehead) / eyeDist);
    }
  }
  vec[232] = round5(Math.min(2.0, minMouthDist));
  vec[233] = round5(Math.min(2.0, minForeheadDist));

  return vec;
}

// Finger state helper for live RULES fallback
function getFingerStates(lm) {
  const wrist = lm[0];
  const scale = dist2D(wrist, lm[9]) || 0.1;
  const ext = (tip, pip) => dist2D(lm[tip], wrist) > dist2D(lm[pip], wrist) * 1.15;
  const curled = (tip, pip) => dist2D(lm[tip], wrist) < dist2D(lm[pip], wrist) * 1.12;
  const thumbExt = dist2D(lm[4], lm[17]) > dist2D(lm[3], lm[17]) * 1.12;

  return {
    scale,
    thumb: thumbExt,
    index: ext(8, 6),
    middle: ext(12, 10),
    ring: ext(16, 14),
    pinky: ext(20, 18),
    indexCurled: curled(8, 6),
    middleCurled: curled(12, 10),
    ringCurled: curled(16, 14),
    pinkyCurled: curled(20, 18)
  };
}

function classifySingleHandRule(lm, handGesture, motionSpeed) {
  const f = getFingerStates(lm);
  const gName = handGesture?.categoryName || "";
  const gScore = handGesture?.score || 0;

  // Middle finger
  if (f.middle && f.indexCurled && f.ringCurled && f.pinkyCurled) return "fuck";

  // OK sign (thumb + index pinched, other 3 extended)
  if (dist2D(lm[4], lm[8]) / f.scale < 0.36 && f.middle && f.ring && f.pinky) return "ok_sign";

  // Finger heart (thumb + index pinched, other 3 curled)
  if (dist2D(lm[4], lm[8]) / f.scale < 0.35 && f.middleCurled && f.ringCurled && f.pinkyCurled) {
    return "finger_heart";
  }

  // Call me (thumb + pinky extended, middle 3 curled)
  if (f.thumb && f.pinky && f.indexCurled && f.middleCurled && f.ringCurled) return "call_me";

  // Finger love (ILY: thumb + index + pinky extended) vs Rock on (index + pinky extended)
  if (f.index && f.pinky && f.middleCurled && f.ringCurled) {
    return f.thumb ? "finger_love" : "rock_on";
  }

  // Peace sign vs Crossed finger (index + middle extended)
  if (f.index && f.middle && f.ringCurled && f.pinkyCurled) {
    const tipGap = dist2D(lm[8], lm[12]) / f.scale;
    return tipGap < 0.22 ? "crossed_finger" : "peace_sign";
  }

  // Pointing directions (only index extended)
  if (f.index && f.middleCurled && f.ringCurled && f.pinkyCurled) {
    const dx = lm[8].x - lm[5].x;
    const dy = lm[8].y - lm[5].y;
    const dz = lm[8].z - lm[5].z;
    const planar = Math.hypot(dx, dy);

    if (Math.abs(dz) > planar * 1.15 && Math.abs(dz) > 0.04) {
      return dz < 0 ? "pointing_front" : "pointing_back";
    }
    if (Math.abs(dy) >= Math.abs(dx)) {
      return dy < 0 ? "pointing_up" : "pointing_down";
    }
    // Mirrored webcam: smaller x is viewer-right, larger x is viewer-left
    return dx < 0 ? "pointing_right" : "pointing_left";
  }

  // Thumbs up / down
  if (gName === "Thumb_Up" && gScore >= 0.55) return "thumbs_up";
  if (gName === "Thumb_Down" && gScore >= 0.55) return "thumbs_down";
  if (f.indexCurled && f.middleCurled && f.ringCurled && f.pinkyCurled) {
    if (lm[4].y < lm[3].y && lm[4].y < lm[5].y - f.scale * 0.15) return "thumbs_up";
    if (lm[4].y > lm[3].y && lm[4].y > lm[5].y + f.scale * 0.15) return "thumbs_down";
    return "raised_fist";
  }

  // Waving hand (open palm with horizontal motion)
  if (f.index && f.middle && f.ring && f.pinky && motionSpeed > 0.015) {
    return "waving_hand";
  }

  return null;
}

function smoothPrediction(bestId, conf) {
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
    conf,
    isStable: maxVotes >= 3 && conf >= CONFIDENCE_THRESHOLD
  };
}

// Live RULES fallback (used if ONNX model is missing or incompatible)
function predictWithRules(faceLm, handLms, gestureResult, poseLm, scores, vec) {
  const eyeDist = faceLm ? dist2D(faceLm[33], faceLm[263]) || 0.1 : 0.1;

  // 1. Two-hand interaction rules (folded hands, clapping, 2-hand heart)
  if (handLms.length >= 2) {
    const [h1, h2] = handLms;
    const s = (dist2D(h1[0], h1[9]) + dist2D(h2[0], h2[9])) / 2 || 0.1;
    const palmDist = dist2D(h1[9], h2[9]) / s;
    const clapMotion = vec[228];

    if (clapMotion > 0.025 && vec[229] < 0.25) {
      return smoothPrediction(CLASS_ID_BY_KEY.clapping_hands, 0.88);
    }
    if (palmDist < 0.75 && dist2D(h1[12], h2[12]) / s < 0.7) {
      return smoothPrediction(CLASS_ID_BY_KEY.folded_hands, 0.88);
    }
    if (
      dist2D(h1[8], h2[8]) / s < 0.75 &&
      dist2D(h1[4], h2[4]) / s < 0.75 &&
      dist2D(h1[0], h2[0]) / s > 0.85
    ) {
      return smoothPrediction(CLASS_ID_BY_KEY.finger_heart, 0.9);
    }
  }

  // 2. Face-contact hand rules (shushing, face palm, salute, headache, cry)
  if (faceLm && handLms.length > 0) {
    const lips = faceLm[13];
    const nose = faceLm[1];
    const forehead = faceLm[10];
    const browCorners = [faceLm[54], faceLm[284]];
    const temples = [faceLm[54], faceLm[284], faceLm[127], faceLm[356]];
    const eyes = [faceLm[33], faceLm[263]];

    for (const lm of handLms) {
      const f = getFingerStates(lm);
      if (f.index && f.middleCurled && f.ringCurled && dist2D(lm[8], lips) / eyeDist < 0.5) {
        return smoothPrediction(CLASS_ID_BY_KEY.shushing, 0.9);
      }
      if (f.index && f.middle && f.ring && dist2D(lm[9], nose) / eyeDist < 0.55) {
        return smoothPrediction(CLASS_ID_BY_KEY.face_palm, 0.88);
      }
      if (
        f.index && f.middle && f.ring && f.pinky &&
        browCorners.some((bc) => dist2D(lm[8], bc) / eyeDist < 0.6) &&
        lm[0].y > lm[8].y
      ) {
        return smoothPrediction(CLASS_ID_BY_KEY.salute, 0.84);
      }
      if (
        dist2D(lm[9], forehead) / eyeDist < 0.72 ||
        temples.some((t) => dist2D(lm[9], t) / eyeDist < 0.7)
      ) {
        return smoothPrediction(CLASS_ID_BY_KEY.headache, 0.86);
      }
      const sadFace = ((scores.mouthFrownLeft || 0) + (scores.mouthFrownRight || 0)) / 2 > 0.25;
      if (sadFace && eyes.some((e) => dist2D(lm[8], e) / eyeDist < 0.5)) {
        return smoothPrediction(CLASS_ID_BY_KEY.cry, 0.82);
      }
    }
  }

  // 3. Upper-body pose rules (raising both hands, cross arm, open arms, shrug, bow)
  if (poseLm && poseLm.length > 24) {
    const lSh = poseLm[11], rSh = poseLm[12];
    const lEl = poseLm[13], rEl = poseLm[14];
    const lWr = poseLm[15], rWr = poseLm[16];
    const nose = poseLm[0];
    const shWidth = dist2D(lSh, rSh) || 0.2;
    const midShY = (lSh.y + rSh.y) / 2;

    if (lWr.y < nose.y && rWr.y < nose.y && handLms.length >= 2) {
      return smoothPrediction(CLASS_ID_BY_KEY.raising_both_hands, 0.88);
    }
    if (
      dist2D(lWr, rEl) / shWidth < 0.55 &&
      dist2D(rWr, lEl) / shWidth < 0.55
    ) {
      return smoothPrediction(CLASS_ID_BY_KEY.cross_arm, 0.86);
    }
    if (
      dist2D(lWr, rWr) / shWidth > 2.3 &&
      Math.abs(lWr.y - lSh.y) / shWidth < 0.65 &&
      Math.abs(rWr.y - rSh.y) / shWidth < 0.65
    ) {
      return smoothPrediction(CLASS_ID_BY_KEY.open_arms, 0.84);
    }
    if (
      (midShY - nose.y) / shWidth < 0.28 &&
      lWr.y < lEl.y + 0.08 &&
      rWr.y < rEl.y + 0.08 &&
      dist2D(lWr, rWr) / shWidth > 1.3
    ) {
      return smoothPrediction(CLASS_ID_BY_KEY.shrug, 0.82);
    }
    if ((midShY - nose.y) / shWidth < 0.15 && nose.y > midShY - 0.04) {
      return smoothPrediction(CLASS_ID_BY_KEY.bow, 0.82);
    }
  }

  // 4. Hand signs (single or double hand)
  const motionSpeed = Math.max(vec[224], vec[227]);
  const handMatches = [];
  for (let i = 0; i < handLms.length; i++) {
    const match = classifySingleHandRule(
      handLms[i],
      gestureResult.gestures?.[i]?.[0],
      motionSpeed
    );
    if (match) handMatches.push(match);
  }

  if (handMatches.length > 0) {
    // Two raised fists -> fighting stance
    if (handMatches.length === 2 && handMatches[0] === "raised_fist" && handMatches[1] === "raised_fist") {
      return smoothPrediction(CLASS_ID_BY_KEY.fighting, 0.88);
    }
    const chosen = handMatches[0];
    return smoothPrediction(CLASS_ID_BY_KEY[chosen], 0.9);
  }

  // 5. Facial expressions (eye roll, surprise, laugh, smile, cry, neutral)
  if (faceLm) {
    const eyeUp = ((scores.eyeLookUpLeft || 0) + (scores.eyeLookUpRight || 0)) / 2;
    const jawOpen = scores.jawOpen || 0;
    const browUp = scores.browInnerUp || 0;
    const smileAvg = ((scores.mouthSmileLeft || 0) + (scores.mouthSmileRight || 0)) / 2;
    const frownAvg = ((scores.mouthFrownLeft || 0) + (scores.mouthFrownRight || 0)) / 2;

    if (eyeUp > 0.55) return smoothPrediction(CLASS_ID_BY_KEY.eye_roll, 0.88);
    if (smileAvg > 0.45 && jawOpen > 0.32) return smoothPrediction(CLASS_ID_BY_KEY.laugh, 0.9);
    if (jawOpen > 0.42 || (jawOpen > 0.3 && browUp > 0.25)) {
      return smoothPrediction(CLASS_ID_BY_KEY.surprise, 0.9);
    }
    if (smileAvg > 0.4) return smoothPrediction(CLASS_ID_BY_KEY.smile, 0.88);
    if (frownAvg > 0.42 && browUp > 0.3) return smoothPrediction(CLASS_ID_BY_KEY.cry, 0.8);
    return smoothPrediction(CLASS_ID_BY_KEY.neutral, 0.82);
  }

  return { label: "none", conf: 0, isStable: false };
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = Array.from(logits, (v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

async function predictWithOnnx(features234) {
  const inputTensor = new ort.Tensor("float32", Float32Array.from(features234), [1, FEATURE_DIM]);
  const outputs = await onnxSession.run({ [onnxInputName]: inputTensor });
  const logits = outputs[onnxOutputName].data;
  const probs = softmax(logits);

  let bestId = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestId]) bestId = i;
  }
  return smoothPrediction(bestId, probs[bestId] || 0);
}

function drawHud(
  faceLandmarks,
  handLandmarksList,
  poseLandmarks,
  activeLabel,
  handMode,
  confidence,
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

  // Upper-body pose skeleton
  if (showHandSkeleton && poseLandmarks && poseLandmarks.length > 24) {
    hudCtx.strokeStyle = "rgba(56, 189, 248, 0.7)";
    hudCtx.lineWidth = 2.5;
    for (const [a, b] of UPPER_POSE_CONNECTIONS) {
      hudCtx.beginPath();
      hudCtx.moveTo((1 - poseLandmarks[a].x) * w, poseLandmarks[a].y * h);
      hudCtx.lineTo((1 - poseLandmarks[b].x) * w, poseLandmarks[b].y * h);
      hudCtx.stroke();
    }
  }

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
    hudCtx.strokeStyle = "#39ff14";
    hudCtx.lineWidth = 3;
    hudCtx.strokeRect(
      (1 - Math.min(1, maxX + padX)) * w,
      Math.max(0, minY - padY) * h,
      (Math.min(1, maxX + padX) - Math.max(0, minX - padX)) * w,
      (Math.min(1, maxY + padY) - Math.max(0, minY - padY)) * h
    );
  }

  // Hand bounding boxes & skeletons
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
      hudCtx.strokeStyle = "#39ff14";
      hudCtx.lineWidth = 2.5;
      hudCtx.strokeRect(
        (1 - Math.min(1, maxX + pad)) * w,
        Math.max(0, minY - pad) * h,
        (Math.min(1, maxX + pad) - Math.max(0, minX - pad)) * w,
        (Math.min(1, maxY + pad) - Math.max(0, minY - pad)) * h
      );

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

  // Telemetry overlay
  hudCtx.textBaseline = "top";
  hudCtx.shadowColor = "rgba(0, 0, 0, 0.85)";
  hudCtx.shadowBlur = 4;

  hudCtx.fillStyle = "#39ff14";
  hudCtx.font = "bold 18px ui-monospace, Menlo, monospace";
  hudCtx.fillText(`${activeLabel} [${handMode}]`, 14, 14);
  hudCtx.fillText(confidence.toFixed(2), 14, 36);

  const smileAvg = ((scores.mouthSmileLeft || 0) + (scores.mouthSmileRight || 0)) / 2;
  const metrics = [
    `engine: ${modelMode}`,
    `hands: ${handLandmarksList.length} (${handMode})`,
    `pose: ${poseLandmarks ? "ok" : "none"}`,
    `smile: ${smileAvg.toFixed(2)}`,
    `jaw_open: ${(scores.jawOpen || 0).toFixed(2)}`
  ];

  hudCtx.fillStyle = "#a3e635";
  hudCtx.font = "bold 13px ui-monospace, Menlo, monospace";
  metrics.forEach((line, idx) => hudCtx.fillText(line, 14, 66 + idx * 18));
  hudCtx.shadowBlur = 0;
}

async function init() {
  try {
    clearMeme();
    assetBase = await detectAssetBase();

    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    [faceLandmarker, gestureRecognizer, poseLandmarker] = await Promise.all([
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
      }),
      PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numPoses: 1
      })
    ]);

    const modelUrls =
      assetBase === "."
        ? ["./models/meme_classifier.onnx", "./public/models/meme_classifier.onnx"]
        : ["./public/models/meme_classifier.onnx", "./models/meme_classifier.onnx"];

    let loadedModelUrl = null;
    for (const url of modelUrls) {
      try {
        onnxSession = await ort.InferenceSession.create(url, {
          executionProviders: ["wasm"]
        });
        loadedModelUrl = url;
        if (url.startsWith("./public/")) assetBase = "./public";
        else assetBase = ".";
        break;
      } catch {
        // Try alternate model path
      }
    }

    if (onnxSession && loadedModelUrl) {
      onnxInputName = onnxSession.inputNames?.[0] || "input";
      onnxOutputName = onnxSession.outputNames?.[0] || "output";

      const probe = new ort.Tensor("float32", new Float32Array(FEATURE_DIM), [1, FEATURE_DIM]);
      const probeOut = await onnxSession.run({ [onnxInputName]: probe });
      const outLen = probeOut[onnxOutputName]?.data?.length || 0;

      if (outLen === MEME_CLASSES.length) {
        onnxReadyForClasses = true;
        if (statusLine) {
          statusLine.style.color = "#4ade80";
          statusLine.textContent = "Custom 36-class ONNX model + Face/Hand/Pose HUD active";
        }
      } else {
        onnxReadyForClasses = false;
        if (statusLine) {
          statusLine.style.color = "#4ade80";
          statusLine.textContent =
            `Live 36-class Rules active (ONNX output had ${outLen} classes; expected ${MEME_CLASSES.length})`;
        }
      }
    } else {
      onnxReadyForClasses = false;
      if (statusLine) {
        statusLine.style.color = "#4ade80";
        statusLine.textContent = "Live 36-class Rules + Face/Hand/Pose HUD active";
      }
      console.warn("ONNX model not found at ./models/ or ./public/models/, using live rules.");
    }

    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    video.addEventListener("loadeddata", () => predictLoop());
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
    const now = Math.max(performance.now(), lastTimestampMs + 1);
    lastTimestampMs = now;

    try {
      const gestureResult = gestureRecognizer.recognizeForVideo(video, now);
      const faceResult = faceLandmarker.detectForVideo(video, now);
      const poseResult = poseLandmarker.detectForVideo(video, now);

      const faceLm = faceResult.faceLandmarks?.[0] || null;
      const handLms = gestureResult.landmarks || [];
      const poseLm = poseResult.landmarks?.[0] || null;
      const handMode = detectHandMode(handLms, gestureResult);

      const scores = {};
      if (faceResult.faceBlendshapes && faceResult.faceBlendshapes.length > 0) {
        for (const b of faceResult.faceBlendshapes[0].categories) {
          scores[b.categoryName] = b.score;
        }
      }

      const features234 = extractFeatures234(faceResult, gestureResult, poseResult);

      if (isRecording && (faceLm || handLms.length > 0 || poseLm)) {
        dataset.push({ label: recordingLabel, features: features234 });
      }

      if (faceLm || handLms.length > 0 || poseLm) {
        const useOnnx = onnxSession && onnxReadyForClasses;
        const pred = useOnnx
          ? await predictWithOnnx(features234)
          : predictWithRules(faceLm, handLms, gestureResult, poseLm, scores, features234);

        drawHud(
          faceLm,
          handLms,
          poseLm,
          pred.label,
          handMode,
          pred.conf,
          scores,
          useOnnx ? "ONNX" : "RULES"
        );

        if (pred.isStable) {
          lowConfFrames = 0;
          if (EMPTY_ON_NEUTRAL && pred.label === "neutral") {
            clearMeme();
          } else {
            updateMeme(pred.label, handMode);
          }
        } else if (pred.conf < CONFIDENCE_THRESHOLD) {
          lowConfFrames += 1;
          if (lowConfFrames >= SMOOTH_WINDOW) clearMeme();
        }
      } else {
        predictionHistory.length = 0;
        lowConfFrames = 0;
        drawHud(faceLm, handLms, poseLm, "none", "none", 0.0, scores, "IDLE");
        clearMeme();
      }
    } finally {
      isInferencing = false;
    }
  }
  requestAnimationFrame(predictLoop);
}

init();
