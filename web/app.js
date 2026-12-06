import {
  FaceLandmarker,
  GestureRecognizer,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const EXPRESSION_LABELS = [
  "happy",
  "surprised",
  "angry",
  "sad",
  "skeptical",
  "disgusted",
  "thinking",
  "neutral",
];

const MEDIAPIPE_GESTURE_MAP = {
  Thumb_Up: "thumbs_up",
  Thumb_Down: "thumbs_down",
  Victory: "peace",
  Open_Palm: "open_palm",
  Pointing_Up: "pointing",
  Closed_Fist: "fist",
  ILoveYou: "iloveyou",
};

const GESTURE_DISPLAY_NAMES = {
  thumbs_up: "Thumbs Up",
  thumbs_down: "Thumbs Down",
  peace: "Peace Sign",
  open_palm: "Open Palm",
  pointing: "Pointing",
  fist: "Clenched Fist",
  iloveyou: "Rock On / ILY",
  facepalm: "Facepalm",
  none: "None",
};

const statusText = document.getElementById("statusText");
const toggleCamBtn = document.getElementById("toggleCamBtn");
const nextMatchBtn = document.getElementById("nextMatchBtn");
const showOverlayChk = document.getElementById("showOverlay");
const autoVarietyChk = document.getElementById("autoVariety");
const holdSlider = document.getElementById("holdSlider");
const holdValue = document.getElementById("holdValue");
const sensSlider = document.getElementById("sensSlider");
const sensValue = document.getElementById("sensValue");

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const gestureBadge = document.getElementById("gestureBadge");
const expressionBars = document.getElementById("expressionBars");
const matchedMemeImg = document.getElementById("matchedMeme");
const memePlaceholder = document.getElementById("memePlaceholder");
const matchTitle = document.getElementById("matchTitle");
const matchMeta = document.getElementById("matchMeta");
const runnerUpGrid = document.getElementById("runnerUpGrid");

let memes = [];
let faceLandmarker = null;
let gestureRecognizer = null;
let stream = null;
let running = false;
let rafId = null;

let lastVideoTime = -1;
let lastTimestampMs = 0;

// Smoothed live state
let smoothedExpr = Object.fromEntries(EXPRESSION_LABELS.map((k) => [k, k === "neutral" ? 1 : 0]));
let smoothedGesture = { name: "none", confidence: 0 };
const SMOOTH_ALPHA = 0.28;

// Hysteresis & variety state
let currentMeme = null;
let currentRanked = [];
let lastSwitchTime = 0;
let recentIds = [];
const HYSTERESIS_MARGIN = 0.16;

function buildExpressionMeters() {
  expressionBars.innerHTML = "";
  for (const label of EXPRESSION_LABELS) {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span>${label}</span>
      <div class="bar-track"><div id="bar-${label}" class="bar-fill"></div></div>
      <span id="val-${label}">0%</span>
    `;
    expressionBars.appendChild(row);
  }
}

function updateExpressionMeters(scores) {
  for (const label of EXPRESSION_LABELS) {
    const pct = Math.round((scores[label] || 0) * 100);
    const fill = document.getElementById(`bar-${label}`);
    const val = document.getElementById(`val-${label}`);
    if (fill) fill.style.width = `${pct}%`;
    if (val) val.textContent = `${pct}%`;
  }
}

async function createVisionTask(factory, vision, options) {
  try {
    return await factory.createFromOptions(vision, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: "GPU" },
    });
  } catch {
    return await factory.createFromOptions(vision, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: "CPU" },
    });
  }
}

async function init() {
  buildExpressionMeters();

  try {
    const res = await fetch("memes_index.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    memes = data.memes.map((m) => {
      const vec = EXPRESSION_LABELS.map((k) => m.expressions[k] || 0);
      const norm = Math.hypot(...vec) || 1;
      return { ...m, exprVec: vec, exprNorm: norm };
    });
    statusText.textContent = `Loaded ${memes.length} memes. Loading MediaPipe vision models...`;
  } catch (err) {
    statusText.textContent =
      "Could not load memes_index.json. Run preprocess_and_index.py and serve the web/ folder over HTTP.";
    console.error(err);
    return;
  }

  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    [faceLandmarker, gestureRecognizer] = await Promise.all([
      createVisionTask(FaceLandmarker, vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        },
        runningMode: "VIDEO",
        outputFaceBlendshapes: true,
        numFaces: 1,
      }),
      createVisionTask(GestureRecognizer, vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        },
        runningMode: "VIDEO",
        numHands: 2,
      }),
    ]);

    statusText.textContent = `Ready (${memes.length} memes indexed). Click Start Camera to begin.`;
    toggleCamBtn.disabled = false;
  } catch (err) {
    statusText.textContent = "Failed to initialize MediaPipe models. Check your internet connection.";
    console.error(err);
  }
}

function getBlendshapeScores(categories, sensitivity) {
  const b = {};
  for (const c of categories) {
    b[c.categoryName] = c.score;
  }
  const get = (name) => b[name] || 0;
  const avg = (a, c) => (get(a) + get(c)) * 0.5;

  const smile = avg("mouthSmileLeft", "mouthSmileRight");
  const cheek = avg("cheekSquintLeft", "cheekSquintRight");
  const browDown = avg("browDownLeft", "browDownRight");
  const browOuter = avg("browOuterUpLeft", "browOuterUpRight");
  const browInner = get("browInnerUp");
  const eyeWide = avg("eyeWideLeft", "eyeWideRight");
  const eyeSquint = avg("eyeSquintLeft", "eyeSquintRight");
  const noseSneer = avg("noseSneerLeft", "noseSneerRight");
  const frown = avg("mouthFrownLeft", "mouthFrownRight");
  const jawOpen = get("jawOpen");

  const raw = {
    happy: (0.62 * smile + 0.30 * cheek + 0.12 * jawOpen * smile) * 1.35,
    surprised: (0.48 * jawOpen + 0.32 * eyeWide + 0.25 * Math.max(browInner, browOuter)) * 1.35,
    angry: (0.58 * browDown + 0.27 * noseSneer + 0.20 * avg("mouthPressLeft", "mouthPressRight")) * 1.45,
    sad: (0.52 * frown + 0.36 * browInner + 0.16 * avg("mouthLowerDownLeft", "mouthLowerDownRight")) * 1.45,
    skeptical:
      (0.95 * Math.abs(get("browOuterUpLeft") - get("browOuterUpRight")) +
        0.55 * Math.abs(get("browDownLeft") - get("browDownRight")) +
        0.22 * eyeSquint) * 1.4,
    disgusted:
      (0.54 * noseSneer + 0.30 * avg("mouthUpperUpLeft", "mouthUpperUpRight") + 0.18 * frown) * 1.45,
    thinking:
      (0.45 * get("mouthPucker") +
        0.35 * Math.max(get("mouthLeft"), get("mouthRight")) +
        0.20 * eyeSquint +
        0.12 * avg("eyeLookUpLeft", "eyeLookUpRight")) * 1.35,
    neutral: 0,
  };

  let peakActive = 0;
  for (const label of EXPRESSION_LABELS) {
    if (label === "neutral") continue;
    raw[label] = Math.min(1, Math.max(0, raw[label] * sensitivity));
    if (raw[label] > peakActive) peakActive = raw[label];
  }
  raw.neutral = Math.max(0, Math.min(1, 0.58 - peakActive));

  return raw;
}

function detectFacepalm(faceLandmarks, handLandmarksList) {
  if (!faceLandmarks?.length || !handLandmarksList?.length) return 0;

  const face = faceLandmarks[0];
  const forehead = face[10];
  const noseBridge = face[168];
  const leftCheek = face[234];
  const rightCheek = face[454];
  const faceWidth = Math.hypot(leftCheek.x - rightCheek.x, leftCheek.y - rightCheek.y) || 0.2;

  for (const hand of handLandmarksList) {
    const palmX = (hand[0].x + hand[9].x) * 0.5;
    const palmY = (hand[0].y + hand[9].y) * 0.5;
    const dForehead = Math.hypot(palmX - forehead.x, palmY - forehead.y);
    const dBridge = Math.hypot(palmX - noseBridge.x, palmY - noseBridge.y);

    if (Math.min(dForehead, dBridge) < faceWidth * 0.65) {
      return 0.92;
    }
  }
  return 0;
}

function extractLiveGesture(faceResult, gestureResult) {
  const facepalmConf = detectFacepalm(faceResult.faceLandmarks, gestureResult.landmarks);
  if (facepalmConf > 0) {
    return { name: "facepalm", confidence: facepalmConf };
  }

  let best = { name: "none", confidence: 0 };
  if (gestureResult.gestures?.length) {
    for (const handGestures of gestureResult.gestures) {
      const top = handGestures[0];
      if (!top) continue;
      const mapped = MEDIAPIPE_GESTURE_MAP[top.categoryName];
      if (mapped && top.score > best.confidence) {
        best = { name: mapped, confidence: top.score };
      }
    }
  }
  return best;
}

function rankMemes(exprScores, gestureState) {
  const liveVec = EXPRESSION_LABELS.map((k) => exprScores[k] || 0);
  const liveNorm = Math.hypot(...liveVec) || 1;
  const activeGesture = gestureState.confidence >= 0.58 ? gestureState.name : "none";

  const scored = memes.map((meme) => {
    let dot = 0;
    for (let i = 0; i < liveVec.length; i++) {
      dot += liveVec[i] * meme.exprVec[i];
    }
    const exprCos = dot / (liveNorm * meme.exprNorm);

    let score;
    if (activeGesture !== "none") {
      if (meme.gesture === activeGesture) {
        score = 0.65 * (meme.gesture_score * gestureState.confidence) + 0.35 * exprCos;
      } else {
        score = 0.32 * exprCos;
      }
    } else {
      score = exprCos + (meme.gesture === "none" ? 0.03 : 0);
    }

    return { meme, score };
  });

  scored.sort((a, b) => b.score - a.score);
  return { ranked: scored, activeGesture };
}

function displayMeme(item, topExpr, activeGesture) {
  currentMeme = item.meme;
  matchedMemeImg.src = item.meme.file;
  matchedMemeImg.classList.remove("hidden");
  memePlaceholder.classList.add("hidden");

  const gestureLabel =
    activeGesture !== "none" ? ` · ${GESTURE_DISPLAY_NAMES[activeGesture]}` : "";
  matchTitle.textContent = `${topExpr.toUpperCase()}${gestureLabel}`;
  matchMeta.textContent = `${item.meme.id} (${Math.round(item.score * 100)}% match)`;

  recentIds.push(item.meme.id);
  if (recentIds.length > 6) recentIds.shift();
}

function renderRunners(ranked, topExpr, activeGesture) {
  runnerUpGrid.innerHTML = "";
  const candidates = ranked.filter((r) => !currentMeme || r.meme.id !== currentMeme.id).slice(0, 4);
  for (const item of candidates) {
    const btn = document.createElement("button");
    btn.className = "runner-card";
    btn.title = `${item.meme.id} (${Math.round(item.score * 100)}%)`;
    btn.innerHTML = `<img src="${item.meme.file}" alt="${item.meme.id}" loading="lazy" />`;
    btn.addEventListener("click", () => {
      lastSwitchTime = performance.now();
      displayMeme(item, topExpr, activeGesture);
    });
    runnerUpGrid.appendChild(btn);
  }
}

function drawLandmarks(faceResult, gestureResult) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!showOverlayChk.checked) return;

  if (faceResult.faceLandmarks?.length) {
    ctx.fillStyle = "rgba(34, 211, 238, 0.7)";
    for (const pt of faceResult.faceLandmarks[0]) {
      ctx.fillRect(pt.x * canvas.width, pt.y * canvas.height, 2, 2);
    }
  }

  if (gestureResult.landmarks?.length) {
    ctx.fillStyle = "rgba(52, 211, 153, 0.95)";
    for (const hand of gestureResult.landmarks) {
      for (const pt of hand) {
        ctx.beginPath();
        ctx.arc(pt.x * canvas.width, pt.y * canvas.height, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}

function loop() {
  if (!running) return;

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const now = performance.now();
    const ts = Math.max(now, lastTimestampMs + 1);
    lastTimestampMs = ts;

    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    const faceResult = faceLandmarker.detectForVideo(video, ts);
    const gestureResult = gestureRecognizer.recognizeForVideo(video, ts);
    drawLandmarks(faceResult, gestureResult);

    const sensitivity = parseFloat(sensSlider.value);
    if (faceResult.faceBlendshapes?.length) {
      const liveExpr = getBlendshapeScores(faceResult.faceBlendshapes[0].categories, sensitivity);
      for (const label of EXPRESSION_LABELS) {
        smoothedExpr[label] =
          SMOOTH_ALPHA * liveExpr[label] + (1 - SMOOTH_ALPHA) * smoothedExpr[label];
      }
    }

    const liveGesture = extractLiveGesture(faceResult, gestureResult);
    if (liveGesture.name === smoothedGesture.name) {
      smoothedGesture.confidence =
        SMOOTH_ALPHA * liveGesture.confidence + (1 - SMOOTH_ALPHA) * smoothedGesture.confidence;
    } else if (liveGesture.confidence > 0.52) {
      smoothedGesture = { ...liveGesture };
    } else {
      smoothedGesture.confidence *= 0.75;
      if (smoothedGesture.confidence < 0.2) {
        smoothedGesture = { name: "none", confidence: 0 };
      }
    }

    updateExpressionMeters(smoothedExpr);

    if (smoothedGesture.name !== "none" && smoothedGesture.confidence >= 0.58) {
      gestureBadge.textContent = `Gesture: ${GESTURE_DISPLAY_NAMES[smoothedGesture.name]} (${Math.round(
        smoothedGesture.confidence * 100
      )}%)`;
      gestureBadge.classList.remove("hidden");
    } else {
      gestureBadge.classList.add("hidden");
    }

    const topExpr = EXPRESSION_LABELS.reduce((best, label) =>
      smoothedExpr[label] > smoothedExpr[best] ? label : best
    );

    const { ranked, activeGesture } = rankMemes(smoothedExpr, smoothedGesture);
    currentRanked = ranked;

    const holdMs = parseFloat(holdSlider.value) * 1000;
    const elapsed = now - lastSwitchTime;
    const currentEntry = currentMeme
      ? ranked.find((r) => r.meme.id === currentMeme.id)
      : null;

    let candidate = ranked[0];
    if (autoVarietyChk.checked && elapsed >= holdMs) {
      const freshTop = ranked.slice(0, 3).find((r) => !recentIds.includes(r.meme.id));
      if (freshTop && ranked[0].score - freshTop.score < 0.08) {
        candidate = freshTop;
      }
    }

    const shouldSwitch =
      !currentMeme ||
      (elapsed >= holdMs && candidate.meme.id !== currentMeme.id) ||
      (currentEntry && candidate.score - currentEntry.score >= HYSTERESIS_MARGIN);

    if (shouldSwitch) {
      lastSwitchTime = now;
      displayMeme(candidate, topExpr, activeGesture);
      renderRunners(ranked, topExpr, activeGesture);
    }
  }

  rafId = requestAnimationFrame(loop);
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    running = true;
    toggleCamBtn.textContent = "Stop Camera";
    nextMatchBtn.disabled = false;
    statusText.textContent = "Live tracking active.";
    loop();
  } catch (err) {
    statusText.textContent = "Camera access denied or unavailable.";
    console.error(err);
  }
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  toggleCamBtn.textContent = "Start Camera";
  nextMatchBtn.disabled = true;
  statusText.textContent = "Camera stopped.";
}

toggleCamBtn.addEventListener("click", () => {
  if (running) stopCamera();
  else startCamera();
});

nextMatchBtn.addEventListener("click", () => {
  if (!currentRanked.length) return;
  const next = currentRanked.find((r) => !currentMeme || r.meme.id !== currentMeme.id);
  if (!next) return;
  const topExpr = EXPRESSION_LABELS.reduce((best, label) =>
    smoothedExpr[label] > smoothedExpr[best] ? label : best
  );
  const activeGesture = smoothedGesture.confidence >= 0.58 ? smoothedGesture.name : "none";
  lastSwitchTime = performance.now();
  displayMeme(next, topExpr, activeGesture);
  renderRunners(currentRanked, topExpr, activeGesture);
});

holdSlider.addEventListener("input", () => {
  holdValue.textContent = `${parseFloat(holdSlider.value).toFixed(1)}s`;
});

sensSlider.addEventListener("input", () => {
  sensValue.textContent = `${parseFloat(sensSlider.value).toFixed(2)}x`;
});

init();