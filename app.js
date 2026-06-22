/**
 * SpinePosture - 脊椎健康姿勢檢測
 * 使用 MediaPipe Pose Landmarker 進行即時影像或上傳圖片的姿勢分析，
 * 並提供日常習慣自我評量問卷。
 */

import { FilesetResolver, PoseLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9/+esm';

const video = document.getElementById('webcam');
const previewImg = document.getElementById('preview-image');
const canvas = document.getElementById('output_canvas');
const canvasCtx = canvas.getContext('2d');
const startBtn = document.getElementById('start-camera');
const uploadBtn = document.getElementById('upload-image-btn');
const uploadInput = document.getElementById('image-upload');
const stopBtn = document.getElementById('stop-camera');
const overlay = document.getElementById('camera-overlay');
const loading = document.getElementById('loading');

const metricEls = {
  neck: document.getElementById('metric-neck'),
  shoulders: document.getElementById('metric-shoulders'),
  trunk: document.getElementById('metric-trunk'),
  summary: document.getElementById('metric-summary'),
};

const quizForm = document.getElementById('posture-quiz');
const quizReset = document.getElementById('quiz-reset');
const quizResult = document.getElementById('quiz-result');
const resultBadge = document.getElementById('result-badge');
const resultTitle = document.getElementById('result-title');
const resultDesc = document.getElementById('result-desc');
const resultTips = document.getElementById('result-tips');

let poseLandmarker = null;
let runningMode = 'IMAGE';
let webcamRunning = false;
let lastVideoTime = -1;

// ==========================
// Utility: vector / geometry
// ==========================

function isVisible(landmark, threshold = 0.5) {
  if (!landmark) return false;
  // MediaPipe 某些輸出可能不包含 visibility，此時直接視為可見
  if (typeof landmark.visibility !== 'number') return true;
  return landmark.visibility > threshold;
}

function midpoint(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

function angleWithVertical(vec) {
  const up = { x: 0, y: -1 };
  const dot = vec.x * up.x + vec.y * up.y;
  const mag = Math.hypot(vec.x, vec.y);
  if (mag === 0) return 0;
  const rad = Math.acos(Math.min(1, Math.max(-1, dot / mag)));
  return (rad * 180) / Math.PI;
}

function angleWithHorizontal(vec) {
  const right = { x: 1, y: 0 };
  const dot = vec.x * right.x + vec.y * right.y;
  const mag = Math.hypot(vec.x, vec.y);
  if (mag === 0) return 0;
  const rad = Math.acos(Math.min(1, Math.max(-1, dot / mag)));
  return (rad * 180) / Math.PI;
}

function classifyAngle(value, goodMax, warnMax) {
  if (value <= goodMax) return { label: '良好', class: 'status-good' };
  if (value <= warnMax) return { label: '注意', class: 'status-warn' };
  return { label: '警訊', class: 'status-bad' };
}

function escapeHtml(str) {
  return str
    .replace(/&/g, '&')
    .replace(/</g, '<')
    .replace(/>/g, '>')
    .replace(/"/g, '"')
    .replace(/'/g, '&#039;');
}

function setLoading(show, text = '正在載入姿勢模型…') {
  loading.querySelector('p').textContent = text;
  if (show) loading.classList.remove('hidden');
  else loading.classList.add('hidden');
}

function setOverlay(msg, showActions = true) {
  overlay.querySelector('p').textContent = msg;
  if (showActions) overlay.classList.remove('hidden');
  else overlay.classList.add('hidden');
}

// ==========================
// MediaPipe Pose Landmarker
// ==========================

async function createPoseLandmarker() {
  if (poseLandmarker) return;

  const vision = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9/wasm'
  );

  const options = {
    baseOptions: {
      modelAssetPath:
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
      delegate: 'GPU',
    },
    runningMode: 'IMAGE',
    numPoses: 1,
  };

  try {
    poseLandmarker = await PoseLandmarker.createFromOptions(vision, options);
  } catch (gpuErr) {
    console.warn('GPU delegate failed, falling back to CPU:', gpuErr);
    options.baseOptions.delegate = 'CPU';
    poseLandmarker = await PoseLandmarker.createFromOptions(vision, options);
  }
  runningMode = 'IMAGE';
}

async function switchRunningMode(mode) {
  if (!poseLandmarker || runningMode === mode) return;
  await poseLandmarker.setOptions({ runningMode: mode });
  runningMode = mode;
}

// ==========================
// Webcam detection
// ==========================

async function initCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setOverlay('您的瀏覽器不支援攝影機功能，請改用「上傳圖片」方式。');
    return;
  }

  startBtn.disabled = true;
  uploadBtn.disabled = true;
  setLoading(true, '正在載入模型與啟動攝影機…');
  setOverlay('', false);

  try {
    await createPoseLandmarker();
    await switchRunningMode('VIDEO');

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720, facingMode: 'user' },
      audio: false,
    });

    previewImg.classList.add('hidden');
    video.classList.remove('hidden');
    video.srcObject = stream;

    // 等待影像尺寸就緒（最多 5 秒）
    await new Promise((resolve, reject) => {
      const onReady = () => {
        cleanup();
        resolve();
      };
      const onError = (e) => {
        cleanup();
        reject(new Error('攝影機影片載入失敗'));
      };
      const timer = setTimeout(() => {
        cleanup();
        resolve(); // 逾時仍繼續，使用後備尺寸
      }, 5000);
      const cleanup = () => {
        clearTimeout(timer);
        video.removeEventListener('loadedmetadata', onReady);
        video.removeEventListener('error', onError);
      };
      video.addEventListener('loadedmetadata', onReady);
      video.addEventListener('error', onError);
      if (video.videoWidth > 0) {
        onReady();
        return;
      }
      video.play().catch(onError);
    });

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    console.log('[SpinePosture] Camera ready:', canvas.width, 'x', canvas.height);

    webcamRunning = true;
    stopBtn.disabled = false;
    setLoading(false);

    console.log('[SpinePosture] Starting prediction loop');
    predictWebcam();
  } catch (err) {
    console.error('Camera or model error:', err);
    setLoading(false);
    startBtn.disabled = false;
    uploadBtn.disabled = false;

    let msg = '無法啟動攝影機或載入模型。';
    if (err.name === 'NotAllowedError') {
      msg = '攝影機權限被拒絕，請在網址列允許後再試，或改用「上傳圖片」。';
    } else if (err.name === 'NotFoundError') {
      msg = '找不到可用的攝影機裝置，請改用「上傳圖片」進行檢測。';
    } else if (err.message && err.message.includes('model')) {
      msg = '姿勢模型載入失敗，請檢查網路連線後再試。';
    }
    setOverlay(msg);
  }
}

function stopCamera() {
  webcamRunning = false;

  const stream = video.srcObject;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }
  video.srcObject = null;
  video.classList.add('hidden');

  canvasCtx.clearRect(0, 0, canvas.width, canvas.height);
  setOverlay('選擇一種方式開始檢測');
  startBtn.disabled = false;
  uploadBtn.disabled = false;
  stopBtn.disabled = true;

  resetMetrics('請選擇攝影機或上傳圖片以取得分析結果');
}

async function predictWebcam() {
  if (!webcamRunning || !poseLandmarker) return;

  // 確保 canvas 有有效尺寸
  if (canvas.width === 0 || canvas.height === 0) {
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
  }

  const nowInMs = performance.now();
  try {
    const results = poseLandmarker.detectForVideo(video, nowInMs);
    console.log('[SpinePosture] detection results:', results);

    if (results.landmarks && results.landmarks.length > 0) {
      const landmarks = results.landmarks[0];
      drawLandmarks(landmarks, canvas.width, canvas.height, true);
      analyzePose(landmarks);
    } else {
      canvasCtx.clearRect(0, 0, canvas.width, canvas.height);
      metricEls.summary.textContent = '未偵測到人體，請調整位置讓上半身入鏡。';
    }
  } catch (err) {
    console.error('[SpinePosture] detection error:', err);
    metricEls.summary.textContent = `偵測發生錯誤：${err.message || err}`;
  }

  if (webcamRunning) {
    requestAnimationFrame(predictWebcam);
  }
}

// ==========================
// Image upload detection
// ==========================

function handleImageUpload(event) {
  const file = event.target.files && event.target.files[0];
  if (!file) return;

  // 重設 input，讓同一張圖片可以重複選擇
  uploadInput.value = '';

  const reader = new FileReader();
  reader.onload = async (e) => {
    setOverlay('', false);
    setLoading(true, '正在載入模型…');

    try {
      await createPoseLandmarker();
      await switchRunningMode('IMAGE');
    } catch (err) {
      console.error('Model load failed:', err);
      setLoading(false);
      resetMetrics(`模型載入失敗：${err.message || '請檢查網路連線並重新整理頁面。'}`);
      setOverlay('模型載入失敗，請檢查網路連線後重新整理。');
      return;
    }

    previewImg.src = e.target.result;
    previewImg.classList.remove('hidden');
    video.classList.add('hidden');
    setLoading(true, '正在分析圖片…');

    try {
      // 等待圖片載入完成並取得尺寸（先綁定事件再給 src 以避免已快取圖片不觸發 onload）
      await new Promise((resolve, reject) => {
        const onLoad = () => {
          previewImg.removeEventListener('load', onLoad);
          previewImg.removeEventListener('error', onError);
          resolve();
        };
        const onError = () => {
          previewImg.removeEventListener('load', onLoad);
          previewImg.removeEventListener('error', onError);
          reject(new Error('圖片載入失敗'));
        };
        previewImg.addEventListener('load', onLoad);
        previewImg.addEventListener('error', onError);
        // 若圖片已經完成載入，直接 resolve
        if (previewImg.complete && previewImg.naturalWidth > 0) {
          onLoad();
        }
      });

      // 限制 canvas 解析度，避免過大圖片造成效能或記憶體問題
      const maxDim = 1280;
      let w = previewImg.naturalWidth;
      let h = previewImg.naturalHeight;
      if (w > maxDim || h > maxDim) {
        const scale = Math.min(maxDim / w, maxDim / h);
        w = Math.round(w * scale);
        h = Math.round(h * scale);
      }
      canvas.width = w;
      canvas.height = h;
      canvasCtx.clearRect(0, 0, w, h);

      // 給瀏覽器一幀時間，確保圖片已完全就緒
      await new Promise((resolve) => requestAnimationFrame(resolve));

      const results = poseLandmarker.detect(previewImg);

      if (results.landmarks && results.landmarks.length > 0) {
        const landmarks = results.landmarks[0];
        drawLandmarks(landmarks, w, h, false);
        analyzePose(landmarks);
      } else {
        resetMetrics('未偵測到人體，請上傳上半身清晰的圖片。');
      }

      setLoading(false);
      stopBtn.disabled = false;
    } catch (err) {
      console.error('Image analysis error:', err);
      setLoading(false);
      const detail = err && err.stack ? `${err.message}\n${err.stack}` : err;
      resetMetrics(`圖片分析失敗：${err.message || '請換一張圖片再試。'}`);
      metricEls.summary.innerHTML += `<br><small style="color:#64748b">技術詳情：${escapeHtml(String(detail)).substring(0, 300)}</small>`;
      setOverlay('圖片分析失敗，請再試一次。');
    }
  };
  reader.onerror = () => {
    resetMetrics('讀取圖片失敗，請確認選擇的是有效的圖片檔案。');
    setOverlay('讀取圖片失敗，請再試一次。');
  };
  reader.readAsDataURL(file);
}

// ==========================
// Drawing
// ==========================

function drawLandmarks(landmarks, width, height, mirror) {
  canvasCtx.clearRect(0, 0, width, height);

  const toCanvasX = (x) => (mirror ? width - x * width : x * width);
  const toCanvasY = (y) => y * height;

  const pairs = [
    [0, 11], [0, 12],   // 鼻子到雙肩
    [11, 12],           // 雙肩
    [11, 23], [12, 24], // 軀幹兩側
    [23, 24],           // 髖部
  ];

  canvasCtx.strokeStyle = '#0EA5E9';
  canvasCtx.lineWidth = Math.max(2, Math.round(width / 320));
  canvasCtx.lineCap = 'round';

  pairs.forEach(([i, j]) => {
    const a = landmarks[i];
    const b = landmarks[j];
    if (isVisible(a) && isVisible(b)) {
      canvasCtx.beginPath();
      canvasCtx.moveTo(toCanvasX(a.x), toCanvasY(a.y));
      canvasCtx.lineTo(toCanvasX(b.x), toCanvasY(b.y));
      canvasCtx.stroke();
    }
  });

  const keyPoints = [0, 11, 12, 23, 24];
  canvasCtx.fillStyle = '#10B981';
  keyPoints.forEach((i) => {
    const p = landmarks[i];
    if (isVisible(p)) {
      canvasCtx.beginPath();
      canvasCtx.arc(toCanvasX(p.x), toCanvasY(p.y), Math.max(3, width / 200), 0, 2 * Math.PI);
      canvasCtx.fill();
    }
  });
}

// ==========================
// Analysis
// ==========================

function updateMetric(element, value, status) {
  element.querySelector('.metric-value').textContent = `${value.toFixed(1)}°`;
  const statusEl = element.querySelector('.metric-status');
  statusEl.textContent = status.label;
  statusEl.className = `metric-status ${status.class}`;
}

function resetMetrics(summaryText = '請選擇攝影機或上傳圖片以取得分析結果') {
  ['neck', 'shoulders', 'trunk'].forEach((key) => {
    const el = metricEls[key];
    el.querySelector('.metric-value').textContent = '--°';
    const statusEl = el.querySelector('.metric-status');
    statusEl.textContent = '待測';
    statusEl.className = 'metric-status';
  });
  metricEls.summary.textContent = summaryText;
}

function analyzePose(landmarks) {
  const nose = landmarks[0];
  const leftShoulder = landmarks[11];
  const rightShoulder = landmarks[12];
  const leftHip = landmarks[23];
  const rightHip = landmarks[24];

  if (
    !isVisible(nose) ||
    !isVisible(leftShoulder) ||
    !isVisible(rightShoulder) ||
    !isVisible(leftHip) ||
    !isVisible(rightHip)
  ) {
    metricEls.summary.textContent = '偵測中，請讓上半身完整入鏡。';
    return;
  }

  const shoulderCenter = midpoint(leftShoulder, rightShoulder);
  const hipCenter = midpoint(leftHip, rightHip);

  // 頸部前傾角：鼻子 -> 肩膀中點，與垂直線夾角
  const neckVec = { x: nose.x - shoulderCenter.x, y: nose.y - shoulderCenter.y };
  const neckAngle = angleWithVertical(neckVec);
  const neckStatus = classifyAngle(neckAngle, 12, 20);
  updateMetric(metricEls.neck, neckAngle, neckStatus);

  // 肩膀傾斜角：雙肩連線與水平線夾角
  const shoulderVec = { x: rightShoulder.x - leftShoulder.x, y: rightShoulder.y - leftShoulder.y };
  const shoulderAngle = angleWithHorizontal(shoulderVec);
  const shoulderStatus = classifyAngle(shoulderAngle, 4, 8);
  updateMetric(metricEls.shoulders, shoulderAngle, shoulderStatus);

  // 軀幹前傾角：臀中點 -> 肩中點，與垂直線夾角
  const trunkVec = { x: shoulderCenter.x - hipCenter.x, y: shoulderCenter.y - hipCenter.y };
  const trunkAngle = angleWithVertical(trunkVec);
  const trunkStatus = classifyAngle(trunkAngle, 8, 16);
  updateMetric(metricEls.trunk, trunkAngle, trunkStatus);

  const statuses = [neckStatus, shoulderStatus, trunkStatus];
  const badCount = statuses.filter((s) => s.class === 'status-bad').length;
  const warnCount = statuses.filter((s) => s.class === 'status-warn').length;

  if (badCount > 0) {
    metricEls.summary.innerHTML =
      '<strong>建議立即調整：</strong>目前偵測到明顯的姿勢前傾或傾斜，請放鬆肩膀、縮下巴，並將背部貼近椅背。';
  } else if (warnCount > 0) {
    metricEls.summary.innerHTML =
      '<strong>需要注意：</strong>部分指標接近不良範圍，建議定時起身伸展，並檢視螢幕與視線高度。';
  } else {
    metricEls.summary.innerHTML =
      '<strong>姿勢良好：</strong>目前上半身排列相當不錯，請繼續保持並記得定時活動！';
  }
}

// ==========================
// Quiz
// ==========================

const quizLevels = {
  A: {
    badge: 'A',
    title: '姿勢風險：良好',
    desc: '你的日常習慣對脊椎相對友善，請繼續保持！',
    class: 'result-level-a',
    tips: [
      '維持每 30–60 分鐘起身活動的節奏。',
      '定期進行核心與背部肌群訓練。',
      '睡前可做簡單的頸部與肩膀伸展。',
    ],
  },
  B: {
    badge: 'B',
    title: '姿勢風險：注意',
    desc: '部分習慣可能讓脊椎長期處於壓力下，建議開始改善。',
    class: 'result-level-b',
    tips: [
      '調整螢幕高度，讓視線平視螢幕上緣。',
      '設定計時器提醒自己定時起身與伸展。',
      '避免翹腳，雙腳平放地面。',
      '每天做 5–10 分鐘的肩頸與上背伸展。',
    ],
  },
  C: {
    badge: 'C',
    title: '姿勢風險：高風險',
    desc: '你的姿勢習慣已對脊椎造成較大負擔，建議盡快調整並諮詢專業。',
    class: 'result-level-c',
    tips: [
      '立即檢視工作站：螢幕、椅子與鍵盤位置。',
      '減少連續久坐時間，每 30 分鐘起身活動。',
      '學習正確坐姿：耳朵、肩膀、髖部成一直線。',
      '若持續痠痛，請諮詢物理治療師或復健科醫師。',
    ],
  },
};

function renderQuizResult(score) {
  let level;
  if (score <= 3) level = 'A';
  else if (score <= 7) level = 'B';
  else level = 'C';

  const data = quizLevels[level];
  quizResult.className = `quiz-result ${data.class}`;
  resultBadge.textContent = data.badge;
  resultTitle.textContent = data.title;
  resultDesc.textContent = data.desc;
  resultTips.innerHTML = data.tips.map((tip) => `<li>${tip}</li>`).join('');

  quizResult.classList.remove('hidden');
  quizResult.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

quizForm.addEventListener('submit', (e) => {
  e.preventDefault();

  const formData = new FormData(quizForm);
  let score = 0;
  let answered = 0;

  for (let i = 1; i <= 6; i++) {
    const value = formData.get(`q${i}`);
    if (value !== null) {
      score += parseInt(value, 10);
      answered++;
    }
  }

  if (answered < 6) {
    alert('請回答所有問題以取得完整結果。');
    return;
  }

  renderQuizResult(score);
});

quizReset.addEventListener('click', () => {
  quizResult.classList.add('hidden');
});

// ==========================
// Event binding
// ==========================

startBtn.addEventListener('click', initCamera);
stopBtn.addEventListener('click', stopCamera);
uploadBtn.addEventListener('click', () => uploadInput.click());
uploadInput.addEventListener('change', handleImageUpload);

// 預先載入模型，減少第一次操作的等待時間
createPoseLandmarker().catch((err) => {
  console.warn('Background model preload failed:', err);
});

