import * as pdfjsLib from "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.8.69/build/pdf.min.mjs";

pdfjsLib.GlobalWorkerOptions.workerSrc =
  "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.8.69/build/pdf.worker.min.mjs";

// ============================================================
// State
// ============================================================
const state = {
  pdfDoc: null,
  pdfName: "",
  scale: 1.25,
  currentPage: 1,
  numPages: 0,
  pages: [], // { pageNum, wrapper, canvas, textLayer, heatmapCanvas, heatmapCtx, spans: [] }

  // Feature toggles
  showCursor: true,
  showHeatmap: true,
  showHighlight: true,
  autoScroll: false,
  showCamera: true,
  showTrail: true,
  showResumeHint: true,
  mouseSimMode: false,

  // Live gaze
  ws: null,
  wsConnected: false,
  gazeX: 0.5,
  gazeY: 0.5,
  faceDetected: false,
  blinking: false,
  calibrated: false,
  calibrationRmse: null,
  fps: 0,
  cameraError: null,

  // Analytics & overlays
  trail: [], // [{ x, y, t }]
  heatmapPoints: new Map(), // pageNum -> [{ nx, ny }]
  gazeLog: [], // [{ timestamp, page, nx, ny, screenX, screenY, text }]
  activeSpans: [],
  lastLogTime: 0,

  // Leave/return resume-reading hint (15 rows x 3 cols per page)
  lastStableCell: null, // { pageNum, row, col }
  cellCandidate: null, // { pageNum, row, col, since }
  awayState: {
    leaveStartedAt: null,
    confirmedAway: false,
    returnStartedAt: null,
    windowBlurred: false,
    mouseOutside: false,
  },
  activeResumeHintEl: null,
  resumeHintFadeTimer: null,
  resumeHintRemoveTimer: null,

  // Calibration
  calActive: false,
  calSampling: false,
  calIndex: 0,
};

const RESUME_GRID_ROWS = 15;
const RESUME_GRID_COLS = 3;
const LEAVE_THRESHOLD_MS = 500;
const RETURN_STABLE_MS = 160;
const STABLE_CELL_MS = 280;
const RESUME_HINT_DURATION_MS = 3500;

const CALIBRATION_POINTS = [
  { x: 0.1, y: 0.12 },
  { x: 0.5, y: 0.12 },
  { x: 0.9, y: 0.12 },
  { x: 0.1, y: 0.5 },
  { x: 0.5, y: 0.5 },
  { x: 0.9, y: 0.5 },
  { x: 0.1, y: 0.88 },
  { x: 0.5, y: 0.88 },
  { x: 0.9, y: 0.88 },
];

// ============================================================
// DOM Elements
// ============================================================
const el = {
  fileInput: document.getElementById("pdf-file-input"),
  btnSample: document.getElementById("btn-sample-pdf"),
  btnEmptySample: document.getElementById("btn-empty-sample"),
  btnPrev: document.getElementById("btn-prev-page"),
  btnNext: document.getElementById("btn-next-page"),
  pageInput: document.getElementById("page-num-input"),
  pageCount: document.getElementById("page-count"),
  btnZoomOut: document.getElementById("btn-zoom-out"),
  btnZoomIn: document.getElementById("btn-zoom-in"),
  btnFitWidth: document.getElementById("btn-fit-width"),
  zoomLabel: document.getElementById("zoom-level"),

  btnCalibrate: document.getElementById("btn-calibrate"),
  toggleCursor: document.getElementById("toggle-cursor"),
  toggleHeatmap: document.getElementById("toggle-heatmap"),
  toggleHighlight: document.getElementById("toggle-highlight"),
  toggleAutoscroll: document.getElementById("toggle-autoscroll"),
  toggleCamera: document.getElementById("toggle-camera"),
  toggleSettings: document.getElementById("toggle-settings"),

  statusBadge: document.getElementById("status-badge"),
  statusText: document.getElementById("status-text"),

  viewerContainer: document.getElementById("viewer-container"),
  emptyState: document.getElementById("empty-state"),
  pdfPages: document.getElementById("pdf-pages"),
  dropOverlay: document.getElementById("drop-overlay"),

  settingsPanel: document.getElementById("settings-panel"),
  btnCloseSettings: document.getElementById("btn-close-settings"),
  statFps: document.getElementById("stat-fps"),
  statSamples: document.getElementById("stat-samples"),
  statCal: document.getElementById("stat-cal"),
  statPage: document.getElementById("stat-page"),
  gazedTextPreview: document.getElementById("gazed-text-preview"),

  sliderCutoff: document.getElementById("slider-cutoff"),
  valCutoff: document.getElementById("val-cutoff"),
  sliderBeta: document.getElementById("slider-beta"),
  valBeta: document.getElementById("val-beta"),
  sliderDwell: document.getElementById("slider-dwell"),
  valDwell: document.getElementById("val-dwell"),
  chkTrail: document.getElementById("chk-trail"),
  chkResumeHint: document.getElementById("chk-resume-hint"),
  chkMouseSim: document.getElementById("chk-mouse-sim"),
  cameraIndexInput: document.getElementById("camera-index-input"),
  btnRestartCam: document.getElementById("btn-restart-cam"),

  btnClearHeatmap: document.getElementById("btn-clear-heatmap"),
  btnResetCal: document.getElementById("btn-reset-cal"),
  btnExportJson: document.getElementById("btn-export-json"),
  btnExportCsv: document.getElementById("btn-export-csv"),

  cameraPip: document.getElementById("camera-pip"),
  pipDragHandle: document.getElementById("pip-drag-handle"),
  btnHidePip: document.getElementById("btn-hide-pip"),
  cameraStreamImg: document.getElementById("camera-stream-img"),
  cameraErrorBanner: document.getElementById("camera-error-banner"),

  trailCanvas: document.getElementById("gaze-trail-canvas"),
  gazeCursor: document.getElementById("gaze-cursor"),
  lastGazeDot: document.getElementById("last-gaze-dot"),

  calModal: document.getElementById("calibration-modal"),
  calTitle: document.getElementById("cal-title"),
  calDesc: document.getElementById("cal-desc"),
  calTarget: document.getElementById("cal-target"),
  calRingProgress: document.getElementById("cal-ring-progress"),
  btnCalCancel: document.getElementById("btn-cal-cancel"),

  toast: document.getElementById("toast"),
};

const trailCtx = el.trailCanvas.getContext("2d");

// ============================================================
// Utilities
// ============================================================
let toastTimer = null;
function showToast(msg, duration = 2600) {
  el.toast.textContent = msg;
  el.toast.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.add("hidden"), duration);
}

function resizeTrailCanvas() {
  const dpr = window.devicePixelRatio || 1;
  el.trailCanvas.width = window.innerWidth * dpr;
  el.trailCanvas.height = window.innerHeight * dpr;
  el.trailCanvas.style.width = `${window.innerWidth}px`;
  el.trailCanvas.style.height = `${window.innerHeight}px`;
  trailCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", resizeTrailCanvas);
resizeTrailCanvas();

// ============================================================
// PDF.js Loading & Rendering
// ============================================================
async function loadPdfFromData(data, name = "document.pdf") {
  try {
    showToast(`正在載入 ${name}...`);
    const loadingTask = pdfjsLib.getDocument({ data });
    state.pdfDoc = await loadingTask.promise;
    state.pdfName = name;
    state.numPages = state.pdfDoc.numPages;
    state.currentPage = 1;
    state.heatmapPoints.clear();
    state.gazeLog = [];
    state.lastStableCell = null;
    state.cellCandidate = null;
    state.awayState.leaveStartedAt = null;
    state.awayState.confirmedAway = false;
    state.awayState.returnStartedAt = null;
    clearResumeHint();

    el.emptyState.classList.add("hidden");
    el.pageCount.textContent = String(state.numPages);
    el.pageInput.max = String(state.numPages);
    el.pageInput.value = "1";
    el.statPage.textContent = `1 / ${state.numPages}`;
    el.statSamples.textContent = "0";

    setPdfControlsEnabled(true);
    await renderAllPages();
    showToast(`已載入 ${name}（共 ${state.numPages} 頁）`);
  } catch (err) {
    console.error("PDF load error:", err);
    showToast(`載入 PDF 失敗：${err.message}`, 4000);
  }
}

async function loadPdfFromUrl(url, name = "sample.pdf") {
  const resp = await fetch(url);
  if (!resp.ok) {
    showToast("找不到範例 PDF 檔案", 3000);
    return;
  }
  const buf = await resp.arrayBuffer();
  await loadPdfFromData(new Uint8Array(buf), name);
}

function setPdfControlsEnabled(enabled) {
  el.btnPrev.disabled = !enabled;
  el.btnNext.disabled = !enabled;
  el.pageInput.disabled = !enabled;
  el.btnZoomOut.disabled = !enabled;
  el.btnZoomIn.disabled = !enabled;
  el.btnFitWidth.disabled = !enabled;
}

async function renderAllPages() {
  if (!state.pdfDoc) return;
  el.pdfPages.innerHTML = "";
  state.pages = [];
  el.zoomLabel.textContent = `${Math.round(state.scale * 100)}%`;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  for (let pageNum = 1; pageNum <= state.numPages; pageNum++) {
    const page = await state.pdfDoc.getPage(pageNum);
    const viewport = page.getViewport({ scale: state.scale });

    const wrapper = document.createElement("div");
    wrapper.className = "pdf-page-wrapper";
    wrapper.dataset.page = String(pageNum);
    wrapper.style.width = `${viewport.width}px`;
    wrapper.style.height = `${viewport.height}px`;

    const badge = document.createElement("div");
    badge.className = "pdf-page-badge";
    badge.textContent = `P.${pageNum}`;

    // PDF render canvas
    const canvas = document.createElement("canvas");
    canvas.className = "pdf-canvas";
    canvas.width = Math.floor(viewport.width * dpr);
    canvas.height = Math.floor(viewport.height * dpr);
    canvas.style.width = `${viewport.width}px`;
    canvas.style.height = `${viewport.height}px`;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Text layer for gaze-to-text detection
    const textLayer = document.createElement("div");
    textLayer.className = "text-layer";

    // Heatmap canvas
    const heatmapCanvas = document.createElement("canvas");
    heatmapCanvas.className = `heatmap-canvas${state.showHeatmap ? "" : " hidden"}`;
    heatmapCanvas.width = Math.floor(viewport.width);
    heatmapCanvas.height = Math.floor(viewport.height);
    heatmapCanvas.style.width = `${viewport.width}px`;
    heatmapCanvas.style.height = `${viewport.height}px`;
    const heatmapCtx = heatmapCanvas.getContext("2d");

    wrapper.appendChild(canvas);
    wrapper.appendChild(textLayer);
    wrapper.appendChild(heatmapCanvas);
    wrapper.appendChild(badge);
    el.pdfPages.appendChild(wrapper);

    await page.render({ canvasContext: ctx, viewport }).promise;

    // Build positioned text spans
    const textContent = await page.getTextContent();
    const spans = buildTextLayer(textLayer, textContent, viewport);

    const pageEntry = {
      pageNum,
      wrapper,
      canvas,
      textLayer,
      heatmapCanvas,
      heatmapCtx,
      spans,
    };
    state.pages.push(pageEntry);

    // Re-draw any existing heatmap points for this page (e.g. after zoom)
    redrawPageHeatmap(pageEntry);
  }
}

function buildTextLayer(container, textContent, viewport) {
  const spans = [];
  for (const item of textContent.items) {
    if (!item.str || !item.str.trim()) continue;
    const tx = pdfjsLib.Util.transform(viewport.transform, item.transform);
    const fontHeight = Math.hypot(tx[2], tx[3]);
    const angle = Math.atan2(tx[1], tx[0]);
    const width = Math.max(item.width * viewport.scale, fontHeight * 0.5);

    const span = document.createElement("span");
    span.textContent = item.str;
    span.style.left = `${tx[4]}px`;
    span.style.top = `${tx[5] - fontHeight}px`;
    span.style.fontSize = `${fontHeight}px`;
    span.style.width = `${width}px`;
    span.style.height = `${fontHeight * 1.25}px`;
    if (Math.abs(angle) > 0.01) {
      span.style.transform = `rotate(${angle}rad)`;
    }
    container.appendChild(span);
    spans.push(span);
  }
  return spans;
}

function scrollToPage(pageNum) {
  const clamped = Math.max(1, Math.min(state.numPages, pageNum));
  const entry = state.pages[clamped - 1];
  if (!entry) return;
  entry.wrapper.scrollIntoView({ behavior: "smooth", block: "start" });
  updateCurrentPage(clamped);
}

function updateCurrentPage(pageNum) {
  state.currentPage = pageNum;
  el.pageInput.value = String(pageNum);
  el.statPage.textContent = `${pageNum} / ${state.numPages}`;
}

// Track visible page on scroll
el.viewerContainer.addEventListener("scroll", () => {
  if (!state.pages.length) return;
  const containerRect = el.viewerContainer.getBoundingClientRect();
  const midY = containerRect.top + containerRect.height * 0.35;
  for (const p of state.pages) {
    const r = p.wrapper.getBoundingClientRect();
    if (r.top <= midY && r.bottom >= midY) {
      if (state.currentPage !== p.pageNum) {
        updateCurrentPage(p.pageNum);
      }
      break;
    }
  }
});

// ============================================================
// Heatmap Drawing
// ============================================================
function drawHeatmapSplat(ctx, x, y, radius = 34) {
  const grad = ctx.createRadialGradient(x, y, 2, x, y, radius);
  grad.addColorStop(0.0, "rgba(239, 68, 68, 0.14)");
  grad.addColorStop(0.4, "rgba(245, 158, 11, 0.08)");
  grad.addColorStop(0.75, "rgba(56, 189, 248, 0.04)");
  grad.addColorStop(1.0, "rgba(56, 189, 248, 0.0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function redrawPageHeatmap(pageEntry) {
  const { heatmapCanvas, heatmapCtx, pageNum } = pageEntry;
  heatmapCtx.clearRect(0, 0, heatmapCanvas.width, heatmapCanvas.height);
  const pts = state.heatmapPoints.get(pageNum);
  if (!pts || !pts.length) return;
  for (const pt of pts) {
    drawHeatmapSplat(
      heatmapCtx,
      pt.nx * heatmapCanvas.width,
      pt.ny * heatmapCanvas.height
    );
  }
}

function clearHeatmap() {
  state.heatmapPoints.clear();
  state.gazeLog = [];
  el.statSamples.textContent = "0";
  for (const p of state.pages) {
    p.heatmapCtx.clearRect(0, 0, p.heatmapCanvas.width, p.heatmapCanvas.height);
  }
  showToast("已清除視線熱區圖與紀錄");
}

// ============================================================
// Leave/Return Resume-Reading Grid Hint (15 x 3 per PDF page)
// ============================================================
function clearResumeHint() {
  clearTimeout(state.resumeHintFadeTimer);
  clearTimeout(state.resumeHintRemoveTimer);
  if (state.activeResumeHintEl) {
    state.activeResumeHintEl.remove();
    state.activeResumeHintEl = null;
  }
}

function showResumeHint(cell) {
  if (!state.showResumeHint || !cell) return;
  const pageEntry = state.pages.find((p) => p.pageNum === cell.pageNum);
  if (!pageEntry) return;

  clearResumeHint();

  const box = document.createElement("div");
  box.className = "resume-hint-box";
  box.style.left = `${(cell.col / RESUME_GRID_COLS) * 100}%`;
  box.style.width = `${(1 / RESUME_GRID_COLS) * 100}%`;
  box.style.top = `${(cell.row / RESUME_GRID_ROWS) * 100}%`;
  box.style.height = `${(1 / RESUME_GRID_ROWS) * 100}%`;

  const label = document.createElement("span");
  label.className = "resume-hint-label";
  label.textContent = "上次讀到這裡";
  box.appendChild(label);

  pageEntry.wrapper.appendChild(box);
  state.activeResumeHintEl = box;

  state.resumeHintFadeTimer = setTimeout(() => {
    box.classList.add("fading-out");
    state.resumeHintRemoveTimer = setTimeout(() => {
      if (state.activeResumeHintEl === box) {
        box.remove();
        state.activeResumeHintEl = null;
      }
    }, 900);
  }, RESUME_HINT_DURATION_MS);
}

function updateStableGazeCell(pageNum, pageNx, pageNy, now) {
  const row = Math.min(RESUME_GRID_ROWS - 1, Math.max(0, Math.floor(pageNy * RESUME_GRID_ROWS)));
  const col = Math.min(RESUME_GRID_COLS - 1, Math.max(0, Math.floor(pageNx * RESUME_GRID_COLS)));

  const cand = state.cellCandidate;
  if (!cand || cand.pageNum !== pageNum || cand.row !== row || cand.col !== col) {
    state.cellCandidate = { pageNum, row, col, since: now };
    return;
  }
  if (now - cand.since >= STABLE_CELL_MS) {
    state.lastStableCell = { pageNum, row, col };
  }
}

function checkLeaveAndReturn({ faceDetected, blinking, unclippedX, unclippedY }, now) {
  if (!state.showResumeHint || state.calActive || !state.pages.length) {
    state.awayState.leaveStartedAt = null;
    state.awayState.confirmedAway = false;
    state.awayState.returnStartedAt = null;
    return;
  }

  const away = state.awayState;
  const inBounds =
    unclippedX >= -0.05 &&
    unclippedX <= 1.05 &&
    unclippedY >= -0.05 &&
    unclippedY <= 1.05;

  const isCurrentlyAway =
    away.windowBlurred ||
    away.mouseOutside ||
    !faceDetected ||
    !inBounds;

  if (isCurrentlyAway) {
    // Normal blink shouldn't trigger "away"
    if (blinking && faceDetected && !away.windowBlurred && !away.mouseOutside) {
      return;
    }
    away.returnStartedAt = null;
    if (away.leaveStartedAt === null) {
      away.leaveStartedAt = now;
    } else if (!away.confirmedAway && now - away.leaveStartedAt >= LEAVE_THRESHOLD_MS) {
      away.confirmedAway = true;
    }
  } else {
    away.leaveStartedAt = null;
    if (away.confirmedAway) {
      if (away.returnStartedAt === null) {
        away.returnStartedAt = now;
      } else if (now - away.returnStartedAt >= RETURN_STABLE_MS) {
        away.confirmedAway = false;
        away.returnStartedAt = null;
        if (state.lastStableCell) {
          showResumeHint(state.lastStableCell);
        }
      }
    }
  }
}

// ============================================================
// Gaze Processing & Interaction
// ============================================================
function handleGazeUpdate(
  nx,
  ny,
  { faceDetected, blinking, calibrated, rmse, fps, cameraError, unclippedX = nx, unclippedY = ny }
) {
  state.gazeX = nx;
  state.gazeY = ny;
  state.faceDetected = faceDetected;
  state.blinking = blinking;
  state.calibrated = calibrated;
  state.calibrationRmse = rmse;
  state.fps = fps;
  state.cameraError = cameraError;

  updateStatusUI();
  const nowMs = performance.now();
  checkLeaveAndReturn({ faceDetected, blinking, unclippedX, unclippedY }, nowMs);

  const screenX = nx * window.innerWidth;
  const screenY = ny * window.innerHeight;

  // Update floating gaze cursor
  if (state.showCursor && faceDetected && !state.calActive) {
    el.gazeCursor.classList.remove("hidden");
    el.gazeCursor.classList.toggle("blinking", Boolean(blinking));
    el.gazeCursor.style.transform = `translate3d(${screenX}px, ${screenY}px, 0)`;
  } else {
    el.gazeCursor.classList.add("hidden");
  }

  // Update trail buffer
  if (faceDetected && !blinking && !state.calActive) {
    const now = performance.now();
    state.trail.push({ x: screenX, y: screenY, t: now });
    if (state.trail.length > 26) state.trail.shift();
  }

  // Do not annotate PDF while calibrating or blinking
  if (!faceDetected || blinking || state.calActive || !state.pages.length) {
    clearActiveSpans();
    return;
  }

  // Auto-scroll when gaze lingers near top/bottom edge of viewer
  if (state.autoScroll) {
    const vr = el.viewerContainer.getBoundingClientRect();
    if (screenX >= vr.left && screenX <= vr.right && screenY >= vr.top && screenY <= vr.bottom) {
      const relY = (screenY - vr.top) / vr.height;
      if (relY > 0.86) {
        const speed = ((relY - 0.86) / 0.14) * 14 + 3;
        el.viewerContainer.scrollTop += speed;
      } else if (relY < 0.12) {
        const speed = ((0.12 - relY) / 0.12) * 14 + 3;
        el.viewerContainer.scrollTop -= speed;
      }
    }
  }

  // Hit-test PDF pages
  let hitPage = null;
  let pageNx = 0;
  let pageNy = 0;

  for (const p of state.pages) {
    const rect = p.wrapper.getBoundingClientRect();
    if (
      screenX >= rect.left &&
      screenX <= rect.right &&
      screenY >= rect.top &&
      screenY <= rect.bottom
    ) {
      hitPage = p;
      pageNx = (screenX - rect.left) / rect.width;
      pageNy = (screenY - rect.top) / rect.height;
      break;
    }
  }

  if (!hitPage) {
    clearActiveSpans();
    return;
  }

  // Record stable gaze grid cell for leave/return resume hint
  if (!state.awayState.confirmedAway) {
    updateStableGazeCell(hitPage.pageNum, pageNx, pageNy, nowMs);
  }

  // Hit-test text layer spans near gaze point
  let gazedText = "";
  if (state.showHighlight) {
    const matched = findNearbySpans(hitPage, screenX, screenY);
    setActiveSpans(matched);
    gazedText = matched.map((s) => s.textContent).join(" ").trim();
    if (gazedText) {
      el.gazedTextPreview.textContent = gazedText;
    }
  } else {
    clearActiveSpans();
  }

  // Throttle heatmap & gaze log accumulation (~15 Hz)
  if (nowMs - state.lastLogTime >= 66) {
    state.lastLogTime = nowMs;

    if (!state.heatmapPoints.has(hitPage.pageNum)) {
      state.heatmapPoints.set(hitPage.pageNum, []);
    }
    state.heatmapPoints.get(hitPage.pageNum).push({ nx: pageNx, ny: pageNy });

    drawHeatmapSplat(
      hitPage.heatmapCtx,
      pageNx * hitPage.heatmapCanvas.width,
      pageNy * hitPage.heatmapCanvas.height
    );

    state.gazeLog.push({
      timestamp: new Date().toISOString(),
      page: hitPage.pageNum,
      nx: Number(pageNx.toFixed(4)),
      ny: Number(pageNy.toFixed(4)),
      screenX: Math.round(screenX),
      screenY: Math.round(screenY),
      text: gazedText,
    });
    el.statSamples.textContent = String(state.gazeLog.length);
  }
}

function findNearbySpans(pageEntry, screenX, screenY) {
  const padX = 28;
  const padY = 14;
  let bestSpan = null;
  let bestDist = Infinity;

  for (const span of pageEntry.spans) {
    const r = span.getBoundingClientRect();
    if (
      screenX >= r.left - padX &&
      screenX <= r.right + padX &&
      screenY >= r.top - padY &&
      screenY <= r.bottom + padY
    ) {
      const cx = (r.left + r.right) * 0.5;
      const cy = (r.top + r.bottom) * 0.5;
      const d = Math.hypot(screenX - cx, (screenY - cy) * 2.2);
      if (d < bestDist) {
        bestDist = d;
        bestSpan = span;
      }
    }
  }

  if (!bestSpan) return [];

  // Highlight the full line sharing nearly the same vertical coordinate
  const targetRect = bestSpan.getBoundingClientRect();
  const targetMidY = (targetRect.top + targetRect.bottom) * 0.5;
  const lineTol = Math.max(targetRect.height * 0.65, 8);

  return pageEntry.spans.filter((span) => {
    const r = span.getBoundingClientRect();
    const midY = (r.top + r.bottom) * 0.5;
    return Math.abs(midY - targetMidY) <= lineTol;
  });
}

function clearActiveSpans() {
  for (const s of state.activeSpans) {
    s.classList.remove("gaze-active");
  }
  state.activeSpans = [];
}

function setActiveSpans(spans) {
  clearActiveSpans();
  for (const s of spans) {
    s.classList.add("gaze-active");
  }
  state.activeSpans = spans;
}

// Render smooth fading gaze trail at 60 FPS
function renderTrailLoop() {
  trailCtx.clearRect(0, 0, window.innerWidth, window.innerHeight);
  if (state.showTrail && !state.calActive && state.trail.length > 1) {
    const now = performance.now();
    // Prune old points (> 550ms)
    while (state.trail.length && now - state.trail[0].t > 550) {
      state.trail.shift();
    }
    for (let i = 1; i < state.trail.length; i++) {
      const p0 = state.trail[i - 1];
      const p1 = state.trail[i];
      const age = 1 - (now - p1.t) / 550;
      if (age <= 0) continue;
      trailCtx.strokeStyle = `rgba(56, 189, 248, ${(age * 0.48).toFixed(3)})`;
      trailCtx.lineWidth = Math.max(1.5, age * 5);
      trailCtx.lineCap = "round";
      trailCtx.beginPath();
      trailCtx.moveTo(p0.x, p0.y);
      trailCtx.lineTo(p1.x, p1.y);
      trailCtx.stroke();
    }
  }
  requestAnimationFrame(renderTrailLoop);
}
requestAnimationFrame(renderTrailLoop);

// ============================================================
// Status UI
// ============================================================
function updateStatusUI() {
  el.statFps.textContent = String(Math.round(state.fps));
  if (state.calibrated) {
    const rmseStr =
      state.calibrationRmse != null ? ` (${(state.calibrationRmse * 100).toFixed(1)}%)` : "";
    el.statCal.textContent = `已校準${rmseStr}`;
  } else {
    el.statCal.textContent = "未校準";
  }

  if (state.cameraError) {
    el.cameraErrorBanner.textContent = state.cameraError;
    el.cameraErrorBanner.classList.remove("hidden");
  } else {
    el.cameraErrorBanner.classList.add("hidden");
  }

  el.statusBadge.className = "status-badge";
  if (state.mouseSimMode) {
    el.statusBadge.classList.add("sim");
    el.statusText.textContent = "滑鼠模擬模式";
  } else if (!state.wsConnected) {
    el.statusBadge.classList.add("disconnected");
    el.statusText.textContent = "後端未連線";
  } else if (state.cameraError) {
    el.statusBadge.classList.add("disconnected");
    el.statusText.textContent = "鏡頭異常";
  } else if (state.faceDetected) {
    el.statusBadge.classList.add("tracking");
    el.statusText.textContent = state.calibrated
      ? `追蹤中 · ${Math.round(state.fps)} FPS`
      : `未校準 · ${Math.round(state.fps)} FPS`;
  } else {
    el.statusBadge.classList.add("no-face");
    el.statusText.textContent = "未偵測到人臉";
  }
}

// ============================================================
// Last Gaze Point (透過 /api/last-gaze 取得凝視滿 0.5 秒記錄的座標)
// ============================================================
const LAST_GAZE_API = "/api/last-gaze";

async function fetchLastGaze() {
  try {
    const resp = await fetch(LAST_GAZE_API, { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    if (!data.found || data.x == null || data.y == null) {
      el.lastGazeDot.classList.add("hidden");
      return;
    }
    const x = Math.min(1, Math.max(0, Number(data.x)));
    const y = Math.min(1, Math.max(0, Number(data.y)));
    el.lastGazeDot.style.transform = `translate3d(${x * window.innerWidth}px, ${y * window.innerHeight}px, 0)`;
    el.lastGazeDot.title = `上次凝視：行 ${(y * 100).toFixed(1)}% · 水平 ${(x * 100).toFixed(1)}%${data.recorded_at ? "｜" + data.recorded_at : ""}`;
    el.lastGazeDot.classList.remove("hidden");
  } catch {
    // API 尚未準備好時不影響即時追蹤
  }
}

fetchLastGaze();
setInterval(fetchLastGaze, 2000);

// ============================================================
// WebSocket Connection
// ============================================================
function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/gaze`);
  state.ws = ws;

  ws.onopen = () => {
    state.wsConnected = true;
    updateStatusUI();
  };

  ws.onmessage = (event) => {
    if (state.mouseSimMode) return;
    try {
      const data = JSON.parse(event.data);
      handleGazeUpdate(data.x, data.y, {
        faceDetected: data.face_detected,
        blinking: data.blinking,
        calibrated: data.calibrated,
        rmse: data.calibration_rmse,
        fps: data.fps,
        cameraError: data.camera_error,
        unclippedX: data.unclipped_x ?? data.x,
        unclippedY: data.unclipped_y ?? data.y,
      });
    } catch {
      // ignore malformed frame
    }
  };

  ws.onclose = () => {
    state.wsConnected = false;
    updateStatusUI();
    setTimeout(connectWebSocket, 1500);
  };

  ws.onerror = () => {
    ws.close();
  };
}
connectWebSocket();

// Mouse simulation fallback
window.addEventListener("mousemove", (e) => {
  if (!state.mouseSimMode) return;
  state.awayState.mouseOutside = false;
  const nx = e.clientX / window.innerWidth;
  const ny = e.clientY / window.innerHeight;
  handleGazeUpdate(
    nx,
    ny,
    {
      faceDetected: true,
      blinking: false,
      calibrated: true,
      rmse: 0,
      fps: 60,
      cameraError: null,
      unclippedX: nx,
      unclippedY: ny,
    }
  );
});

document.addEventListener("mouseleave", () => {
  if (!state.mouseSimMode) return;
  state.awayState.mouseOutside = true;
  checkLeaveAndReturn(
    { faceDetected: true, blinking: false, unclippedX: -1, unclippedY: -1 },
    performance.now()
  );
});

window.addEventListener("blur", () => {
  state.awayState.windowBlurred = true;
  checkLeaveAndReturn(
    { faceDetected: state.faceDetected, blinking: false, unclippedX: state.gazeX, unclippedY: state.gazeY },
    performance.now()
  );
});

window.addEventListener("focus", () => {
  state.awayState.windowBlurred = false;
});

document.addEventListener("visibilitychange", () => {
  state.awayState.windowBlurred = document.hidden;
});

setInterval(() => {
  if (state.awayState.windowBlurred || (state.mouseSimMode && state.awayState.mouseOutside)) {
    checkLeaveAndReturn(
      {
        faceDetected: state.mouseSimMode ? true : state.faceDetected,
        blinking: false,
        unclippedX: state.awayState.mouseOutside ? -1 : state.gazeX,
        unclippedY: state.awayState.mouseOutside ? -1 : state.gazeY,
      },
      performance.now()
    );
  }
}, 150);

// ============================================================
// 9-Point Calibration Flow
// ============================================================
async function startCalibration() {
  if (state.mouseSimMode) {
    showToast("請先關閉滑鼠模擬模式再進行攝影機校準");
    return;
  }
  await fetch("/api/calibration/start", { method: "POST" });
  state.calActive = true;
  state.calSampling = false;
  state.calIndex = 0;

  el.calModal.classList.remove("hidden");
  el.gazeCursor.classList.add("hidden");
  positionCalibrationTarget(0);
}

function positionCalibrationTarget(idx) {
  const pt = CALIBRATION_POINTS[idx];
  el.calTitle.textContent = `9 點視線校準 (${idx + 1} / ${CALIBRATION_POINTS.length})`;
  el.calDesc.textContent =
    "請保持頭部自然放鬆，眼睛直視發光的目標圓點，然後點擊該圓點（或按空白鍵）。";
  el.calTarget.style.left = `${pt.x * 100}%`;
  el.calTarget.style.top = `${pt.y * 100}%`;
  el.calTarget.classList.remove("sampling");
  el.calRingProgress.style.strokeDashoffset = "176";
}

async function captureCurrentCalibrationPoint() {
  if (!state.calActive || state.calSampling) return;
  state.calSampling = true;
  el.calTarget.classList.add("sampling");

  const pt = CALIBRATION_POINTS[state.calIndex];
  const samplesPerPoint = 14;
  let collected = 0;
  let attempts = 0;

  while (collected < samplesPerPoint && attempts < samplesPerPoint * 3) {
    if (!state.calActive) return;
    attempts++;
    try {
      const res = await fetch("/api/calibration/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ x: pt.x, y: pt.y }),
      });
      const data = await res.json();
      if (data.ok) {
        collected++;
        const progress = collected / samplesPerPoint;
        el.calRingProgress.style.strokeDashoffset = String(176 * (1 - progress));
      }
    } catch {
      // retry next tick
    }
    await new Promise((r) => setTimeout(r, 38));
  }

  state.calSampling = false;

  if (collected < 4) {
    el.calTarget.classList.remove("sampling");
    el.calRingProgress.style.strokeDashoffset = "176";
    el.calDesc.textContent = "未能穩定偵測到眼睛，請正對攝影機並再點擊一次。";
    return;
  }

  state.calIndex++;
  if (state.calIndex < CALIBRATION_POINTS.length) {
    positionCalibrationTarget(state.calIndex);
  } else {
    await finishCalibration();
  }
}

async function finishCalibration() {
  el.calTitle.textContent = "正在計算校準模型...";
  try {
    const res = await fetch("/api/calibration/fit", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "校準失敗");
    closeCalibration();
    showToast(`校準完成！使用 ${data.samples} 筆樣本，誤差 RMSE = ${(data.rmse * 100).toFixed(2)}%`, 4000);
  } catch (err) {
    showToast(`校準失敗：${err.message}`, 4000);
    closeCalibration();
  }
}

function closeCalibration() {
  state.calActive = false;
  state.calSampling = false;
  el.calModal.classList.add("hidden");
}

el.btnCalibrate.addEventListener("click", startCalibration);
el.calTarget.addEventListener("click", captureCurrentCalibrationPoint);
el.btnCalCancel.addEventListener("click", closeCalibration);

window.addEventListener("keydown", (e) => {
  if (!state.calActive) return;
  if (e.code === "Space" || e.code === "Enter") {
    e.preventDefault();
    captureCurrentCalibrationPoint();
  } else if (e.code === "Escape") {
    closeCalibration();
  }
});

// ============================================================
// Toolbar & Settings Event Listeners
// ============================================================
el.fileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const buf = await file.arrayBuffer();
  await loadPdfFromData(new Uint8Array(buf), file.name);
  e.target.value = "";
});

el.btnSample.addEventListener("click", () => loadPdfFromUrl("/api/sample-pdf", "sample.pdf"));
el.btnEmptySample.addEventListener("click", () => loadPdfFromUrl("/api/sample-pdf", "sample.pdf"));

el.btnPrev.addEventListener("click", () => scrollToPage(state.currentPage - 1));
el.btnNext.addEventListener("click", () => scrollToPage(state.currentPage + 1));
el.pageInput.addEventListener("change", () => {
  const val = parseInt(el.pageInput.value, 10);
  if (!Number.isNaN(val)) scrollToPage(val);
});

el.btnZoomOut.addEventListener("click", async () => {
  state.scale = Math.max(0.5, Number((state.scale - 0.15).toFixed(2)));
  await renderAllPages();
});

el.btnZoomIn.addEventListener("click", async () => {
  state.scale = Math.min(2.5, Number((state.scale + 0.15).toFixed(2)));
  await renderAllPages();
});

el.btnFitWidth.addEventListener("click", async () => {
  if (!state.pdfDoc) return;
  const firstPage = await state.pdfDoc.getPage(1);
  const baseViewport = firstPage.getViewport({ scale: 1.0 });
  const targetWidth = Math.max(320, el.viewerContainer.clientWidth - 64);
  state.scale = Math.min(2.4, Math.max(0.5, targetWidth / baseViewport.width));
  await renderAllPages();
});

function bindToggle(btn, prop, onChange) {
  btn.addEventListener("click", () => {
    state[prop] = !state[prop];
    btn.classList.toggle("active", state[prop]);
    onChange?.(state[prop]);
  });
}

bindToggle(el.toggleCursor, "showCursor", (on) => {
  if (!on) el.gazeCursor.classList.add("hidden");
});

bindToggle(el.toggleHeatmap, "showHeatmap", (on) => {
  for (const p of state.pages) {
    p.heatmapCanvas.classList.toggle("hidden", !on);
  }
});

bindToggle(el.toggleHighlight, "showHighlight", (on) => {
  if (!on) clearActiveSpans();
});

bindToggle(el.toggleAutoscroll, "autoScroll", (on) => {
  showToast(on ? "已開啟視線自動捲動" : "已關閉視線自動捲動", 1800);
});

bindToggle(el.toggleCamera, "showCamera", (on) => {
  el.cameraPip.classList.toggle("hidden", !on);
});

el.btnHidePip.addEventListener("click", () => {
  state.showCamera = false;
  el.toggleCamera.classList.remove("active");
  el.cameraPip.classList.add("hidden");
});

el.toggleSettings.addEventListener("click", () => {
  el.settingsPanel.classList.toggle("hidden");
});
el.btnCloseSettings.addEventListener("click", () => {
  el.settingsPanel.classList.add("hidden");
});

// Smoothing sliders
async function sendSmoothing() {
  const min_cutoff = parseFloat(el.sliderCutoff.value);
  const beta = parseFloat(el.sliderBeta.value);
  el.valCutoff.textContent = min_cutoff.toFixed(1);
  el.valBeta.textContent = beta.toFixed(2);
  await fetch("/api/tracker/smoothing", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ min_cutoff, beta }),
  });
}
el.sliderCutoff.addEventListener("input", sendSmoothing);
el.sliderBeta.addEventListener("input", sendSmoothing);

// 凝視記錄時間（秒），透過 API 設定後端 tracker
async function sendDwell() {
  const dwell_ms = parseInt(el.sliderDwell.value, 10);
  el.valDwell.textContent = `${(dwell_ms / 1000).toFixed(1)} 秒`;
  await fetch("/api/tracker/dwell", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dwell_ms }),
  });
}
el.sliderDwell.addEventListener("input", sendDwell);

// 啟動時讀回後端目前的設定（預設 500ms）
(async () => {
  try {
    const resp = await fetch("/api/tracker/dwell", { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    const ms = Math.min(5000, Math.max(100, Number(data.dwell_ms)));
    el.sliderDwell.value = String(ms);
    el.valDwell.textContent = `${(ms / 1000).toFixed(1)} 秒`;
  } catch {
    // 後端尚未提供此 API 時維持預設值
  }
})();

el.chkTrail.addEventListener("change", () => {
  state.showTrail = el.chkTrail.checked;
});

el.chkResumeHint.addEventListener("change", () => {
  state.showResumeHint = el.chkResumeHint.checked;
  if (!state.showResumeHint) {
    clearResumeHint();
  }
});

el.chkMouseSim.addEventListener("change", () => {
  state.mouseSimMode = el.chkMouseSim.checked;
  updateStatusUI();
  showToast(state.mouseSimMode ? "已切換為滑鼠模擬模式" : "已切回 MediaPipe 攝影機追蹤");
});

el.btnRestartCam.addEventListener("click", async () => {
  const idx = parseInt(el.cameraIndexInput.value, 10) || 0;
  await fetch("/api/tracker/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ camera_index: idx }),
  });
  el.cameraStreamImg.src = `/api/camera/preview?t=${Date.now()}`;
  showToast(`已重啟攝影機 #${idx}`);
});

el.btnClearHeatmap.addEventListener("click", clearHeatmap);

el.btnResetCal.addEventListener("click", async () => {
  await fetch("/api/calibration/reset", { method: "POST" });
  showToast("已重置視線校準資料");
});

// Export JSON / CSV
function downloadFile(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

el.btnExportJson.addEventListener("click", () => {
  if (!state.gazeLog.length) {
    showToast("尚無視線紀錄可匯出");
    return;
  }
  const payload = {
    document: state.pdfName,
    exportedAt: new Date().toISOString(),
    totalSamples: state.gazeLog.length,
    samples: state.gazeLog,
  };
  downloadFile(
    JSON.stringify(payload, null, 2),
    `gaze-log-${Date.now()}.json`,
    "application/json"
  );
});

el.btnExportCsv.addEventListener("click", () => {
  if (!state.gazeLog.length) {
    showToast("尚無視線紀錄可匯出");
    return;
  }
  const header = "timestamp,page,nx,ny,screenX,screenY,text\n";
  const rows = state.gazeLog
    .map((r) => {
      const safeText = `"${(r.text || "").replace(/"/g, '""')}"`;
      return `${r.timestamp},${r.page},${r.nx},${r.ny},${r.screenX},${r.screenY},${safeText}`;
    })
    .join("\n");
  downloadFile(header + rows, `gaze-log-${Date.now()}.csv`, "text/csv;charset=utf-8");
});

// ============================================================
// Drag & Drop PDF
// ============================================================
let dragCounter = 0;
window.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragCounter++;
  el.dropOverlay.classList.remove("hidden");
});
window.addEventListener("dragover", (e) => {
  e.preventDefault();
});
window.addEventListener("dragleave", () => {
  dragCounter--;
  if (dragCounter <= 0) {
    dragCounter = 0;
    el.dropOverlay.classList.add("hidden");
  }
});
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  dragCounter = 0;
  el.dropOverlay.classList.add("hidden");
  const file = e.dataTransfer?.files?.[0];
  if (file && file.type === "application/pdf") {
    const buf = await file.arrayBuffer();
    await loadPdfFromData(new Uint8Array(buf), file.name);
  } else {
    showToast("請拖放 PDF 格式檔案 (.pdf)");
  }
});

// ============================================================
// Draggable Camera PiP
// ============================================================
(() => {
  let dragging = false;
  let offsetX = 0;
  let offsetY = 0;

  el.pipDragHandle.addEventListener("mousedown", (e) => {
    dragging = true;
    const rect = el.cameraPip.getBoundingClientRect();
    offsetX = e.clientX - rect.left;
    offsetY = e.clientY - rect.top;
    el.cameraPip.style.right = "auto";
    el.cameraPip.style.bottom = "auto";
    el.cameraPip.style.left = `${rect.left}px`;
    el.cameraPip.style.top = `${rect.top}px`;
  });

  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const x = Math.max(8, Math.min(window.innerWidth - el.cameraPip.offsetWidth - 8, e.clientX - offsetX));
    const y = Math.max(60, Math.min(window.innerHeight - el.cameraPip.offsetHeight - 8, e.clientY - offsetY));
    el.cameraPip.style.left = `${x}px`;
    el.cameraPip.style.top = `${y}px`;
  });

  window.addEventListener("mouseup", () => {
    dragging = false;
  });
})();
