"""MediaPipe FaceLandmarker + OpenCV real-time eye/gaze tracker."""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .calibration import GazeCalibrator
from .filters import GazeSmoother2D

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# 凝視（dwell）判定：同一位置停留滿 0.5 秒才記錄座標
GAZE_DWELL_MS = 500
GAZE_DWELL_RADIUS = 0.03  # 正規化螢幕座標容許半徑（抖動容差）
LAST_GAZE_PATH = Path(__file__).resolve().parent.parent / "last_gaze_position.json"

# MediaPipe 478-landmark indices for eyes & irises
LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_IRIS_INDICES = [468, 469, 470, 471, 472]
RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]


@dataclass
class GazeState:
    x: float = 0.5
    y: float = 0.5
    raw_x: float = 0.5
    raw_y: float = 0.5
    unclipped_x: float = 0.5
    unclipped_y: float = 0.5
    face_detected: bool = False
    blinking: bool = False
    calibrated: bool = False
    calibration_rmse: Optional[float] = None
    ear: float = 0.3
    fps: float = 0.0
    camera_running: bool = False
    camera_error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    features: Optional[list[float]] = None

    def to_ws_dict(self) -> dict[str, Any]:
        return {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "raw_x": round(self.raw_x, 4),
            "raw_y": round(self.raw_y, 4),
            "unclipped_x": round(self.unclipped_x, 4),
            "unclipped_y": round(self.unclipped_y, 4),
            "face_detected": self.face_detected,
            "blinking": self.blinking,
            "calibrated": self.calibrated,
            "calibration_rmse": self.calibration_rmse,
            "ear": round(self.ear, 3),
            "fps": round(self.fps, 1),
            "camera_running": self.camera_running,
            "camera_error": self.camera_error,
            "timestamp": self.timestamp,
        }


def _ascii_runtime_model_dir() -> Path:
    """MediaPipe 在 Windows 上無法開啟含中文的路徑，先複製到純 ASCII 目錄。"""
    base = Path(os.environ.get("LOCALAPPDATA", "/tmp")) / "gaze-pdf-reader"
    base.mkdir(parents=True, exist_ok=True)
    return base


def ensure_model_file(model_path: Path) -> Path:
    if not model_path.exists() or model_path.stat().st_size < 100_000:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model_path)
    # 複製到 ASCII 路徑供 MediaPipe 載入（原始檔保留供更新比對）
    runtime_model = _ascii_runtime_model_dir() / model_path.name
    try:
        shutil.copyfile(model_path, runtime_model)
        return runtime_model
    except OSError:
        return model_path


class GazeTracker:
    """Background webcam + MediaPipe FaceLandmarker gaze estimation engine."""

    def __init__(
        self,
        model_path: Path,
        calibration_path: Path,
        camera_index: int = 0,
    ) -> None:
        self.model_path = model_path
        self.camera_index = camera_index
        self.calibrator = GazeCalibrator(calibration_path)
        self.smoother = GazeSmoother2D(min_cutoff=0.9, beta=0.08)

        self._lock = threading.Lock()
        self._state = GazeState(
            calibrated=self.calibrator.is_calibrated,
            calibration_rmse=self.calibrator.rmse,
        )
        self._latest_jpeg: Optional[bytes] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_valid_gaze: tuple[float, float] = (0.5, 0.5)

        # 凝視滿 0.5 秒後記錄的最後凝視座標（供 API 查詢）
        self._last_gaze: Optional[dict[str, Any]] = None
        self._dwell_anchor: Optional[tuple[float, float, float]] = None
        self._dwell_recorded = False
        self.gaze_dwell_ms = GAZE_DWELL_MS  # 可由設定頁調整
        self._load_last_gaze()

    # ------------------------------------------------------------------
    # 凝視 0.5 秒記錄（螢幕正規化座標 x, y，範圍 0~1）
    # ------------------------------------------------------------------
    def _load_last_gaze(self) -> None:
        if not LAST_GAZE_PATH.exists():
            return
        try:
            data = json.loads(LAST_GAZE_PATH.read_text(encoding="utf-8"))
            x, y = float(data["x"]), float(data["y"])
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                self._last_gaze = {
                    "found": True,
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "recorded_at": str(data.get("recorded_at", "")),
                }
        except Exception:
            self._last_gaze = None

    def _persist_last_gaze(self) -> None:
        try:
            LAST_GAZE_PATH.write_text(
                json.dumps(self._last_gaze, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def get_last_gaze(self) -> dict[str, Any]:
        with self._lock:
            if self._last_gaze is None:
                return {"found": False}
            return dict(self._last_gaze)

    def get_gaze_dwell(self) -> int:
        with self._lock:
            return self.gaze_dwell_ms

    def set_gaze_dwell(self, dwell_ms: int) -> int:
        """設定凝視多久才記錄（毫秒），並立即重新計時。"""
        value = int(max(100, min(5000, dwell_ms)))
        with self._lock:
            self.gaze_dwell_ms = value
            self._reset_dwell()
        return value

    def _reset_dwell(self) -> None:
        self._dwell_anchor = None
        self._dwell_recorded = False

    def _update_dwell(self, x: float, y: float, now: float) -> None:
        anchor = self._dwell_anchor
        if anchor is None:
            self._dwell_anchor = (x, y, now)
            self._dwell_recorded = False
            return
        if math.hypot(x - anchor[0], y - anchor[1]) > GAZE_DWELL_RADIUS:
            # 移到新位置：重新計時
            self._dwell_anchor = (x, y, now)
            self._dwell_recorded = False
            return
        if self._dwell_recorded or now - anchor[2] < self.gaze_dwell_ms / 1000.0:
            return
        # 同一位置已凝視滿設定時間 → 記錄一次
        self._dwell_recorded = True
        self._last_gaze = {
            "found": True,
            "x": round(x, 4),
            "y": round(y, 4),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        self._persist_last_gaze()

    def start(self, camera_index: Optional[int] = None) -> None:
        if camera_index is not None:
            self.camera_index = camera_index
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="GazeTrackerThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        with self._lock:
            self._state.camera_running = False
            self._state.face_detected = False

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_state(self) -> GazeState:
        with self._lock:
            return GazeState(
                x=self._state.x,
                y=self._state.y,
                raw_x=self._state.raw_x,
                raw_y=self._state.raw_y,
                unclipped_x=self._state.unclipped_x,
                unclipped_y=self._state.unclipped_y,
                face_detected=self._state.face_detected,
                blinking=self._state.blinking,
                calibrated=self.calibrator.is_calibrated,
                calibration_rmse=self.calibrator.rmse,
                ear=self._state.ear,
                fps=self._state.fps,
                camera_running=self._state.camera_running,
                camera_error=self._state.camera_error,
                timestamp=self._state.timestamp,
                features=list(self._state.features) if self._state.features else None,
            )

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def set_smoothing(self, min_cutoff: float, beta: float) -> None:
        with self._lock:
            self.smoother.set_params(min_cutoff, beta)

    def collect_calibration_sample(self, target_x: float, target_y: float) -> dict[str, Any]:
        """Record current gaze features for a calibration target point."""
        state = self.get_state()
        if not state.face_detected or state.features is None:
            return {"ok": False, "error": "未偵測到人臉或眼睛，請面向鏡頭並保持光線充足。"}
        if state.blinking:
            return {"ok": False, "error": "偵測到眨眼，略過此幀。"}
        count = self.calibrator.add_sample(state.features, target_x, target_y)
        return {"ok": True, "sample_count": count}

    def fit_calibration(self) -> dict[str, Any]:
        result = self.calibrator.fit()
        with self._lock:
            self._state.calibrated = True
            self._state.calibration_rmse = self.calibrator.rmse
            self.smoother.reset()
        return result

    def reset_calibration(self) -> None:
        self.calibrator.reset()
        with self._lock:
            self._state.calibrated = False
            self._state.calibration_rmse = None
            self.smoother.reset()

    def _create_landmarker(self) -> mp_vision.FaceLandmarker:
        model_file = ensure_model_file(self.model_path)
        base_options = mp_python.BaseOptions(model_asset_path=str(model_file))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        return mp_vision.FaceLandmarker.create_from_options(options)

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        # On Windows, DirectShow (CAP_DSHOW) opens webcams much faster and more reliably.
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    @staticmethod
    def _eye_features(
        landmarks: Any,
        c1_idx: int,
        c2_idx: int,
        top_idx: int,
        bot_idx: int,
        iris_indices: list[int],
    ) -> tuple[float, float, float]:
        c1 = landmarks[c1_idx]
        c2 = landmarks[c2_idx]
        top = landmarks[top_idx]
        bot = landmarks[bot_idx]

        iris_x = float(np.mean([landmarks[i].x for i in iris_indices]))
        iris_y = float(np.mean([landmarks[i].y for i in iris_indices]))

        x_min = min(c1.x, c2.x)
        x_max = max(c1.x, c2.x)
        eye_w = max(x_max - x_min, 1e-6)
        eye_h = abs(bot.y - top.y)
        ear = eye_h / eye_w

        # Horizontal ratio in [0, 1] across eye corners
        ratio_x = (iris_x - x_min) / eye_w
        # Vertical ratio anchored to eye corner midline (stable against eyelid movement)
        mid_y = 0.5 * (c1.y + c2.y)
        ratio_y = 0.5 + (iris_y - mid_y) / (eye_w * 0.45)

        return ratio_x, ratio_y, ear

    @staticmethod
    def _extract_head_pose(
        result: Any, landmarks: Any
    ) -> tuple[float, float, float, float]:
        yaw = 0.0
        pitch = 0.0
        if result.facial_transformation_matrixes:
            mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            if mat.shape == (4, 4):
                r = mat[:3, :3]
                yaw = float(math.atan2(r[0, 2], r[2, 2]))
                pitch = float(math.asin(float(np.clip(-r[1, 2], -1.0, 1.0))))
        nose = landmarks[1]
        return yaw, pitch, float(nose.x), float(nose.y)

    @staticmethod
    def _extract_blendshapes(result: Any) -> tuple[float, float, float]:
        if not result.face_blendshapes:
            return 0.0, 0.0, 0.0
        bs = {b.category_name: b.score for b in result.face_blendshapes[0]}
        look_right = 0.5 * (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0))
        look_left = 0.5 * (bs.get("eyeLookInLeft", 0.0) + bs.get("eyeLookOutRight", 0.0))
        look_up = 0.5 * (bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0))
        look_down = 0.5 * (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0))
        blink = 0.5 * (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0))
        return float(look_right - look_left), float(look_down - look_up), float(blink)

    @staticmethod
    def _draw_preview(
        frame: np.ndarray,
        landmarks: Optional[Any],
        gaze_x: float,
        gaze_y: float,
        blinking: bool,
        calibrated: bool,
        fps: float,
    ) -> bytes:
        h, w = frame.shape[:2]
        vis = frame.copy()

        if landmarks is not None:
            # Draw eye contours
            for contour in (LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR):
                pts = np.array(
                    [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in contour],
                    dtype=np.int32,
                )
                cv2.polylines(vis, [pts], isClosed=True, color=(94, 234, 212), thickness=1, lineType=cv2.LINE_AA)

            # Draw iris centers
            for iris_idx in (468, 473):
                cx = int(landmarks[iris_idx].x * w)
                cy = int(landmarks[iris_idx].y * h)
                color = (0, 140, 255) if blinking else (56, 189, 248)
                cv2.circle(vis, (cx, cy), 4, color, -1, lineType=cv2.LINE_AA)
                cv2.circle(vis, (cx, cy), 8, color, 1, lineType=cv2.LINE_AA)

        # Downscale preview while preserving the camera's native aspect ratio
        preview_w = 360
        preview_h = max(1, round(preview_w * h / max(w, 1)))
        preview = cv2.resize(vis, (preview_w, preview_h), interpolation=cv2.INTER_AREA)

        if landmarks is not None:
            # Mini gaze radar box in bottom-right of preview
            box_w, box_h = 84, 52
            bx1, by1 = preview_w - box_w - 8, preview_h - box_h - 8
            cv2.rectangle(preview, (bx1, by1), (bx1 + box_w, by1 + box_h), (24, 24, 32), -1)
            cv2.rectangle(preview, (bx1, by1), (bx1 + box_w, by1 + box_h), (100, 116, 139), 1)
            gx_pt = int(bx1 + np.clip(gaze_x, 0.0, 1.0) * box_w)
            gy_pt = int(by1 + np.clip(gaze_y, 0.0, 1.0) * box_h)
            cv2.circle(preview, (gx_pt, gy_pt), 4, (56, 189, 248), -1, lineType=cv2.LINE_AA)

        status_text = (
            f"FPS: {fps:.0f} | {w}x{h} | "
            + ("CALIBRATED" if calibrated else "UNCALIBRATED")
            + (" | BLINK" if blinking else "")
        )
        cv2.rectangle(preview, (0, 0), (preview_w, 22), (15, 23, 42), -1)
        cv2.putText(
            preview,
            status_text,
            (8, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

        ok, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return buf.tobytes() if ok else b""

    def _run_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        landmarker: Optional[mp_vision.FaceLandmarker] = None
        try:
            landmarker = self._create_landmarker()
            cap = self._open_camera()
            if cap is None:
                with self._lock:
                    self._state.camera_running = False
                    self._state.camera_error = (
                        f"無法開啟攝影機 (index={self.camera_index})，請確認鏡頭已連接且未被其他程式佔用。"
                    )
                return

            with self._lock:
                self._state.camera_running = True
                self._state.camera_error = None

            fps_counter = 0
            fps_timer = time.perf_counter()
            current_fps = 0.0
            last_ts_ms = 0

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue

                # Mirror frame horizontally so screen left/right matches image left/right
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                now_ms = int(time.perf_counter() * 1000)
                if now_ms <= last_ts_ms:
                    now_ms = last_ts_ms + 1
                last_ts_ms = now_ms

                result = landmarker.detect_for_video(mp_image, now_ms)

                fps_counter += 1
                now_perf = time.perf_counter()
                if now_perf - fps_timer >= 0.5:
                    current_fps = fps_counter / (now_perf - fps_timer)
                    fps_counter = 0
                    fps_timer = now_perf

                landmarks = result.face_landmarks[0] if result.face_landmarks else None

                if landmarks is not None and len(landmarks) >= 478:
                    l_rx, l_ry, l_ear = self._eye_features(
                        landmarks, 33, 133, 159, 145, LEFT_IRIS_INDICES
                    )
                    r_rx, r_ry, r_ear = self._eye_features(
                        landmarks, 362, 263, 386, 374, RIGHT_IRIS_INDICES
                    )
                    avg_x = 0.5 * (l_rx + r_rx)
                    avg_y = 0.5 * (l_ry + r_ry)
                    ear = 0.5 * (l_ear + r_ear)

                    blend_x, blend_y, blink_score = self._extract_blendshapes(result)
                    yaw, pitch, head_x, head_y = self._extract_head_pose(result, landmarks)

                    features = [
                        avg_x,
                        avg_y,
                        l_rx,
                        r_rx,
                        l_ry,
                        r_ry,
                        blend_x,
                        blend_y,
                        yaw,
                        pitch,
                        head_x,
                        head_y,
                    ]

                    blinking = (ear < 0.16) or (blink_score > 0.52)
                    unclipped_x, unclipped_y = self.calibrator.predict(features, clip=False)
                    raw_x = float(np.clip(unclipped_x, 0.0, 1.0))
                    raw_y = float(np.clip(unclipped_y, 0.0, 1.0))

                    if blinking:
                        # Freeze gaze position while blinking so cursor doesn't dip
                        smooth_x, smooth_y = self._last_valid_gaze
                        self._reset_dwell()
                    else:
                        smooth_x, smooth_y = self.smoother.update(raw_x, raw_y, now_perf)
                        smooth_x = float(np.clip(smooth_x, 0.0, 1.0))
                        smooth_y = float(np.clip(smooth_y, 0.0, 1.0))
                        self._last_valid_gaze = (smooth_x, smooth_y)
                        # 同一位置凝視滿 0.5 秒才記錄座標
                        self._update_dwell(smooth_x, smooth_y, now_perf)

                    jpeg = self._draw_preview(
                        frame,
                        landmarks,
                        smooth_x,
                        smooth_y,
                        blinking,
                        self.calibrator.is_calibrated,
                        current_fps,
                    )
                    with self._lock:
                        self._state.x = smooth_x
                        self._state.y = smooth_y
                        self._state.raw_x = raw_x
                        self._state.raw_y = raw_y
                        self._state.unclipped_x = unclipped_x
                        self._state.unclipped_y = unclipped_y
                        self._state.face_detected = True
                        self._state.blinking = blinking
                        self._state.ear = ear
                        self._state.fps = current_fps
                        self._state.calibrated = self.calibrator.is_calibrated
                        self._state.calibration_rmse = self.calibrator.rmse
                        self._state.timestamp = time.time()
                        self._state.features = features
                        self._latest_jpeg = jpeg
                else:
                    self._reset_dwell()
                    jpeg = self._draw_preview(
                        frame,
                        None,
                        self._last_valid_gaze[0],
                        self._last_valid_gaze[1],
                        False,
                        self.calibrator.is_calibrated,
                        current_fps,
                    )
                    with self._lock:
                        self._state.face_detected = False
                        self._state.blinking = False
                        self._state.fps = current_fps
                        self._state.timestamp = time.time()
                        self._state.features = None
                        self._latest_jpeg = jpeg

        except Exception as exc:
            with self._lock:
                self._state.camera_running = False
                self._state.camera_error = f"眼球追蹤初始化錯誤: {exc}"
        finally:
            if cap is not None:
                cap.release()
            if landmarker is not None:
                landmarker.close()
            with self._lock:
                self._state.camera_running = False
