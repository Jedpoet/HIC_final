"""9-point gaze calibration using regularized polynomial Ridge Regression."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np


class GazeCalibrator:
    """Maps eye/iris/head-pose feature vectors to normalized screen coordinates [0, 1]."""

    def __init__(self, save_path: Path, alpha: float = 2.5) -> None:
        self.save_path = save_path
        self.alpha = alpha

        # Collected calibration samples before fitting
        self._samples_features: list[list[float]] = []
        self._samples_targets: list[list[float]] = []

        # Fitted model parameters
        self.is_calibrated: bool = False
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._weights_x: Optional[np.ndarray] = None
        self._weights_y: Optional[np.ndarray] = None
        self.rmse: Optional[float] = None
        self.num_points: int = 0

        self.load()

    @staticmethod
    def _expand_features(X: np.ndarray) -> np.ndarray:
        """Build linear + squared + key cross-term features with bias column.

        Expected input columns (12 features):
        0: avg_iris_x, 1: avg_iris_y,
        2: left_iris_x, 3: right_iris_x,
        4: left_iris_y, 5: right_iris_y,
        6: blend_x, 7: blend_y,
        8: head_yaw, 9: head_pitch,
        10: head_x, 11: head_y
        """
        ones = np.ones((X.shape[0], 1), dtype=np.float64)
        # Quadratic terms for the main gaze & head-pose dimensions
        sq = X[:, [0, 1, 6, 7, 8, 9]] ** 2
        # Cross terms: iris_x * iris_y, iris_x * head_yaw, iris_y * head_pitch, blend_x * blend_y
        cross = np.column_stack(
            [
                X[:, 0] * X[:, 1],
                X[:, 0] * X[:, 8],
                X[:, 1] * X[:, 9],
                X[:, 6] * X[:, 7],
                X[:, 8] * X[:, 9],
            ]
        )
        return np.hstack([ones, X, sq, cross])

    def clear_samples(self) -> None:
        self._samples_features.clear()
        self._samples_targets.clear()

    def add_sample(self, features: list[float], target_x: float, target_y: float) -> int:
        self._samples_features.append(list(features))
        self._samples_targets.append([float(target_x), float(target_y)])
        return len(self._samples_features)

    def fit(self) -> dict[str, Any]:
        if len(self._samples_features) < 5:
            raise ValueError(
                f"需要至少 5 組校準樣本，目前只有 {len(self._samples_features)} 組。"
            )

        X_raw = np.asarray(self._samples_features, dtype=np.float64)
        Y = np.asarray(self._samples_targets, dtype=np.float64)

        # Standardize input features
        mean = X_raw.mean(axis=0)
        std = X_raw.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        X_norm = (X_raw - mean) / std

        Phi = self._expand_features(X_norm)
        n_features = Phi.shape[1]

        # Ridge regression: (Phi^T Phi + alpha * I) w = Phi^T y  (do not penalize bias)
        reg = np.eye(n_features, dtype=np.float64) * self.alpha
        reg[0, 0] = 0.0

        A = Phi.T @ Phi + reg
        wx = np.linalg.solve(A, Phi.T @ Y[:, 0])
        wy = np.linalg.solve(A, Phi.T @ Y[:, 1])

        pred_x = Phi @ wx
        pred_y = Phi @ wy
        err = np.sqrt((pred_x - Y[:, 0]) ** 2 + (pred_y - Y[:, 1]) ** 2)
        rmse = float(np.sqrt(np.mean(err**2)))

        self._mean = mean
        self._std = std
        self._weights_x = wx
        self._weights_y = wy
        self.is_calibrated = True
        self.rmse = round(rmse, 4)
        self.num_points = len(self._samples_features)

        self.save()
        return {
            "calibrated": True,
            "samples": self.num_points,
            "rmse": self.rmse,
        }

    def predict(self, features: list[float], clip: bool = True) -> tuple[float, float]:
        if (
            not self.is_calibrated
            or self._mean is None
            or self._std is None
            or self._weights_x is None
            or self._weights_y is None
        ):
            return self.heuristic_predict(features, clip=clip)

        x_raw = np.asarray(features, dtype=np.float64).reshape(1, -1)
        x_norm = (x_raw - self._mean) / self._std
        phi = self._expand_features(x_norm)
        px = float((phi @ self._weights_x)[0])
        py = float((phi @ self._weights_y)[0])
        if not (math.isfinite(px) and math.isfinite(py)):
            return 0.5, 0.5
        if clip:
            return float(np.clip(px, 0.0, 1.0)), float(np.clip(py, 0.0, 1.0))
        return px, py

    @staticmethod
    def heuristic_predict(features: list[float], clip: bool = True) -> tuple[float, float]:
        """Uncalibrated fallback mapping from iris ratio + blendshapes + head pose."""
        avg_iris_x = features[0]  # ~0.35..0.65 (0.5 center)
        avg_iris_y = features[1]  # ~0.35..0.65 (0.5 center)
        blend_x = features[6]  # -1..1
        blend_y = features[7]  # -1..1
        head_yaw = features[8]  # radians roughly -0.5..0.5
        head_pitch = features[9]  # radians roughly -0.4..0.4

        # Combine iris position, blendshape gaze, and head pose
        gx = 0.5 + (avg_iris_x - 0.5) * 3.0 + blend_x * 0.45 + head_yaw * 0.9
        gy = 0.5 + (avg_iris_y - 0.5) * 3.2 + blend_y * 0.45 - head_pitch * 0.9

        if not (math.isfinite(gx) and math.isfinite(gy)):
            return 0.5, 0.5
        if clip:
            return float(np.clip(gx, 0.0, 1.0)), float(np.clip(gy, 0.0, 1.0))
        return float(gx), float(gy)

    def reset(self) -> None:
        self.clear_samples()
        self.is_calibrated = False
        self._mean = None
        self._std = None
        self._weights_x = None
        self._weights_y = None
        self.rmse = None
        self.num_points = 0
        if self.save_path.exists():
            self.save_path.unlink(missing_ok=True)

    def save(self) -> None:
        if not self.is_calibrated or self._mean is None or self._std is None:
            return
        payload = {
            "alpha": self.alpha,
            "mean": self._mean.tolist(),
            "std": self._std.tolist(),
            "weights_x": self._weights_x.tolist() if self._weights_x is not None else [],
            "weights_y": self._weights_y.tolist() if self._weights_y is not None else [],
            "rmse": self.rmse,
            "num_points": self.num_points,
        }
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        self.save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> bool:
        if not self.save_path.exists():
            return False
        try:
            data = json.loads(self.save_path.read_text(encoding="utf-8"))
            self._mean = np.asarray(data["mean"], dtype=np.float64)
            self._std = np.asarray(data["std"], dtype=np.float64)
            self._weights_x = np.asarray(data["weights_x"], dtype=np.float64)
            self._weights_y = np.asarray(data["weights_y"], dtype=np.float64)
            self.rmse = data.get("rmse")
            self.num_points = int(data.get("num_points", 0))
            self.is_calibrated = True
            return True
        except Exception:
            self.is_calibrated = False
            return False
