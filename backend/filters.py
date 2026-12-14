"""One-Euro Filter for low-latency, jitter-free gaze coordinate smoothing."""

from __future__ import annotations

import math
import time
from typing import Optional


class _LowPassFilter:
    def __init__(self, alpha: float, init_val: float = 0.0) -> None:
        self._y: Optional[float] = None
        self._s: Optional[float] = None
        self._alpha = alpha
        if init_val is not None:
            self._s = init_val

    def filter_with_alpha(self, value: float, alpha: float) -> float:
        self._alpha = alpha
        if self._s is None:
            result = value
        else:
            result = alpha * value + (1.0 - alpha) * self._s
        self._y = value
        self._s = result
        return result

    def last_value(self) -> Optional[float]:
        return self._y

    def reset(self) -> None:
        self._y = None
        self._s = None


class OneEuroFilter:
    """Adaptive low-pass filter: smooth during fixations, responsive during saccades."""

    def __init__(
        self,
        min_cutoff: float = 0.8,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_filter = _LowPassFilter(1.0, None)  # type: ignore[arg-type]
        self._dx_filter = _LowPassFilter(1.0, None)  # type: ignore[arg-type]
        self._last_time: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, value: float, timestamp: Optional[float] = None) -> float:
        now = timestamp if timestamp is not None else time.perf_counter()
        if self._last_time is None:
            self._last_time = now
            self._dx_filter.filter_with_alpha(0.0, 1.0)
            return self._x_filter.filter_with_alpha(value, 1.0)

        dt = max(now - self._last_time, 1e-4)
        self._last_time = now

        prev_x = self._x_filter.last_value()
        dx = 0.0 if prev_x is None else (value - prev_x) / dt
        edx = self._dx_filter.filter_with_alpha(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x_filter.filter_with_alpha(value, self._alpha(cutoff, dt))

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_time = None


class GazeSmoother2D:
    """2D One-Euro smoother with configurable smoothness."""

    def __init__(self, min_cutoff: float = 0.9, beta: float = 0.08, d_cutoff: float = 1.0) -> None:
        self.fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def update(self, x: float, y: float, timestamp: Optional[float] = None) -> tuple[float, float]:
        ts = timestamp if timestamp is not None else time.perf_counter()
        return self.fx.filter(x, ts), self.fy.filter(y, ts)

    def set_params(self, min_cutoff: float, beta: float) -> None:
        self.fx.min_cutoff = min_cutoff
        self.fy.min_cutoff = min_cutoff
        self.fx.beta = beta
        self.fy.beta = beta

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()
