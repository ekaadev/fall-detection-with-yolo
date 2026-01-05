"""
Utility Functions
=================

Helper functions for the fall detection system.
"""

import os
import sys
import math
import numpy as np
from typing import Tuple, Optional, List
from datetime import datetime


def calculate_angle(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Calculate angle between two points relative to horizontal.

    Args:
        p1: First point (x, y).
        p2: Second point (x, y).

    Returns:
        Angle in degrees (0-180).
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return abs(math.degrees(math.atan2(dy, dx)))


def calculate_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Calculate Euclidean distance between two points.

    Args:
        p1: First point (x, y).
        p2: Second point (x, y).

    Returns:
        Distance in pixels.
    """
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)


def normalize_keypoints(
    keypoints: np.ndarray,
    frame_width: int,
    frame_height: int
) -> np.ndarray:
    """
    Normalize keypoint coordinates to 0-1 range.

    Args:
        keypoints: Array of keypoints (N, 3).
        frame_width: Frame width in pixels.
        frame_height: Frame height in pixels.

    Returns:
        Normalized keypoints.
    """
    normalized = keypoints.copy()
    if frame_width > 0 and frame_height > 0:
        normalized[:, 0] /= frame_width
        normalized[:, 1] /= frame_height
    return normalized


def get_body_center(keypoints: np.ndarray, min_confidence: float = 0.3) -> Optional[Tuple[float, float]]:
    """
    Calculate the center of mass of visible keypoints.

    Args:
        keypoints: Array of keypoints (17, 3).
        min_confidence: Minimum confidence threshold.

    Returns:
        Center point (x, y) or None if not enough keypoints.
    """
    valid_points = keypoints[keypoints[:, 2] >= min_confidence]
    if len(valid_points) < 3:
        return None

    return (
        float(np.mean(valid_points[:, 0])),
        float(np.mean(valid_points[:, 1]))
    )


def calculate_body_bbox(
    keypoints: np.ndarray,
    min_confidence: float = 0.3,
    padding: float = 0.1
) -> Optional[Tuple[int, int, int, int]]:
    """
    Calculate bounding box from keypoints.

    Args:
        keypoints: Array of keypoints (17, 3).
        min_confidence: Minimum confidence threshold.
        padding: Padding as percentage of size.

    Returns:
        Bounding box (x1, y1, x2, y2) or None.
    """
    valid_points = keypoints[keypoints[:, 2] >= min_confidence]
    if len(valid_points) < 3:
        return None

    x_min = float(np.min(valid_points[:, 0]))
    x_max = float(np.max(valid_points[:, 0]))
    y_min = float(np.min(valid_points[:, 1]))
    y_max = float(np.max(valid_points[:, 1]))

    width = x_max - x_min
    height = y_max - y_min

    # Add padding
    x_min -= width * padding
    x_max += width * padding
    y_min -= height * padding
    y_max += height * padding

    return (int(x_min), int(y_min), int(x_max), int(y_max))


def format_timestamp(timestamp: float) -> str:
    """
    Format Unix timestamp to readable string.

    Args:
        timestamp: Unix timestamp.

    Returns:
        Formatted datetime string.
    """
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def get_system_info() -> dict:
    """
    Get system information for debugging.

    Returns:
        Dictionary with system info.
    """
    import platform
    import torch
    import cv2

    info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "opencv_version": cv2.__version__,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()

    return info


def check_dependencies() -> bool:
    """
    Check if all required dependencies are installed.

    Returns:
        True if all dependencies are available.
    """
    required = [
        ('cv2', 'opencv-python'),
        ('numpy', 'numpy'),
        ('torch', 'torch'),
        ('ultralytics', 'ultralytics'),
        ('yaml', 'pyyaml'),
    ]

    optional = [
        ('telegram', 'python-telegram-bot'),
    ]

    all_ok = True

    for module, package in required:
        try:
            __import__(module)
        except ImportError:
            print(f"❌ Missing required package: {package}")
            all_ok = False

    for module, package in optional:
        try:
            __import__(module)
        except ImportError:
            print(f"⚠️ Missing optional package: {package}")

    return all_ok


class MovingAverage:
    """Simple moving average calculator."""

    def __init__(self, window_size: int = 10):
        """
        Initialize moving average.

        Args:
            window_size: Number of samples to average.
        """
        self.window_size = window_size
        self.values: List[float] = []

    def update(self, value: float) -> float:
        """
        Add value and return current average.

        Args:
            value: New value to add.

        Returns:
            Current moving average.
        """
        self.values.append(value)
        if len(self.values) > self.window_size:
            self.values.pop(0)
        return sum(self.values) / len(self.values)

    def reset(self):
        """Reset the moving average."""
        self.values.clear()

    @property
    def average(self) -> float:
        """Get current average without adding new value."""
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)


class RateLimiter:
    """Simple rate limiter for alerts."""

    def __init__(self, cooldown_seconds: float = 30.0):
        """
        Initialize rate limiter.

        Args:
            cooldown_seconds: Minimum time between allowed actions.
        """
        self.cooldown = cooldown_seconds
        self.last_action_time: dict = {}

    def can_proceed(self, key: str = "default") -> bool:
        """
        Check if action can proceed.

        Args:
            key: Identifier for the rate limit (e.g., person_id).

        Returns:
            True if action is allowed.
        """
        import time
        current_time = time.time()

        if key not in self.last_action_time:
            return True

        elapsed = current_time - self.last_action_time[key]
        return elapsed >= self.cooldown

    def record_action(self, key: str = "default"):
        """
        Record that an action was performed.

        Args:
            key: Identifier for the rate limit.
        """
        import time
        self.last_action_time[key] = time.time()

    def reset(self, key: str = None):
        """
        Reset rate limiter.

        Args:
            key: Specific key to reset, or None to reset all.
        """
        if key is None:
            self.last_action_time.clear()
        elif key in self.last_action_time:
            del self.last_action_time[key]

