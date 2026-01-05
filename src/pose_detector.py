"""
Pose Detector Module
====================

Handles YOLOv11-Pose model loading and inference for human pose estimation.
"""

import logging
import torch
import numpy as np
from typing import Optional, List, Tuple
from dataclasses import dataclass
from ultralytics import YOLO

logger = logging.getLogger(__name__)


# YOLOv11-Pose keypoint indices (COCO format)
class KeypointIndex:
    """COCO keypoint indices for YOLOv11-Pose."""
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16


# Skeleton connections for visualization
SKELETON_CONNECTIONS = [
    (KeypointIndex.NOSE, KeypointIndex.LEFT_EYE),
    (KeypointIndex.NOSE, KeypointIndex.RIGHT_EYE),
    (KeypointIndex.LEFT_EYE, KeypointIndex.LEFT_EAR),
    (KeypointIndex.RIGHT_EYE, KeypointIndex.RIGHT_EAR),
    (KeypointIndex.NOSE, KeypointIndex.LEFT_SHOULDER),
    (KeypointIndex.NOSE, KeypointIndex.RIGHT_SHOULDER),
    (KeypointIndex.LEFT_SHOULDER, KeypointIndex.RIGHT_SHOULDER),
    (KeypointIndex.LEFT_SHOULDER, KeypointIndex.LEFT_ELBOW),
    (KeypointIndex.LEFT_ELBOW, KeypointIndex.LEFT_WRIST),
    (KeypointIndex.RIGHT_SHOULDER, KeypointIndex.RIGHT_ELBOW),
    (KeypointIndex.RIGHT_ELBOW, KeypointIndex.RIGHT_WRIST),
    (KeypointIndex.LEFT_SHOULDER, KeypointIndex.LEFT_HIP),
    (KeypointIndex.RIGHT_SHOULDER, KeypointIndex.RIGHT_HIP),
    (KeypointIndex.LEFT_HIP, KeypointIndex.RIGHT_HIP),
    (KeypointIndex.LEFT_HIP, KeypointIndex.LEFT_KNEE),
    (KeypointIndex.LEFT_KNEE, KeypointIndex.LEFT_ANKLE),
    (KeypointIndex.RIGHT_HIP, KeypointIndex.RIGHT_KNEE),
    (KeypointIndex.RIGHT_KNEE, KeypointIndex.RIGHT_ANKLE),
]


@dataclass
class PersonPose:
    """Represents a detected person's pose."""
    person_id: int
    keypoints: np.ndarray  # Shape: (17, 3) - x, y, confidence
    bbox: np.ndarray  # Shape: (4,) - x1, y1, x2, y2
    confidence: float

    @property
    def center(self) -> Tuple[float, float]:
        """Get center point of bounding box."""
        return (
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2
        )

    @property
    def width(self) -> float:
        """Get bounding box width."""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        """Get bounding box height."""
        return self.bbox[3] - self.bbox[1]

    @property
    def aspect_ratio(self) -> float:
        """Get height/width aspect ratio."""
        if self.width > 0:
            return self.height / self.width
        return 0

    def get_keypoint(self, index: int, min_confidence: float = 0.0) -> Optional[Tuple[float, float, float]]:
        """
        Get specific keypoint if confidence is above threshold.

        Args:
            index: Keypoint index from KeypointIndex class.
            min_confidence: Minimum confidence threshold.

        Returns:
            Tuple of (x, y, confidence) or None if below threshold.
        """
        if index < 0 or index >= len(self.keypoints):
            return None
        kp = self.keypoints[index]
        if kp[2] >= min_confidence:
            return (kp[0], kp[1], kp[2])
        return None

    def get_midpoint(self, idx1: int, idx2: int, min_confidence: float = 0.0) -> Optional[Tuple[float, float]]:
        """
        Get midpoint between two keypoints.

        Args:
            idx1: First keypoint index.
            idx2: Second keypoint index.
            min_confidence: Minimum confidence threshold for both keypoints.

        Returns:
            Tuple of (x, y) midpoint or None if either keypoint is invalid.
        """
        kp1 = self.get_keypoint(idx1, min_confidence)
        kp2 = self.get_keypoint(idx2, min_confidence)

        if kp1 is None or kp2 is None:
            return None

        return ((kp1[0] + kp2[0]) / 2, (kp1[1] + kp2[1]) / 2)


class PoseDetector:
    """
    YOLOv11-Pose based human pose detector.

    Handles model loading, inference, and pose extraction.
    """

    def __init__(
        self,
        model_variant: str = "yolo11n-pose",
        confidence: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "auto",
        half_precision: bool = True
    ):
        """
        Initialize pose detector.

        Args:
            model_variant: YOLOv11-pose model variant (n, s, m, l, x).
            confidence: Detection confidence threshold.
            iou_threshold: NMS IOU threshold.
            device: Device to run on ('cuda', 'cpu', or 'auto').
            half_precision: Use FP16 on GPU.
        """
        self.model_variant = model_variant
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.half_precision = half_precision

        # Determine device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Initializing PoseDetector with {model_variant} on {self.device}")

        # Load model
        self.model = self._load_model()

        # Person ID counter
        self._person_counter = 0

    def _load_model(self) -> YOLO:
        """Load YOLOv11-Pose model."""
        try:
            logger.info(f"Loading model: {self.model_variant}")
            model = YOLO(self.model_variant)

            # Warm up model
            logger.info("Warming up model...")
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            model.predict(
                dummy,
                device=self.device,
                verbose=False,
                conf=self.confidence
            )

            logger.info(f"Model loaded successfully on {self.device}")
            if self.device == "cuda":
                logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
                logger.info(f"CUDA Version: {torch.version.cuda}")

            return model

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> List[PersonPose]:
        """
        Detect poses in a frame.

        Args:
            frame: BGR image as numpy array.

        Returns:
            List of PersonPose objects for detected people.
        """
        try:
            # Run inference
            results = self.model.predict(
                frame,
                device=self.device,
                conf=self.confidence,
                iou=self.iou_threshold,
                verbose=False,
                half=self.half_precision and self.device == "cuda"
            )

            poses = []

            for result in results:
                if result.keypoints is None or result.boxes is None:
                    continue

                keypoints_data = result.keypoints.data.cpu().numpy()
                boxes_data = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()

                for i, (kps, box, conf) in enumerate(zip(keypoints_data, boxes_data, confs)):
                    self._person_counter += 1
                    pose = PersonPose(
                        person_id=self._person_counter,
                        keypoints=kps,
                        bbox=box,
                        confidence=float(conf)
                    )
                    poses.append(pose)

            return poses

        except Exception as e:
            logger.error(f"Detection error: {e}")
            return []

    def get_device_info(self) -> dict:
        """Get information about the device being used."""
        info = {
            "device": self.device,
            "model": self.model_variant,
        }

        if self.device == "cuda":
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
            info["memory_allocated"] = f"{torch.cuda.memory_allocated(0) / 1024**2:.1f} MB"
            info["memory_cached"] = f"{torch.cuda.memory_reserved(0) / 1024**2:.1f} MB"

        return info

