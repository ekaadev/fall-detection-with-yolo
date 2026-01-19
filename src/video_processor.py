"""
Video Processor Module
======================

Handles video capture, frame processing, and display.
Supports webcam, video files, and RTSP streams.
"""

import logging
import time
import cv2
import numpy as np
from typing import Optional, Tuple, Union
from dataclasses import dataclass
from threading import Thread, Lock
from queue import Queue, Empty

logger = logging.getLogger(__name__)


@dataclass
class FrameData:
    """Container for frame data with metadata."""
    frame: np.ndarray
    timestamp: float
    frame_number: int
    fps: float = 0.0


class VideoCapture:
    """
    Video capture with buffering and threading support.

    Features:
    - Threaded capture for better performance
    - Automatic reconnection for streams
    - FPS calculation
    - Frame skipping support
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        buffer_size: int = 2,
        threaded: bool = True
    ):
        """
        Initialize video capture.

        Args:
            source: Video source (0 for webcam, path for file, URL for stream).
            width: Desired frame width (0 for original).
            height: Desired frame height (0 for original).
            target_fps: Target FPS (0 for original).
            buffer_size: Frame buffer size for threaded capture.
            threaded: Use threaded capture.
        """
        self.source = source
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.buffer_size = buffer_size
        self.threaded = threaded

        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running = False
        self.frame_count = 0

        # Threading
        self._thread: Optional[Thread] = None
        self._frame_queue: Queue = Queue(maxsize=buffer_size)
        self._lock = Lock()

        # FPS calculation
        self._fps_start_time = time.time()
        self._fps_frame_count = 0
        self._current_fps = 0.0

        # Frame timing
        self._last_frame_time = 0.0
        self._frame_interval = 1.0 / target_fps if target_fps > 0 else 0

        logger.info(f"VideoCapture initialized with source: {source}")

    def start(self) -> bool:
        """
        Start video capture.

        Returns:
            True if capture started successfully.
        """
        try:
            self.cap = cv2.VideoCapture(self.source)

            if not self.cap.isOpened():
                logger.error(f"Failed to open video source: {self.source}")
                return False

            # Set resolution if specified
            if self.width > 0:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            if self.height > 0:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if self.target_fps > 0:
                self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)

            # Get actual properties
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.fps = actual_fps if actual_fps > 0 else 30.0

            logger.info(f"Video capture started: {actual_width}x{actual_height} @ {self.fps:.1f} FPS")

            self.is_running = True
            self._fps_start_time = time.time()

            if self.threaded:
                self._start_capture_thread()

            return True

        except Exception as e:
            logger.error(f"Error starting video capture: {e}")
            return False

    def _start_capture_thread(self):
        """Start background capture thread."""
        self._thread = Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.debug("Capture thread started")

    def _capture_loop(self):
        """Background capture loop."""
        while self.is_running:
            try:
                ret, frame = self.cap.read()

                if not ret:
                    if isinstance(self.source, str) and not self.source.isdigit():
                        # End of video file
                        logger.info("End of video file reached")
                        self.is_running = False
                        break
                    else:
                        # Stream error, try to reconnect
                        logger.warning("Frame capture failed, attempting reconnect...")
                        time.sleep(1)
                        self._reconnect()
                        continue

                timestamp = time.time()
                self.frame_count += 1

                frame_data = FrameData(
                    frame=frame,
                    timestamp=timestamp,
                    frame_number=self.frame_count
                )

                # Try to put in queue, drop if full
                try:
                    self._frame_queue.put_nowait(frame_data)
                except:
                    # Queue full, skip frame
                    pass

            except Exception as e:
                logger.error(f"Capture thread error: {e}")
                time.sleep(0.1)

    def _reconnect(self) -> bool:
        """Attempt to reconnect to video source."""
        try:
            if self.cap:
                self.cap.release()

            self.cap = cv2.VideoCapture(self.source)

            if self.cap.isOpened():
                if self.width > 0:
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                if self.height > 0:
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                logger.info("Reconnected to video source")
                return True

        except Exception as e:
            logger.error(f"Reconnection failed: {e}")

        return False

    def read(self) -> Optional[FrameData]:
        """
        Read a frame from the video source.

        Returns:
            FrameData object or None if no frame available.
        """
        if not self.is_running:
            return None

        if self.threaded:
            try:
                frame_data = self._frame_queue.get(timeout=1.0)
                self._update_fps()
                frame_data.fps = self._current_fps
                return frame_data
            except Empty:
                return None
        else:
            ret, frame = self.cap.read()
            if not ret:
                return None

            timestamp = time.time()
            self.frame_count += 1
            self._update_fps()

            return FrameData(
                frame=frame,
                timestamp=timestamp,
                frame_number=self.frame_count,
                fps=self._current_fps
            )

    def _update_fps(self):
        """Update FPS calculation."""
        self._fps_frame_count += 1
        elapsed = time.time() - self._fps_start_time

        if elapsed >= 1.0:
            self._current_fps = self._fps_frame_count / elapsed
            self._fps_frame_count = 0
            self._fps_start_time = time.time()

    def get_frame_size(self) -> Tuple[int, int]:
        """Get current frame size (width, height)."""
        if self.cap:
            return (
                int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            )
        return (0, 0)

    def stop(self):
        """Stop video capture."""
        self.is_running = False

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        if self.cap:
            self.cap.release()
            self.cap = None

        logger.info("Video capture stopped")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


class FrameVisualizer:
    """
    Visualizes detection results on video frames.

    Features:
    - Keypoint and skeleton drawing
    - Status overlays
    - FPS display
    - Privacy-focused options
    """

    # Color scheme (BGR)
    COLORS = {
        'normal': (0, 255, 0),       # Green
        'warning': (0, 165, 255),     # Orange
        'danger': (0, 0, 255),        # Red
        'info': (255, 255, 0),        # Cyan
        'skeleton': (255, 255, 255),  # White
        'text_bg': (0, 0, 0),         # Black
    }

    # Keypoint colors by body part
    KEYPOINT_COLORS = {
        'face': (255, 200, 0),      # Light blue
        'arm': (0, 255, 255),       # Yellow
        'leg': (255, 0, 255),       # Magenta
        'torso': (0, 255, 0),       # Green
    }

    def __init__(
        self,
        draw_keypoints: bool = True,
        draw_bbox: bool = True,
        draw_skeleton: bool = True,
        show_fps: bool = True,
        show_status: bool = True,
        font_scale: float = 0.6
    ):
        """
        Initialize frame visualizer.

        Args:
            draw_keypoints: Draw keypoint markers.
            draw_bbox: Draw bounding boxes.
            draw_skeleton: Draw skeleton connections.
            show_fps: Show FPS counter.
            show_status: Show detection status.
            font_scale: Font size scale.
        """
        self.draw_keypoints = draw_keypoints
        self.draw_bbox = draw_bbox
        self.draw_skeleton = draw_skeleton
        self.show_fps = show_fps
        self.show_status = show_status
        self.font_scale = font_scale

    def draw(
        self,
        frame: np.ndarray,
        poses: list,
        fall_states: dict,
        fps: float = 0.0,
        fall_detected: bool = False
    ) -> np.ndarray:
        """
        Draw visualizations on frame.

        Args:
            frame: Input frame.
            poses: List of PersonPose objects.
            fall_states: Dictionary of PersonState objects.
            fps: Current FPS.
            fall_detected: Whether a fall is currently detected.

        Returns:
            Annotated frame.
        """
        output = frame.copy()

        for pose in poses:
            # Get state for this person
            state = fall_states.get(pose.person_id)
            is_falling = state and state.is_fallen

            # Determine color based on state
            if is_falling:
                color = self.COLORS['danger']
            elif state and state.fall_frame_count > 0:
                color = self.COLORS['warning']
            else:
                color = self.COLORS['normal']

            # Draw bounding box
            if self.draw_bbox:
                self._draw_bbox(output, pose, color, state)

            # Draw skeleton
            if self.draw_skeleton:
                self._draw_skeleton(output, pose, color)

            # Draw keypoints
            if self.draw_keypoints:
                self._draw_keypoints(output, pose)

        # Draw FPS
        if self.show_fps:
            self._draw_fps(output, fps)

        # Draw status
        if self.show_status:
            self._draw_status(output, poses, fall_states, fall_detected)

        # Draw fall alert overlay
        if fall_detected:
            self._draw_fall_alert(output)

        return output

    def _draw_bbox(self, frame: np.ndarray, pose, color: tuple, state):
        """Draw bounding box with label."""
        from .fall_detector import ActivityState

        x1, y1, x2, y2 = map(int, pose.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label
        label_parts = [f"ID:{pose.person_id}"]

        if state:
            label_parts.append(state.activity.value)
            if state.is_fallen:
                label_parts.append(f"FALL:{state.fall_confidence:.0%}")

        label = " | ".join(label_parts)

        # Background for label
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
        )
        cv2.rectangle(
            frame,
            (x1, y1 - text_h - 10),
            (x1 + text_w + 10, y1),
            self.COLORS['text_bg'],
            -1
        )
        cv2.putText(
            frame,
            label,
            (x1 + 5, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            color,
            1
        )

        # Draw detailed indicators if available (Real-time Evaluation)
        if state and state.last_indicators:
            ind_y = y1 + 25
            indicators = state.last_indicators
            
            # Helper to draw metric line
            def draw_metric(name, value, threshold=None, comp='<'):
                nonlocal ind_y
                
                # Determine color based on threshold violation
                text_color = (200, 200, 200) # Default gray
                if threshold is not None:
                    is_bad = (value < threshold) if comp == '<' else (value > threshold)
                    if is_bad:
                        text_color = self.COLORS['warning']
                
                text = f"{name}: {value:.2f}"
                cv2.putText(
                    frame, text, (x1 + 5, ind_y),
                    cv2.FONT_HERSHEY_SIMPLEX, self.font_scale * 0.8,
                    text_color, 1
                )
                ind_y += 20

            # Draw key metrics
            draw_metric("Conf", state.fall_confidence, 0.5, '>')
            draw_metric("Angle", indicators.get('body_orientation', 0), 45, '>')
            draw_metric("Ratio", indicators.get('aspect_ratio', 0), 0.9, '<')
            draw_metric("Hip", indicators.get('hip_height_ratio', 1.0), 0.6, '<')
            
            if indicators.get('vertical_velocity', 0) > 5:
                draw_metric("Vel", indicators['vertical_velocity'], 12, '>')

    def _draw_skeleton(self, frame: np.ndarray, pose, color: tuple):
        """Draw skeleton connections."""
        from .pose_detector import SKELETON_CONNECTIONS

        for connection in SKELETON_CONNECTIONS:
            idx1, idx2 = connection
            kp1 = pose.get_keypoint(idx1, 0.3)
            kp2 = pose.get_keypoint(idx2, 0.3)

            if kp1 and kp2:
                pt1 = (int(kp1[0]), int(kp1[1]))
                pt2 = (int(kp2[0]), int(kp2[1]))
                cv2.line(frame, pt1, pt2, color, 2)

    def _draw_keypoints(self, frame: np.ndarray, pose):
        """Draw keypoint markers."""
        from .pose_detector import KeypointIndex

        for i in range(17):
            kp = pose.get_keypoint(i, 0.3)
            if kp:
                center = (int(kp[0]), int(kp[1]))

                # Color by body part
                if i <= 4:  # Face
                    color = self.KEYPOINT_COLORS['face']
                    radius = 3
                elif i in [5, 6, 7, 8, 9, 10]:  # Arms
                    color = self.KEYPOINT_COLORS['arm']
                    radius = 4
                elif i in [11, 12]:  # Hips
                    color = self.KEYPOINT_COLORS['torso']
                    radius = 5
                else:  # Legs
                    color = self.KEYPOINT_COLORS['leg']
                    radius = 4

                cv2.circle(frame, center, radius, color, -1)
                cv2.circle(frame, center, radius + 1, (0, 0, 0), 1)

    def _draw_fps(self, frame: np.ndarray, fps: float):
        """Draw FPS counter."""
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            self.COLORS['info'],
            2
        )

    def _draw_status(self, frame: np.ndarray, poses: list, fall_states: dict, fall_detected: bool):
        """Draw detection status with detailed activity."""
        h, w = frame.shape[:2]

        # Status bar background
        cv2.rectangle(frame, (0, h - 40), (w, h), (30, 30, 30), -1)

        # 1. Person count
        status_text = f"Persons: {len(poses)}"
        cv2.putText(
            frame,
            status_text,
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            self.COLORS['info'],
            1
        )

        # 2. Most critical status
        # Find the most critical state among all persons
        # Priority: FALLEN > FALLING > LYING > SITTING > BENDING > STANDING
        current_status = "NO PERSON"
        status_color = self.COLORS['text_bg']
        
        if poses:
            # Default
            current_status = "MONITORING"
            status_color = self.COLORS['normal']
            
            # Check states
            for pose in poses:
                state = fall_states.get(pose.person_id)
                if not state:
                    continue
                    
                activity = state.activity.value.upper()
                
                if state.is_fallen:
                    current_status = f"FALL DETECTED ({activity})"
                    status_color = self.COLORS['danger']
                    break # Highest priority
                
                elif activity in ["FALLING", "LYING"]:
                    current_status = f"WARNING: {activity}"
                    status_color = self.COLORS['warning']
                
                elif activity == "SITTING" and current_status not in ["FALL DETECTED", "WARNING"]:
                    current_status = "STATUS: SITTING"
                    status_color = (255, 165, 0) # Orange
                    
                elif activity == "STANDING" and "STATUS" not in current_status and "WARNING" not in current_status:
                    current_status = "STATUS: STANDING"
                    status_color = self.COLORS['normal']

        # Draw status indicator
        (text_w, text_h), _ = cv2.getTextSize(
            current_status, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 2
        )
        
        # Right aligned
        x_pos = w - text_w - 20
        cv2.putText(
            frame,
            current_status,
            (x_pos, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            status_color,
            2
        )

    def _draw_fall_alert(self, frame: np.ndarray):
        """Draw fall alert overlay."""
        h, w = frame.shape[:2]

        # Red border
        cv2.rectangle(frame, (0, 0), (w, h), self.COLORS['danger'], 8)

        # Alert banner
        banner_h = 60
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h//2 - banner_h//2), (w, h//2 + banner_h//2), self.COLORS['danger'], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Alert text
        alert_text = "! FALL DETECTED !"
        (text_w, text_h), _ = cv2.getTextSize(
            alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3
        )
        cv2.putText(
            frame,
            alert_text,
            ((w - text_w) // 2, h // 2 + text_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (255, 255, 255),
            3
        )

