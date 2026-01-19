"""
Fall Detection Algorithm
========================

Advanced fall detection using keypoint analysis with multiple criteria
to minimize false positives and false negatives.
"""

import logging
import time
import math
import numpy as np
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field
from collections import deque
from enum import Enum

from .pose_detector import PersonPose, KeypointIndex

logger = logging.getLogger(__name__)


class ActivityState(Enum):
    """Possible activity states for a person."""
    UNKNOWN = "unknown"
    STANDING = "standing"
    WALKING = "walking"
    SITTING = "sitting"
    LYING = "lying"
    BENDING = "bending"
    FALLING = "falling"
    FALLEN = "fallen"


@dataclass
class PersonState:
    """Tracks the state of a detected person across frames."""
    person_id: int

    # Current state
    activity: ActivityState = ActivityState.UNKNOWN

    # Position history (for velocity calculation)
    position_history: deque = field(default_factory=lambda: deque(maxlen=30))

    # Keypoint history for temporal analysis
    keypoint_history: deque = field(default_factory=lambda: deque(maxlen=30))

    # Reference measurements (when standing)
    reference_height: float = 0.0
    reference_hip_height: float = 0.0
    reference_shoulder_width: float = 0.0

    # Fall detection counters
    fall_frame_count: int = 0
    stable_frame_count: int = 0

    # Timestamps
    last_update_time: float = 0.0
    fall_detected_time: float = 0.0
    last_alert_time: float = 0.0

    # Fall confidence
    fall_confidence: float = 0.0

    # Is currently in fall state
    is_fallen: bool = False

    # Last calculated indicators (for visualization)
    last_indicators: Dict[str, float] = field(default_factory=dict)


@dataclass
class FallEvent:
    """Represents a detected fall event."""
    person_id: int
    timestamp: float
    confidence: float
    position: Tuple[float, float]
    keypoints: np.ndarray
    previous_activity: ActivityState


class FallDetector:
    """
    Advanced fall detection algorithm using multiple criteria.

    Detection criteria:
    1. Body aspect ratio (height/width ratio drops significantly)
    2. Hip height relative to normal standing height
    3. Shoulder angle relative to vertical
    4. Sudden velocity changes (rapid downward movement)
    5. Ground proximity (keypoints near floor level)
    6. Temporal consistency (fall confirmed over multiple frames)
    """

    def __init__(
        self,
        keypoint_confidence: float = 0.3,
        aspect_ratio_threshold: float = 0.9,  # Slightly relaxed for webcam
        hip_height_threshold: float = 0.6,    # Stricter: hips must drop significantly
        shoulder_angle_threshold: float = 45, # Stricter: 45 degrees is already quite tilted
        velocity_threshold: float = 12,       # More sensitive to slower falls
        confirmation_frames: int = 5,         # Faster detection
        alert_cooldown: float = 10,
        ground_contact_detection: bool = False, # Disable by default for webcam as floor is undefined
        floor_level_percent: float = 90,
        frame_height: int = 480
    ):
        """
        Initialize fall detector.

        Args:
            keypoint_confidence: Minimum confidence for keypoints.
            aspect_ratio_threshold: Below this ratio suggests horizontal position.
            hip_height_threshold: Hip height ratio relative to standing height.
            shoulder_angle_threshold: Max shoulder angle from vertical (degrees).
            velocity_threshold: Pixels/frame for sudden movement detection.
            confirmation_frames: Frames needed to confirm fall.
            alert_cooldown: Seconds between alerts for same person.
            ground_contact_detection: Enable floor proximity detection.
            floor_level_percent: Floor level as percentage from top of frame.
            frame_height: Height of video frame in pixels.
        """
        self.keypoint_confidence = keypoint_confidence
        self.aspect_ratio_threshold = aspect_ratio_threshold
        self.hip_height_threshold = hip_height_threshold
        self.shoulder_angle_threshold = shoulder_angle_threshold
        self.velocity_threshold = velocity_threshold
        self.confirmation_frames = confirmation_frames
        self.alert_cooldown = alert_cooldown
        self.ground_contact_detection = ground_contact_detection
        self.floor_level_percent = floor_level_percent
        self.frame_height = frame_height

        # Track person states
        self.person_states: Dict[int, PersonState] = {}

        # Recent fall events
        self.fall_events: List[FallEvent] = []

        logger.info("FallDetector initialized with parameters:")
        logger.info(f"  - Aspect ratio threshold: {aspect_ratio_threshold}")
        logger.info(f"  - Hip height threshold: {hip_height_threshold}")
        logger.info(f"  - Shoulder angle threshold: {shoulder_angle_threshold}°")
        logger.info(f"  - Confirmation frames: {confirmation_frames}")

    def update_frame_height(self, height: int):
        """Update frame height for floor level calculation."""
        self.frame_height = height

    def process(self, poses: List[PersonPose], frame_time: float = None) -> List[FallEvent]:
        """
        Process detected poses and check for falls.

        Args:
            poses: List of detected PersonPose objects.
            frame_time: Current frame timestamp (uses time.time() if None).

        Returns:
            List of newly detected FallEvent objects.
        """
        if frame_time is None:
            frame_time = time.time()

        new_fall_events = []

        for pose in poses:
            # Get or create person state
            state = self._get_or_create_state(pose, frame_time)

            # Update position history
            center = pose.center
            state.position_history.append((center[0], center[1], frame_time))
            state.keypoint_history.append(pose.keypoints.copy())

            # Calculate fall indicators
            indicators = self._calculate_fall_indicators(pose, state)

            # Determine if falling
            is_falling = self._evaluate_fall_status(indicators, pose, state)

            # Update state based on detection
            if is_falling:
                state.fall_frame_count += 1
                state.stable_frame_count = 0

                # Calculate confidence based on indicators
                state.fall_confidence = self._calculate_fall_confidence(indicators)

                # Check if fall is confirmed
                if state.fall_frame_count >= self.confirmation_frames:
                    if not state.is_fallen:
                        # New fall detected
                        state.is_fallen = True
                        state.fall_detected_time = frame_time
                        state.activity = ActivityState.FALLEN

                        # Check cooldown before creating event
                        if frame_time - state.last_alert_time >= self.alert_cooldown:
                            fall_event = FallEvent(
                                person_id=pose.person_id,
                                timestamp=frame_time,
                                confidence=state.fall_confidence,
                                position=center,
                                keypoints=pose.keypoints.copy(),
                                previous_activity=state.activity
                            )
                            new_fall_events.append(fall_event)
                            self.fall_events.append(fall_event)
                            state.last_alert_time = frame_time

                            logger.warning(f"FALL DETECTED - Person {pose.person_id}, "
                                         f"Confidence: {state.fall_confidence:.1%}")
            else:
                state.stable_frame_count += 1
                state.fall_frame_count = max(0, state.fall_frame_count - 2)  # Gradual decrease

                # Reset fall state if stable for enough frames
                if state.stable_frame_count >= self.confirmation_frames * 2:
                    if state.is_fallen:
                        logger.info(f"Person {pose.person_id} recovered from fall state")
                    state.is_fallen = False
                    state.fall_confidence = 0.0

                # Update activity state
                state.activity = self._classify_activity(pose, indicators)

                state.activity = self._classify_activity(pose, indicators)

            # Store indicators for visualization
            state.last_indicators = indicators
            state.last_update_time = frame_time

        # Clean up old states (persons no longer visible)
        self._cleanup_old_states(frame_time)

        return new_fall_events

    def _get_or_create_state(self, pose: PersonPose, frame_time: float) -> PersonState:
        """Get existing state or create new one for a person."""
        # Simple ID matching based on position proximity
        # In production, use a proper tracking algorithm

        best_match_id = None
        min_distance = float('inf')

        for state_id, state in self.person_states.items():
            if len(state.position_history) > 0:
                last_pos = state.position_history[-1]
                dist = math.sqrt(
                    (pose.center[0] - last_pos[0])**2 +
                    (pose.center[1] - last_pos[1])**2
                )
                if dist < min_distance and dist < 100:  # Max 100px movement
                    min_distance = dist
                    best_match_id = state_id

        if best_match_id is not None:
            return self.person_states[best_match_id]

        # Create new state
        state = PersonState(person_id=pose.person_id)
        state.reference_height = pose.height

        # Calculate reference hip height
        hip_mid = pose.get_midpoint(
            KeypointIndex.LEFT_HIP,
            KeypointIndex.RIGHT_HIP,
            self.keypoint_confidence
        )
        if hip_mid:
            state.reference_hip_height = hip_mid[1]

        # Calculate reference shoulder width
        left_shoulder = pose.get_keypoint(KeypointIndex.LEFT_SHOULDER, self.keypoint_confidence)
        right_shoulder = pose.get_keypoint(KeypointIndex.RIGHT_SHOULDER, self.keypoint_confidence)
        if left_shoulder and right_shoulder:
            state.reference_shoulder_width = abs(left_shoulder[0] - right_shoulder[0])

        self.person_states[pose.person_id] = state
        return state

    def _calculate_fall_indicators(self, pose: PersonPose, state: PersonState) -> Dict[str, float]:
        """Calculate various fall indicators from pose data."""
        indicators = {
            'aspect_ratio': 0.0,
            'hip_height_ratio': 1.0,
            'shoulder_angle': 0.0,
            'vertical_velocity': 0.0,
            'ground_proximity': 0.0,
            'body_orientation': 0.0,
            'head_below_hip': False,
        }

        # 1. Aspect ratio (height/width)
        indicators['aspect_ratio'] = pose.aspect_ratio

        # 2. Hip height ratio
        hip_mid = pose.get_midpoint(
            KeypointIndex.LEFT_HIP,
            KeypointIndex.RIGHT_HIP,
            self.keypoint_confidence
        )
        if hip_mid and state.reference_hip_height > 0:
            # Lower hip = higher y value in image coordinates
            current_hip_from_bottom = self.frame_height - hip_mid[1]
            reference_from_bottom = self.frame_height - state.reference_hip_height
            if reference_from_bottom > 0:
                indicators['hip_height_ratio'] = current_hip_from_bottom / reference_from_bottom

        # 3. Shoulder angle from vertical
        left_shoulder = pose.get_keypoint(KeypointIndex.LEFT_SHOULDER, self.keypoint_confidence)
        right_shoulder = pose.get_keypoint(KeypointIndex.RIGHT_SHOULDER, self.keypoint_confidence)
        if left_shoulder and right_shoulder:
            dx = right_shoulder[0] - left_shoulder[0]
            dy = right_shoulder[1] - left_shoulder[1]
            angle = abs(math.degrees(math.atan2(dy, dx)))
            # 0° = horizontal, 90° = vertical
            # We want angle from horizontal (shoulders should be ~horizontal when standing)
            indicators['shoulder_angle'] = abs(angle)

        # 4. Vertical velocity (from position history)
        if len(state.position_history) >= 2:
            prev = state.position_history[-2]
            curr = state.position_history[-1]
            dt = curr[2] - prev[2]
            if dt > 0:
                # Positive velocity = moving down (y increases downward)
                indicators['vertical_velocity'] = (curr[1] - prev[1]) / dt * 0.033  # Normalize to ~30fps

        # 5. Ground proximity (percentage of keypoints near floor)
        floor_y = self.frame_height * (self.floor_level_percent / 100)
        near_floor_count = 0
        valid_keypoint_count = 0

        for i in range(17):
            kp = pose.get_keypoint(i, self.keypoint_confidence)
            if kp:
                valid_keypoint_count += 1
                if kp[1] >= floor_y:
                    near_floor_count += 1

        if valid_keypoint_count > 0:
            indicators['ground_proximity'] = near_floor_count / valid_keypoint_count

        # 6. Body orientation (torso angle)
        shoulder_mid = pose.get_midpoint(
            KeypointIndex.LEFT_SHOULDER,
            KeypointIndex.RIGHT_SHOULDER,
            self.keypoint_confidence
        )
        if shoulder_mid and hip_mid:
            dx = shoulder_mid[0] - hip_mid[0]
            dy = shoulder_mid[1] - hip_mid[1]
            # Angle from vertical (normally ~0 when standing)
            torso_angle = abs(math.degrees(math.atan2(dx, -dy)))
            indicators['body_orientation'] = torso_angle

        # 7. Head below hip check
        nose = pose.get_keypoint(KeypointIndex.NOSE, self.keypoint_confidence)
        if nose and hip_mid:
            indicators['head_below_hip'] = nose[1] > hip_mid[1]

        return indicators

    def _evaluate_fall_status(
        self,
        indicators: Dict[str, float],
        pose: PersonPose,
        state: PersonState
    ) -> bool:
        """
        Evaluate if current pose indicates a fall.

        Uses multiple criteria with weighted scoring.
        """
        fall_score = 0.0
        max_score = 0.0

        # Criterion 1: Low aspect ratio (body is horizontal)
        if indicators['aspect_ratio'] < self.aspect_ratio_threshold:
            fall_score += 2.0
        elif indicators['aspect_ratio'] < self.aspect_ratio_threshold * 1.5:
            fall_score += 1.0
        max_score += 2.0

        # Criterion 2: Hip height dropped significantly
        if indicators['hip_height_ratio'] < self.hip_height_threshold:
            fall_score += 2.5
        elif indicators['hip_height_ratio'] < self.hip_height_threshold * 1.3:
            fall_score += 1.0
        max_score += 2.5

        # Criterion 3: Body tilted significantly
        if indicators['body_orientation'] > self.shoulder_angle_threshold:
            fall_score += 2.0
        elif indicators['body_orientation'] > self.shoulder_angle_threshold * 0.7:
            fall_score += 1.0
        max_score += 2.0

        # Criterion 4: Rapid downward velocity
        if indicators['vertical_velocity'] > self.velocity_threshold:
            fall_score += 1.5
        max_score += 1.5

        # Criterion 5: High ground proximity
        if self.ground_contact_detection:
            if indicators['ground_proximity'] > 0.5:
                fall_score += 1.5
            elif indicators['ground_proximity'] > 0.3:
                fall_score += 0.75
            max_score += 1.5

        # Criterion 6: Head below hip (strong indicator)
        if indicators['head_below_hip']:
            fall_score += 2.0
        max_score += 2.0

        # Calculate normalized score
        normalized_score = fall_score / max_score if max_score > 0 else 0

        # Threshold for fall detection
        # Require at least 50% of max score for fall indication
        return normalized_score >= 0.50

    def _calculate_fall_confidence(self, indicators: Dict[str, float]) -> float:
        """Calculate confidence score for fall detection."""
        confidence = 0.0

        # Aspect ratio contribution
        if indicators['aspect_ratio'] < self.aspect_ratio_threshold:
            ratio = 1.0 - (indicators['aspect_ratio'] / self.aspect_ratio_threshold)
            confidence += min(0.3, ratio * 0.3)

        # Hip height contribution
        if indicators['hip_height_ratio'] < self.hip_height_threshold:
            ratio = 1.0 - (indicators['hip_height_ratio'] / self.hip_height_threshold)
            confidence += min(0.25, ratio * 0.25)

        # Body orientation contribution
        if indicators['body_orientation'] > self.shoulder_angle_threshold:
            ratio = (indicators['body_orientation'] - self.shoulder_angle_threshold) / 90
            confidence += min(0.2, ratio * 0.2)

        # Ground proximity contribution
        confidence += indicators['ground_proximity'] * 0.15

        # Head below hip contribution
        if indicators['head_below_hip']:
            confidence += 0.1

        return min(1.0, confidence + 0.3)  # Base confidence of 0.3 if falling

    def _classify_activity(self, pose: PersonPose, indicators: Dict[str, float]) -> ActivityState:
        """Classify current activity based on pose indicators."""
        aspect_ratio = indicators['aspect_ratio']
        body_orientation = indicators['body_orientation']
        hip_height_ratio = indicators['hip_height_ratio']

        # Lying detection
        if aspect_ratio < 0.5 and indicators['ground_proximity'] > 0.6:
            return ActivityState.LYING

        # Sitting detection
        # - Hip height dropped (ratio < 0.8)
        # - Upper body still relatively upright (angle < 40)
        # - Aspect ratio not extremely low (still > 0.6)
        if hip_height_ratio < 0.8 and body_orientation < 40 and aspect_ratio > 0.6:
            return ActivityState.SITTING

        # Bending detection
        # - Torso angled (> 40) but not horizontal (< 80)
        # - Hips haven't dropped as much as sitting usually
        if body_orientation >= 40 and body_orientation < 80 and aspect_ratio > 0.6:
            return ActivityState.BENDING

        # Standing/Walking (default upright posture)
        # - Upright torso
        # - Normal aspect ratio
        if aspect_ratio >= 0.8 and body_orientation < 40:
             # Check for walking velocity
            if abs(indicators['vertical_velocity']) > 2 or abs(indicators.get('horizontal_velocity', 0)) > 2:
                return ActivityState.WALKING
            return ActivityState.STANDING

        return ActivityState.UNKNOWN

    def _cleanup_old_states(self, current_time: float, max_age: float = 5.0):
        """Remove states for persons not seen recently."""
        to_remove = []
        for person_id, state in self.person_states.items():
            if current_time - state.last_update_time > max_age:
                to_remove.append(person_id)

        for person_id in to_remove:
            del self.person_states[person_id]
            logger.debug(f"Removed stale state for person {person_id}")

    def get_person_state(self, person_id: int) -> Optional[PersonState]:
        """Get the current state for a specific person."""
        return self.person_states.get(person_id)

    def get_all_states(self) -> Dict[int, PersonState]:
        """Get all current person states."""
        return self.person_states.copy()

    def reset(self):
        """Reset all tracking states."""
        self.person_states.clear()
        self.fall_events.clear()
        logger.info("FallDetector reset")

