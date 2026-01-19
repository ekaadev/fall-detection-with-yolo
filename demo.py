#!/usr/bin/env python3
"""
Demo Script for Fall Detection System
======================================

This script runs a demo of the fall detection system.
It can use a webcam, video file, or generate synthetic test data.

Usage:
    python demo.py              # Use webcam
    python demo.py --synthetic  # Use synthetic falling animation
    python demo.py --video path/to/video.mp4
"""

import sys
import time
import argparse
import numpy as np
import cv2
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config
from src.logger import setup_logging
from src.pose_detector import PoseDetector, PersonPose, KeypointIndex
from src.fall_detector import FallDetector, ActivityState
from src.video_processor import FrameVisualizer
from src.telegram_alert import TelegramAlertSystem


def create_synthetic_keypoints(
    frame_num: int,
    total_frames: int,
    frame_width: int,
    frame_height: int,
    fall_start: int,
    fall_duration: int
) -> np.ndarray:
    """
    Create synthetic keypoints that simulate a person falling.

    Args:
        frame_num: Current frame number.
        total_frames: Total frames in animation.
        frame_width: Frame width.
        frame_height: Frame height.
        fall_start: Frame when fall starts.
        fall_duration: Number of frames for fall.

    Returns:
        Array of 17 keypoints (x, y, confidence).
    """
    # Center of frame
    cx = frame_width // 2
    cy = frame_height // 2

    # Standing person dimensions
    head_y = 100
    shoulder_y = 150
    hip_y = 280
    knee_y = 380
    ankle_y = 450
    shoulder_width = 80
    hip_width = 60

    # Calculate fall progress
    if frame_num < fall_start:
        progress = 0.0  # Standing
    elif frame_num < fall_start + fall_duration:
        progress = (frame_num - fall_start) / fall_duration  # Falling
    else:
        progress = 1.0  # Fallen

    # Apply fall transformation
    # Rotate body and move towards ground
    angle = progress * np.pi / 2  # 0 to 90 degrees

    def rotate_point(x, y, pivot_x, pivot_y, angle):
        """Rotate point around pivot."""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        x_new = pivot_x + (x - pivot_x) * cos_a - (y - pivot_y) * sin_a
        y_new = pivot_y + (x - pivot_x) * sin_a + (y - pivot_y) * cos_a
        return x_new, y_new

    # Pivot at hip level
    pivot_y = hip_y

    # Create base keypoints (standing position)
    base_keypoints = [
        (cx, head_y),                    # 0: nose
        (cx - 15, head_y - 10),          # 1: left eye
        (cx + 15, head_y - 10),          # 2: right eye
        (cx - 25, head_y),               # 3: left ear
        (cx + 25, head_y),               # 4: right ear
        (cx - shoulder_width//2, shoulder_y),  # 5: left shoulder
        (cx + shoulder_width//2, shoulder_y),  # 6: right shoulder
        (cx - shoulder_width//2 - 20, shoulder_y + 80),  # 7: left elbow
        (cx + shoulder_width//2 + 20, shoulder_y + 80),  # 8: right elbow
        (cx - shoulder_width//2 - 30, shoulder_y + 150), # 9: left wrist
        (cx + shoulder_width//2 + 30, shoulder_y + 150), # 10: right wrist
        (cx - hip_width//2, hip_y),      # 11: left hip
        (cx + hip_width//2, hip_y),      # 12: right hip
        (cx - hip_width//2, knee_y),     # 13: left knee
        (cx + hip_width//2, knee_y),     # 14: right knee
        (cx - hip_width//2, ankle_y),    # 15: left ankle
        (cx + hip_width//2, ankle_y),    # 16: right ankle
    ]

    # Apply rotation for falling
    keypoints = []
    for i, (x, y) in enumerate(base_keypoints):
        rx, ry = rotate_point(x, y, cx, pivot_y, angle)
        # Also move down as falling
        ry += progress * 150
        keypoints.append([rx, ry, 0.95])

    return np.array(keypoints, dtype=np.float32)


def create_synthetic_bbox(keypoints: np.ndarray) -> np.ndarray:
    """Create bounding box from keypoints."""
    valid = keypoints[keypoints[:, 2] > 0.5]
    if len(valid) == 0:
        return np.array([0, 0, 100, 100])

    x_min = np.min(valid[:, 0]) - 20
    x_max = np.max(valid[:, 0]) + 20
    y_min = np.min(valid[:, 1]) - 20
    y_max = np.max(valid[:, 1]) + 20

    return np.array([x_min, y_min, x_max, y_max])


def run_synthetic_demo():
    """Run demo with synthetic falling animation."""
    print("\n" + "="*60)
    print("Fall Detection System - Synthetic Demo")
    print("="*60)
    print("\nThis demo simulates a person falling using synthetic keypoints.")
    print("Watch how the system detects the fall state.\n")
    print("Press 'q' to quit, 'r' to restart animation\n")

    # Parameters
    frame_width = 640
    frame_height = 480
    total_frames = 300
    fall_start = 100
    fall_duration = 30

    # Initialize components
    fall_detector = FallDetector(
        keypoint_confidence=0.3,
        aspect_ratio_threshold=1.0,
        hip_height_threshold=0.5,
        shoulder_angle_threshold=60,
        velocity_threshold=15,
        confirmation_frames=8,
        alert_cooldown=30,
        frame_height=frame_height
    )

    visualizer = FrameVisualizer(
        draw_keypoints=True,
        draw_bbox=True,
        draw_skeleton=True,
        show_fps=True,
        show_status=True
    )

    frame_num = 0
    fps_counter = 0
    fps_start = time.time()
    current_fps = 0

    while True:
        # Create synthetic frame
        frame = np.full((frame_height, frame_width, 3), (40, 40, 40), dtype=np.uint8)

        # Add instructions
        cv2.putText(frame, "SYNTHETIC DEMO", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        phase = "Standing" if frame_num < fall_start else \
                "Falling" if frame_num < fall_start + fall_duration else \
                "Fallen"
        cv2.putText(frame, f"Phase: {phase}", (10, 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Frame: {frame_num}/{total_frames}", (frame_width - 150, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        # Generate synthetic keypoints
        keypoints = create_synthetic_keypoints(
            frame_num, total_frames, frame_width, frame_height,
            fall_start, fall_duration
        )

        # Create PersonPose object
        bbox = create_synthetic_bbox(keypoints)
        pose = PersonPose(
            person_id=1,
            keypoints=keypoints,
            bbox=bbox,
            confidence=0.95
        )

        # Process with fall detector
        fall_events = fall_detector.process([pose], time.time())

        # Check if fallen
        states = fall_detector.get_all_states()
        any_fallen = any(s.is_fallen for s in states.values())

        # Draw visualization
        output = visualizer.draw(
            frame, [pose], states,
            fps=current_fps,
            fall_detected=any_fallen
        )

        # Show frame
        cv2.imshow("Fall Detection Demo", output)

        # Handle input
        key = cv2.waitKey(33) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            frame_num = 0
            fall_detector.reset()
            print("Animation restarted")

        # Update counters
        frame_num = (frame_num + 1) % total_frames
        fps_counter += 1

        if time.time() - fps_start >= 1.0:
            current_fps = fps_counter
            fps_counter = 0
            fps_start = time.time()

    cv2.destroyAllWindows()
    print("\nDemo ended.")


def run_video_demo(video_path: str = None):
    """Run demo with video file or webcam input."""
    is_webcam = video_path is None or video_path == "0" or video_path.isdigit()
    source = int(video_path) if is_webcam and video_path and video_path.isdigit() else (0 if is_webcam else video_path)

    print("\n" + "="*60)
    if is_webcam:
        print("Fall Detection System - Webcam Demo")
    else:
        print("Fall Detection System - Video Demo")
        print(f"Video: {video_path}")
    print("="*60)
    print("\nInitializing... This may take a moment.\n")

    # Load config
    config = load_config("config/config.yaml")
    setup_logging(level="INFO")

    # Initialize pose detector
    print("Loading YOLOv11-Pose model...")
    pose_detector = PoseDetector(
        model_variant=config.model.variant,
        confidence=config.model.confidence,
        device=config.model.device
    )

    # Initialize fall detector
    fall_detector = FallDetector(
        keypoint_confidence=config.fall_detection.keypoint_confidence,
        confirmation_frames=config.fall_detection.confirmation_frames,
        frame_height=config.video.height or 480
    )

    # Initialize visualizer
    visualizer = FrameVisualizer()

    # Initialize Telegram alerts
    telegram = None
    if config.telegram.enabled:
        print("Initializing Telegram alert system...")
        telegram = TelegramAlertSystem(
            bot_token=config.telegram.bot_token,
            chat_id=config.telegram.chat_id,
            enabled=config.telegram.enabled,
            send_skeleton_image=config.telegram.send_skeleton_image,
            send_raw_image=config.telegram.send_raw_image,
            message_template=config.telegram.message_template,
            location=config.telegram.location
        )
        if telegram.enabled:
            print("Telegram alerts enabled")
        else:
            print("Telegram alerts disabled (check config)")

    # Open video source
    if is_webcam:
        print(f"Opening webcam {source}...")
    else:
        print(f"Opening video file: {video_path}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open {'webcam' if is_webcam else 'video file'}")
        return

    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0

    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        frame_width = 640
        frame_height = 480

    # Update fall detector with actual frame height
    fall_detector.update_frame_height(frame_height)

    print(f"\nVideo opened successfully!")
    print(f"Resolution: {frame_width}x{frame_height}")
    print(f"FPS: {video_fps:.1f}")
    if not is_webcam:
        print(f"Total frames: {total_frames}")
        print(f"Duration: {total_frames/video_fps:.1f} seconds")
    print("\nControls:")
    print("  'q' - Quit")
    print("  'r' - Reset detector")
    print("  'p' - Pause/Resume (video only)")
    print("  's' - Save current frame\n")

    fps_counter = 0
    fps_start = time.time()
    current_fps = 0
    frame_counter = 0
    paused = False
    fall_count = 0

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    if is_webcam:
                        print("Error reading frame")
                        break
                    else:
                        print("\nEnd of video reached")
                        break

                frame_counter += 1

                # Detect poses
                poses = pose_detector.detect(frame)

                # Process for falls
                fall_events = fall_detector.process(poses, time.time())

                # Count falls
                if fall_events:
                    fall_count += len(fall_events)
                    for event in fall_events:
                        print(f"\n⚠️  FALL DETECTED! Person {event.person_id} - Confidence: {event.confidence:.1%}")
                        
                        # Send Telegram alert
                        if telegram and telegram.enabled:
                            try:
                                success = telegram.send_alert_sync(event, frame)
                                if success:
                                    print("  ✅ Telegram alert sent")
                                else:
                                    print("  ❌ Failed to send Telegram alert")
                            except Exception as e:
                                print(f"  ❌ Error sending alert: {e}")

                # Get states
                states = fall_detector.get_all_states()
                any_fallen = any(s.is_fallen for s in states.values())

                # Draw
                output = visualizer.draw(
                    frame, poses, states,
                    fps=current_fps,
                    fall_detected=any_fallen
                )

                # Add progress bar for video
                if not is_webcam:
                    progress = frame_counter / total_frames if total_frames > 0 else 0
                    bar_width = frame_width - 20
                    bar_height = 10
                    cv2.rectangle(output, (10, frame_height - 60), (10 + bar_width, frame_height - 50), (50, 50, 50), -1)
                    cv2.rectangle(output, (10, frame_height - 60), (10 + int(bar_width * progress), frame_height - 50), (0, 255, 0), -1)

                    # Frame info
                    info_text = f"Frame: {frame_counter}/{total_frames} ({progress*100:.1f}%)"
                    cv2.putText(output, info_text, (10, frame_height - 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            else:
                # Show paused message
                overlay = output.copy()
                cv2.rectangle(overlay, (0, 0), (frame_width, frame_height), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.5, output, 0.5, 0, output)
                cv2.putText(output, "PAUSED", (frame_width//2 - 100, frame_height//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)

            cv2.imshow("Fall Detection", output)

            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                fall_detector.reset()
                fall_count = 0
                print("\nDetector reset")
            elif key == ord('p') and not is_webcam:
                paused = not paused
                print(f"\n{'Paused' if paused else 'Resumed'}")
            elif key == ord('s'):
                filename = f"frame_{frame_counter}_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, output)
                print(f"\nFrame saved: {filename}")

            # FPS calculation
            if not paused:
                fps_counter += 1
                if time.time() - fps_start >= 1.0:
                    current_fps = fps_counter
                    fps_counter = 0
                    fps_start = time.time()

    finally:
        cap.release()
        cv2.destroyAllWindows()

        print("\n" + "="*60)
        print("Demo Summary:")
        print(f"  Frames processed: {frame_counter}")
        print(f"  Falls detected: {fall_count}")
        print("="*60)
        print("\nDemo ended.")


def main():
    parser = argparse.ArgumentParser(
        description="Fall Detection Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python demo.py                      # Use webcam
  python demo.py --video video.mp4    # Use video file
  python demo.py --video 0            # Use webcam 0
  python demo.py --synthetic          # Synthetic animation
        """
    )
    parser.add_argument("--synthetic", action="store_true",
                       help="Use synthetic falling animation")
    parser.add_argument("--video", type=str, default=None,
                       help="Path to video file or webcam index (default: webcam 0)")
    args = parser.parse_args()

    if args.synthetic:
        run_synthetic_demo()
    else:
        run_video_demo(args.video)


if __name__ == "__main__":
    main()

