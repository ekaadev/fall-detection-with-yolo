#!/usr/bin/env python3
import sys
import time
import argparse
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config
from src.logger import setup_logging
from src.pose_detector import PoseDetector
from src.fall_detector import FallDetector
from src.video_processor import FrameVisualizer


def run_video_demo(video_path: str = None):

    is_webcam = video_path is None or video_path == "0" or video_path.isdigit()
    source = int(video_path) if is_webcam and video_path and video_path.isdigit() else (0 if is_webcam else video_path)

    print("\n================ Fall Detection Realtime Demo ================")

    config = load_config("config/config.yaml")
    setup_logging(level="INFO")

    print("Loading YOLO Pose model...")
    pose_detector = PoseDetector(
        model_variant=config.model.variant,
        confidence=config.model.confidence,
        device=config.model.device
    )

    fall_detector = FallDetector(
        keypoint_confidence=config.fall_detection.keypoint_confidence,
        confirmation_frames=config.fall_detection.confirmation_frames,
        frame_height=config.video.height or 480
    )

    visualizer = FrameVisualizer()

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("❌ Could not open video/webcam")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    fall_detector.update_frame_height(frame_height)

    print(f"Resolution: {frame_width}x{frame_height}")
    print(f"Video FPS: {video_fps:.1f}")

    fps_counter = 0
    fps_start = time.time()
    current_fps = 0

    frame_counter = 0
    fall_count = 0

    latencies = []
    confidences = []

    while True:

        ret, frame = cap.read()
        if not ret:
            print("End of video / webcam error")
            break

        frame_counter += 1

        # ===== Realtime latency measurement =====
        start_time = time.time()

        poses = pose_detector.detect(frame)
        fall_events = fall_detector.process(poses, time.time())

        latency = time.time() - start_time
        latencies.append(latency)

        # ===== Collect confidence =====
        if fall_events:
            fall_count += len(fall_events)
            for event in fall_events:
                confidences.append(event.confidence)

        states = fall_detector.get_all_states()
        any_fallen = any(s.is_fallen for s in states.values())

        output = visualizer.draw(
            frame,
            poses,
            states,
            fps=current_fps,
            fall_detected=any_fallen
        )

        # ===== Realtime evaluation text =====
        avg_latency = np.mean(latencies) if latencies else 0
        avg_conf = np.mean(confidences) if confidences else 0

        cv2.putText(output, f"Frames: {frame_counter}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        cv2.putText(output, f"Falls: {fall_count}",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        cv2.putText(output, f"Latency avg: {avg_latency*1000:.1f} ms",
                    (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        cv2.putText(output, f"Confidence avg: {avg_conf:.2f}",
                    (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        cv2.imshow("Fall Detection Realtime Evaluation", output)

        # ===== Keyboard =====
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        # ===== FPS calculation =====
        fps_counter += 1
        if time.time() - fps_start >= 1.0:
            current_fps = fps_counter
            fps_counter = 0
            fps_start = time.time()

    cap.release()
    cv2.destroyAllWindows()

    # ===== Final Summary =====
    print("\n=========== FINAL EVALUATION ===========")
    print(f"Total frames: {frame_counter}")
    print(f"Falls detected: {fall_count}")
    print(f"Avg FPS: {current_fps}")
    print(f"Avg latency: {np.mean(latencies)*1000:.2f} ms")
    print(f"Avg confidence: {np.mean(confidences) if confidences else 0:.2f}")
    print("=======================================")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None)
    args = parser.parse_args()

    run_video_demo(args.video)


if __name__ == "__main__":
    main()
