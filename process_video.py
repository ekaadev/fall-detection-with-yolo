#!/usr/bin/env python3
"""
Video Fall Detection Processor
===============================

Process video files for fall detection with optional output saving.

Usage:
    python process_video.py input.mp4
    python process_video.py input.mp4 --output result.mp4
    python process_video.py input.mp4 --save-events
"""

import sys
import time
import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict

import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config
from src.logger import setup_logging
from src.pose_detector import PoseDetector
from src.fall_detector import FallDetector, FallEvent
from src.video_processor import FrameVisualizer


class VideoFallProcessor:
    """Process video files for fall detection."""

    def __init__(
        self,
        input_path: str,
        output_path: str = None,
        config_path: str = "config/config.yaml",
        save_events: bool = False,
        save_frames: bool = False,
        show_preview: bool = True
    ):
        """
        Initialize video processor.

        Args:
            input_path: Path to input video file.
            output_path: Path to save output video (optional).
            config_path: Path to configuration file.
            save_events: Save fall events to JSON file.
            save_frames: Save frames where falls are detected.
            show_preview: Show video preview window.
        """
        self.input_path = Path(input_path)
        self.output_path = Path(output_path) if output_path else None
        self.save_events = save_events
        self.save_frames = save_frames
        self.show_preview = show_preview

        if not self.input_path.exists():
            raise FileNotFoundError(f"Video file not found: {input_path}")

        # Load config
        self.config = load_config(config_path)

        # Initialize components
        self.pose_detector = None
        self.fall_detector = None
        self.visualizer = None
        self.video_writer = None

        # Statistics
        self.stats = {
            'total_frames': 0,
            'processed_frames': 0,
            'fall_events': [],
            'processing_time': 0,
            'start_time': None,
            'end_time': None
        }

    def initialize(self):
        """Initialize processing components."""
        print("\n" + "="*60)
        print("Video Fall Detection Processor")
        print("="*60)
        print(f"\nInput: {self.input_path}")
        if self.output_path:
            print(f"Output: {self.output_path}")
        print()

        # Initialize pose detector
        print("Loading YOLOv11-Pose model...")
        self.pose_detector = PoseDetector(
            model_variant=self.config.model.variant,
            confidence=self.config.model.confidence,
            device=self.config.model.device
        )

        # Open video
        cap = cv2.VideoCapture(str(self.input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {self.input_path}")

        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        print(f"\nVideo Properties:")
        print(f"  Resolution: {frame_width}x{frame_height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Total Frames: {total_frames}")
        print(f"  Duration: {duration:.2f} seconds")

        self.stats['total_frames'] = total_frames

        # Initialize fall detector
        self.fall_detector = FallDetector(
            keypoint_confidence=self.config.fall_detection.keypoint_confidence,
            aspect_ratio_threshold=self.config.fall_detection.aspect_ratio_threshold,
            hip_height_threshold=self.config.fall_detection.hip_height_threshold,
            shoulder_angle_threshold=self.config.fall_detection.shoulder_angle_threshold,
            velocity_threshold=self.config.fall_detection.velocity_threshold,
            confirmation_frames=self.config.fall_detection.confirmation_frames,
            alert_cooldown=self.config.fall_detection.alert_cooldown,
            frame_height=frame_height
        )

        # Initialize visualizer
        self.visualizer = FrameVisualizer(
            draw_keypoints=True,
            draw_bbox=True,
            draw_skeleton=True,
            show_fps=True,
            show_status=True
        )

        # Setup output video writer if needed
        if self.output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                str(self.output_path),
                fourcc,
                fps,
                (frame_width, frame_height)
            )
            print(f"\nOutput video will be saved to: {self.output_path}")

        # Create output directories
        if self.save_frames:
            self.frames_dir = Path("output/frames")
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            print(f"Fall frames will be saved to: {self.frames_dir}")

        cap.release()

        print("\nInitialization complete!")
        print("="*60)

    def process(self):
        """Process the video file."""
        self.stats['start_time'] = time.time()

        cap = cv2.VideoCapture(str(self.input_path))
        frame_count = 0
        fps_counter = 0
        fps_start = time.time()
        current_fps = 0

        print("\nProcessing video...")
        print("Press 'q' to stop, 'p' to pause/resume\n")

        paused = False

        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_count += 1
                    timestamp = frame_count / cap.get(cv2.CAP_PROP_FPS)

                    # Detect poses
                    start_detect = time.time()
                    poses = self.pose_detector.detect(frame)
                    detect_time = time.time() - start_detect

                    # Process for falls
                    fall_events = self.fall_detector.process(poses, timestamp)

                    # Handle fall events
                    for event in fall_events:
                        self._handle_fall_event(event, frame, frame_count, timestamp)

                    # Get current states
                    states = self.fall_detector.get_all_states()
                    any_fallen = any(s.is_fallen for s in states.values())

                    # Draw visualization
                    output = self.visualizer.draw(
                        frame, poses, states,
                        fps=current_fps,
                        fall_detected=any_fallen
                    )

                    # Add processing info
                    progress = frame_count / self.stats['total_frames'] * 100
                    info_text = f"Processing: {progress:.1f}% | Detection: {detect_time*1000:.1f}ms"
                    cv2.putText(output, info_text, (10, output.shape[0] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    # Save to output video
                    if self.video_writer:
                        self.video_writer.write(output)

                    # Show preview
                    if self.show_preview:
                        cv2.imshow("Processing Video", output)

                    self.stats['processed_frames'] = frame_count

                    # Print progress
                    if frame_count % 30 == 0:
                        print(f"Progress: {progress:.1f}% | Frame {frame_count}/{self.stats['total_frames']} | "
                              f"Falls: {len(self.stats['fall_events'])} | FPS: {current_fps:.1f}")

                    # FPS calculation
                    fps_counter += 1
                    if time.time() - fps_start >= 1.0:
                        current_fps = fps_counter
                        fps_counter = 0
                        fps_start = time.time()

                # Handle keyboard input
                if self.show_preview:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\nStopping processing...")
                        break
                    elif key == ord('p'):
                        paused = not paused
                        print(f"\n{'Paused' if paused else 'Resumed'}")

        finally:
            cap.release()
            if self.video_writer:
                self.video_writer.release()
            if self.show_preview:
                cv2.destroyAllWindows()

            self.stats['end_time'] = time.time()
            self.stats['processing_time'] = self.stats['end_time'] - self.stats['start_time']

            self._print_summary()

            if self.save_events:
                self._save_events_json()

    def _handle_fall_event(self, event: FallEvent, frame: np.ndarray, frame_num: int, timestamp: float):
        """Handle detected fall event."""
        event_info = {
            'frame': frame_num,
            'timestamp': timestamp,
            'person_id': event.person_id,
            'confidence': float(event.confidence),
            'position': {
                'x': float(event.position[0]),
                'y': float(event.position[1])
            }
        }

        self.stats['fall_events'].append(event_info)

        print(f"\n⚠️  FALL DETECTED!")
        print(f"   Frame: {frame_num} ({timestamp:.2f}s)")
        print(f"   Person: {event.person_id}")
        print(f"   Confidence: {event.confidence:.1%}")

        # Save frame if requested
        if self.save_frames:
            filename = self.frames_dir / f"fall_frame_{frame_num}_{event.person_id}.jpg"
            # Draw visualization
            states = self.fall_detector.get_all_states()
            output = self.visualizer.draw(
                frame.copy(),
                [p for p in self.fall_detector.person_states.values()],
                states,
                fall_detected=True
            )
            cv2.imwrite(str(filename), output)
            print(f"   Saved frame: {filename}")

    def _print_summary(self):
        """Print processing summary."""
        print("\n" + "="*60)
        print("Processing Summary")
        print("="*60)
        print(f"\nVideo: {self.input_path.name}")
        print(f"Frames Processed: {self.stats['processed_frames']}/{self.stats['total_frames']}")
        print(f"Processing Time: {self.stats['processing_time']:.2f} seconds")
        print(f"Average FPS: {self.stats['processed_frames']/self.stats['processing_time']:.2f}")
        print(f"\nFalls Detected: {len(self.stats['fall_events'])}")

        if self.stats['fall_events']:
            print("\nFall Events:")
            for i, event in enumerate(self.stats['fall_events'], 1):
                print(f"  {i}. Frame {event['frame']} ({event['timestamp']:.2f}s) - "
                      f"Person {event['person_id']} - Confidence: {event['confidence']:.1%}")

        if self.output_path and self.output_path.exists():
            print(f"\nOutput video saved: {self.output_path}")

        print("="*60)

    def _save_events_json(self):
        """Save fall events to JSON file."""
        output_json = self.input_path.with_suffix('.json')

        report = {
            'video_file': str(self.input_path),
            'processed_date': datetime.now().isoformat(),
            'statistics': {
                'total_frames': self.stats['total_frames'],
                'processed_frames': self.stats['processed_frames'],
                'processing_time': self.stats['processing_time'],
                'average_fps': self.stats['processed_frames']/self.stats['processing_time']
            },
            'fall_events': self.stats['fall_events'],
            'configuration': {
                'model': self.config.model.variant,
                'confirmation_frames': self.config.fall_detection.confirmation_frames,
                'aspect_ratio_threshold': self.config.fall_detection.aspect_ratio_threshold,
                'hip_height_threshold': self.config.fall_detection.hip_height_threshold
            }
        }

        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"\nEvents saved to: {output_json}")


def main():
    parser = argparse.ArgumentParser(
        description="Process video file for fall detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python process_video.py input.mp4
  python process_video.py input.mp4 --output result.mp4
  python process_video.py input.mp4 --save-events --save-frames
  python process_video.py input.mp4 --no-preview --output result.mp4
        """
    )

    parser.add_argument(
        'input',
        type=str,
        help='Path to input video file'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Path to save output video (optional)'
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )

    parser.add_argument(
        '--save-events',
        action='store_true',
        help='Save fall events to JSON file'
    )

    parser.add_argument(
        '--save-frames',
        action='store_true',
        help='Save frames where falls are detected'
    )

    parser.add_argument(
        '--no-preview',
        action='store_true',
        help='Disable video preview window (faster processing)'
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(level="INFO")

    try:
        processor = VideoFallProcessor(
            input_path=args.input,
            output_path=args.output,
            config_path=args.config,
            save_events=args.save_events,
            save_frames=args.save_frames,
            show_preview=not args.no_preview
        )

        processor.initialize()
        processor.process()

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

