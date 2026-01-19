"""
Fall Detection System - Main Application
=========================================

Main application that integrates all components for real-time
fall detection using YOLOv11-Pose.

Usage:
    python main.py [--config CONFIG_PATH] [--source SOURCE]
"""

import os
import sys
import time
import signal
import argparse
import logging
import asyncio
from pathlib import Path
from typing import Optional

import cv2

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config, Config
from src.logger import setup_logging, FallDetectionLogger
from src.pose_detector import PoseDetector
from src.fall_detector import FallDetector
from src.video_processor import VideoCapture, FrameVisualizer
from src.telegram_alert import TelegramAlertSystem

logger = logging.getLogger(__name__)


class FallDetectionSystem:
    """
    Main fall detection system application.

    Integrates pose detection, fall analysis, visualization,
    and alert systems for real-time monitoring.
    """

    def __init__(self, config: Config):
        """
        Initialize fall detection system.

        Args:
            config: Configuration object.
        """
        self.config = config
        self.is_running = False

        # Components
        self.video_capture: Optional[VideoCapture] = None
        self.pose_detector: Optional[PoseDetector] = None
        self.fall_detector: Optional[FallDetector] = None
        self.visualizer: Optional[FrameVisualizer] = None
        self.telegram: Optional[TelegramAlertSystem] = None
        self.fall_logger: Optional[FallDetectionLogger] = None

        # Statistics
        self.stats = {
            'frames_processed': 0,
            'falls_detected': 0,
            'alerts_sent': 0,
            'start_time': 0.0,
        }

        # Frame skip counter
        self._frame_skip_counter = 0

        logger.info("FallDetectionSystem initialized")

    def initialize(self) -> bool:
        """
        Initialize all components.

        Returns:
            True if initialization successful.
        """
        try:
            logger.info("=" * 60)
            logger.info("Fall Detection System - Initializing")
            logger.info("=" * 60)

            # Initialize fall logger
            self.fall_logger = FallDetectionLogger()

            # Initialize pose detector
            logger.info("Loading pose detection model...")
            self.pose_detector = PoseDetector(
                model_variant=self.config.model.variant,
                confidence=self.config.model.confidence,
                iou_threshold=self.config.model.iou_threshold,
                device=self.config.model.device,
                half_precision=self.config.performance.half_precision
            )
            device_info = self.pose_detector.get_device_info()
            logger.info(f"Model loaded on: {device_info['device']}")

            # Initialize video capture
            logger.info("Initializing video capture...")
            self.video_capture = VideoCapture(
                source=self.config.video.source,
                width=self.config.video.width,
                height=self.config.video.height,
                target_fps=self.config.video.fps,
                threaded=self.config.performance.multi_thread
            )

            # Initialize fall detector
            frame_height = self.config.video.height or 480
            self.fall_detector = FallDetector(
                keypoint_confidence=self.config.fall_detection.keypoint_confidence,
                aspect_ratio_threshold=self.config.fall_detection.aspect_ratio_threshold,
                hip_height_threshold=self.config.fall_detection.hip_height_threshold,
                shoulder_angle_threshold=self.config.fall_detection.shoulder_angle_threshold,
                velocity_threshold=self.config.fall_detection.velocity_threshold,
                confirmation_frames=self.config.fall_detection.confirmation_frames,
                alert_cooldown=self.config.fall_detection.alert_cooldown,
                ground_contact_detection=self.config.fall_detection.ground_contact_detection,
                floor_level_percent=self.config.fall_detection.floor_level_percent,
                frame_height=frame_height
            )

            # Initialize visualizer
            self.visualizer = FrameVisualizer(
                draw_keypoints=self.config.display.draw_keypoints,
                draw_bbox=self.config.display.draw_bbox,
                draw_skeleton=self.config.display.draw_skeleton,
                show_fps=self.config.display.show_fps,
                show_status=self.config.display.show_status,
                font_scale=self.config.display.font_scale
            )

            # Initialize Telegram alerts
            if self.config.telegram.enabled:
                logger.info("Initializing Telegram alert system...")
                self.telegram = TelegramAlertSystem(
                    bot_token=self.config.telegram.bot_token,
                    chat_id=self.config.telegram.chat_id,
                    enabled=self.config.telegram.enabled,
                    send_skeleton_image=self.config.telegram.send_skeleton_image,
                    send_raw_image=self.config.telegram.send_raw_image,
                    message_template=self.config.telegram.message_template,
                    location=self.config.telegram.location
                )
                if self.telegram.enabled:
                    logger.info("Telegram alerts enabled")
                else:
                    logger.warning("Telegram alerts disabled (configuration issue)")

            logger.info("=" * 60)
            logger.info("Initialization complete!")
            logger.info("=" * 60)

            return True

        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def run(self):
        """Main processing loop."""
        if not self.video_capture.start():
            logger.error("Failed to start video capture")
            return

        # Get actual frame size
        frame_width, frame_height = self.video_capture.get_frame_size()
        self.fall_detector.update_frame_height(frame_height)

        logger.info(f"Video source: {frame_width}x{frame_height}")
        logger.info("Starting detection loop... Press 'q' to quit")

        self.is_running = True
        self.stats['start_time'] = time.time()

        try:
            while self.is_running:
                # Get frame
                frame_data = self.video_capture.read()
                if frame_data is None:
                    if not self.video_capture.is_running:
                        logger.info("Video source ended")
                        break
                    continue

                # Frame skipping - DISABLED to match demo.py smoothness
                # self._frame_skip_counter += 1
                # if self._frame_skip_counter % self.config.performance.frame_skip != 0:
                #     continue

                # Process frame
                start_time = time.time()

                # Detect poses
                poses = self.pose_detector.detect(frame_data.frame)

                # Check for falls
                fall_events = self.fall_detector.process(poses, frame_data.timestamp)

                # Handle fall events
                for fall_event in fall_events:
                    self._handle_fall_event(fall_event, frame_data.frame)

                detection_time = (time.time() - start_time) * 1000

                # Update statistics
                self.stats['frames_processed'] += 1

                # Check if any person is in fallen state
                any_fallen = any(
                    state.is_fallen
                    for state in self.fall_detector.get_all_states().values()
                )

                # Visualize
                if self.config.display.show_window:
                    display_frame = self.visualizer.draw(
                        frame_data.frame,
                        poses,
                        self.fall_detector.get_all_states(),
                        fps=frame_data.fps,
                        fall_detected=any_fallen
                    )

                    cv2.imshow(self.config.display.window_name, display_frame)

                    # Match demo.py speed: Process every frame, minimal wait
                    # Reliance on inference time for pacing
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('q'):
                        logger.info("Quit requested")
                        break
                    elif key == ord('r'):
                        logger.info("Resetting fall detector states")
                        self.fall_detector.reset()
                    elif key == ord('t'):
                        self._send_test_alert()

                # Log performance periodically
                if self.stats['frames_processed'] % 100 == 0:
                    self.fall_logger.log_performance(
                        fps=frame_data.fps,
                        detection_time_ms=detection_time,
                        person_count=len(poses)
                    )

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Error in main loop: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop()

    def _handle_fall_event(self, fall_event, frame):
        """Handle detected fall event."""
        self.stats['falls_detected'] += 1

        # Log fall event
        self.fall_logger.log_fall_event(
            person_id=fall_event.person_id,
            confidence=fall_event.confidence,
            position=fall_event.position,
            indicators={}
        )

        # Send Telegram alert
        if self.telegram and self.telegram.enabled:
            try:
                success = self.telegram.send_alert_sync(fall_event, frame)
                self.fall_logger.log_alert_sent(
                    person_id=fall_event.person_id,
                    alert_type="telegram",
                    success=success
                )
                if success:
                    self.stats['alerts_sent'] += 1
            except Exception as e:
                logger.error(f"Failed to send alert: {e}")

    def _send_test_alert(self):
        """Send a test alert."""
        if self.telegram:
            logger.info("Sending test alert...")
            success = self.telegram.send_test_message_sync()
            if success:
                logger.info("Test alert sent successfully")
            else:
                logger.error("Failed to send test alert")

    def stop(self):
        """Stop the system and cleanup."""
        logger.info("Stopping Fall Detection System...")

        self.is_running = False

        if self.video_capture:
            self.video_capture.stop()

        cv2.destroyAllWindows()

        # Print statistics
        runtime = time.time() - self.stats['start_time'] if self.stats['start_time'] > 0 else 0
        logger.info("=" * 60)
        logger.info("Session Statistics:")
        logger.info(f"  Runtime: {runtime:.1f} seconds")
        logger.info(f"  Frames processed: {self.stats['frames_processed']}")
        logger.info(f"  Average FPS: {self.stats['frames_processed'] / runtime if runtime > 0 else 0:.1f}")
        logger.info(f"  Falls detected: {self.stats['falls_detected']}")
        logger.info(f"  Alerts sent: {self.stats['alerts_sent']}")
        logger.info("=" * 60)
        logger.info("System stopped")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fall Detection System using YOLOv11-Pose",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Use webcam with default config
  python main.py --source video.mp4       # Process video file
  python main.py --source 0               # Use webcam 0
  python main.py --source rtsp://...      # Use RTSP stream
  python main.py --config custom.yaml     # Use custom config
        """
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )

    parser.add_argument(
        '--source', '-s',
        type=str,
        default=None,
        help='Video source (overrides config)'
    )

    parser.add_argument(
        '--device', '-d',
        type=str,
        default=None,
        choices=['cpu', 'cuda', 'cuda:0', 'cuda:1', 'auto'],
        help='Device to use (overrides config)'
    )

    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Disable video display window'
    )

    parser.add_argument(
        '--test-telegram',
        action='store_true',
        help='Send test Telegram message and exit'
    )

    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Run algorithm accuracy benchmark and exit'
    )

    parser.add_argument(
        '--log-level',
        type=str,
        default=None,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Log level (overrides config)'
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Load configuration
    config = load_config(args.config)

    # Override with command line arguments
    if args.source is not None:
        # Try to convert to int for webcam
        try:
            config.video.source = int(args.source)
        except ValueError:
            config.video.source = args.source

    if args.device is not None:
        config.model.device = args.device

    if args.no_display:
        config.display.show_window = False

    if args.log_level is not None:
        config.logging.level = args.log_level

    # Setup logging
    setup_logging(
        level=config.logging.level,
        log_file=config.logging.file,
        max_size_mb=config.logging.max_size_mb,
        backup_count=config.logging.backup_count
    )

    # Test Telegram mode
    if args.test_telegram:
        logger.info("Testing Telegram configuration...")
        telegram = TelegramAlertSystem(
            bot_token=config.telegram.bot_token,
            chat_id=config.telegram.chat_id,
            enabled=True,
            location=config.telegram.location
        )
        success = telegram.send_test_message_sync()
        sys.exit(0 if success else 1)

    # Benchmark mode
    if args.benchmark:
        from benchmark import benchmark_fall_detector
        benchmark_fall_detector()
        sys.exit(0)

    # Create and run system
    system = FallDetectionSystem(config)

    # Setup signal handlers
    def signal_handler(signum, frame):
        logger.info("Received shutdown signal")
        system.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Initialize and run
    if system.initialize():
        system.run()
    else:
        logger.error("Failed to initialize system")
        sys.exit(1)


if __name__ == "__main__":
    main()

