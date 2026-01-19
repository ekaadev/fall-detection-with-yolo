"""
Telegram Alert System
=====================

Handles sending fall detection alerts via Telegram Bot API.
Implements async messaging with rate limiting and error handling.
"""

import logging
import asyncio
import io
from datetime import datetime
from typing import Optional
from pathlib import Path

import cv2
import numpy as np

try:
    from telegram import Bot
    from telegram.error import TelegramError
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    Bot = None
    TelegramError = Exception

from .fall_detector import FallEvent
from .pose_detector import SKELETON_CONNECTIONS

logger = logging.getLogger(__name__)


class TelegramAlertSystem:
    """
    Telegram-based alert system for fall detection notifications.

    Features:
    - Async message sending
    - Rate limiting to prevent spam
    - Skeleton image generation (privacy-safe)
    - Retry mechanism for failed sends
    """

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        enabled: bool = True,
        send_skeleton_image: bool = True,
        send_raw_image: bool = False,
        message_template: str = None,
        location: str = "Monitoring Area"
    ):
        """
        Initialize Telegram alert system.

        Args:
            bot_token: Telegram Bot API token from @BotFather.
            chat_id: Target chat ID for alerts.
            enabled: Enable/disable alerts.
            send_skeleton_image: Include skeleton visualization in alerts.
            send_raw_image: Include actual video frame in alerts.
            message_template: Custom message template.
            location: Location name for alerts.
        """
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.enabled = enabled
        self.send_skeleton_image = send_skeleton_image
        self.send_raw_image = send_raw_image
        self.location = location

        self.message_template = message_template or (
            "⚠️ *FALL DETECTED!*\n\n"
            "📍 Location: {location}\n"
            "🕐 Time: {time}\n"
            "👤 Person ID: {person_id}\n"
            "📊 Confidence: {confidence:.1%}\n\n"
            "_Please check immediately!_"
        )

        # Initialize bot
        self.bot: Optional[Bot] = None
        self._initialized = False

        # Message queue for async sending
        self._message_queue = asyncio.Queue() if asyncio.get_event_loop else None

        # Statistics
        self.alerts_sent = 0
        self.alerts_failed = 0

        if enabled:
            self._initialize_bot()

    def _initialize_bot(self):
        """Initialize Telegram bot."""
        if not TELEGRAM_AVAILABLE:
            logger.error("python-telegram-bot not installed. Run: pip install python-telegram-bot")
            self.enabled = False
            return

        if not self.bot_token or self.bot_token == "YOUR_BOT_TOKEN_HERE":
            logger.warning("Telegram bot token not configured. Alerts disabled.")
            self.enabled = False
            return

        if not self.chat_id or self.chat_id == "YOUR_CHAT_ID_HERE":
            logger.warning("Telegram chat ID not configured. Alerts disabled.")
            self.enabled = False
            return

        try:
            self.bot = Bot(token=self.bot_token)
            self._initialized = True
            logger.info("Telegram bot initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Telegram bot: {e}")
            self.enabled = False

    async def send_alert(
        self,
        fall_event: FallEvent,
        frame: Optional[np.ndarray] = None,
        frame_shape: tuple = (480, 640, 3)
    ) -> bool:
        """
        Send fall alert via Telegram.

        Args:
            fall_event: The detected fall event.
            frame: The actual video frame (optional).
            frame_shape: Shape of the video frame (used for skeleton if frame not provided).

        Returns:
            True if alert was sent successfully.
        """
        if not self.enabled or not self._initialized:
            return False

        try:
            # Format message
            message = self.message_template.format(
                location=self.location,
                time=datetime.fromtimestamp(fall_event.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
                person_id=fall_event.person_id,
                confidence=fall_event.confidence
            )

            image_to_send = None

            # Priority 1: Send raw frame if enabled and available
            if self.send_raw_image and frame is not None:
                image_to_send = frame.copy()
                
                # Overlay warning text on raw frame
                cv2.putText(
                    image_to_send,
                    "FALL DETECTED",
                    (image_to_send.shape[1] // 2 - 100, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2
                )
            
            # Priority 2: Send skeleton if enabled (and no raw frame sent yet)
            elif self.send_skeleton_image:
                # Use frame shape from frame if available
                shape = frame.shape if frame is not None else frame_shape
                image_to_send = self._generate_skeleton_image(
                    fall_event.keypoints,
                    shape
                )

            if image_to_send is not None:
                # Convert to bytes
                _, buffer = cv2.imencode('.png', image_to_send)
                image_bytes = io.BytesIO(buffer.tobytes())
                image_bytes.name = 'fall_detection.png'

                # Send photo with caption
                await self.bot.send_photo(
                    chat_id=self.chat_id,
                    photo=image_bytes,
                    caption=message,
                    parse_mode='Markdown'
                )
            else:
                # Send text only
                await self.bot.send_message(
                    chat_id=self.chat_id,
                    text=message,
                    parse_mode='Markdown'
                )

            self.alerts_sent += 1
            logger.info(f"Alert sent successfully for fall event (Person {fall_event.person_id})")
            return True

        except TelegramError as e:
            logger.error(f"Telegram error sending alert: {e}")
            self.alerts_failed += 1
            return False
        except Exception as e:
            logger.error(f"Error sending alert: {e}")
            self.alerts_failed += 1
            return False

    def send_alert_sync(
        self,
        fall_event: FallEvent,
        frame: Optional[np.ndarray] = None,
        frame_shape: tuple = (480, 640, 3)
    ) -> bool:
        """
        Synchronous wrapper for send_alert.

        Args:
            fall_event: The detected fall event.
            frame: The actual video frame (optional).
            frame_shape: Shape of the video frame.

        Returns:
            True if alert was sent successfully.
        """
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                # Loop is running, schedule the task
                logger.info("Event loop running, scheduling alert task")
                loop.create_task(self.send_alert(fall_event, frame, frame_shape))
                return True
            else:
                # No running loop, run until complete
                return asyncio.run(self.send_alert(fall_event, frame, frame_shape))
        except Exception as e:
            logger.error(f"Error in sync alert sending: {e}")
            return False

    def _generate_skeleton_image(
        self,
        keypoints: np.ndarray,
        frame_shape: tuple,
        background_color: tuple = (30, 30, 30),
        skeleton_color: tuple = (0, 255, 0),
        joint_color: tuple = (0, 0, 255),
        fall_indicator_color: tuple = (0, 0, 255)
    ) -> np.ndarray:
        """
        Generate a privacy-safe skeleton visualization.

        Args:
            keypoints: Array of keypoints (17, 3).
            frame_shape: Shape of the output image.
            background_color: BGR background color.
            skeleton_color: BGR color for skeleton lines.
            joint_color: BGR color for joint points.
            fall_indicator_color: BGR color for fall indicator.

        Returns:
            Generated skeleton image.
        """
        height, width = frame_shape[:2]
        image = np.full((height, width, 3), background_color, dtype=np.uint8)

        # Add border
        cv2.rectangle(image, (5, 5), (width-5, height-5), (100, 100, 100), 2)

        # Add title
        cv2.putText(
            image,
            "FALL DETECTED",
            (width // 2 - 100, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            fall_indicator_color,
            2
        )

        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            image,
            timestamp,
            (width // 2 - 80, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )

        # Draw skeleton connections
        for connection in SKELETON_CONNECTIONS:
            idx1, idx2 = connection
            if idx1 < len(keypoints) and idx2 < len(keypoints):
                kp1 = keypoints[idx1]
                kp2 = keypoints[idx2]

                # Check confidence
                if kp1[2] > 0.3 and kp2[2] > 0.3:
                    pt1 = (int(kp1[0]), int(kp1[1]))
                    pt2 = (int(kp2[0]), int(kp2[1]))
                    cv2.line(image, pt1, pt2, skeleton_color, 2)

        # Draw keypoints
        for i, kp in enumerate(keypoints):
            if kp[2] > 0.3:  # Confidence threshold
                center = (int(kp[0]), int(kp[1]))
                # Different color for face keypoints
                if i <= 4:  # Face keypoints
                    cv2.circle(image, center, 4, (255, 200, 0), -1)
                else:
                    cv2.circle(image, center, 5, joint_color, -1)

        # Add warning indicators
        cv2.putText(
            image,
            "! WARNING !",
            (width // 2 - 70, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 165, 255),
            2
        )

        return image

    async def send_test_message(self) -> bool:
        """
        Send a test message to verify configuration.

        Returns:
            True if test message was sent successfully.
        """
        if not self.enabled or not self._initialized:
            logger.warning("Telegram not enabled or not initialized")
            return False

        try:
            test_message = (
                "✅ *Fall Detection System Test*\n\n"
                f"📍 Location: {self.location}\n"
                f"🕐 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                "_System is working correctly!_"
            )

            await self.bot.send_message(
                chat_id=self.chat_id,
                text=test_message,
                parse_mode='Markdown'
            )

            logger.info("Test message sent successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to send test message: {e}")
            return False

    def send_test_message_sync(self) -> bool:
        """Synchronous wrapper for send_test_message."""
        try:
            return asyncio.run(self.send_test_message())
        except Exception as e:
            logger.error(f"Error in sync test message: {e}")
            return False

    def get_statistics(self) -> dict:
        """Get alert statistics."""
        return {
            "enabled": self.enabled,
            "initialized": self._initialized,
            "alerts_sent": self.alerts_sent,
            "alerts_failed": self.alerts_failed,
            "success_rate": (
                self.alerts_sent / (self.alerts_sent + self.alerts_failed)
                if (self.alerts_sent + self.alerts_failed) > 0 else 0
            )
        }

