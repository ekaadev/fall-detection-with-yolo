"""
Logging Configuration
=====================

Sets up logging for the fall detection system.
"""

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    max_size_mb: int = 10,
    backup_count: int = 5
) -> logging.Logger:
    """
    Set up logging configuration for the application.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR).
        log_file: Path to log file (None for console only).
        max_size_mb: Maximum log file size in MB.
        backup_count: Number of backup files to keep.

    Returns:
        Root logger instance.
    """
    # Convert level string to constant
    log_level = getattr(logging, level.upper(), logging.INFO)

    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Remove existing handlers
    root_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler (if specified)
    if log_file:
        try:
            # Ensure directory exists
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)

            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=max_size_mb * 1024 * 1024,
                backupCount=backup_count,
                encoding='utf-8'
            )
            file_handler.setLevel(log_level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)

            logging.info(f"Logging to file: {log_file}")

        except Exception as e:
            logging.warning(f"Failed to set up file logging: {e}")

    # Set level for specific noisy loggers
    logging.getLogger('ultralytics').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)

    return root_logger


class FallDetectionLogger:
    """
    Specialized logger for fall detection events.

    Logs fall events with detailed information for analysis.
    """

    def __init__(self, logger_name: str = "fall_detection"):
        self.logger = logging.getLogger(logger_name)

    def log_fall_event(
        self,
        person_id: int,
        confidence: float,
        position: tuple,
        indicators: dict
    ):
        """Log a fall detection event with details."""
        self.logger.warning(
            f"FALL EVENT | Person: {person_id} | "
            f"Confidence: {confidence:.1%} | "
            f"Position: ({position[0]:.0f}, {position[1]:.0f}) | "
            f"Indicators: {indicators}"
        )

    def log_activity_change(
        self,
        person_id: int,
        old_activity: str,
        new_activity: str
    ):
        """Log activity state change."""
        self.logger.info(
            f"Activity Change | Person: {person_id} | "
            f"{old_activity} -> {new_activity}"
        )

    def log_alert_sent(
        self,
        person_id: int,
        alert_type: str,
        success: bool
    ):
        """Log alert notification."""
        status = "SUCCESS" if success else "FAILED"
        self.logger.info(
            f"Alert {status} | Person: {person_id} | Type: {alert_type}"
        )

    def log_performance(
        self,
        fps: float,
        detection_time_ms: float,
        person_count: int
    ):
        """Log performance metrics."""
        self.logger.debug(
            f"Performance | FPS: {fps:.1f} | "
            f"Detection: {detection_time_ms:.1f}ms | "
            f"Persons: {person_count}"
        )

