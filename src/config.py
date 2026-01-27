"""
Configuration Manager
=====================

Handles loading and validation of configuration from YAML files.
"""

import yaml
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Union

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Model configuration settings."""
    variant: str = "yolo11n-pose"
    confidence: float = 0.5
    iou_threshold: float = 0.45
    device: str = "auto"


@dataclass
class VideoConfig:
    """Video source configuration settings."""
    source: Union[int, str] = 0
    width: int = 640
    height: int = 480
    fps: int = 30


@dataclass
class FallDetectionConfig:
    """Fall detection algorithm configuration settings."""
    keypoint_confidence: float = 0.3
    aspect_ratio_threshold: float = 1.0
    hip_height_threshold: float = 0.5
    shoulder_angle_threshold: float = 60
    velocity_threshold: float = 15
    confirmation_frames: int = 8
    alert_cooldown: float = 30
    ground_contact_detection: bool = True
    floor_level_percent: float = 85


@dataclass
class TelegramConfig:
    """Telegram notification configuration settings."""
    enabled: bool = True
    bot_token: str = ""
    chat_id: str = ""
    send_skeleton_image: bool = True
    send_raw_image: bool = False
    message_template: str = "⚠️ FALL DETECTED!\n📍 Location: {location}\n🕐 Time: {time}\n👤 Person ID: {person_id}\n📊 Confidence: {confidence:.1%}"
    location: str = "Monitoring Area"


@dataclass
class DisplayConfig:
    """Display configuration settings."""
    show_window: bool = True
    window_name: str = "Fall Detection System"
    draw_keypoints: bool = True
    draw_bbox: bool = True
    draw_skeleton: bool = True
    show_fps: bool = True
    show_status: bool = True
    font_scale: float = 0.6


@dataclass
class LoggingConfig:
    """Logging configuration settings."""
    level: str = "INFO"
    file: str = "logs/fall_detection.log"
    max_size_mb: int = 10
    backup_count: int = 5


@dataclass
class PrivacyConfig:
    """Privacy configuration settings."""
    save_video: bool = False
    keypoints_only: bool = True
    blur_faces: bool = False


@dataclass
class PerformanceConfig:
    """Performance configuration settings."""
    frame_skip: int = 1
    multi_thread: bool = True
    batch_size: int = 1
    half_precision: bool = True


@dataclass
class Config:
    """Main configuration container."""
    model: ModelConfig = field(default_factory=ModelConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    fall_detection: FallDetectionConfig = field(default_factory=FallDetectionConfig)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file. If None, uses default config.

    Returns:
        Config object with all settings.
    """
    config = Config()

    if config_path is None:
        # Try to find config in standard locations
        possible_paths = [
            Path("config/config.yaml"),
            Path("config.yaml"),
            Path(__file__).parent.parent.parent / "config" / "config.yaml",
        ]
        for path in possible_paths:
            if path.exists():
                config_path = str(path)
                break

    if config_path and Path(config_path).exists():
        logger.info(f"Loading configuration from: {config_path}")
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                yaml_config = yaml.safe_load(f)

            if yaml_config:
                config = _parse_config(yaml_config)

        except Exception as e:
            logger.error(f"Error loading config file: {e}")
            logger.info("Using default configuration")
    else:
        logger.warning(f"Config file not found: {config_path}")
        logger.info("Using default configuration")

    return config


def _parse_config(yaml_config: dict) -> Config:
    """Parse YAML dictionary into Config object."""
    config = Config()

    if 'model' in yaml_config:
        config.model = ModelConfig(**yaml_config['model'])

    if 'video' in yaml_config:
        config.video = VideoConfig(**yaml_config['video'])

    if 'fall_detection' in yaml_config:
        config.fall_detection = FallDetectionConfig(**yaml_config['fall_detection'])

    if 'telegram' in yaml_config:
        config.telegram = TelegramConfig(**yaml_config['telegram'])

    if 'display' in yaml_config:
        config.display = DisplayConfig(**yaml_config['display'])

    if 'logging' in yaml_config:
        config.logging = LoggingConfig(**yaml_config['logging'])

    if 'privacy' in yaml_config:
        config.privacy = PrivacyConfig(**yaml_config['privacy'])

    if 'performance' in yaml_config:
        config.performance = PerformanceConfig(**yaml_config['performance'])

    return config


def save_config(config: Config, config_path: str) -> None:
    """
    Save configuration to YAML file.

    Args:
        config: Config object to save.
        config_path: Path to save configuration file.
    """
    config_dict = {
        'model': config.model.__dict__,
        'video': config.video.__dict__,
        'fall_detection': config.fall_detection.__dict__,
        'telegram': config.telegram.__dict__,
        'display': config.display.__dict__,
        'logging': config.logging.__dict__,
        'privacy': config.privacy.__dict__,
        'performance': config.performance.__dict__,
    }

    # Ensure directory exists
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Configuration saved to: {config_path}")

