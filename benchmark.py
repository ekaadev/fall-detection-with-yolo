#!/usr/bin/env python3
"""
System Check and Benchmark
===========================

Checks system compatibility and benchmarks performance.

Usage:
    python benchmark.py
"""

import sys
import time
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def print_header(title: str):
    """Print formatted header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def check_dependencies():
    """Check all required dependencies."""
    print_header("Dependency Check")

    required = [
        ("Python", "sys", lambda: f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"),
        ("NumPy", "numpy", lambda: __import__("numpy").__version__),
        ("OpenCV", "cv2", lambda: __import__("cv2").__version__),
        ("PyTorch", "torch", lambda: __import__("torch").__version__),
        ("Ultralytics", "ultralytics", lambda: __import__("ultralytics").__version__),
        ("PyYAML", "yaml", lambda: __import__("yaml").__version__),
    ]

    optional = [
        ("python-telegram-bot", "telegram", lambda: __import__("telegram").__version__),
    ]

    all_ok = True

    for name, module, version_fn in required:
        try:
            ver = version_fn()
            print(f"  ✓ {name}: {ver}")
        except ImportError:
            print(f"  ✗ {name}: NOT INSTALLED")
            all_ok = False
        except Exception as e:
            print(f"  ? {name}: Error - {e}")

    print("\n  Optional:")
    for name, module, version_fn in optional:
        try:
            ver = version_fn()
            print(f"  ✓ {name}: {ver}")
        except ImportError:
            print(f"  ○ {name}: Not installed (optional)")
        except Exception as e:
            print(f"  ? {name}: Error - {e}")

    return all_ok


def check_gpu():
    """Check GPU availability."""
    print_header("GPU Check")

    try:
        import torch

        if torch.cuda.is_available():
            print(f"  ✓ CUDA Available: Yes")
            print(f"  ✓ CUDA Version: {torch.version.cuda}")
            print(f"  ✓ GPU Count: {torch.cuda.device_count()}")

            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"\n  GPU {i}: {props.name}")
                print(f"    - Memory: {props.total_memory / 1024**3:.1f} GB")
                print(f"    - Compute Capability: {props.major}.{props.minor}")

            return True
        else:
            print("  ○ CUDA: Not available (will use CPU)")
            return False

    except Exception as e:
        print(f"  ✗ Error checking GPU: {e}")
        return False


def benchmark_model():
    """Benchmark YOLOv11-Pose inference speed."""
    print_header("Model Benchmark")

    try:
        import torch
        from ultralytics import YOLO

        # Select device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n  Device: {device}")

        # Test different model sizes
        models = ["yolo11n-pose", "yolo11s-pose"]

        for model_name in models:
            print(f"\n  Testing {model_name}...")

            try:
                model = YOLO(model_name)

                # Create test image
                test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

                # Warmup
                print("    Warming up...")
                for _ in range(5):
                    model.predict(test_img, device=device, verbose=False)

                # Benchmark
                print("    Benchmarking (100 iterations)...")
                times = []
                for _ in range(100):
                    start = time.time()
                    model.predict(test_img, device=device, verbose=False)
                    times.append(time.time() - start)

                avg_time = np.mean(times) * 1000
                std_time = np.std(times) * 1000
                fps = 1000 / avg_time

                print(f"\n    Results for {model_name}:")
                print(f"      - Average: {avg_time:.2f} ms (±{std_time:.2f})")
                print(f"      - FPS: {fps:.1f}")

            except Exception as e:
                print(f"    Error with {model_name}: {e}")

    except Exception as e:
        print(f"  ✗ Benchmark failed: {e}")


def benchmark_fall_detector():
    """Benchmark fall detection algorithm."""
    print_header("Fall Detection Algorithm Benchmark")

    try:
        from src.fall_detector import FallDetector
        from src.pose_detector import PersonPose

        detector = FallDetector(frame_height=480)

        # Create synthetic poses
        poses = []
        for i in range(5):  # 5 people
            keypoints = np.random.rand(17, 3) * np.array([640, 480, 1])
            keypoints[:, 2] = np.random.rand(17) * 0.5 + 0.5  # Confidence 0.5-1.0
            bbox = np.array([100 + i*80, 50, 200 + i*80, 450])
            poses.append(PersonPose(
                person_id=i,
                keypoints=keypoints,
                bbox=bbox,
                confidence=0.9
            ))

        # Benchmark
        print("\n  Testing with 5 people, 10000 iterations...")
        times = []
        for _ in range(10000):
            start = time.time()
            detector.process(poses, time.time())
            times.append(time.time() - start)

        avg_time = np.mean(times) * 1000
        std_time = np.std(times) * 1000

        print(f"\n  Results:")
        print(f"    - Average: {avg_time:.3f} ms (±{std_time:.3f})")
        print(f"    - Max iterations/sec: {1000/avg_time:.0f}")

    except Exception as e:
        print(f"  ✗ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()


def check_video_sources():
    """Check available video sources."""
    print_header("Video Source Check")

    try:
        import cv2

        # Check webcams
        print("\n  Checking webcams...")
        for i in range(3):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                print(f"    ✓ Webcam {i}: {w}x{h} @ {fps:.0f} FPS")
                cap.release()
            else:
                print(f"    ○ Webcam {i}: Not available")

    except Exception as e:
        print(f"  ✗ Error: {e}")


def test_config():
    """Test configuration loading."""
    print_header("Configuration Test")

    try:
        from src.config import load_config

        config = load_config("config/config.yaml")

        print(f"\n  Configuration loaded successfully!")
        print(f"    - Model: {config.model.variant}")
        print(f"    - Device: {config.model.device}")
        print(f"    - Video source: {config.video.source}")
        print(f"    - Telegram enabled: {config.telegram.enabled}")

    except Exception as e:
        print(f"  ✗ Error loading config: {e}")


def main():
    """Run all checks and benchmarks."""
    print("\n" + "#" * 60)
    print("#" + " " * 58 + "#")
    print("#     Fall Detection System - System Check & Benchmark     #")
    print("#" + " " * 58 + "#")
    print("#" * 60)

    # Run checks
    deps_ok = check_dependencies()
    gpu_ok = check_gpu()
    check_video_sources()
    test_config()

    if deps_ok:
        benchmark_fall_detector()

        # Only run model benchmark if explicitly requested
        # (it can take a while and downloads models)
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--full", action="store_true",
                           help="Run full benchmark including model download")
        args = parser.parse_args()

        if args.full:
            benchmark_model()
        else:
            print("\n  Note: Run with --full to benchmark YOLO models")

    # Summary
    print_header("Summary")
    print(f"\n  Dependencies: {'✓ OK' if deps_ok else '✗ Missing packages'}")
    print(f"  GPU: {'✓ Available' if gpu_ok else '○ CPU only'}")
    print(f"\n  Recommended model based on your system:")
    if gpu_ok:
        print("    → yolo11s-pose (good balance of speed and accuracy)")
    else:
        print("    → yolo11n-pose (fastest, best for CPU)")

    print("\n" + "=" * 60)
    print("  System check complete!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

