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
    """Evaluate fall detection algorithm using synthetic data."""
    print_header("Fall Detection Evaluation (Synthetic)")

    try:
        from src.fall_detector import FallDetector, ActivityState
        from src.pose_detector import PersonPose

        # Configuration
        NUM_SAMPLES = 100
        FRAME_WIDTH = 640
        FRAME_HEIGHT = 480
        
        detector = FallDetector(
            frame_height=FRAME_HEIGHT,
            confirmation_frames=3,  # Faster for benchmark
            alert_cooldown=0
        )

        print(f"  Generating {NUM_SAMPLES * 2} synthetic sequences...")

        # Metrics counters
        tp = 0  # Fall correctly detected
        fn = 0  # Fall missed
        tn = 0  # Normal correctly identified
        fp = 0  # Normal incorrectly detected as fall

        # 1. Test Normal Activities (Standing/Walking) -> Expect NEGATIVE
        print("  Testing Normal Activities (Negative Class)...", end="")
        for i in range(NUM_SAMPLES):
            detector.reset()
            # Simulate person walking across screen
            start_x = np.random.randint(100, 500)
            
            # Generate 20 frames of walking (upright)
            for f in range(20):
                # Small random movement
                x = start_x + (f * 2) 
                y = 200 + np.sin(f/3) * 5
                
                # Create upright keypoints
                kps = _create_pose_keypoints(x, y, h=170, w=50, upright=True)
                pose = PersonPose(1, kps, np.array([x-25, y-85, x+25, y+85]), 0.9)
                
                events = detector.process([pose], time.time() + f*0.1)
                
                if events: # False Positive
                    fp += 1
                    break
            else:
                tn += 1 # Correctly finished without fall detection
        print(" Done")

        # 2. Test Fall Scenarios -> Expect POSITIVE
        print("  Testing Fall Scenarios (Positive Class)...", end="")
        for i in range(NUM_SAMPLES):
            detector.reset()
            # Simulate fall
            start_x = np.random.randint(100, 500)
            ground_y = 400
            
            # Generate 20 frames: 10 standing, 10 falling
            detected = False
            for f in range(20):
                if f < 5: # Standing
                    x = start_x
                    y = 200
                    upright = True
                    ratio = 1.0
                elif f < 10: # Falling phase
                    x = start_x
                    y = 200 + (f-5) * 40 # Drop fast
                    upright = False # Tilt
                    ratio = 1.0 - (f-5) * 0.1 # Width increases relative to height
                else: # Fallen
                    x = start_x
                    y = ground_y
                    upright = False
                    ratio = 0.4
                
                kps = _create_pose_keypoints(x, y, h=170, w=50, upright=upright, ratio=ratio)
                pose = PersonPose(1, kps, np.array([x-25, y-85, x+25, y+85]), 0.9)
                
                events = detector.process([pose], time.time() + f*0.1)
                
                if events:
                    detected = True
                    break
            
            if detected:
                tp += 1
            else:
                fn += 1
        print(" Done")

        # Calculate Metrics
        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        print("\n  Performance Metrics:")
        print(f"    Total Samples: {total}")
        print(f"    - Accuracy:    {accuracy:.2%} (Overall correctness)")
        print(f"    - Precision:   {precision:.2%} (Reliability of fall alerts)")
        print(f"    - Recall:      {recall:.2%} (Ability to catch falls)")
        print(f"    - Specificity: {specificity:.2%} (Ability to ignore normal activity)")
        print(f"    - F1 Score:    {f1_score:.2f}  (Balance of Precision & Recall)")
        
        print("\n  Confusion Matrix:")
        print(f"    [ TP={tp:<3} | FN={fn:<3} ] (Actual Falls)")
        print(f"    [ FP={fp:<3} | TN={tn:<3} ] (Actual Normal)")

    except Exception as e:
        print(f"  ✗ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()

def _create_pose_keypoints(x, y, h, w, upright=True, ratio=1.0):
    """Helper to create dummy keypoints."""
    # Simplified: just creating enough structure for the detector
    kps = np.zeros((17, 3))
    kps[:, 2] = 0.9 # Confidence
    
    if upright:
        # Vertical alignment
        kps[0] = [x, y - h/2, 0.9] # Nose
        kps[11] = [x - w/2, y, 0.9] # L Hip
        kps[12] = [x + w/2, y, 0.9] # R Hip
        kps[15] = [x - w/2, y + h/2, 0.9] # L Ankle
        kps[16] = [x + w/2, y + h/2, 0.9] # R Ankle
    else:
        # Horizontal/Fallen alignment (rotated 90 deg approx)
        if ratio < 0.6: # Flat
            kps[0] = [x - h/2, y + h/2, 0.9] # Nose (low)
            kps[11] = [x, y + h/2, 0.9] 
            kps[12] = [x, y + h/2, 0.9]
            kps[15] = [x + h/2, y + h/2, 0.9]
        else: # Tilted
            kps[0] = [x, y, 0.9]
            kps[11] = [x, y + 50, 0.9]
            kps[16] = [x, y + 100, 0.9]

    return kps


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

