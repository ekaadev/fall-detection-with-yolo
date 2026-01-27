#!/usr/bin/env python3
"""
Evaluate Fall Detection on Image Dataset
=========================================

This script evaluates the fall detection system using a labeled image dataset.
It uses YOLO-format labels as ground truth.

Dataset Structure:
  dataset/fall_dataset/
  ├── images/
  │   ├── train/
  │   └── val/
  └── labels/
      ├── train/
      └── val/

Usage:
    python evaluate_images.py --dataset dataset/fall_dataset --split val
"""

import cv2
import numpy as np
import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple, Dict

sys.path.insert(0, str(Path(__file__).parent))

from src.pose_detector import PoseDetector
from src.fall_detector import FallDetector


def load_dataset(dataset_path: str, split: str = "val") -> List[Tuple[Path, Path]]:
    """
    Load image paths and their corresponding label paths.
    
    Returns list of (image_path, label_path) tuples.
    """
    dataset_dir = Path(dataset_path)
    images_dir = dataset_dir / "images" / split
    labels_dir = dataset_dir / "labels" / split
    
    if not images_dir.exists():
        print(f"Error: Images directory not found: {images_dir}")
        sys.exit(1)
        
    pairs = []
    
    for img_path in images_dir.glob("*"):
        if img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
            # Find corresponding label
            label_path = labels_dir / (img_path.stem + ".txt")
            pairs.append((img_path, label_path))
    
    return pairs


def has_fall_label(label_path: Path, fall_class_id: int = 0) -> bool:
    """
    Check if label file contains fall class.
    
    YOLO format: class_id x_center y_center width height
    """
    if not label_path.exists():
        return False
        
    try:
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    if class_id == fall_class_id:
                        return True
    except Exception:
        pass
        
    return False


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict:
    """Calculate evaluation metrics."""
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    
    eps = 1e-7
    
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * (precision * recall) / (precision + recall + eps)
    
    # Calculate AP (Average Precision)
    indices = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[indices]
    
    n_positives = np.sum(y_true)
    if n_positives > 0:
        tp_cumsum = np.cumsum(y_true_sorted)
        fp_cumsum = np.cumsum(1 - y_true_sorted)
        
        recall_curve = tp_cumsum / n_positives
        precision_curve = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        ap = 0.0
        prev_recall = 0.0
        for r, p in zip(recall_curve, precision_curve):
            if r > prev_recall:
                ap += (r - prev_recall) * p
                prev_recall = r
    else:
        ap = 0.0
    
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ap": ap
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Fall Detection on Image Dataset")
    parser.add_argument("--dataset", type=str, 
                       default="dataset/fall_dataset",
                       help="Path to dataset directory")
    parser.add_argument("--split", type=str, default="val",
                       choices=["train", "val"],
                       help="Dataset split to evaluate (train or val)")
    parser.add_argument("--fall-class", type=int, default=0,
                       help="Class ID for 'fall' in YOLO labels")
    parser.add_argument("--threshold", type=float, default=0.5,
                       help="Confidence threshold for fall detection")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device for inference (cpu, cuda, auto)")
    parser.add_argument("--show", action="store_true",
                       help="Show each image with detection result")
    
    args = parser.parse_args()
    
    print("="*60)
    print("Fall Detection - Image Dataset Evaluation")
    print("="*60)
    
    # Load dataset
    print(f"\nLoading dataset from: {args.dataset}")
    print(f"Split: {args.split}")
    
    pairs = load_dataset(args.dataset, args.split)
    print(f"Found {len(pairs)} images")
    
    if len(pairs) == 0:
        print("No images found!")
        return
    
    # Initialize models
    print("\nInitializing models...")
    pose_detector = PoseDetector(
        model_variant="yolo11n-pose",
        device=args.device
    )
    
    fall_detector = FallDetector(
        confirmation_frames=1,  # Single image, immediate detection
        alert_cooldown=0
    )
    
    # Evaluation storage
    y_true = []
    y_pred = []
    y_score = []
    
    # Process each image
    print(f"\nProcessing images (threshold={args.threshold})...")
    start_time = time.time()
    
    for i, (img_path, label_path) in enumerate(pairs):
        # Ground truth from label file
        gt_fall = has_fall_label(label_path, args.fall_class)
        y_true.append(1 if gt_fall else 0)
        
        # Load and process image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not load {img_path}")
            y_pred.append(0)
            y_score.append(0.0)
            continue
        
        # Reset detector for each image (independent evaluation)
        fall_detector.reset()
        fall_detector.update_frame_height(img.shape[0])
        
        # Detect poses
        poses = pose_detector.detect(img)
        
        # For single image, we need to analyze pose directly
        # Since FallDetector uses temporal confirmation, we'll check indicators
        max_conf = 0.0
        is_predicted_fall = False
        
        if poses:
            # Process once to initialize state
            fall_detector.process(poses, time.time())
            
            # Check states for potential fall indicators
            for state in fall_detector.get_all_states().values():
                indicators = state.last_indicators
                
                # Calculate a single-frame fall likelihood
                score = 0.0
                total = 0.0
                
                if indicators.get('aspect_ratio', 2.0) < 0.9:
                    score += 2.0
                total += 2.0
                
                if indicators.get('hip_height_ratio', 1.0) < 0.6:
                    score += 2.5
                total += 2.5
                
                if indicators.get('body_orientation', 0) > 45:
                    score += 2.0
                total += 2.0
                
                if indicators.get('head_below_hip', False):
                    score += 2.0
                total += 2.0
                
                if indicators.get('ground_proximity', 0) > 0.5:
                    score += 1.5
                total += 1.5
                
                conf = score / total if total > 0 else 0
                if conf > max_conf:
                    max_conf = conf
        
        is_predicted_fall = max_conf >= args.threshold
        y_pred.append(1 if is_predicted_fall else 0)
        y_score.append(max_conf)
        
        # Progress
        if (i + 1) % 20 == 0 or (i + 1) == len(pairs):
            print(f"  Processed: {i+1}/{len(pairs)}", end='\r')
        
        # Optional visualization
        if args.show:
            color = (0, 0, 255) if is_predicted_fall else (0, 255, 0)
            status = f"PRED:{'FALL' if is_predicted_fall else 'OK'} | GT:{'FALL' if gt_fall else 'OK'}"
            cv2.putText(img, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(img, f"Conf: {max_conf:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            cv2.imshow("Evaluation", img)
            key = cv2.waitKey(0)
            if key == ord('q'):
                break
    
    if args.show:
        cv2.destroyAllWindows()
    
    elapsed = time.time() - start_time
    
    # Convert to numpy
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_score = np.array(y_score)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, y_score)
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"\nDataset: {args.dataset}/{args.split}")
    print(f"Total Images: {len(pairs)}")
    print(f"Processing Time: {elapsed:.1f}s ({len(pairs)/elapsed:.1f} img/s)")
    print(f"Threshold: {args.threshold}")
    
    print("\n--- Confusion Matrix ---")
    print(f"  [ TP={metrics['tp']:<4} | FN={metrics['fn']:<4} ]  (Actual Falls)")
    print(f"  [ FP={metrics['fp']:<4} | TN={metrics['tn']:<4} ]  (Actual Normal)")
    
    print("\n--- Metrics ---")
    print(f"  Precision:   {metrics['precision']:.2%}")
    print(f"  Recall:      {metrics['recall']:.2%}")
    print(f"  F1-Score:    {metrics['f1']:.4f}")
    print(f"  mAP (AP):    {metrics['ap']:.4f}")
    print("="*60)


if __name__ == "__main__":
    main()
