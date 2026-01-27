import cv2
import numpy as np
import argparse
import time
import sys
from pathlib import Path
from typing import List, Tuple

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pose_detector import PoseDetector
from src.fall_detector import FallDetector

def parse_intervals(interval_str: str) -> List[Tuple[float, float]]:
    """
    Parse a string of intervals in format "start1-end1,start2-end2".
    Example: "10.5-15.0,20.0-22.5"
    """
    intervals = []
    if not interval_str:
        return intervals
    
    try:
        parts = interval_str.split(',')
        for part in parts:
            part = part.strip()
            if '-' in part:
                start, end = map(float, part.split('-'))
                intervals.append((start, end))
    except ValueError:
        print(f"Error parsing intervals: {interval_str}")
        sys.exit(1)
    
    return intervals

def is_fall_ground_truth(timestamp: float, intervals: List[Tuple[float, float]]) -> bool:
    """Check if timestamp is within any ground truth fall interval."""
    for start, end in intervals:
        if start <= timestamp <= end:
            return True
    return False

def calculate_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Calculate Average Precision (AP) manually."""
    indices = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[indices]
    
    tp = np.cumsum(y_true_sorted)
    fp = np.cumsum(1 - y_true_sorted)
    n_positives = np.sum(y_true)
    
    if n_positives == 0:
        return 0.0
        
    recall = tp / n_positives
    precision = tp / (tp + fp)
    
    if len(recall) == 0:
        return 0.0
        
    ap = 0.0
    prev_recall = 0.0
    for r, p in zip(recall, precision):
        if r > prev_recall:
            ap += (r - prev_recall) * p
            prev_recall = r
            
    return ap

def merge_intervals(intervals: List[Tuple[float, float]], gap_threshold: float = 2.0) -> List[Tuple[float, float]]:
    """Merge intervals that are close to each other."""
    if not intervals:
        return []
        
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    
    for current_start, current_end in intervals[1:]:
        last_start, last_end = merged[-1]
        
        # If overlap or close enough
        if current_start <= last_end + gap_threshold:
            # Merge
            new_end = max(last_end, current_end)
            merged[-1] = (last_start, new_end)
        else:
            merged.append((current_start, current_end))
            
    return merged

def main():
    parser = argparse.ArgumentParser(description="Evaluate Fall Detection Metrics on Video")
    parser.add_argument("--source", type=str, default="test_video.mp4", help="Path to video file")
    parser.add_argument("--scan", action="store_true", help="Scan video to find fall intervals (Scan Mode)")
    parser.add_argument("--true-intervals", type=str, default="", 
                       help="Time intervals where fall happens (Ground Truth). Format: 'start-end,start-end'")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold for counting a detection as Positive")
    parser.add_argument("--device", type=str, default="auto", help="Device (cpu, cuda)")
    
    args = parser.parse_args()

    # Initialize models
    print(f"Initializing models (Device: {args.device})...")
    pose_detector = PoseDetector(model_variant="yolo11n-pose", device=args.device)
    fall_detector = FallDetector()

    # Open video
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"Error opening video: {args.source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Processing {args.source} ({total_frames} frames, {fps:.1f} FPS)...")
    
    # Mode Scan vs Eval
    if args.scan:
        print("\n[MODE: SCAN] Scanning video for potential falls...")
        print("Note: This will output timestamps where the system THINKS a fall happened.")
        print("You should verify these times and use them as --true-intervals for evaluation.\n")
    else:
        gt_intervals = parse_intervals(args.true_intervals)
        if gt_intervals:
            print(f"[MODE: EVAL] Ground Truth Intervals: {gt_intervals}")
        else:
            print("[MODE: EVAL] WARNING: No ground truth intervals provided!")
            print("metrics will assume NO FALLS occurred (Accuracy will be high if nothing is detected).")

    # Storage
    y_true = []   
    y_score = [] 
    detected_frames = [] # timestamps of detections
    
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = frame_idx / fps
            
            # Prediction
            poses = pose_detector.detect(frame)
            fall_detector.process(poses, current_time)
            
            # Get max confidence
            max_conf = 0.0
            # Check active states
            for state in fall_detector.get_all_states().values():
                if state.fall_confidence > max_conf:
                    max_conf = state.fall_confidence

            y_score.append(max_conf)
            
            # Logic breakdown based on mode
            if args.scan:
                if max_conf >= args.threshold:
                    detected_frames.append(current_time)
            else:
                # Evaluation Mode
                is_fall_gt = is_fall_ground_truth(current_time, gt_intervals)
                y_true.append(1 if is_fall_gt else 0)

            # Progress
            if frame_idx % 30 == 0:
                status = "SCANNING" if args.scan else f"GT:{1 if is_fall_gt else 0}"
                print(f"Frame {frame_idx}/{total_frames} | {current_time:.1f}s | Score: {max_conf:.2f} | {status}", end='\r')
            
            frame_idx += 1
            
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        cap.release()

    print("\n" + "="*60)
    
    if args.scan:
        if not detected_frames:
            print("RESULT: No falls detected with current threshold.")
        else:
            # Convert list of timestamps to intervals
            # Simple grouping: if frames are consecutive (within 1/FPS), group them.
            # Using gap_threshold of 1.0 second to merge flickering detections
            
            raw_intervals = []
            if detected_frames:
                start = detected_frames[0]
                prev = start
                for t in detected_frames[1:]:
                    if t - prev > 1.0: # Gap > 1 second, new interval
                        raw_intervals.append((start, prev))
                        start = t
                    prev = t
                raw_intervals.append((start, prev))
            
            # Merge closer intervals
            final_intervals = merge_intervals(raw_intervals)
            
            print("SUGGESTED INTERVALS (Copy this to --true-intervals):")
            print("-" * 40)
            
            interval_strings = []
            for start, end in final_intervals:
                # Pad slightly (-1s, +1s) for safety context
                s = max(0.0, start - 1.0)
                e = end + 2.0
                print(f"  • Fall detected around: {start:.1f}s to {end:.1f}s -> Interval: {s:.1f}-{e:.1f}")
                interval_strings.append(f"{s:.1f}-{e:.1f}")
            
            joined_str = ",".join(interval_strings)
            print("-" * 40)
            print("COMMAND TO RUN EVALUATION:")
            print(f'python evaluate_video.py --source "{args.source}" --true-intervals "{joined_str}"')
            print("-" * 40)

    else:
        # Evaluation Logic
        y_true = np.array(y_true)
        y_score = np.array(y_score)
        
        y_pred = (y_score >= args.threshold).astype(int)
        
        tp = np.sum((y_pred == 1) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        
        epsilon = 1e-7
        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)
        f1 = 2 * (precision * recall) / (precision + recall + epsilon)
        accuracy = (tp + tn) / (len(y_true) + epsilon)
        ap = calculate_ap(y_true, y_score)
        
        print(f"EVALUATION RESULTS (Threshold={args.threshold})")
        print("-" * 40)
        print(f"Confusion Matrix:")
        print(f"  [ TP={tp:<4} | FN={fn:<4} ] (Actual Falls)")
        print(f"  [ FP={fp:<4} | TN={tn:<4} ] (Actual Normal)")
        print("-" * 40)
        print(f"Accuracy:    {accuracy:.2%}")
        print(f"Precision:   {precision:.2%}")
        print(f"Recall:      {recall:.2%}")
        print(f"F1-Score:    {f1:.4f}")
        print(f"mAP (AP):    {ap:.4f}")
        print("="*60)

if __name__ == "__main__":
    main()
