#!/usr/bin/env python3
"""
Batch Video Processor
=====================

Process multiple video files for fall detection.

Usage:
    python batch_process.py videos/
    python batch_process.py video1.mp4 video2.mp4 video3.mp4
"""

import sys
import argparse
from pathlib import Path
from typing import List

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from process_video import VideoFallProcessor
from src.logger import setup_logging


def find_video_files(path: Path) -> List[Path]:
    """Find all video files in a directory."""
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}

    if path.is_file():
        return [path]
    elif path.is_dir():
        videos = []
        for ext in video_extensions:
            videos.extend(path.glob(f"*{ext}"))
            videos.extend(path.glob(f"*{ext.upper()}"))
        return sorted(videos)
    else:
        return []


def main():
    parser = argparse.ArgumentParser(
        description="Batch process multiple videos for fall detection"
    )

    parser.add_argument(
        'inputs',
        nargs='+',
        type=str,
        help='Video files or directory containing videos'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='output/processed',
        help='Directory to save output videos'
    )

    parser.add_argument(
        '--save-events',
        action='store_true',
        help='Save fall events to JSON files'
    )

    parser.add_argument(
        '--save-frames',
        action='store_true',
        help='Save frames where falls are detected'
    )

    parser.add_argument(
        '--no-preview',
        action='store_true',
        help='Disable preview windows (faster)'
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(level="INFO")

    # Collect all video files
    all_videos = []
    for input_path in args.inputs:
        path = Path(input_path)
        videos = find_video_files(path)
        all_videos.extend(videos)

    if not all_videos:
        print("No video files found!")
        sys.exit(1)

    # Remove duplicates
    all_videos = list(set(all_videos))

    print("\n" + "="*60)
    print("Batch Video Processing")
    print("="*60)
    print(f"\nFound {len(all_videos)} video(s) to process:")
    for i, video in enumerate(all_videos, 1):
        print(f"  {i}. {video.name}")
    print()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each video
    results = []
    for i, video_path in enumerate(all_videos, 1):
        print(f"\n{'='*60}")
        print(f"Processing video {i}/{len(all_videos)}")
        print(f"{'='*60}\n")

        try:
            output_path = output_dir / f"processed_{video_path.name}"

            processor = VideoFallProcessor(
                input_path=str(video_path),
                output_path=str(output_path),
                save_events=args.save_events,
                save_frames=args.save_frames,
                show_preview=not args.no_preview
            )

            processor.initialize()
            processor.process()

            results.append({
                'video': video_path.name,
                'success': True,
                'falls': len(processor.stats['fall_events']),
                'frames': processor.stats['processed_frames']
            })

        except Exception as e:
            print(f"\nError processing {video_path.name}: {e}")
            results.append({
                'video': video_path.name,
                'success': False,
                'error': str(e)
            })

    # Print final summary
    print("\n" + "="*60)
    print("Batch Processing Complete")
    print("="*60)
    print(f"\nProcessed: {len(all_videos)} videos")

    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful

    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    if successful > 0:
        print("\nResults:")
        for result in results:
            if result['success']:
                print(f"  ✓ {result['video']}: {result['falls']} falls, {result['frames']} frames")
            else:
                print(f"  ✗ {result['video']}: {result.get('error', 'Unknown error')}")

    print(f"\nOutput directory: {output_dir}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

