#!/usr/bin/env python
"""Run inference on a weightlifting video"""

import sys
import argparse
from pathlib import Path
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.pipeline import process_video


def main():
    parser = argparse.ArgumentParser(description="Run inference on weightlifting video")
    parser.add_argument(
        '--video',
        type=str,
        required=True,
        help='Path to input video'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs',
        help='Directory for output files'
    )
    parser.add_argument(
        '--lift_classifier',
        type=str,
        default=None,
        help='Path to trained lift classifier model'
    )
    parser.add_argument(
        '--plate_detector',
        type=str,
        default=None,
        help='Path to trained plate detector model'
    )
    parser.add_argument(
        '--use_color_detection',
        action='store_true',
        default=True,
        help='Use color-based plate detection (default: True)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to run on (cuda or cpu)'
    )
    parser.add_argument(
        '--sample_rate',
        type=int,
        default=1,
        help='Process every Nth frame (1 = all frames)'
    )
    parser.add_argument(
        '--no_video',
        action='store_true',
        help='Skip creating annotated video'
    )

    args = parser.parse_args()

    # Check if video exists
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video not found: {video_path}")
        sys.exit(1)

    # Run inference
    print(f"Processing video: {video_path}")

    results = process_video(
        video_path=str(video_path),
        output_dir=args.output_dir,
        lift_classifier_path=args.lift_classifier,
        plate_detector_path=args.plate_detector,
        use_color_detection=args.use_color_detection,
        device=args.device,
        sample_rate=args.sample_rate,
        visualize=not args.no_video
    )

    # Print summary
    print("\n" + "=" * 60)
    print("ANALYSIS RESULTS")
    print("=" * 60)
    print(f"Lift Type: {results['lift_type'].upper()}")
    print(f"Confidence: {results['lift_confidence']:.1%}")
    print(f"Estimated Weight: {results['estimated_weight']:.1f} kg")
    print(f"Frames Analyzed: {results['num_frames_analyzed']}")
    print("=" * 60)

    # Print detailed probabilities if available
    if results['lift_probabilities']:
        from src.utils.config import LIFT_TYPES
        print("\nDetailed Probabilities:")
        for lift_type, prob in zip(LIFT_TYPES, results['lift_probabilities']):
            print(f"  {lift_type:15s}: {prob:.1%}")

    output_dir = Path(args.output_dir)
    print(f"\nOutputs saved to: {output_dir}")
    print(f"  - Annotated video: {output_dir / video_path.stem}_annotated.mp4")
    print(f"  - Results JSON: {output_dir / video_path.stem}_results.json")


if __name__ == '__main__':
    main()
