#!/usr/bin/env python
"""
Golden Dataset Test Suite for Weightlifting Analysis

This script demonstrates how to test the weightlifting analysis pipeline
with a golden dataset of sample videos.

Since we cannot download copyrighted weightlifting videos, this script shows:
1. How to structure a golden dataset
2. How to run batch inference
3. How to collect and analyze results
4. Expected outputs and metrics

To use with real videos:
1. Place your videos in data/videos/golden_dataset/
2. Name them descriptively (e.g., clean_100kg.mp4, snatch_80kg.mp4)
3. Run this script to process all videos
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import pandas as pd
from datetime import datetime
from typing import Dict, List
import argparse

from src.inference.pipeline import WeightliftingPipeline
from src.data.video_loader import get_video_info


class GoldenDatasetTester:
    """Test suite for validating the weightlifting analysis pipeline"""

    def __init__(self, video_dir: str, output_dir: str = 'outputs/golden_dataset'):
        self.video_dir = Path(video_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.pipeline = WeightliftingPipeline(
            use_color_detection=True,
            device='cuda'
        )

        self.results = []

    def process_all_videos(self) -> List[Dict]:
        """Process all videos in the golden dataset directory"""

        # Find all video files
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.MOV', '*.MP4']
        video_files = []
        for ext in video_extensions:
            video_files.extend(self.video_dir.glob(ext))

        if not video_files:
            print(f"No videos found in {self.video_dir}")
            print("\nTo use this test suite:")
            print("1. Download or record weightlifting videos")
            print("2. Place them in data/videos/golden_dataset/")
            print("3. Name them descriptively (e.g., clean_100kg.mp4)")
            print("4. Run this script again")
            return []

        print(f"Found {len(video_files)} videos to process\n")
        print("=" * 80)

        # Process each video
        for i, video_path in enumerate(video_files, 1):
            print(f"\n[{i}/{len(video_files)}] Processing: {video_path.name}")
            print("-" * 80)

            try:
                # Get video info
                info = get_video_info(video_path)
                print(f"  Duration: {info['duration']:.1f}s")
                print(f"  Resolution: {info['width']}x{info['height']}")
                print(f"  FPS: {info['fps']:.1f}")

                # Run inference
                result = self.pipeline.process_video(
                    video_path=str(video_path),
                    output_video_path=str(self.output_dir / f"{video_path.stem}_annotated.mp4"),
                    output_json_path=str(self.output_dir / f"{video_path.stem}_results.json"),
                    visualize=True,
                    sample_rate=2  # Process every 2nd frame for speed
                )

                # Extract expected info from filename if available
                expected_lift = self._extract_lift_from_filename(video_path.stem)
                expected_weight = self._extract_weight_from_filename(video_path.stem)

                # Compile results
                test_result = {
                    'video_name': video_path.name,
                    'video_path': str(video_path),
                    'duration': info['duration'],
                    'resolution': f"{info['width']}x{info['height']}",
                    'fps': info['fps'],
                    'detected_lift': result['lift_type'],
                    'lift_confidence': result['lift_confidence'],
                    'detected_weight': result['estimated_weight'],
                    'expected_lift': expected_lift,
                    'expected_weight': expected_weight,
                    'num_frames_analyzed': result['num_frames_analyzed'],
                    'timestamp': datetime.now().isoformat()
                }

                # Check accuracy if expected values are available
                if expected_lift:
                    test_result['lift_correct'] = (result['lift_type'] == expected_lift)

                if expected_weight:
                    weight_diff = abs(result['estimated_weight'] - expected_weight)
                    test_result['weight_error_kg'] = weight_diff
                    test_result['weight_within_5kg'] = weight_diff <= 5

                self.results.append(test_result)

                # Print results
                print(f"\n  Results:")
                print(f"    Detected Lift: {result['lift_type'].upper()} ({result['lift_confidence']:.1%})")
                print(f"    Detected Weight: {result['estimated_weight']:.1f} kg")

                if expected_lift:
                    status = "✓" if test_result['lift_correct'] else "✗"
                    print(f"    Expected Lift: {expected_lift} {status}")

                if expected_weight:
                    status = "✓" if test_result.get('weight_within_5kg', False) else "✗"
                    print(f"    Expected Weight: {expected_weight} kg {status}")
                    print(f"    Weight Error: ±{test_result['weight_error_kg']:.1f} kg")

                print(f"  ✓ Results saved to {self.output_dir / video_path.stem}_results.json")

            except Exception as e:
                print(f"  ✗ Error processing {video_path.name}: {e}")
                test_result = {
                    'video_name': video_path.name,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                }
                self.results.append(test_result)

        return self.results

    def _extract_lift_from_filename(self, filename: str) -> str:
        """Extract expected lift type from filename"""
        filename_lower = filename.lower()

        if 'clean_pull' in filename_lower or 'cleanpull' in filename_lower:
            return 'clean_pull'
        elif 'clean' in filename_lower:
            return 'clean'
        elif 'snatch' in filename_lower:
            return 'snatch'
        elif 'jerk' in filename_lower:
            return 'jerk'
        elif 'deadlift' in filename_lower:
            return 'deadlift'

        return None

    def _extract_weight_from_filename(self, filename: str) -> float:
        """Extract expected weight from filename (e.g., clean_100kg.mp4 -> 100.0)"""
        import re

        # Look for patterns like 100kg, 100_kg, 100.5kg
        match = re.search(r'(\d+(?:\.\d+)?)\s*kg', filename.lower())
        if match:
            return float(match.group(1))

        return None

    def generate_report(self) -> pd.DataFrame:
        """Generate a summary report of all test results"""

        if not self.results:
            print("No results to report")
            return None

        df = pd.DataFrame(self.results)

        # Save detailed results
        report_path = self.output_dir / 'golden_dataset_results.csv'
        df.to_csv(report_path, index=False)
        print(f"\n✓ Detailed results saved to {report_path}")

        # Save JSON
        json_path = self.output_dir / 'golden_dataset_results.json'
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"✓ JSON results saved to {json_path}")

        # Print summary statistics
        print("\n" + "=" * 80)
        print("GOLDEN DATASET TEST SUMMARY")
        print("=" * 80)

        print(f"\nTotal Videos Processed: {len(df)}")

        if 'error' in df.columns:
            errors = df['error'].notna().sum()
            if errors > 0:
                print(f"Errors: {errors}")

        if 'lift_correct' in df.columns:
            correct = df['lift_correct'].sum()
            total = df['lift_correct'].notna().sum()
            if total > 0:
                print(f"\nLift Classification Accuracy: {correct}/{total} ({100*correct/total:.1f}%)")

        if 'weight_within_5kg' in df.columns:
            within_5kg = df['weight_within_5kg'].sum()
            total = df['weight_within_5kg'].notna().sum()
            if total > 0:
                print(f"Weight Estimation (±5kg): {within_5kg}/{total} ({100*within_5kg/total:.1f}%)")

        if 'weight_error_kg' in df.columns and df['weight_error_kg'].notna().sum() > 0:
            mean_error = df['weight_error_kg'].mean()
            print(f"Mean Weight Error: ±{mean_error:.2f} kg")

        # Lift type distribution
        if 'detected_lift' in df.columns:
            print("\nDetected Lift Distribution:")
            for lift, count in df['detected_lift'].value_counts().items():
                print(f"  {lift:15s}: {count:3d}")

        # Confidence statistics
        if 'lift_confidence' in df.columns and df['lift_confidence'].notna().sum() > 0:
            mean_conf = df['lift_confidence'].mean()
            print(f"\nMean Confidence: {mean_conf:.1%}")

        print("=" * 80)

        return df

    def cleanup(self):
        """Release resources"""
        self.pipeline.close()


def main():
    parser = argparse.ArgumentParser(description="Golden Dataset Test Suite")
    parser.add_argument(
        '--video_dir',
        type=str,
        default='data/videos/golden_dataset',
        help='Directory containing test videos'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/golden_dataset',
        help='Directory for test outputs'
    )

    args = parser.parse_args()

    print("=" * 80)
    print("WEIGHTLIFTING ANALYSIS - GOLDEN DATASET TEST SUITE")
    print("=" * 80)
    print(f"\nVideo Directory: {args.video_dir}")
    print(f"Output Directory: {args.output_dir}\n")

    # Run tests
    tester = GoldenDatasetTester(args.video_dir, args.output_dir)

    try:
        results = tester.process_all_videos()

        if results:
            report = tester.generate_report()

            print(f"\n✓ Test suite complete!")
            print(f"  - Annotated videos: {args.output_dir}/*_annotated.mp4")
            print(f"  - Individual results: {args.output_dir}/*_results.json")
            print(f"  - Summary report: {args.output_dir}/golden_dataset_results.csv")
        else:
            print("\nNo videos found to process.")
            print("\nSUGGESTED TEST VIDEOS:")
            print("  Download or record videos and name them descriptively:")
            print("  - clean_100kg.mp4")
            print("  - snatch_80kg.mp4")
            print("  - jerk_120kg.mp4")
            print("  - deadlift_150kg.mp4")
            print("  - clean_pull_90kg.mp4")

    finally:
        tester.cleanup()


if __name__ == '__main__':
    main()
