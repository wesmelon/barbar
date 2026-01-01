#!/usr/bin/env python
"""Launch the labeling interface"""

import sys
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.labeling.labeling_tool import LabelingInterface


def main():
    parser = argparse.ArgumentParser(description="Launch video labeling interface")
    parser.add_argument(
        '--video_dir',
        type=str,
        required=True,
        help='Directory containing videos to label'
    )
    parser.add_argument(
        '--annotations',
        type=str,
        default='data/labels/annotations.json',
        help='Path to save annotations'
    )
    parser.add_argument(
        '--share',
        action='store_true',
        help='Create shareable Gradio link'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=7860,
        help='Port to run server on'
    )

    args = parser.parse_args()

    # Verify video directory exists
    video_dir = Path(args.video_dir)
    if not video_dir.exists():
        print(f"Error: Video directory not found: {video_dir}")
        sys.exit(1)

    # Create labeling interface
    print(f"Loading videos from: {video_dir}")
    print(f"Annotations will be saved to: {args.annotations}")

    labeling_tool = LabelingInterface(
        video_dir=str(video_dir),
        annotations_path=args.annotations
    )

    # Launch
    labeling_tool.launch(
        share=args.share,
        server_port=args.port
    )


if __name__ == '__main__':
    main()
