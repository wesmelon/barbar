#!/usr/bin/env python
"""
Create a simple demonstration video for testing the pipeline

This creates a synthetic video with colored rectangles to simulate
Olympic plates, which can be used to test the plate detection system.
"""

import cv2
import numpy as np
from pathlib import Path


def create_demo_video(
    output_path: str = 'data/videos/golden_dataset/demo_test.mp4',
    duration: int = 5,
    fps: int = 30,
    width: int = 1280,
    height: int = 720
):
    """Create a demo video with colored rectangles simulating plates"""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    total_frames = duration * fps

    print(f"Creating demo video: {output_path}")
    print(f"  Resolution: {width}x{height}")
    print(f"  Duration: {duration}s @ {fps} fps")
    print(f"  Total frames: {total_frames}")

    # Plate colors (BGR format)
    plates = {
        'red': (0, 0, 255),
        'blue': (255, 0, 0),
        'yellow': (0, 255, 255),
        'green': (0, 255, 0),
    }

    for frame_idx in range(total_frames):
        # Create blank frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Background (gray)
        frame[:, :] = (50, 50, 50)

        # Draw "barbell" (gray horizontal bar)
        bar_y = height // 2
        cv2.rectangle(frame, (100, bar_y - 5), (width - 100, bar_y + 5), (100, 100, 100), -1)

        # Draw plates on left side
        plate_x = 200
        plate_y = bar_y
        plate_radius = 80

        # Animate slightly (simulate movement)
        offset = int(10 * np.sin(2 * np.pi * frame_idx / fps))

        for i, (color_name, color_bgr) in enumerate(plates.items()):
            # Draw two plates per color (one on each side)
            # Left side
            center_x = plate_x + i * 40
            center_y = plate_y + offset

            cv2.circle(frame, (center_x, center_y), plate_radius, color_bgr, -1)
            cv2.circle(frame, (center_x, center_y), plate_radius, (255, 255, 255), 2)

            # Add label
            cv2.putText(
                frame,
                color_name[0].upper(),
                (center_x - 10, center_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # Right side (mirror)
            center_x = width - plate_x - i * 40
            cv2.circle(frame, (center_x, center_y), plate_radius, color_bgr, -1)
            cv2.circle(frame, (center_x, center_y), plate_radius, (255, 255, 255), 2)

            cv2.putText(
                frame,
                color_name[0].upper(),
                (center_x - 10, center_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

        # Add title
        cv2.putText(
            frame,
            "Demo: Olympic Plate Detection Test",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2
        )

        # Add weight info
        total_weight = 20 + 2 * (25 + 20 + 15 + 10)  # Bar + plates both sides
        cv2.putText(
            frame,
            f"Expected Weight: {total_weight} kg",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Add frame number
        cv2.putText(
            frame,
            f"Frame: {frame_idx + 1}/{total_frames}",
            (50, height - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1
        )

        out.write(frame)

    out.release()
    print(f"✓ Demo video created: {output_path}")
    print(f"\nTo test the pipeline:")
    print(f"  python scripts/run_inference.py --video {output_path}")

    return str(output_path)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Create demo test video")
    parser.add_argument(
        '--output',
        type=str,
        default='data/videos/golden_dataset/demo_test.mp4',
        help='Output video path'
    )
    parser.add_argument('--duration', type=int, default=5, help='Duration in seconds')
    parser.add_argument('--fps', type=int, default=30, help='Frames per second')
    parser.add_argument('--width', type=int, default=1280, help='Video width')
    parser.add_argument('--height', type=int, default=720, help='Video height')

    args = parser.parse_args()

    create_demo_video(
        output_path=args.output,
        duration=args.duration,
        fps=args.fps,
        width=args.width,
        height=args.height
    )
