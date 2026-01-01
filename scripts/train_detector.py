#!/usr/bin/env python
"""Train the plate detection model (YOLO-based)"""

import sys
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.plate_detector import PlateDetector, create_yolo_dataset_yaml
from src.utils.config import PLATE_WEIGHTS


def main():
    parser = argparse.ArgumentParser(description="Train plate detector")
    parser.add_argument(
        '--data_yaml',
        type=str,
        required=True,
        help='Path to YOLO dataset YAML config'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='data/checkpoints/plate_detector',
        help='Directory to save model checkpoints'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Batch size'
    )
    parser.add_argument(
        '--img_size',
        type=int,
        default=640,
        help='Input image size'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to train on (cuda or cpu)'
    )
    parser.add_argument(
        '--pretrained',
        type=str,
        default='yolov8n.pt',
        help='Pretrained weights to start from'
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if data YAML exists
    if not Path(args.data_yaml).exists():
        print(f"Error: Data YAML not found: {args.data_yaml}")
        print("\nPlease create a YOLO dataset with the following structure:")
        print("  images/train/  - training images")
        print("  images/val/    - validation images")
        print("  labels/train/  - training labels (YOLO format)")
        print("  labels/val/    - validation labels (YOLO format)")
        print("\nOr run this script to create a template YAML:")
        print(f"  python -c \"from src.models.plate_detector import create_yolo_dataset_yaml; "
              f"create_yolo_dataset_yaml('images/train', 'images/val', '{args.data_yaml}')\"")
        sys.exit(1)

    # Create detector
    print("Initializing plate detector...")
    detector = PlateDetector(
        model_path=args.pretrained,
        device=args.device
    )

    # Train
    print(f"Training on {args.device}...")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")

    results = detector.train(
        data_yaml=args.data_yaml,
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch_size,
        project=str(output_dir),
        name='training',
        patience=20,
        save=True,
        plots=True
    )

    print("\nTraining complete!")
    print(f"Best model saved to: {output_dir}/training/weights/best.pt")


if __name__ == '__main__':
    main()
