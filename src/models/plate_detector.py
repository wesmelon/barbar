"""Plate detection models for identifying and classifying weightlifting plates"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import torch

from ..utils.config import PLATE_COLORS, PLATE_WEIGHTS


class ColorBasedPlateDetector:
    """Detect plates using color-based segmentation"""

    def __init__(
        self,
        min_area: int = 500,
        max_area: int = 50000,
        confidence_threshold: float = 0.3
    ):
        """
        Args:
            min_area: Minimum contour area for plate detection
            max_area: Maximum contour area for plate detection
            confidence_threshold: Minimum confidence for detection
        """
        self.min_area = min_area
        self.max_area = max_area
        self.confidence_threshold = confidence_threshold

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """Detect plates in a frame

        Args:
            frame: Input frame (BGR format)

        Returns:
            List of detections with bbox, color, weight, confidence
        """
        detections = []

        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Detect each color
        for color_name, color_range in PLATE_COLORS.items():
            masks = []

            # Some colors (like red) wrap around the hue spectrum
            if 'lower1' in color_range:
                mask1 = cv2.inRange(
                    hsv,
                    np.array(color_range['lower1']),
                    np.array(color_range['upper1'])
                )
                mask2 = cv2.inRange(
                    hsv,
                    np.array(color_range['lower2']),
                    np.array(color_range['upper2'])
                )
                mask = cv2.bitwise_or(mask1, mask2)
            else:
                mask = cv2.inRange(
                    hsv,
                    np.array(color_range['lower']),
                    np.array(color_range['upper'])
                )

            # Morphological operations to clean up mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            # Find contours
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            # Process each contour
            for contour in contours:
                area = cv2.contourArea(contour)

                if self.min_area <= area <= self.max_area:
                    # Get bounding box
                    x, y, w, h = cv2.boundingRect(contour)

                    # Calculate confidence based on shape circularity
                    # Plates are circular/elliptical
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                    else:
                        circularity = 0

                    confidence = min(circularity, 1.0)

                    if confidence >= self.confidence_threshold:
                        # Get weight for this color
                        weight = PLATE_WEIGHTS.get(color_name, 0)

                        detection = {
                            'bbox': (x, y, x + w, y + h),
                            'color': color_name,
                            'weight': weight,
                            'confidence': confidence,
                            'area': area
                        }
                        detections.append(detection)

        return detections

    def detect_and_count_plates(
        self,
        frame: np.ndarray
    ) -> Tuple[List[Dict], float]:
        """Detect plates and estimate total weight

        Args:
            frame: Input frame

        Returns:
            detections: List of plate detections
            total_weight: Estimated total weight (one side only)
        """
        detections = self.detect(frame)

        # Group by color and count
        color_counts = {}
        for det in detections:
            color = det['color']
            color_counts[color] = color_counts.get(color, 0) + 1

        # Calculate weight (assumes we see one side)
        total_weight = 0
        for color, count in color_counts.items():
            weight_per_plate = PLATE_WEIGHTS.get(color, 0)
            # Take the most common count (mode) as the number of plates
            total_weight += weight_per_plate * count

        return detections, total_weight


class PlateDetector:
    """Advanced plate detector using deep learning (YOLO-based)"""

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = 'cuda'
    ):
        """
        Args:
            model_path: Path to trained YOLO model (uses pretrained if None)
            conf_threshold: Confidence threshold
            iou_threshold: IOU threshold for NMS
            device: Device to run on ('cuda' or 'cpu')
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

        # Initialize YOLO model
        try:
            from ultralytics import YOLO

            if model_path and Path(model_path).exists():
                self.model = YOLO(model_path)
            else:
                # Use base model for transfer learning
                self.model = YOLO('yolov8n.pt')

            self.model.to(device)
            self.use_yolo = True

        except ImportError:
            print("Warning: ultralytics not installed. Falling back to color-based detection.")
            self.use_yolo = False
            self.color_detector = ColorBasedPlateDetector()

        # Plate color classes (for YOLO training)
        self.class_names = list(PLATE_WEIGHTS.keys())

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """Detect plates in frame

        Args:
            frame: Input frame (BGR)

        Returns:
            List of detections
        """
        if not self.use_yolo:
            return self.color_detector.detect(frame)

        # Run YOLO inference
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )

        detections = []

        if len(results) > 0:
            result = results[0]

            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for box, conf, cls_id in zip(boxes, confidences, class_ids):
                    if cls_id < len(self.class_names):
                        color = self.class_names[cls_id]
                        weight = PLATE_WEIGHTS.get(color, 0)

                        detection = {
                            'bbox': tuple(box),
                            'color': color,
                            'weight': weight,
                            'confidence': float(conf),
                        }
                        detections.append(detection)

        return detections

    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        imgsz: int = 640,
        batch: int = 16,
        **kwargs
    ):
        """Train the YOLO model

        Args:
            data_yaml: Path to dataset YAML config
            epochs: Number of training epochs
            imgsz: Input image size
            batch: Batch size
            **kwargs: Additional training arguments
        """
        if not self.use_yolo:
            raise RuntimeError("YOLO not available for training")

        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=self.device,
            **kwargs
        )

        return results

    def save(self, path: str):
        """Save model weights"""
        if self.use_yolo:
            self.model.save(path)


def create_yolo_dataset_yaml(
    train_images: str,
    val_images: str,
    output_path: str,
    class_names: Optional[List[str]] = None
) -> None:
    """Create YAML config for YOLO training

    Args:
        train_images: Path to training images directory
        val_images: Path to validation images directory
        output_path: Where to save YAML file
        class_names: List of class names
    """
    if class_names is None:
        class_names = list(PLATE_WEIGHTS.keys())

    yaml_content = f"""# Plate Detection Dataset
path: .
train: {train_images}
val: {val_images}

# Classes
names:
"""

    for idx, name in enumerate(class_names):
        yaml_content += f"  {idx}: {name}\n"

    with open(output_path, 'w') as f:
        f.write(yaml_content)

    print(f"Created YOLO dataset config at {output_path}")
