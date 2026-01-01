"""Weight estimation from plate detections"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter

from ..utils.config import PLATE_WEIGHTS, BARBELL_WEIGHT, BARBELL_WEIGHT_WOMEN


class WeightEstimator:
    """Estimate total barbell weight from plate detections"""

    def __init__(
        self,
        barbell_weight: float = BARBELL_WEIGHT,
        side_detection_mode: str = 'both',
        temporal_smoothing: bool = True,
        smoothing_window: int = 5
    ):
        """
        Args:
            barbell_weight: Weight of the empty barbell (kg)
            side_detection_mode: 'both', 'single', or 'auto'
            temporal_smoothing: Apply temporal smoothing across frames
            smoothing_window: Number of frames for smoothing
        """
        self.barbell_weight = barbell_weight
        self.side_detection_mode = side_detection_mode
        self.temporal_smoothing = temporal_smoothing
        self.smoothing_window = smoothing_window
        self.weight_history = []

    def estimate_from_detections(
        self,
        detections: List[Dict],
        frame_width: Optional[int] = None
    ) -> Tuple[float, Dict]:
        """Estimate weight from plate detections

        Args:
            detections: List of plate detections
            frame_width: Width of frame (for side detection)

        Returns:
            total_weight: Estimated total weight
            details: Dictionary with detailed breakdown
        """
        if not detections:
            return self.barbell_weight, {'plates': {}, 'sides': 0}

        # Group plates by color
        plate_counts = Counter([d['color'] for d in detections])

        # Determine if we're seeing both sides or one side
        num_sides = self._determine_sides(detections, frame_width)

        # Calculate plate weight
        plate_weight = 0
        for color, count in plate_counts.items():
            weight_per_plate = PLATE_WEIGHTS.get(color, 0)

            if num_sides == 1:
                # Seeing one side, double for both sides
                plate_weight += weight_per_plate * count * 2
            else:
                # Seeing both sides
                plate_weight += weight_per_plate * count

        # Total weight
        total_weight = self.barbell_weight + plate_weight

        # Apply temporal smoothing
        if self.temporal_smoothing:
            self.weight_history.append(total_weight)
            if len(self.weight_history) > self.smoothing_window:
                self.weight_history.pop(0)
            total_weight = np.median(self.weight_history)

        details = {
            'plates': dict(plate_counts),
            'sides': num_sides,
            'plate_weight': plate_weight,
            'barbell_weight': self.barbell_weight,
        }

        return total_weight, details

    def _determine_sides(
        self,
        detections: List[Dict],
        frame_width: Optional[int]
    ) -> int:
        """Determine if we're seeing one or both sides of the barbell

        Args:
            detections: Plate detections
            frame_width: Frame width

        Returns:
            Number of sides visible (1 or 2)
        """
        if self.side_detection_mode == 'single':
            return 1
        elif self.side_detection_mode == 'both':
            return 2

        # Auto mode: use spatial clustering
        if frame_width is None:
            # Default to both sides
            return 2

        # Get x-coordinates of plate centers
        x_coords = []
        for det in detections:
            bbox = det['bbox']
            x_center = (bbox[0] + bbox[2]) / 2
            x_coords.append(x_center)

        if len(x_coords) < 2:
            return 1

        # Check if plates are clustered on both sides
        x_coords = np.array(x_coords)
        left_plates = np.sum(x_coords < frame_width / 2)
        right_plates = np.sum(x_coords >= frame_width / 2)

        # If plates on both sides, likely seeing both sides
        if left_plates > 0 and right_plates > 0:
            return 2
        else:
            return 1

    def estimate_from_colors(
        self,
        colors: List[str],
        counts: Optional[List[int]] = None
    ) -> float:
        """Estimate weight from color list (for manual labeling)

        Args:
            colors: List of plate colors (e.g., ['red', 'blue', 'blue'])
            counts: Optional counts for each color

        Returns:
            Total estimated weight
        """
        if counts is None:
            counts = [1] * len(colors)

        plate_weight = 0
        for color, count in zip(colors, counts):
            weight = PLATE_WEIGHTS.get(color, 0)
            # Assume we're specifying one side, so multiply by 2
            plate_weight += weight * count * 2

        return self.barbell_weight + plate_weight

    def reset_history(self):
        """Reset temporal smoothing history"""
        self.weight_history = []

    def get_standard_loadings(self) -> Dict[float, List[str]]:
        """Get common plate loadings for standard weights

        Returns:
            Dictionary mapping weights to plate combinations
        """
        # Common Olympic weightlifting weights
        loadings = {
            60: ['green', 'green'],  # 20 + 2x(10x2)
            80: ['blue', 'blue'],    # 20 + 2x(20x2)
            100: ['red', 'red'],     # 20 + 2x(25x2)
            120: ['red', 'red', 'green', 'green'],  # 20 + 2x(35x2)
            140: ['red', 'red', 'blue', 'blue'],     # 20 + 2x(45x2)
            160: ['red', 'red', 'red', 'red'],       # 20 + 2x(50x2)
        }
        return loadings

    def suggest_plates(self, target_weight: float) -> List[str]:
        """Suggest plate combination for target weight

        Args:
            target_weight: Desired total weight

        Returns:
            List of plate colors for one side
        """
        remaining = (target_weight - self.barbell_weight) / 2

        plates = []
        # Sort plates by weight (descending)
        sorted_plates = sorted(
            PLATE_WEIGHTS.items(),
            key=lambda x: x[1],
            reverse=True
        )

        for color, weight in sorted_plates:
            while remaining >= weight:
                plates.append(color)
                remaining -= weight

        return plates

    def validate_weight(
        self,
        detected_weight: float,
        tolerance: float = 2.5
    ) -> Tuple[bool, Optional[float]]:
        """Validate if detected weight matches a standard loading

        Args:
            detected_weight: Detected weight
            tolerance: Allowed tolerance in kg

        Returns:
            is_valid: Whether weight seems valid
            nearest_standard: Nearest standard weight
        """
        # Standard increments (usually 2.5kg or 5kg)
        standard_weights = np.arange(
            self.barbell_weight,
            200,
            2.5
        )

        # Find nearest standard weight
        differences = np.abs(standard_weights - detected_weight)
        nearest_idx = np.argmin(differences)
        nearest_weight = standard_weights[nearest_idx]
        difference = differences[nearest_idx]

        is_valid = difference <= tolerance

        return is_valid, nearest_weight if is_valid else None
