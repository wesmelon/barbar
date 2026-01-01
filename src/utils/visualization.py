"""Visualization utilities for displaying results"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
import mediapipe as mp


def draw_pose_landmarks(
    frame: np.ndarray,
    landmarks,
    connections=None
) -> np.ndarray:
    """Draw pose landmarks on a frame

    Args:
        frame: Input frame (BGR)
        landmarks: MediaPipe pose landmarks
        connections: Landmark connections to draw

    Returns:
        Frame with landmarks drawn
    """
    if landmarks is None:
        return frame

    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    annotated_frame = frame.copy()

    if connections is None:
        connections = mp_pose.POSE_CONNECTIONS

    mp_drawing.draw_landmarks(
        annotated_frame,
        landmarks,
        connections,
        mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
        mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=1)
    )

    return annotated_frame


def draw_plate_detections(
    frame: np.ndarray,
    detections: List[Dict],
    show_weight: bool = True
) -> np.ndarray:
    """Draw plate detections on a frame

    Args:
        frame: Input frame (BGR)
        detections: List of detection dicts with 'bbox', 'color', 'weight', 'confidence'
        show_weight: Whether to show weight labels

    Returns:
        Frame with detections drawn
    """
    annotated_frame = frame.copy()

    color_map = {
        'red': (0, 0, 255),
        'blue': (255, 0, 0),
        'yellow': (0, 255, 255),
        'green': (0, 255, 0),
        'white_small': (255, 255, 255),
        'black_small': (0, 0, 0),
    }

    for det in detections:
        bbox = det['bbox']  # (x1, y1, x2, y2)
        color_name = det['color']
        weight = det.get('weight', 0)
        conf = det.get('confidence', 0)

        # Get color for drawing
        draw_color = color_map.get(color_name, (128, 128, 128))

        # Draw bounding box
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), draw_color, 2)

        # Draw label
        if show_weight:
            label = f"{color_name}: {weight}kg ({conf:.2f})"
        else:
            label = f"{color_name} ({conf:.2f})"

        # Background for text
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            annotated_frame,
            (x1, y1 - text_height - 4),
            (x1 + text_width, y1),
            draw_color,
            -1
        )

        # Text
        cv2.putText(
            annotated_frame,
            label,
            (x1, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    return annotated_frame


def draw_lift_prediction(
    frame: np.ndarray,
    lift_type: str,
    confidence: float,
    total_weight: Optional[float] = None,
    position: Tuple[int, int] = (10, 30)
) -> np.ndarray:
    """Draw lift prediction on frame

    Args:
        frame: Input frame
        lift_type: Predicted lift type
        confidence: Prediction confidence
        total_weight: Total detected weight (optional)
        position: Text position (x, y)

    Returns:
        Annotated frame
    """
    annotated_frame = frame.copy()
    x, y = position

    # Draw lift type
    text = f"Lift: {lift_type.upper()} ({confidence:.2%})"
    cv2.putText(
        annotated_frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    # Draw weight if available
    if total_weight is not None:
        weight_text = f"Weight: {total_weight:.1f} kg"
        cv2.putText(
            annotated_frame,
            weight_text,
            (x, y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2
        )

    return annotated_frame


def create_summary_video(
    input_video_path: str,
    output_video_path: str,
    predictions: List[Dict],
    fps: Optional[int] = None
) -> None:
    """Create an annotated video with predictions

    Args:
        input_video_path: Path to input video
        output_video_path: Path to save annotated video
        predictions: List of per-frame predictions
        fps: Output FPS (uses input FPS if None)
    """
    cap = cv2.VideoCapture(input_video_path)

    if fps is None:
        fps = int(cap.get(cv2.CAP_PROP_FPS))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx < len(predictions):
            pred = predictions[frame_idx]

            # Draw pose if available
            if 'landmarks' in pred:
                frame = draw_pose_landmarks(frame, pred['landmarks'])

            # Draw plates if available
            if 'plates' in pred:
                frame = draw_plate_detections(frame, pred['plates'])

            # Draw lift prediction
            if 'lift_type' in pred:
                frame = draw_lift_prediction(
                    frame,
                    pred['lift_type'],
                    pred.get('confidence', 0),
                    pred.get('total_weight')
                )

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()


def create_results_summary(
    predictions: List[Dict],
    output_path: str
) -> None:
    """Create a visual summary of analysis results

    Args:
        predictions: List of predictions
        output_path: Path to save summary image
    """
    import matplotlib.pyplot as plt
    from collections import Counter

    # Extract lift types
    lift_types = [p.get('lift_type', 'unknown') for p in predictions if 'lift_type' in p]
    lift_counter = Counter(lift_types)

    # Extract weights
    weights = [p.get('total_weight', 0) for p in predictions if 'total_weight' in p]

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Lift type distribution
    if lift_counter:
        axes[0].bar(lift_counter.keys(), lift_counter.values())
        axes[0].set_title('Lift Type Distribution')
        axes[0].set_xlabel('Lift Type')
        axes[0].set_ylabel('Frame Count')
        axes[0].tick_params(axis='x', rotation=45)

    # Weight over time
    if weights:
        axes[1].plot(weights)
        axes[1].set_title('Detected Weight Over Time')
        axes[1].set_xlabel('Frame')
        axes[1].set_ylabel('Weight (kg)')
        axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
