"""End-to-end inference pipeline for weightlifting video analysis"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Optional, Dict, List, Union
from tqdm import tqdm
import json

from ..data.video_loader import VideoLoader, get_video_info
from ..models.plate_detector import PlateDetector, ColorBasedPlateDetector
from ..models.lift_classifier import LiftClassifier, PoseFeatureExtractor
from ..models.weight_estimator import WeightEstimator
from ..utils.visualization import (
    draw_pose_landmarks,
    draw_plate_detections,
    draw_lift_prediction,
    create_summary_video
)


class WeightliftingPipeline:
    """End-to-end pipeline for analyzing weightlifting videos"""

    def __init__(
        self,
        lift_classifier_path: Optional[str] = None,
        plate_detector_path: Optional[str] = None,
        use_color_detection: bool = True,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Args:
            lift_classifier_path: Path to trained lift classifier
            plate_detector_path: Path to trained plate detector
            use_color_detection: Use color-based detection (faster, no training needed)
            device: Device to run models on
        """
        self.device = device

        # Initialize pose feature extractor
        self.pose_extractor = PoseFeatureExtractor()

        # Initialize lift classifier
        if lift_classifier_path and Path(lift_classifier_path).exists():
            self.lift_classifier = LiftClassifier()
            state_dict = torch.load(lift_classifier_path, map_location=device)
            self.lift_classifier.load_state_dict(state_dict)
            self.lift_classifier.to(device)
            self.lift_classifier.eval()
        else:
            print("Warning: No lift classifier model provided. Using rule-based classification.")
            self.lift_classifier = None

        # Initialize plate detector
        if use_color_detection:
            self.plate_detector = ColorBasedPlateDetector()
        else:
            self.plate_detector = PlateDetector(
                model_path=plate_detector_path,
                device=device
            )

        # Initialize weight estimator
        self.weight_estimator = WeightEstimator()

        # Video loader
        self.video_loader = VideoLoader(target_fps=30)

    def process_video(
        self,
        video_path: Union[str, Path],
        output_video_path: Optional[str] = None,
        output_json_path: Optional[str] = None,
        visualize: bool = True,
        sample_rate: int = 1
    ) -> Dict:
        """Process a weightlifting video

        Args:
            video_path: Path to input video
            output_video_path: Path to save annotated video
            output_json_path: Path to save results JSON
            visualize: Whether to create visualizations
            sample_rate: Process every Nth frame for efficiency

        Returns:
            results: Dictionary with analysis results
        """
        video_path = Path(video_path)
        print(f"Processing video: {video_path}")

        # Load video
        frames, metadata = self.video_loader.load_video(video_path)
        print(f"Loaded {len(frames)} frames at {metadata['effective_fps']:.1f} fps")

        # Process frames
        frame_results = []
        pose_sequences = []
        all_landmarks = []

        print("Analyzing frames...")
        for i in tqdm(range(0, len(frames), sample_rate)):
            frame = frames[i]

            # Convert BGR to RGB for pose estimation
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Extract pose
            pose_sequence, landmarks = self.pose_extractor.extract_pose_sequence(
                frame_rgb[np.newaxis, ...]
            )

            # Detect plates
            plate_detections = self.plate_detector.detect(frame)

            # Estimate weight
            total_weight, weight_details = self.weight_estimator.estimate_from_detections(
                plate_detections,
                frame_width=metadata['width']
            )

            # Store results
            frame_result = {
                'frame_idx': i,
                'plates': plate_detections,
                'total_weight': total_weight,
                'weight_details': weight_details,
                'has_pose': pose_sequence is not None,
                'landmarks': landmarks[0] if landmarks else None
            }

            frame_results.append(frame_result)

            if pose_sequence is not None:
                pose_sequences.append(pose_sequence[0])

            all_landmarks.append(landmarks[0] if landmarks else None)

        # Classify lift type
        lift_type = "unknown"
        lift_confidence = 0.0
        lift_probabilities = None

        if len(pose_sequences) > 0:
            pose_sequences = np.array(pose_sequences)

            if self.lift_classifier is not None:
                lift_type, lift_confidence, lift_probabilities = self.lift_classifier.predict(
                    pose_sequences,
                    device=self.device
                )
            else:
                # Rule-based classification fallback
                lift_type, lift_confidence = self._rule_based_classification(pose_sequences)

        # Get most common weight
        weights = [fr['total_weight'] for fr in frame_results if fr['total_weight'] > 0]
        if weights:
            # Use median weight
            estimated_weight = np.median(weights)
        else:
            estimated_weight = 20.0  # Just the bar

        # Compile results
        results = {
            'video_path': str(video_path),
            'metadata': metadata,
            'lift_type': lift_type,
            'lift_confidence': float(lift_confidence),
            'lift_probabilities': lift_probabilities.tolist() if lift_probabilities is not None else None,
            'estimated_weight': float(estimated_weight),
            'frame_results': frame_results,
            'num_frames_analyzed': len(frame_results),
        }

        # Save results
        if output_json_path:
            self._save_results(results, output_json_path)

        # Create annotated video
        if visualize and output_video_path:
            self._create_annotated_video(
                frames,
                frame_results,
                all_landmarks,
                lift_type,
                lift_confidence,
                estimated_weight,
                output_video_path,
                metadata['effective_fps']
            )

        return results

    def _rule_based_classification(
        self,
        pose_sequences: np.ndarray
    ) -> tuple:
        """Simple rule-based lift classification

        Args:
            pose_sequences: Pose landmarks over time

        Returns:
            lift_type, confidence
        """
        # Analyze vertical movement patterns
        # Hip vertical position
        hip_y = pose_sequences[:, 7, 1]  # Assuming hip is at index 7

        # Range of vertical motion
        vertical_range = np.max(hip_y) - np.min(hip_y)

        # Wrist vertical position
        wrist_y = pose_sequences[:, 5, 1]  # Assuming wrist at index 5

        # Maximum wrist height
        max_wrist_height = np.min(wrist_y)  # Lower y = higher in image

        # Simple heuristics
        if vertical_range < 0.2:
            # Limited vertical movement = deadlift or pull
            if max_wrist_height > 0.4:
                return "deadlift", 0.6
            else:
                return "clean_pull", 0.6
        else:
            # Full movement
            if max_wrist_height < 0.2:
                # Bar goes overhead = snatch or jerk
                # Check if it's explosive (snatch) or has a dip (jerk)
                return "snatch", 0.5
            else:
                # Bar at shoulder height = clean
                return "clean", 0.6

    def _create_annotated_video(
        self,
        frames: np.ndarray,
        frame_results: List[Dict],
        landmarks_list: List,
        lift_type: str,
        lift_confidence: float,
        estimated_weight: float,
        output_path: str,
        fps: float
    ):
        """Create annotated video with visualizations"""
        print(f"Creating annotated video: {output_path}")

        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, int(fps), (width, height))

        for i, frame in enumerate(tqdm(frames, desc="Rendering")):
            annotated_frame = frame.copy()

            # Find matching frame result
            frame_result = None
            for fr in frame_results:
                if fr['frame_idx'] == i:
                    frame_result = fr
                    break

            if frame_result:
                # Draw plates
                if frame_result['plates']:
                    annotated_frame = draw_plate_detections(
                        annotated_frame,
                        frame_result['plates']
                    )

                # Draw pose
                if i < len(landmarks_list) and landmarks_list[i]:
                    annotated_frame = draw_pose_landmarks(
                        annotated_frame,
                        landmarks_list[i]
                    )

            # Draw overall prediction
            annotated_frame = draw_lift_prediction(
                annotated_frame,
                lift_type,
                lift_confidence,
                estimated_weight
            )

            out.write(annotated_frame)

        out.release()
        print(f"Saved annotated video to {output_path}")

    def _save_results(self, results: Dict, output_path: str):
        """Save results to JSON"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Remove non-serializable fields
        serializable_results = results.copy()
        for fr in serializable_results['frame_results']:
            fr['landmarks'] = None  # Remove MediaPipe landmarks

        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"Saved results to {output_path}")

    def close(self):
        """Release resources"""
        self.pose_extractor.close()


def process_video(
    video_path: str,
    output_dir: Optional[str] = None,
    **kwargs
) -> Dict:
    """Convenience function to process a single video

    Args:
        video_path: Path to video
        output_dir: Directory for outputs (creates if needed)
        **kwargs: Additional arguments for pipeline

    Returns:
        results: Analysis results
    """
    video_path = Path(video_path)

    if output_dir is None:
        output_dir = Path('outputs')

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set output paths
    output_video_path = output_dir / f"{video_path.stem}_annotated.mp4"
    output_json_path = output_dir / f"{video_path.stem}_results.json"

    # Create pipeline
    pipeline = WeightliftingPipeline(**kwargs)

    # Process
    results = pipeline.process_video(
        video_path,
        output_video_path=str(output_video_path),
        output_json_path=str(output_json_path),
        visualize=True
    )

    pipeline.close()

    return results
