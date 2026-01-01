"""Lift classification using pose estimation and temporal modeling"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, List, Dict, Tuple
import mediapipe as mp

from ..utils.config import LIFT_TYPES, LIFT_CLASSIFIER_CONFIG, POSE_CONFIG


class PoseFeatureExtractor:
    """Extract pose features from video frames using MediaPipe"""

    def __init__(
        self,
        model_complexity: int = POSE_CONFIG['model_complexity'],
        min_detection_confidence: float = POSE_CONFIG['min_detection_confidence'],
        min_tracking_confidence: float = POSE_CONFIG['min_tracking_confidence']
    ):
        """
        Args:
            model_complexity: MediaPipe model complexity (0, 1, or 2)
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
        """
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # Relevant landmarks for weightlifting
        self.landmark_indices = [
            0,   # nose
            11, 12,  # shoulders
            13, 14,  # elbows
            15, 16,  # wrists
            23, 24,  # hips
            25, 26,  # knees
            27, 28,  # ankles
        ]

    def extract_pose_sequence(
        self,
        frames: np.ndarray
    ) -> Tuple[Optional[np.ndarray], List]:
        """Extract pose landmarks from video frames

        Args:
            frames: Array of frames (T, H, W, 3) in RGB format

        Returns:
            pose_sequence: Array of shape (T, num_landmarks, 3) or None
            landmarks_list: List of landmark objects for visualization
        """
        pose_sequence = []
        landmarks_list = []

        for frame in frames:
            # Process frame
            results = self.pose.process(frame)

            if results.pose_landmarks:
                # Extract landmark coordinates
                landmarks = []
                for idx in self.landmark_indices:
                    lm = results.pose_landmarks.landmark[idx]
                    landmarks.append([lm.x, lm.y, lm.z])

                pose_sequence.append(landmarks)
                landmarks_list.append(results.pose_landmarks)
            else:
                # No pose detected, use zeros
                pose_sequence.append(
                    np.zeros((len(self.landmark_indices), 3))
                )
                landmarks_list.append(None)

        if len(pose_sequence) == 0:
            return None, landmarks_list

        pose_sequence = np.array(pose_sequence)
        return pose_sequence, landmarks_list

    def extract_pose_features(
        self,
        pose_sequence: np.ndarray
    ) -> np.ndarray:
        """Extract engineered features from pose sequence

        Args:
            pose_sequence: Pose landmarks (T, num_landmarks, 3)

        Returns:
            features: Feature vector
        """
        features = []

        # Temporal features
        # 1. Velocity (first derivative)
        velocity = np.diff(pose_sequence, axis=0)
        features.append(np.mean(np.abs(velocity), axis=(0, 1)))
        features.append(np.std(velocity, axis=(0, 1)))

        # 2. Acceleration (second derivative)
        acceleration = np.diff(velocity, axis=0)
        features.append(np.mean(np.abs(acceleration), axis=(0, 1)))

        # Spatial features
        # 3. Body angles (hip, knee, elbow angles over time)
        angles = self._compute_joint_angles(pose_sequence)
        features.append(np.mean(angles, axis=0))
        features.append(np.std(angles, axis=0))
        features.append(np.min(angles, axis=0))
        features.append(np.max(angles, axis=0))

        # 4. Vertical displacement (for detecting pulls vs full lifts)
        hip_y = pose_sequence[:, 7:9, 1]  # Hip y-coordinates
        vertical_range = np.max(hip_y) - np.min(hip_y)
        features.append([vertical_range])

        return np.concatenate([f.flatten() for f in features])

    def _compute_joint_angles(
        self,
        pose_sequence: np.ndarray
    ) -> np.ndarray:
        """Compute joint angles over time

        Args:
            pose_sequence: Pose landmarks (T, num_landmarks, 3)

        Returns:
            angles: Array of angles (T, num_angles)
        """
        angles_over_time = []

        for pose in pose_sequence:
            angles = []

            # Hip angle (shoulder-hip-knee)
            # Left side
            if len(pose) >= 11:
                shoulder = pose[1]  # left shoulder
                hip = pose[7]       # left hip
                knee = pose[9]      # left knee
                angle = self._compute_angle(shoulder, hip, knee)
                angles.append(angle)

            # Knee angle (hip-knee-ankle)
            if len(pose) >= 11:
                hip = pose[7]
                knee = pose[9]
                ankle = pose[11]
                angle = self._compute_angle(hip, knee, ankle)
                angles.append(angle)

            # Elbow angle (shoulder-elbow-wrist)
            if len(pose) >= 7:
                shoulder = pose[1]
                elbow = pose[3]
                wrist = pose[5]
                angle = self._compute_angle(shoulder, elbow, wrist)
                angles.append(angle)

            angles_over_time.append(angles if angles else [0, 0, 0])

        return np.array(angles_over_time)

    def _compute_angle(
        self,
        point1: np.ndarray,
        point2: np.ndarray,
        point3: np.ndarray
    ) -> float:
        """Compute angle between three points

        Args:
            point1, point2, point3: 3D points

        Returns:
            Angle in degrees
        """
        vector1 = point1[:2] - point2[:2]
        vector2 = point3[:2] - point2[:2]

        cos_angle = np.dot(vector1, vector2) / (
            np.linalg.norm(vector1) * np.linalg.norm(vector2) + 1e-6
        )
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle) * 180 / np.pi

        return angle

    def close(self):
        """Release MediaPipe resources"""
        self.pose.close()


class LiftClassifier(nn.Module):
    """Neural network for lift classification from pose sequences"""

    def __init__(
        self,
        num_landmarks: int = 13,
        num_classes: int = len(LIFT_TYPES),
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3
    ):
        """
        Args:
            num_landmarks: Number of pose landmarks
            num_classes: Number of lift types
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super().__init__()

        self.num_landmarks = num_landmarks
        self.num_classes = num_classes

        # Input: (batch, seq_len, num_landmarks * 3)
        input_size = num_landmarks * 3

        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(
        self,
        pose_sequence: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass

        Args:
            pose_sequence: (batch, seq_len, num_landmarks, 3)
            lengths: Actual sequence lengths (for packing)

        Returns:
            logits: (batch, num_classes)
        """
        batch_size, seq_len, num_landmarks, _ = pose_sequence.shape

        # Reshape to (batch, seq_len, num_landmarks * 3)
        x = pose_sequence.reshape(batch_size, seq_len, -1)

        # LSTM
        if lengths is not None:
            # Pack sequence for variable lengths
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            lstm_out, _ = self.lstm(x)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                lstm_out, batch_first=True
            )
        else:
            lstm_out, _ = self.lstm(x)

        # Attention pooling
        attention_weights = self.attention(lstm_out)  # (batch, seq_len, 1)
        attention_weights = torch.softmax(attention_weights, dim=1)
        context = torch.sum(lstm_out * attention_weights, dim=1)  # (batch, hidden*2)

        # Classification
        logits = self.classifier(context)

        return logits

    def predict(
        self,
        pose_sequence: np.ndarray,
        device: str = 'cuda'
    ) -> Tuple[str, float, np.ndarray]:
        """Predict lift type from pose sequence

        Args:
            pose_sequence: Pose landmarks (T, num_landmarks, 3)
            device: Device to run on

        Returns:
            lift_type: Predicted lift type
            confidence: Prediction confidence
            probabilities: Class probabilities
        """
        self.eval()

        # Convert to tensor
        x = torch.from_numpy(pose_sequence).float().unsqueeze(0)  # (1, T, L, 3)
        x = x.to(device)

        with torch.no_grad():
            logits = self.forward(x)
            probabilities = torch.softmax(logits, dim=1)
            confidence, pred_idx = torch.max(probabilities, dim=1)

        pred_idx = pred_idx.item()
        confidence = confidence.item()
        probabilities = probabilities.cpu().numpy()[0]

        lift_type = LIFT_TYPES[pred_idx]

        return lift_type, confidence, probabilities


def create_lift_classifier(
    pretrained_path: Optional[str] = None,
    device: str = 'cuda'
) -> LiftClassifier:
    """Create lift classifier model

    Args:
        pretrained_path: Path to pretrained weights
        device: Device to load on

    Returns:
        model: LiftClassifier instance
    """
    model = LiftClassifier()

    if pretrained_path:
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict)

    model = model.to(device)
    return model
