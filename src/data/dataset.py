"""PyTorch dataset for lift classification"""

import json
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, List
from torch.utils.data import Dataset
import cv2

from .video_loader import extract_frames
from ..utils.config import LIFT_TYPES, LIFT_CLASSIFIER_CONFIG


class LiftDataset(Dataset):
    """Dataset for lift classification training"""

    def __init__(
        self,
        data_dir: str,
        annotations_file: str,
        num_frames: int = 32,
        transform=None,
        split: str = 'train'
    ):
        """
        Args:
            data_dir: Directory containing video files
            annotations_file: JSON file with annotations
            num_frames: Number of frames to extract per video
            transform: Optional transform to apply
            split: 'train', 'val', or 'test'
        """
        self.data_dir = Path(data_dir)
        self.num_frames = num_frames
        self.transform = transform
        self.split = split

        # Load annotations
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)

        # Filter by split if specified
        if split in self.annotations:
            self.samples = self.annotations[split]
        else:
            self.samples = self.annotations

        # Create label mapping
        self.label_to_idx = {label: idx for idx, label in enumerate(LIFT_TYPES)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}

        print(f"Loaded {len(self.samples)} samples for {split} split")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        """Get a sample

        Returns:
            frames: Tensor of shape (T, C, H, W)
            label: Class label index
            metadata: Dictionary with additional info
        """
        sample = self.samples[idx]

        video_path = self.data_dir / sample['video_path']
        lift_type = sample['lift_type']
        label = self.label_to_idx[lift_type]

        # Load frames
        frames = extract_frames(video_path, num_frames=self.num_frames, method='uniform')

        # Convert to RGB and normalize
        frames = frames[..., ::-1]  # BGR to RGB
        frames = frames.astype(np.float32) / 255.0

        # Apply transforms
        if self.transform:
            frames = self.transform(frames)

        # Convert to tensor (T, H, W, C) -> (T, C, H, W)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)

        metadata = {
            'video_path': str(video_path),
            'lift_type': lift_type,
            'weight': sample.get('weight', None),
            'idx': idx
        }

        return frames, label, metadata


class PlateDetectionDataset(Dataset):
    """Dataset for plate detection training (YOLO format)"""

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        transform=None
    ):
        """
        Args:
            images_dir: Directory with training images
            labels_dir: Directory with YOLO format labels
            transform: Albumentations transform
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.transform = transform

        # Find all images
        self.image_paths = sorted(list(self.images_dir.glob('*.jpg')) +
                                   list(self.images_dir.glob('*.png')))

        print(f"Found {len(self.image_paths)} images for plate detection")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        """Get a sample for plate detection"""
        img_path = self.image_paths[idx]
        label_path = self.labels_dir / f"{img_path.stem}.txt"

        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load labels (YOLO format: class x_center y_center width height)
        bboxes = []
        class_labels = []

        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_labels.append(int(parts[0]))
                        bboxes.append([float(x) for x in parts[1:]])

        # Apply transforms
        if self.transform:
            transformed = self.transform(
                image=image,
                bboxes=bboxes,
                class_labels=class_labels
            )
            image = transformed['image']
            bboxes = transformed['bboxes']
            class_labels = transformed['class_labels']

        return {
            'image': image,
            'bboxes': bboxes,
            'class_labels': class_labels,
            'image_path': str(img_path)
        }


def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, torch.Tensor, List[Dict]]:
    """Collate function for DataLoader

    Args:
        batch: List of (frames, label, metadata) tuples

    Returns:
        Batched frames, labels, and metadata
    """
    frames_list = []
    labels_list = []
    metadata_list = []

    for frames, label, metadata in batch:
        frames_list.append(frames)
        labels_list.append(label)
        metadata_list.append(metadata)

    frames_batch = torch.stack(frames_list)
    labels_batch = torch.tensor(labels_list, dtype=torch.long)

    return frames_batch, labels_batch, metadata_list


def create_train_val_split(
    annotations: List[Dict],
    train_ratio: float = 0.8,
    random_seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """Split annotations into train and validation sets

    Args:
        annotations: List of annotation dictionaries
        train_ratio: Ratio of training samples
        random_seed: Random seed for reproducibility

    Returns:
        train_samples, val_samples
    """
    np.random.seed(random_seed)

    indices = np.random.permutation(len(annotations))
    split_idx = int(len(annotations) * train_ratio)

    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]

    train_samples = [annotations[i] for i in train_indices]
    val_samples = [annotations[i] for i in val_indices]

    return train_samples, val_samples
