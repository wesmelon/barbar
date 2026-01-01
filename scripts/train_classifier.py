#!/usr/bin/env python
"""Train the lift classification model"""

import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import LiftDataset, collate_fn
from src.models.lift_classifier import LiftClassifier, PoseFeatureExtractor
from src.utils.config import LIFT_TYPES
import numpy as np


def train_epoch(model, dataloader, criterion, optimizer, device, pose_extractor):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="Training")
    for frames, labels, metadata in pbar:
        batch_size = frames.shape[0]

        # Extract pose features for each video in batch
        pose_sequences_batch = []
        for i in range(batch_size):
            video_frames = frames[i].permute(0, 2, 3, 1).numpy()  # (T, H, W, C)
            video_frames = (video_frames * 255).astype(np.uint8)

            pose_seq, _ = pose_extractor.extract_pose_sequence(video_frames)
            if pose_seq is not None:
                pose_sequences_batch.append(pose_seq)
            else:
                # Use zeros if no pose detected
                pose_sequences_batch.append(
                    np.zeros((video_frames.shape[0], 13, 3))
                )

        # Stack and convert to tensor
        pose_sequences = np.stack(pose_sequences_batch)
        pose_sequences = torch.from_numpy(pose_sequences).float().to(device)
        labels = labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(pose_sequences)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Statistics
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        pbar.set_postfix({
            'loss': total_loss / (pbar.n + 1),
            'acc': 100 * correct / total
        })

    return total_loss / len(dataloader), 100 * correct / total


def validate(model, dataloader, criterion, device, pose_extractor):
    """Validate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for frames, labels, metadata in tqdm(dataloader, desc="Validating"):
            batch_size = frames.shape[0]

            # Extract pose features
            pose_sequences_batch = []
            for i in range(batch_size):
                video_frames = frames[i].permute(0, 2, 3, 1).numpy()
                video_frames = (video_frames * 255).astype(np.uint8)

                pose_seq, _ = pose_extractor.extract_pose_sequence(video_frames)
                if pose_seq is not None:
                    pose_sequences_batch.append(pose_seq)
                else:
                    pose_sequences_batch.append(
                        np.zeros((video_frames.shape[0], 13, 3))
                    )

            pose_sequences = np.stack(pose_sequences_batch)
            pose_sequences = torch.from_numpy(pose_sequences).float().to(device)
            labels = labels.to(device)

            outputs = model(pose_sequences)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return total_loss / len(dataloader), 100 * correct / total


def main():
    parser = argparse.ArgumentParser(description="Train lift classifier")
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Directory containing video data'
    )
    parser.add_argument(
        '--annotations',
        type=str,
        required=True,
        help='Path to annotations JSON file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='data/checkpoints',
        help='Directory to save checkpoints'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=4,
        help='Batch size'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        help='Learning rate'
    )
    parser.add_argument(
        '--num_frames',
        type=int,
        default=32,
        help='Number of frames per video'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to train on'
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load datasets
    print("Loading datasets...")
    train_dataset = LiftDataset(
        data_dir=args.data_dir,
        annotations_file=args.annotations,
        num_frames=args.num_frames,
        split='train'
    )

    val_dataset = LiftDataset(
        data_dir=args.data_dir,
        annotations_file=args.annotations,
        num_frames=args.num_frames,
        split='val'
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn
    )

    # Create model
    print("Creating model...")
    model = LiftClassifier(
        num_landmarks=13,
        num_classes=len(LIFT_TYPES),
        hidden_size=128,
        num_layers=2,
        dropout=0.3
    )
    model = model.to(args.device)

    # Create pose extractor
    pose_extractor = PoseFeatureExtractor()

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
    )

    # Training loop
    print(f"Training on {args.device}...")
    best_val_acc = 0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, args.device, pose_extractor
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, args.device, pose_extractor
        )

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        scheduler.step(val_loss)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = output_dir / 'lift_classifier_best.pth'
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best model to {checkpoint_path}")

        # Save latest model
        latest_path = output_dir / 'lift_classifier_latest.pth'
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
        }, latest_path)

    print(f"\nTraining complete! Best validation accuracy: {best_val_acc:.2f}%")

    # Cleanup
    pose_extractor.close()


if __name__ == '__main__':
    main()
