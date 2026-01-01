"""Interactive labeling interface for weightlifting videos"""

import json
import gradio as gr
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

from ..utils.config import LIFT_TYPES, PLATE_WEIGHTS
from ..data.video_loader import VideoLoader, get_video_info
from ..models.plate_detector import ColorBasedPlateDetector


class AnnotationManager:
    """Manage video annotations"""

    def __init__(self, annotations_path: str):
        """
        Args:
            annotations_path: Path to JSON annotations file
        """
        self.annotations_path = Path(annotations_path)
        self.annotations = self._load_annotations()

    def _load_annotations(self) -> Dict:
        """Load existing annotations"""
        if self.annotations_path.exists():
            with open(self.annotations_path, 'r') as f:
                return json.load(f)
        return {'train': [], 'val': [], 'test': []}

    def save_annotations(self):
        """Save annotations to file"""
        self.annotations_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.annotations_path, 'w') as f:
            json.dump(self.annotations, f, indent=2)

    def add_annotation(
        self,
        video_path: str,
        lift_type: str,
        weight: float,
        plates: List[str],
        split: str = 'train',
        notes: str = ''
    ):
        """Add a new annotation"""
        annotation = {
            'video_path': str(video_path),
            'lift_type': lift_type,
            'weight': weight,
            'plates': plates,
            'notes': notes,
            'timestamp': datetime.now().isoformat()
        }

        if split not in self.annotations:
            self.annotations[split] = []

        self.annotations[split].append(annotation)
        self.save_annotations()

    def get_annotations_for_video(self, video_path: str) -> Optional[Dict]:
        """Get existing annotation for a video"""
        for split in ['train', 'val', 'test']:
            for ann in self.annotations.get(split, []):
                if ann['video_path'] == str(video_path):
                    return ann
        return None

    def update_annotation(
        self,
        video_path: str,
        **kwargs
    ):
        """Update existing annotation"""
        for split in ['train', 'val', 'test']:
            for i, ann in enumerate(self.annotations.get(split, [])):
                if ann['video_path'] == str(video_path):
                    self.annotations[split][i].update(kwargs)
                    self.save_annotations()
                    return True
        return False

    def get_stats(self) -> Dict:
        """Get annotation statistics"""
        stats = {
            'total': 0,
            'by_split': {},
            'by_lift_type': {}
        }

        for split in ['train', 'val', 'test']:
            count = len(self.annotations.get(split, []))
            stats['by_split'][split] = count
            stats['total'] += count

            for ann in self.annotations.get(split, []):
                lift_type = ann['lift_type']
                stats['by_lift_type'][lift_type] = stats['by_lift_type'].get(lift_type, 0) + 1

        return stats


class LabelingInterface:
    """Gradio interface for labeling videos"""

    def __init__(
        self,
        video_dir: str,
        annotations_path: str = 'data/labels/annotations.json'
    ):
        """
        Args:
            video_dir: Directory containing videos
            annotations_path: Path to save annotations
        """
        self.video_dir = Path(video_dir)
        self.annotation_manager = AnnotationManager(annotations_path)
        self.plate_detector = ColorBasedPlateDetector()

        # Get list of videos
        self.video_paths = sorted(
            list(self.video_dir.glob('*.mp4')) +
            list(self.video_dir.glob('*.avi')) +
            list(self.video_dir.glob('*.mov'))
        )

        self.current_video_idx = 0
        self.current_video = None

    def load_video(self, video_idx: int):
        """Load video at index"""
        if 0 <= video_idx < len(self.video_paths):
            self.current_video_idx = video_idx
            self.current_video = self.video_paths[video_idx]
            return str(self.current_video)
        return None

    def get_video_frame(self, video_path: str, frame_idx: int = 0):
        """Get a frame from video for preview"""
        if not video_path:
            return None

        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()

        if ret:
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame

        return None

    def detect_plates_in_frame(self, video_path: str, frame_idx: int = 0):
        """Detect plates in a frame"""
        frame = self.get_video_frame(video_path, frame_idx)
        if frame is None:
            return None, []

        # Convert to BGR for detection
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # Detect plates
        detections = self.plate_detector.detect(frame_bgr)

        # Draw detections
        from ..utils.visualization import draw_plate_detections
        annotated_frame = draw_plate_detections(frame_bgr, detections)
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        # Extract detected colors
        detected_colors = [d['color'] for d in detections]

        return annotated_frame, detected_colors

    def create_interface(self):
        """Create Gradio interface"""

        with gr.Blocks(title="Weightlifting Video Labeling") as interface:
            gr.Markdown("# Weightlifting Video Labeling Tool")

            with gr.Row():
                with gr.Column(scale=2):
                    # Video display
                    video_player = gr.Video(label="Video")
                    frame_preview = gr.Image(label="Frame Preview")

                    with gr.Row():
                        frame_slider = gr.Slider(
                            minimum=0,
                            maximum=100,
                            step=1,
                            value=0,
                            label="Frame"
                        )
                        detect_btn = gr.Button("Detect Plates")

                with gr.Column(scale=1):
                    # Annotation controls
                    gr.Markdown("### Annotation")

                    video_selector = gr.Dropdown(
                        choices=[str(p.name) for p in self.video_paths],
                        label="Select Video",
                        value=str(self.video_paths[0].name) if self.video_paths else None
                    )

                    lift_type = gr.Dropdown(
                        choices=LIFT_TYPES,
                        label="Lift Type",
                        value=LIFT_TYPES[0]
                    )

                    # Plate selection
                    gr.Markdown("### Plates (one side)")
                    plate_checkboxes = {}
                    for color, weight in PLATE_WEIGHTS.items():
                        with gr.Row():
                            checkbox = gr.Checkbox(label=f"{color.replace('_', ' ').title()} ({weight}kg)")
                            count = gr.Number(value=0, label="Count", precision=0)
                            plate_checkboxes[color] = (checkbox, count)

                    total_weight = gr.Number(label="Total Weight (kg)", value=20.0)
                    calculate_weight_btn = gr.Button("Calculate Weight")

                    split_selector = gr.Radio(
                        choices=['train', 'val', 'test'],
                        label="Dataset Split",
                        value='train'
                    )

                    notes = gr.Textbox(
                        label="Notes",
                        placeholder="Optional notes about this video"
                    )

                    save_btn = gr.Button("Save Annotation", variant="primary")
                    status = gr.Textbox(label="Status", value="Ready")

                    # Navigation
                    with gr.Row():
                        prev_btn = gr.Button("← Previous")
                        next_btn = gr.Button("Next →")

            # Stats panel
            with gr.Row():
                stats_display = gr.JSON(label="Annotation Statistics")

            # Event handlers
            def load_video_handler(video_name):
                """Load selected video"""
                video_path = self.video_dir / video_name
                info = get_video_info(video_path)

                # Load existing annotation
                existing = self.annotation_manager.get_annotations_for_video(str(video_path))

                frame_slider_update = gr.Slider(maximum=info['total_frames'] - 1)

                if existing:
                    # Populate fields with existing annotation
                    return (
                        str(video_path),
                        frame_slider_update,
                        existing.get('lift_type', LIFT_TYPES[0]),
                        existing.get('weight', 20.0),
                        "Loaded existing annotation"
                    )
                else:
                    return (
                        str(video_path),
                        frame_slider_update,
                        LIFT_TYPES[0],
                        20.0,
                        "Ready to annotate"
                    )

            def calculate_weight_handler(*checkbox_counts):
                """Calculate total weight from selected plates"""
                total = 20.0  # Barbell weight

                plate_colors = list(PLATE_WEIGHTS.keys())
                for i, color in enumerate(plate_colors):
                    checkbox_val = checkbox_counts[i * 2]
                    count_val = checkbox_counts[i * 2 + 1]

                    if checkbox_val and count_val > 0:
                        weight = PLATE_WEIGHTS[color]
                        total += weight * count_val * 2  # Both sides

                return total

            def save_annotation_handler(
                video_name,
                lift_type_val,
                weight_val,
                split_val,
                notes_val,
                *checkbox_counts
            ):
                """Save annotation"""
                video_path = self.video_dir / video_name

                # Get selected plates
                plates = []
                plate_colors = list(PLATE_WEIGHTS.keys())
                for i, color in enumerate(plate_colors):
                    checkbox_val = checkbox_counts[i * 2]
                    count_val = int(checkbox_counts[i * 2 + 1])

                    if checkbox_val and count_val > 0:
                        plates.extend([color] * count_val)

                self.annotation_manager.add_annotation(
                    video_path=str(video_path),
                    lift_type=lift_type_val,
                    weight=weight_val,
                    plates=plates,
                    split=split_val,
                    notes=notes_val
                )

                stats = self.annotation_manager.get_stats()
                return f"Saved! Total annotations: {stats['total']}", stats

            def detect_plates_handler(video_path, frame_idx):
                """Detect plates in current frame"""
                if not video_path:
                    return None, "No video loaded"

                annotated_frame, detected_colors = self.detect_plates_in_frame(
                    video_path,
                    int(frame_idx)
                )

                if annotated_frame is not None:
                    return annotated_frame, f"Detected: {', '.join(detected_colors)}"
                else:
                    return None, "Detection failed"

            def update_frame_preview(video_path, frame_idx):
                """Update frame preview"""
                frame = self.get_video_frame(video_path, int(frame_idx))
                return frame

            # Wire up events
            video_selector.change(
                fn=load_video_handler,
                inputs=[video_selector],
                outputs=[video_player, frame_slider, lift_type, total_weight, status]
            )

            frame_slider.change(
                fn=update_frame_preview,
                inputs=[video_player, frame_slider],
                outputs=[frame_preview]
            )

            detect_btn.click(
                fn=detect_plates_handler,
                inputs=[video_player, frame_slider],
                outputs=[frame_preview, status]
            )

            # Calculate weight button
            checkbox_inputs = []
            for color in PLATE_WEIGHTS.keys():
                checkbox_inputs.append(plate_checkboxes[color][0])
                checkbox_inputs.append(plate_checkboxes[color][1])

            calculate_weight_btn.click(
                fn=calculate_weight_handler,
                inputs=checkbox_inputs,
                outputs=[total_weight]
            )

            # Save button
            save_btn.click(
                fn=save_annotation_handler,
                inputs=[
                    video_selector,
                    lift_type,
                    total_weight,
                    split_selector,
                    notes
                ] + checkbox_inputs,
                outputs=[status, stats_display]
            )

            # Load initial stats
            interface.load(
                fn=lambda: self.annotation_manager.get_stats(),
                outputs=[stats_display]
            )

        return interface

    def launch(self, **kwargs):
        """Launch the interface"""
        interface = self.create_interface()
        interface.launch(**kwargs)


def main(video_dir: str, annotations_path: str = 'data/labels/annotations.json'):
    """Main function to launch labeling tool"""
    labeling_tool = LabelingInterface(video_dir, annotations_path)
    labeling_tool.launch(share=False)


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python labeling_tool.py <video_dir> [annotations_path]")
        sys.exit(1)

    video_dir = sys.argv[1]
    annotations_path = sys.argv[2] if len(sys.argv) > 2 else 'data/labels/annotations.json'

    main(video_dir, annotations_path)
