# Quick Start Guide

Get up and running with the Olympic Weightlifting Analysis System in minutes!

## Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd barbar

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Optional: Install in development mode
pip install -e .
```

## Verify GPU Setup

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Quick Test

### 1. Run Inference on a Video (No Training Required!)

The system works out-of-the-box with color-based plate detection and rule-based lift classification:

```bash
# Place your video in data/videos/
mkdir -p data/videos
# Copy your video file here

# Run inference
python scripts/run_inference.py \
    --video data/videos/your_video.mp4 \
    --output_dir outputs \
    --device cuda

# Results will be saved to:
# - outputs/your_video_annotated.mp4 (visualized video)
# - outputs/your_video_results.json (detailed results)
```

### 2. Label Your Own Data

Start the interactive labeling interface:

```bash
python scripts/labeling_tool.py --video_dir data/videos
```

This will open a web interface (default: http://localhost:7860) where you can:
- Select videos from your directory
- Classify lift types
- Mark visible plates
- Annotate weights
- Assign train/val/test splits

Labels are saved to `data/labels/annotations.json`

### 3. Train Custom Models (Optional)

Once you have labeled data:

#### Train Lift Classifier

```bash
python scripts/train_classifier.py \
    --data_dir data/videos \
    --annotations data/labels/annotations.json \
    --epochs 50 \
    --batch_size 4
```

#### Train Plate Detector (Advanced)

First, prepare YOLO format dataset:
```
data/plates/
  ├── images/
  │   ├── train/
  │   └── val/
  └── labels/
      ├── train/
      └── val/
```

Then train:
```bash
python scripts/train_detector.py \
    --data_yaml data/plates/data.yaml \
    --epochs 100
```

### 4. Run with Trained Models

```bash
python scripts/run_inference.py \
    --video data/videos/your_video.mp4 \
    --lift_classifier data/checkpoints/lift_classifier_best.pth \
    --device cuda
```

## Using in Python

```python
from src.inference.pipeline import process_video

results = process_video(
    video_path='data/videos/my_lift.mp4',
    output_dir='outputs',
    use_color_detection=True,  # Fast, no training needed
    device='cuda'
)

print(f"Lift: {results['lift_type']}")
print(f"Weight: {results['estimated_weight']} kg")
```

## Jupyter Notebook Demo

```bash
cd notebooks
jupyter notebook demo.ipynb
```

## Project Structure

```
barbar/
├── src/              # Source code
│   ├── models/      # ML models (plate detector, lift classifier)
│   ├── data/        # Data loading utilities
│   ├── labeling/    # Labeling interface
│   ├── inference/   # Inference pipeline
│   └── utils/       # Helper utilities
├── scripts/         # Executable scripts
├── notebooks/       # Jupyter demos
└── data/           # Data directory
    ├── videos/     # Input videos
    ├── labels/     # Annotations
    └── checkpoints/ # Trained models
```

## Common Issues

### CUDA Out of Memory
- Reduce batch size: `--batch_size 2`
- Process fewer frames: `--sample_rate 2` (every 2nd frame)

### No Plates Detected
- Adjust lighting in video
- Ensure plates are clearly visible
- Try different frames: `--sample_rate 5`

### Poor Lift Classification
- Train custom model on your data
- Ensure clear view of full body in video
- Check pose detection works (run demo notebook)

## Next Steps

1. **Collect Data**: Record your lifts with good lighting and camera angle
2. **Label Data**: Use the labeling tool to annotate 20-50 videos
3. **Train Models**: Train on your labeled data for best accuracy
4. **Analyze**: Run inference on all your training videos
5. **Track Progress**: Build a dashboard to track your progress over time!

## Support

- Issues: https://github.com/yourusername/barbar/issues
- Documentation: See README.md
- Examples: See notebooks/demo.ipynb
