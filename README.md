# Olympic Weightlifting Video Analysis System

A computer vision system for analyzing Olympic weightlifting videos that can:
- Classify lift types (clean, clean pull, snatch, jerk, deadlift)
- Detect and calculate barbell weight from plate colors
- Provide a labeling interface for training data annotation
- Run locally on NVIDIA GPU

## Features

### Lift Classification
Uses pose estimation (MediaPipe) combined with temporal analysis to classify:
- Clean
- Clean Pull
- Snatch
- Jerk
- Deadlift

### Weight Detection
Detects Olympic weightlifting plates by color:
- Red: 25kg
- Blue: 20kg
- Yellow: 15kg
- Green: 10kg
- Additional support for change plates (2.5kg, 1.25kg, 0.5kg)

### Data Labeling
Interactive Gradio interface for:
- Labeling lift types
- Marking plate visibility and colors
- Annotating weight amounts
- Managing training datasets

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Label Your Data
```bash
python scripts/labeling_tool.py --video_dir /path/to/videos
```

### 2. Train Models
```bash
# Train lift classifier
python scripts/train_classifier.py --data_dir ./labeled_data

# Train plate detector (if using custom detector)
python scripts/train_detector.py --data_dir ./labeled_data
```

### 3. Run Inference
```bash
python scripts/run_inference.py --video /path/to/video.mp4 --output results.json
```

## Project Structure

```
barbar/
├── src/
│   ├── models/          # Model implementations
│   ├── data/            # Data loading utilities
│   ├── labeling/        # Labeling interface
│   ├── inference/       # Inference pipeline
│   └── utils/           # Helper utilities
├── scripts/             # Training and inference scripts
├── notebooks/           # Demo notebooks
└── data/                # Data directory (gitignored)
```

## GPU Requirements

- NVIDIA GPU with CUDA support
- Minimum 4GB VRAM recommended
- CUDA 11.8+ and cuDNN installed

## License

MIT
