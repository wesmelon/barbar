# Contributing to Barbar

Thank you for your interest in contributing! This document provides guidelines for contributing to the Olympic Weightlifting Analysis System.

## Development Setup

```bash
# Clone and install in development mode
git clone <repo-url>
cd barbar
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Install development dependencies
pip install pytest black flake8
```

## Code Style

We follow PEP 8 with some modifications:
- Line length: 100 characters
- Use Black for formatting: `black src/ scripts/`
- Use flake8 for linting: `flake8 src/ scripts/`

## Project Structure

```
src/
├── models/       # ML model implementations
├── data/         # Data loading and processing
├── labeling/     # Annotation tools
├── inference/    # Inference pipeline
└── utils/        # Utilities and helpers
```

## Adding New Features

### 1. New Lift Types

To add a new lift type:

1. Update `src/utils/config.py`:
```python
LIFT_TYPES = [
    'clean',
    'clean_pull',
    'snatch',
    'jerk',
    'deadlift',
    'your_new_lift'  # Add here
]
```

2. Retrain the classifier with labeled examples

### 2. New Plate Colors

To add a new plate color:

1. Update `src/utils/config.py`:
```python
PLATE_WEIGHTS = {
    'red': 25.0,
    'new_color': weight,  # Add here
}

PLATE_COLORS = {
    'new_color': {
        'lower': (h_min, s_min, v_min),  # HSV range
        'upper': (h_max, s_max, v_max),
    }
}
```

2. Test color detection on sample frames

### 3. New Models

To add a new model architecture:

1. Create file in `src/models/`
2. Inherit from `nn.Module`
3. Add to `src/models/__init__.py`
4. Create training script in `scripts/`

## Testing

```bash
# Run tests
pytest tests/

# Add new tests in tests/ directory
tests/
├── test_models.py
├── test_data.py
└── test_inference.py
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Run tests and linting
5. Commit with clear messages
6. Push to your fork
7. Open a Pull Request

## Reporting Issues

When reporting issues, include:
- System info (GPU, CUDA version, OS)
- Python version
- Full error traceback
- Minimal reproducible example
- Expected vs actual behavior

## Feature Requests

We welcome feature requests! Please open an issue with:
- Clear description of the feature
- Use case / motivation
- Proposed implementation (if any)

## Areas for Contribution

### High Priority
- [ ] Better rule-based lift classification
- [ ] Multi-person detection and tracking
- [ ] Real-time inference optimization
- [ ] Mobile/edge deployment
- [ ] Web interface for inference

### Medium Priority
- [ ] Additional plate detection methods
- [ ] Form analysis (depth, bar path)
- [ ] Rep counting
- [ ] Training load tracking
- [ ] Export to common formats

### Documentation
- [ ] Video tutorials
- [ ] More example notebooks
- [ ] API documentation
- [ ] Best practices guide

## Code of Conduct

Be respectful, inclusive, and constructive. This is a collaborative project aimed at helping athletes improve their training.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
