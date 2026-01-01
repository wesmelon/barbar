"""Configuration constants for the weightlifting analysis system"""

# Lift classification types
LIFT_TYPES = [
    'clean',
    'clean_pull',
    'snatch',
    'jerk',
    'deadlift'
]

# Plate color to weight mapping (in kg)
PLATE_WEIGHTS = {
    'red': 25.0,
    'blue': 20.0,
    'yellow': 15.0,
    'green': 10.0,
    'white_small': 5.0,
    'black_small': 2.5,
    'chrome_small': 1.25,
    'silver_small': 0.5,
}

# RGB color ranges for plate detection (HSV ranges)
PLATE_COLORS = {
    'red': {
        'lower1': (0, 100, 100),
        'upper1': (10, 255, 255),
        'lower2': (160, 100, 100),
        'upper2': (180, 255, 255),
    },
    'blue': {
        'lower': (100, 100, 100),
        'upper': (130, 255, 255),
    },
    'yellow': {
        'lower': (20, 100, 100),
        'upper': (40, 255, 255),
    },
    'green': {
        'lower': (40, 100, 100),
        'upper': (80, 255, 255),
    },
}

# Bar weight (Olympic barbell)
BARBELL_WEIGHT = 20.0  # kg (men's Olympic barbell)
BARBELL_WEIGHT_WOMEN = 15.0  # kg (women's Olympic barbell)

# Model configurations
LIFT_CLASSIFIER_CONFIG = {
    'input_size': (224, 224),
    'sequence_length': 32,  # Number of frames to analyze
    'num_classes': len(LIFT_TYPES),
    'dropout': 0.3,
}

PLATE_DETECTOR_CONFIG = {
    'model_name': 'yolov8n.pt',  # Nano model for speed
    'conf_threshold': 0.5,
    'iou_threshold': 0.45,
    'img_size': 640,
}

# Pose estimation config
POSE_CONFIG = {
    'model_complexity': 1,  # MediaPipe: 0, 1, or 2
    'min_detection_confidence': 0.5,
    'min_tracking_confidence': 0.5,
}

# Video processing
VIDEO_CONFIG = {
    'target_fps': 30,
    'max_frames': 300,  # Maximum frames to process per video
}
