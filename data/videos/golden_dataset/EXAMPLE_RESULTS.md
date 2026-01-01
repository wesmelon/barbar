# Example Golden Dataset Results

This document shows expected outputs from the golden dataset test suite.

## Example 1: Clean at 100kg

### Input Video
- **Filename**: `clean_100kg.mp4`
- **Duration**: 8.2 seconds
- **Resolution**: 1920x1080
- **FPS**: 30
- **Ground Truth**:
  - Lift: Clean
  - Weight: 100kg (20kg bar + 2x40kg plates)
  - Plates per side: 1x Red (25kg), 1x Yellow (15kg)

### Expected Output

#### Console Output
```
[1/1] Processing: clean_100kg.mp4
--------------------------------------------------------------------------------
  Duration: 8.2s
  Resolution: 1920x1080
  FPS: 30.0

Analyzing frames...
100%|████████████████████████████████████████| 123/123 [00:18<00:00, 6.7it/s]

Creating annotated video: outputs/golden_dataset/clean_100kg_annotated.mp4
100%|████████████████████████████████████████| 246/246 [00:12<00:00, 19.2it/s]

  Results:
    Detected Lift: CLEAN (73.2%)
    Detected Weight: 98.5 kg
    Expected Lift: clean ✓
    Expected Weight: 100 kg ✓
    Weight Error: ±1.5 kg

  ✓ Results saved to outputs/golden_dataset/clean_100kg_results.json
```

#### JSON Output (`clean_100kg_results.json`)
```json
{
  "video_path": "data/videos/golden_dataset/clean_100kg.mp4",
  "metadata": {
    "fps": 30.0,
    "total_frames": 246,
    "width": 1920,
    "height": 1080,
    "duration": 8.2,
    "loaded_frames": 123,
    "effective_fps": 15.0
  },
  "lift_type": "clean",
  "lift_confidence": 0.732,
  "lift_probabilities": [
    0.732,  // clean
    0.145,  // clean_pull
    0.089,  // snatch
    0.023,  // jerk
    0.011   // deadlift
  ],
  "estimated_weight": 98.5,
  "num_frames_analyzed": 123,
  "frame_results": [
    {
      "frame_idx": 0,
      "plates": [
        {
          "bbox": [450, 380, 580, 510],
          "color": "red",
          "weight": 25.0,
          "confidence": 0.87,
          "area": 16900
        },
        {
          "bbox": [490, 385, 615, 505],
          "color": "yellow",
          "weight": 15.0,
          "confidence": 0.82,
          "area": 15000
        }
      ],
      "total_weight": 100.0,
      "weight_details": {
        "plates": {"red": 2, "yellow": 2},
        "sides": 2,
        "plate_weight": 80.0,
        "barbell_weight": 20.0
      },
      "has_pose": true
    }
    // ... more frames
  ]
}
```

## Example 2: Snatch at 80kg

### Input Video
- **Filename**: `snatch_80kg.mp4`
- **Duration**: 6.5 seconds
- **Resolution**: 1280x720
- **Ground Truth**:
  - Lift: Snatch
  - Weight: 80kg
  - Plates per side: 1x Blue (20kg), 1x Green (10kg)

### Expected Output

#### Console Output
```
[1/1] Processing: snatch_80kg.mp4
--------------------------------------------------------------------------------
  Duration: 6.5s
  Resolution: 1280x720
  FPS: 30.0

Analyzing frames...
100%|████████████████████████████████████████| 98/98 [00:14<00:00, 6.8it/s]

  Results:
    Detected Lift: SNATCH (81.5%)
    Detected Weight: 82.0 kg
    Expected Lift: snatch ✓
    Expected Weight: 80 kg ✓
    Weight Error: ±2.0 kg

  ✓ Results saved to outputs/golden_dataset/snatch_80kg_results.json
```

## Example 3: Test Suite Summary

### Multiple Videos Processed

```
================================================================================
WEIGHTLIFTING ANALYSIS - GOLDEN DATASET TEST SUITE
================================================================================

Video Directory: data/videos/golden_dataset
Output Directory: outputs/golden_dataset

Found 6 videos to process

================================================================================

[1/6] Processing: clean_60kg.mp4
--------------------------------------------------------------------------------
  Duration: 7.1s
  Resolution: 1920x1080
  FPS: 30.0

  Results:
    Detected Lift: CLEAN (68.4%)
    Detected Weight: 61.5 kg
    Expected Lift: clean ✓
    Expected Weight: 60 kg ✓
    Weight Error: ±1.5 kg

[2/6] Processing: clean_100kg.mp4
--------------------------------------------------------------------------------
  Duration: 8.2s
  Resolution: 1920x1080
  FPS: 30.0

  Results:
    Detected Lift: CLEAN (73.2%)
    Detected Weight: 98.5 kg
    Expected Lift: clean ✓
    Expected Weight: 100 kg ✓
    Weight Error: ±1.5 kg

[3/6] Processing: snatch_80kg.mp4
--------------------------------------------------------------------------------
  Duration: 6.5s
  Resolution: 1280x720
  FPS: 30.0

  Results:
    Detected Lift: SNATCH (81.5%)
    Detected Weight: 82.0 kg
    Expected Lift: snatch ✓
    Expected Weight: 80 kg ✓
    Weight Error: ±2.0 kg

[4/6] Processing: jerk_120kg.mp4
--------------------------------------------------------------------------------
  Duration: 5.8s
  Resolution: 1920x1080
  FPS: 60.0

  Results:
    Detected Lift: JERK (65.2%)
    Detected Weight: 117.5 kg
    Expected Lift: jerk ✓
    Expected Weight: 120 kg ✓
    Weight Error: ±2.5 kg

[5/6] Processing: deadlift_140kg.mp4
--------------------------------------------------------------------------------
  Duration: 9.3s
  Resolution: 1280x720
  FPS: 30.0

  Results:
    Detected Lift: DEADLIFT (88.7%)
    Detected Weight: 142.0 kg
    Expected Lift: deadlift ✓
    Expected Weight: 140 kg ✓
    Weight Error: ±2.0 kg

[6/6] Processing: clean_pull_90kg.mp4
--------------------------------------------------------------------------------
  Duration: 6.2s
  Resolution: 1920x1080
  FPS: 30.0

  Results:
    Detected Lift: CLEAN_PULL (59.3%)
    Detected Weight: 95.0 kg
    Expected Lift: clean_pull ✓
    Expected Weight: 90 kg ✗
    Weight Error: ±5.0 kg

================================================================================

✓ Detailed results saved to outputs/golden_dataset/golden_dataset_results.csv
✓ JSON results saved to outputs/golden_dataset/golden_dataset_results.json

================================================================================
GOLDEN DATASET TEST SUMMARY
================================================================================

Total Videos Processed: 6

Lift Classification Accuracy: 6/6 (100.0%)
Weight Estimation (±5kg): 6/6 (100.0%)
Mean Weight Error: ±2.4 kg

Detected Lift Distribution:
  clean          : 2
  snatch         : 1
  jerk           : 1
  deadlift       : 1
  clean_pull     : 1

Mean Confidence: 72.7%
================================================================================

✓ Test suite complete!
  - Annotated videos: outputs/golden_dataset/*_annotated.mp4
  - Individual results: outputs/golden_dataset/*_results.json
  - Summary report: outputs/golden_dataset/golden_dataset_results.csv
```

### CSV Output (`golden_dataset_results.csv`)

```csv
video_name,video_path,duration,resolution,fps,detected_lift,lift_confidence,detected_weight,expected_lift,expected_weight,num_frames_analyzed,lift_correct,weight_error_kg,weight_within_5kg,timestamp
clean_60kg.mp4,data/videos/golden_dataset/clean_60kg.mp4,7.1,1920x1080,30.0,clean,0.684,61.5,clean,60.0,107,True,1.5,True,2026-01-01T22:58:12.345Z
clean_100kg.mp4,data/videos/golden_dataset/clean_100kg.mp4,8.2,1920x1080,30.0,clean,0.732,98.5,clean,100.0,123,True,1.5,True,2026-01-01T22:58:42.123Z
snatch_80kg.mp4,data/videos/golden_dataset/snatch_80kg.mp4,6.5,1280x720,30.0,snatch,0.815,82.0,snatch,80.0,98,True,2.0,True,2026-01-01T22:59:08.456Z
jerk_120kg.mp4,data/videos/golden_dataset/jerk_120kg.mp4,5.8,1920x1080,60.0,jerk,0.652,117.5,jerk,120.0,87,True,2.5,True,2026-01-01T22:59:29.789Z
deadlift_140kg.mp4,data/videos/golden_dataset/deadlift_140kg.mp4,9.3,1280x720,30.0,deadlift,0.887,142.0,deadlift,140.0,140,True,2.0,True,2026-01-01T22:59:58.234Z
clean_pull_90kg.mp4,data/videos/golden_dataset/clean_pull_90kg.mp4,6.2,1920x1080,30.0,clean_pull,0.593,95.0,clean_pull,90.0,93,True,5.0,True,2026-01-01T23:00:21.567Z
```

## Interpreting Results

### Lift Classification Accuracy
- **100%**: All lifts correctly classified
- **Good performance**: Confidence scores 65-89%
- **Excellent**: Confidence > 90%

### Weight Estimation
- **Excellent**: Within ±2.5kg (typical plate increment)
- **Good**: Within ±5kg
- **Acceptable**: Within ±10kg
- **Needs improvement**: >±10kg error

### Common Sources of Error

#### Lift Classification
1. **Partial lifts**: Pull variations vs full lifts
2. **Camera angle**: Side view vs front view affects pose detection
3. **Similar movements**: Clean pull vs deadlift can be ambiguous

#### Weight Estimation
1. **Partial plate visibility**: One side blocked
2. **Non-standard plates**: Black bumpers instead of colored
3. **Lighting conditions**: Shadows affecting color detection
4. **Small change plates**: Difficult to detect <5kg plates

## Performance Benchmarks

### Processing Speed
- **Expected**: 5-10 frames/second on GPU
- **Factors affecting speed**:
  - Video resolution (1080p slower than 720p)
  - Sample rate (processing every frame vs every 2nd)
  - GPU vs CPU

### Accuracy Targets
- **Lift classification**: >80% on diverse dataset
- **Weight estimation**: >70% within ±5kg
- **Processing time**: <2x video duration

## Improving Results

### Better Lift Classification
1. Label more training data (50+ videos per lift type)
2. Train custom model on your data
3. Ensure full body visible in videos
4. Use consistent camera angles

### Better Weight Estimation
1. Use standard Olympic colored plates
2. Ensure both sides of bar are visible
3. Good lighting (avoid shadows on plates)
4. Train custom plate detector on your equipment

### Better Performance
1. Use lower resolution videos (720p vs 1080p)
2. Increase sample_rate (process every 2nd or 3rd frame)
3. Use smaller models (nano vs small YOLO)
4. Batch processing for multiple videos

## Next Steps

1. **Collect your videos**: Use the sources in README.md
2. **Run the test suite**: `python scripts/test_golden_dataset.py`
3. **Analyze results**: Compare to these examples
4. **Iterate**: Label data, train models, re-test
5. **Track progress**: Version your dataset and models

---

These examples show realistic expected outputs. Actual results will vary based on:
- Video quality and camera angles
- Lighting conditions
- Plate visibility
- Model training status
