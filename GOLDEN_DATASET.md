# Golden Dataset Guide

This guide explains how to create and use a golden dataset for testing the weightlifting analysis system.

## What is a Golden Dataset?

A golden dataset is a collection of test videos with known ground truth labels used to:
- Validate system accuracy
- Benchmark performance
- Detect regressions
- Compare model versions

## Directory Structure

```
data/videos/golden_dataset/
├── clean_60kg.mp4          # Clean at 60kg
├── clean_100kg.mp4         # Clean at 100kg
├── snatch_80kg.mp4         # Snatch at 80kg
├── jerk_120kg.mp4          # Jerk at 120kg
├── deadlift_140kg.mp4      # Deadlift at 140kg
└── clean_pull_90kg.mp4     # Clean pull at 90kg
```

## Naming Convention

Use descriptive filenames that encode the ground truth:

**Format**: `{lift_type}_{weight}kg.mp4`

**Lift Types**:
- `clean` - Full clean (bar to shoulders)
- `clean_pull` - Clean pull (bar to knees/mid-thigh)
- `snatch` - Snatch (bar overhead in one motion)
- `jerk` - Jerk (from shoulders to overhead)
- `deadlift` - Deadlift (bar to standing)

**Examples**:
- `clean_100kg.mp4` - 100kg clean
- `snatch_80.5kg.mp4` - 80.5kg snatch
- `jerk_120kg_session1.mp4` - 120kg jerk (session 1)

## Finding/Creating Test Videos

### Option 1: Record Your Own

Best option for accuracy:
1. Set up camera with clear view of:
   - Full body (head to feet)
   - Barbell and plates clearly visible
   - Good lighting
2. Perform lifts with known weights
3. Use colored Olympic plates (red=25kg, blue=20kg, etc.)
4. Name files according to convention

### Option 2: Public Datasets

Free sources for weightlifting videos:

- **[Pexels](https://www.pexels.com/search/videos/weightlifting/)** - Free stock videos, no attribution required
- **[Pixabay](https://pixabay.com/videos/search/weightlifting/)** - Royalty-free videos
- **[Mixkit](https://mixkit.co/free-stock-video/gym/)** - Free gym and fitness videos
- **YouTube** - With proper licensing (Creative Commons)

### Option 3: Sports Archives

- **[Archive.org Sports Collection](https://archive.org/details/public-domain-archive)** - Public domain sports footage
- Olympic footage - Check licensing for old Olympic games

## Running the Test Suite

### Basic Usage

```bash
# Process all videos in golden dataset
python scripts/test_golden_dataset.py

# Custom directories
python scripts/test_golden_dataset.py \
    --video_dir /path/to/videos \
    --output_dir outputs/my_test
```

### Expected Outputs

For each video, the system generates:
1. **Annotated video**: `{name}_annotated.mp4` - Visual results
2. **JSON results**: `{name}_results.json` - Detailed predictions
3. **Summary CSV**: `golden_dataset_results.csv` - All results
4. **Summary JSON**: `golden_dataset_results.json` - Machine-readable

### Example Output

```
================================================================================
GOLDEN DATASET TEST SUMMARY
================================================================================

Total Videos Processed: 6

Lift Classification Accuracy: 5/6 (83.3%)
Weight Estimation (±5kg): 4/6 (66.7%)
Mean Weight Error: ±3.2 kg

Detected Lift Distribution:
  clean          : 2
  snatch         : 1
  jerk           : 1
  deadlift       : 1
  clean_pull     : 1

Mean Confidence: 72.5%
================================================================================
```

## Evaluation Metrics

### Lift Classification
- **Accuracy**: % of correctly classified lifts
- **Confidence**: Mean confidence score
- **Per-class accuracy**: Accuracy for each lift type

### Weight Estimation
- **Within ±5kg**: % predictions within 5kg tolerance
- **Mean absolute error**: Average error in kg
- **Median error**: Median error (robust to outliers)

## Recommended Golden Dataset

Minimum viable dataset (10-20 videos):

| Lift Type | Count | Weight Range | Notes |
|-----------|-------|--------------|-------|
| Clean | 3-4 | 60-120kg | Various weights |
| Snatch | 3-4 | 50-100kg | Full lifts |
| Jerk | 2-3 | 80-140kg | From rack/blocks |
| Deadlift | 2-3 | 100-180kg | Conventional stance |
| Clean Pull | 2-3 | 80-120kg | To knees or mid-thigh |

**Diversity considerations**:
- Different athletes (male/female, body types)
- Different angles (front, side, 45°)
- Different lighting conditions
- Different backgrounds
- Different plate configurations

## Video Quality Requirements

### Minimum Requirements
- **Resolution**: 720p (1280x720) or higher
- **FPS**: 24 fps minimum (30+ recommended)
- **Duration**: 5-15 seconds per lift
- **Lighting**: Clear view of athlete and barbell
- **Framing**: Full body visible throughout lift

### Optimal Settings
- **Resolution**: 1080p (1920x1080)
- **FPS**: 30-60 fps
- **Angle**: Slightly angled (30-45°) from front
- **Distance**: 2-4 meters from athlete
- **Plates**: Colored Olympic plates clearly visible

## Creating Ground Truth Labels

For advanced testing, create detailed annotations:

```json
{
  "video_path": "clean_100kg.mp4",
  "ground_truth": {
    "lift_type": "clean",
    "weight_kg": 100.0,
    "plates_per_side": [
      {"color": "red", "weight": 25.0, "count": 1},
      {"color": "blue", "weight": 20.0, "count": 1},
      {"color": "green", "weight": 10.0, "count": 1}
    ],
    "barbell_type": "mens_olympic",
    "successful": true,
    "notes": "Good form, clean catch"
  }
}
```

Save as `ground_truth.json` in the golden dataset directory.

## Continuous Testing

### During Development

```bash
# Quick test on subset
python scripts/test_golden_dataset.py --sample_rate 5

# Full accuracy test
python scripts/test_golden_dataset.py --sample_rate 1
```

### Before Releases

1. Run full golden dataset test
2. Compare results to previous version
3. Ensure no regressions in accuracy
4. Document any changes

### Performance Benchmarking

Track over time:
- Processing speed (FPS)
- Accuracy metrics
- Confidence scores
- Error rates

## Troubleshooting

### No Plates Detected
- Ensure plates are clearly visible
- Check lighting (avoid shadows)
- Verify plate colors match config
- Try different camera angle

### Wrong Lift Classification
- Check full body is visible
- Ensure lift is representative example
- Consider that some lifts are ambiguous
- May need more training data

### Weight Estimation Off
- Verify plate colors are correct
- Check if both sides visible
- Ensure plates are Olympic standard
- Validate barbell weight setting

## Expanding the Dataset

As you collect more videos:

1. **Organize by category**
   ```
   golden_dataset/
   ├── clean/
   ├── snatch/
   ├── jerk/
   ├── deadlift/
   └── clean_pull/
   ```

2. **Add metadata**
   - Athlete info (optional)
   - Session date
   - Equipment used
   - Video quality notes

3. **Version control**
   - Track dataset versions
   - Document changes
   - Maintain reproducibility

## Example: Building Your First Golden Dataset

### Day 1: Record Videos (30 min)
1. Set up camera
2. Load bar with 60kg (red plates)
3. Record 3 cleans
4. Load 80kg (red + green)
5. Record 3 snatches
6. Load 100kg (red + blue)
7. Record 3 jerks

### Day 2: Process Videos (15 min)
1. Transfer to computer
2. Name files: `clean_60kg_1.mp4`, etc.
3. Place in `data/videos/golden_dataset/`
4. Run test suite

### Day 3: Analyze Results (15 min)
1. Review annotated videos
2. Check accuracy metrics
3. Identify problem cases
4. Plan improvements

## Next Steps

- ✅ Create your golden dataset
- ✅ Run baseline tests
- ✅ Label your own training data
- ✅ Train custom models
- ✅ Re-test on golden dataset
- ✅ Compare improvements

---

**Note**: Since we cannot redistribute copyrighted videos, you'll need to create your own golden dataset. The test framework is ready - just add your videos!
