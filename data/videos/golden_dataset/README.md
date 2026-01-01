# Golden Dataset Directory

This directory is for storing test videos to validate the weightlifting analysis system.

## Quick Start

### Option 1: Record Your Own Videos (Recommended)

1. **Set up your camera**:
   - Distance: 2-4 meters from lifting area
   - Angle: Slightly angled (30-45°) from front
   - Height: Waist to chest level
   - Ensure full body visible (head to feet)

2. **Recording checklist**:
   - ✓ Good lighting (avoid shadows on plates)
   - ✓ Colored Olympic plates clearly visible
   - ✓ Full body in frame throughout lift
   - ✓ Camera stable (use tripod if possible)
   - ✓ Record 5-15 seconds per lift

3. **Recommended lifts to record**:
   - Clean: 60kg, 80kg, 100kg
   - Snatch: 50kg, 70kg, 90kg
   - Jerk: 80kg, 100kg, 120kg
   - Deadlift: 100kg, 140kg, 180kg
   - Clean Pull: 80kg, 100kg, 120kg

4. **File naming**:
   ```
   {lift_type}_{weight}kg.mp4

   Examples:
   - clean_100kg.mp4
   - snatch_80kg.mp4
   - jerk_120kg.mp4
   ```

5. **Place videos here** and run:
   ```bash
   python scripts/test_golden_dataset.py
   ```

### Option 2: Download Free Stock Videos

Since we cannot redistribute copyrighted content, here are sources where you can download weightlifting videos:

#### Free Stock Video Sites

1. **[Pexels - Weightlifting](https://www.pexels.com/search/videos/weightlifting/)**
   - Completely free, no attribution required
   - High quality HD and 4K videos
   - Search for "olympic weightlifting", "clean and jerk", "snatch"

2. **[Pixabay - Weight Lifting](https://pixabay.com/videos/search/weight%20lifting/)**
   - Royalty-free videos
   - No attribution required
   - Good selection of gym and weightlifting footage

3. **[Mixkit - Gym Videos](https://mixkit.co/free-stock-video/gym/)**
   - Free HD videos without watermarks
   - Fitness and strength training content

4. **[Videvo - Sports](https://www.videvo.net/stock-video-footage/sports/)**
   - Free stock footage
   - Some require attribution

#### How to Download:

1. Visit one of the sites above
2. Search for specific lifts:
   - "clean and jerk"
   - "snatch weightlifting"
   - "Olympic weightlifting"
   - "barbell clean"
3. Download videos (usually available in MP4 format)
4. Rename according to naming convention
5. Place in this directory

### Option 3: YouTube (With Caution)

If using YouTube videos:
- ⚠️ Check license (Creative Commons only)
- Use `yt-dlp` or similar tools
- Respect copyright and fair use
- For testing purposes only

```bash
# Install yt-dlp
pip install yt-dlp

# Download a Creative Commons video
yt-dlp -f "best[height<=1080]" -o "clean_example.mp4" <youtube-url>
```

## Expected Results

Once you have videos in this directory, running the test suite will:

1. **Process each video**:
   - Detect plates by color
   - Estimate total weight
   - Classify lift type
   - Extract pose keypoints

2. **Generate outputs**:
   ```
   outputs/golden_dataset/
   ├── clean_100kg_annotated.mp4    # Visual results
   ├── clean_100kg_results.json     # Detailed predictions
   ├── snatch_80kg_annotated.mp4
   ├── snatch_80kg_results.json
   ├── golden_dataset_results.csv   # Summary of all results
   └── golden_dataset_results.json  # Machine-readable summary
   ```

3. **Evaluation metrics**:
   - Lift classification accuracy
   - Weight estimation accuracy (±5kg tolerance)
   - Mean confidence scores
   - Per-lift type performance

## Minimum Test Set

For meaningful validation, we recommend at least:

- ✓ **10-15 total videos**
- ✓ **At least 2 videos per lift type**
- ✓ **Various weights (light, medium, heavy)**
- ✓ **Different athletes/angles if possible**

## Example Results

Expected output from the test suite:

```
================================================================================
GOLDEN DATASET TEST SUMMARY
================================================================================

Total Videos Processed: 12

Lift Classification Accuracy: 10/12 (83.3%)
Weight Estimation (±5kg): 9/12 (75.0%)
Mean Weight Error: ±3.8 kg

Detected Lift Distribution:
  clean          : 3
  snatch         : 3
  jerk           : 2
  deadlift       : 2
  clean_pull     : 2

Mean Confidence: 68.2%
================================================================================
```

## Troubleshooting

### No plates detected
- Ensure colored Olympic plates are visible
- Check lighting (plates should be clearly distinguishable)
- Verify plates are standard colors (red, blue, yellow, green)

### Wrong lift classification
- Check that full body is visible in frame
- Ensure video shows complete lift movement
- Some lifts may be ambiguous (e.g., clean pull vs deadlift)

### Weight estimation inaccurate
- Verify all plates are visible from camera angle
- Check if both sides of barbell are visible
- Ensure plates match Olympic standard colors
- Validate barbell weight is set correctly (20kg for men's bar)

## Next Steps

1. ✅ Add videos to this directory
2. ✅ Name them according to convention
3. ✅ Run: `python scripts/test_golden_dataset.py`
4. ✅ Review results in `outputs/golden_dataset/`
5. ✅ Use insights to improve your training data
6. ✅ Train custom models on your labeled data
7. ✅ Re-test and compare improvements

## Contributing

If you'd like to contribute a public domain golden dataset:
1. Ensure videos are properly licensed
2. Include ground truth labels
3. Document video capture conditions
4. Submit via pull request

---

**Note**: This directory is gitignored to avoid accidentally committing large video files. The `.gitkeep` file preserves the directory structure.

## Legal Notice

When using videos:
- ✓ Respect copyright and licensing
- ✓ Only use content you have rights to
- ✓ Attribute when required
- ✓ Follow platform terms of service
- ✓ For research/testing purposes only

For commercial use, ensure you have proper licensing for all content.
