# Driver Drowsiness Detection System

A Python-based system that detects driver drowsiness using a laptop's webcam by monitoring eye closure patterns. The system can use a trained eye-state classifier (recommended) or fallback to an Eye Aspect Ratio (EAR) heuristic and triggers an alarm when eyes remain closed for a threshold duration.

## Features

- Real-time drowsiness detection using webcam feed
- Eye-state classifier (SVM on HOG features) with webcam calibration
- Eye Aspect Ratio (EAR) fallback when model is not available
- Visual feedback with face bounding box and status indicators
- Audio alarm alert when drowsiness is detected
- FPS counter for performance monitoring
- Logging system to record drowsiness alerts
- Multi-threaded alarm playback (doesn't freeze video feed)
- Efficient CPU-based processing (no GPU required)

## Requirements

- Python 3.7 or higher
- Webcam (built-in or external)

## Installation

1. Clone or download this project

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Generate the alarm sound file:
```bash
python generate_alarm.py
```

Alternatively, you can provide your own `alarm.wav` file (16-bit PCM, mono or stereo, common sample rates like 44100 Hz).

## Train Model with Real Images (RECOMMENDED)

For best accuracy, train the model using your own images:

### Step 1: Collect Training Images
```bash
python collect_training_images.py
```

**Controls:**
- Press `o` to save OPEN-eye samples (look at camera with eyes open)
- Press `c` to save CLOSED-eye samples (close your eyes gently)
- Press `s` to auto-save 5 samples quickly
- Press `q` to quit

**Tips:**
- Collect at least 100-200 samples per class for good accuracy
- Ensure good lighting and look directly at the camera
- Vary your head position slightly for better training
- Images are saved in `training_data/open/` and `training_data/closed/`

### Step 2: Train the Model
```bash
python train_from_real_images.py
```

This will:
- Load collected images
- Apply data augmentation to increase dataset size
- Train an SVM classifier optimized for your face
- Save the model to `models/eye_state_svm.joblib`

The model trained on real images is much more accurate than synthetic data!

### Alternative: Quick Calibration
For a quicker (but less accurate) option, you can use the old calibration script:
```bash
python calibrate_eye_classifier.py
```

## Usage

Run the detection system:
```bash
python drowsiness_detector.py
```

### Controls

- Press `q` key to quit the application
- The system will automatically start detecting once the camera feed is active

### Adjustable Parameters

You can modify parameters in `drowsiness_detector.py` in the `main()` function:

- `ear_threshold`: EAR value below which eye is considered closed (default: 0.25)
  - Lower values = more sensitive (will detect smaller eye closures)
  - Higher values = less sensitive
  
- `drowsy_duration`: Duration in seconds eyes must be closed to trigger alarm (default: 3.0)
  - Adjust based on your needs (e.g., 2.0 for more sensitive detection, 4.0 for less)

## How It Works

1. **Face & Eye Detection**: OpenCV Haar cascades detect the face and eyes
2. **Eye-State Classification**: If `models/eye_state_svm.joblib` exists, eye crops are converted to HOG features and classified (open/closed)
3. **EAR Fallback**: If no model is found, falls back to simple EAR computed from eye bounding boxes
4. **Drowsiness Decision**: If eyes are closed continuously beyond the configured duration, an alarm plays and an event is logged

## File Structure

```
driver-sleep-detection/
├── drowsiness_detector.py      # Main detection logic (model+EAR)
├── utils.py                    # Helpers (EAR, HOG, eye cropping)
├── collect_training_images.py  # Collect real images for training (NEW)
├── train_from_real_images.py   # Train model from real images (NEW)
├── test_model.py                # Test model accuracy and live detection (NEW)
├── train_from_data.py          # Auto-train model with synthetic data
├── calibrate_eye_classifier.py # Manual calibration from webcam
├── generate_alarm.py           # Script to generate alarm.wav
├── training_data/              # Collected training images (created)
│   ├── open/                   # Open eye images
│   └── closed/                 # Closed eye images
├── models/                     # Trained models (created)
│   └── eye_state_svm.joblib    # Trained SVM model
├── alarm.wav                    # Alarm sound file (generated)
├── drowsiness_log.txt          # Log file (created automatically)
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Output Files

- `drowsiness_log.txt`: Records timestamps of all drowsiness alerts
  - Format: `YYYY-MM-DD HH:MM:SS - DROWSINESS ALERT TRIGGERED`

## Performance

- Typical FPS: ~20-30 on standard laptops (depends on hardware and lighting)
- CPU usage: Moderate (Haar + small SVM)
- Memory usage: Low (~200-300 MB)

## Troubleshooting

### Camera not opening
- Ensure your webcam is not being used by another application
- Try changing camera index: `cv2.VideoCapture(1)` instead of `cv2.VideoCapture(0)`

### Alarm not playing
- Ensure `alarm.wav` exists in the project directory
- Install pygame: `pip install pygame`
- For alternative, install playsound: `pip install playsound`

### Low FPS
- Close other applications using the camera
- Reduce video resolution in the code (modify `cap.set(cv2.CAP_PROP_FRAME_WIDTH, ...)`)
- Adjust MediaPipe detection confidence thresholds

### False positives (alarm triggers too often)
**IMPORTANT:** If you're getting false positives, the model was likely trained on synthetic data which doesn't match real images well.

**Solution:** Retrain using your own images:
1. Run `python collect_training_images.py` to collect real images
2. Run `python train_from_real_images.py` to train a new model
3. The new model will be much more accurate!

If false positives persist:
- Increase `ear_threshold` in `drowsiness_detector.py` (e.g., 0.25 instead of 0.20)
- Increase `drowsy_duration` (e.g., 3.5 instead of 2.5)

### False negatives (not detecting drowsiness)
**IMPORTANT:** If the model is not detecting when you're actually drowsy:

1. **Test the model first:**
   ```bash
   python test_model.py
   ```
   This will show if the model is working correctly on your training data.

2. **Test live detection:**
   ```bash
   python test_model.py live
   ```
   Close your eyes and see if the model shows "CLOSED". If it doesn't, the model may need retraining.

3. **If model is not working:**
   - Make sure you collected enough closed eye samples (100+)
   - Ensure closed eye samples are actually of closed eyes
   - Retrain: `python train_from_real_images.py`

4. **Adjust sensitivity if needed:**
   - Decrease `ear_threshold` in `drowsiness_detector.py` (e.g., 0.20 instead of 0.22)
   - Decrease `drowsy_duration` (e.g., 1.5 instead of 2.0)

## Testing

To test the system:
1. Ensure good lighting for face detection
2. Sit at a comfortable distance from the webcam (about 1-2 feet)
3. The system will display "Awake" when eyes are open
4. Close your eyes for 3 seconds to trigger the alarm
5. Check `drowsiness_log.txt` to verify logging is working

## Notes

- The system works best with good lighting and clear view of the face
- Make sure your face is fully visible to the camera
- The EAR threshold may need adjustment based on individual differences
- For production use, consider additional sensors (head pose, yawning detection, etc.)

## License

This project is provided as-is for educational and personal use.

