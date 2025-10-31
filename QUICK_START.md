# Quick Start Guide - Driver Sleep Detection

## Problem: False Positives
If the alarm triggers when you're awake, the model was likely trained on synthetic (fake) data that doesn't match real images well.

## Solution: Train with Real Images

### Step 1: Collect Your Eye Images (5-10 minutes)
```bash
python collect_training_images.py
```

1. Look at your webcam
2. Press `o` key repeatedly when your eyes are **OPEN** (collect 100-200 samples)
3. Press `c` key repeatedly when your eyes are **CLOSED** (collect 100-200 samples)
4. Press `s` for quick auto-save (saves 5 samples automatically)
5. Press `q` when done

**Tips:**
- Good lighting helps!
- Vary your head position slightly
- Look directly at the camera
- Make sure both eyes are visible

Images are saved to `training_data/open/` and `training_data/closed/`

### Step 2: Train the Model (1-2 minutes)
```bash
python train_from_real_images.py
```

This will:
- Load your collected images
- Create augmented versions (brightness, rotation, etc.)
- Train a model specifically for your face
- Save it to `models/eye_state_svm.joblib`

### Step 3: Use the Improved Detector
```bash
python drowsiness_detector.py
```

The new model is trained on **your real images**, so it will be much more accurate!

## What Changed?

✅ **Improved image collection** - Better UI, easier to use  
✅ **Real image training** - Uses your actual eye images instead of synthetic data  
✅ **Data augmentation** - Automatically creates variations for better training  
✅ **Conservative detection** - Requires both eyes closed + EAR agreement to reduce false positives  
✅ **Better model parameters** - Optimized for accuracy

## Troubleshooting

**Still getting false positives?**
- Make sure you collected enough samples (100+ per class)
- Try collecting more samples with different lighting
- Adjust thresholds in `drowsiness_detector.py` if needed

**Model not loading?**
- Make sure `models/eye_state_svm.joblib` exists
- Run the training script again if needed

