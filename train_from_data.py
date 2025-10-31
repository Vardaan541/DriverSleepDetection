"""
Automatically train eye state classifier using synthetic and augmented data.
This script generates training samples and trains the model without requiring
manual data collection.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from joblib import dump
from utils import extract_hog_features
import urllib.request
import tempfile
import zipfile


def create_synthetic_eye_image(eye_state='open', width=34, height=26, with_glasses=False, eye_variation='normal'):
    """
    Create a synthetic eye image based on state, with support for glasses and variations.
    
    Args:
        eye_state: 'open' or 'closed'
        width: Image width
        height: Image height
        with_glasses: Whether to add glasses/spectacles
        eye_variation: 'normal', 'small', 'large', 'narrow', 'wide'
    
    Returns:
        numpy array: Grayscale eye image
    """
    img = np.full((height, width), 180, dtype=np.uint8)  # Background skin tone
    center_x, center_y = width // 2, height // 2
    
    # Eye shape parameters based on variation
    shape_params = {
        'normal': (width//2 - 2, height//2 - 1),
        'small': (width//2 - 4, height//2 - 2),
        'large': (width//2, height//2),
        'narrow': (width//2 - 3, height//2 - 2),
        'wide': (width//2 - 1, height//2 - 1)
    }
    eye_w, eye_h = shape_params.get(eye_variation, shape_params['normal'])
    
    if eye_state == 'open':
        # Draw an open eye: elliptical shape with iris and pupil
        # Eye outline (ellipse) - sclera
        cv2.ellipse(img, (center_x, center_y), (eye_w, eye_h), 
                   0, 0, 360, 230, -1)
        cv2.ellipse(img, (center_x, center_y), (eye_w, eye_h), 
                   0, 0, 360, 200, 2)
        
        # Upper eyelid
        top_pts = np.array([[center_x - eye_w, center_y - eye_h//2],
                           [center_x - eye_w//2, center_y - eye_h//2 - 1],
                           [center_x, center_y - eye_h//2],
                           [center_x + eye_w//2, center_y - eye_h//2 - 1],
                           [center_x + eye_w, center_y - eye_h//2]], np.int32)
        cv2.polylines(img, [top_pts], False, 180, 1)
        
        # Lower eyelid
        bottom_pts = np.array([[center_x - eye_w, center_y + eye_h//2],
                              [center_x - eye_w//2, center_y + eye_h//2 + 1],
                              [center_x, center_y + eye_h//2],
                              [center_x + eye_w//2, center_y + eye_h//2 + 1],
                              [center_x + eye_w, center_y + eye_h//2]], np.int32)
        cv2.polylines(img, [bottom_pts], False, 200, 1)
        
        # Iris - position can vary slightly
        iris_offset_x = np.random.randint(-2, 3)
        iris_offset_y = np.random.randint(-1, 2)
        iris_center = (center_x + iris_offset_x, center_y + iris_offset_y)
        iris_radius = max(eye_h//3, 4)
        cv2.circle(img, iris_center, iris_radius, 100, -1)
        
        # Pupil
        pupil_radius = max(iris_radius//2, 2)
        cv2.circle(img, iris_center, pupil_radius, 20, -1)
        
        # Highlight
        highlight_x = iris_center[0] - 2
        highlight_y = iris_center[1] - 2
        if 0 <= highlight_x < width and 0 <= highlight_y < height:
            cv2.circle(img, (highlight_x, highlight_y), 2, 255, -1)
    else:  # closed
        # Draw a closed eye: curved line with variations
        curve_depth = np.random.randint(1, 3)
        pts = np.array([[2, center_y], 
                       [width//4, center_y - curve_depth], 
                       [width//2, center_y], 
                       [3*width//4, center_y - curve_depth], 
                       [width-2, center_y]], np.int32)
        cv2.polylines(img, [pts], False, 160, 2)
        cv2.fillPoly(img, [pts], 140)
        
        # Add eyelash details
        for x in range(4, width-4, 4):
            cv2.line(img, (x, center_y), (x, center_y - 1), 150, 1)
    
    # Add glasses/spectacles if requested
    if with_glasses:
        # Glasses frame - horizontal line above and below eye
        frame_thickness = 2
        frame_y_top = max(0, center_y - eye_h - 2)
        frame_y_bottom = min(height, center_y + eye_h + 2)
        
        # Top frame
        cv2.rectangle(img, (0, frame_y_top), (width, frame_y_top + frame_thickness), 
                     100, -1)
        # Bottom frame
        cv2.rectangle(img, (0, frame_y_bottom - frame_thickness), (width, frame_y_bottom), 
                     100, -1)
        
        # Side frames (lens edges)
        cv2.rectangle(img, (0, frame_y_top), (3, frame_y_bottom), 90, -1)
        cv2.rectangle(img, (width-3, frame_y_top), (width, frame_y_bottom), 90, -1)
        
        # Glasses reflection/glare (common with glasses)
        if np.random.random() > 0.5:  # 50% chance of reflection
            glare_x = np.random.randint(width//4, 3*width//4)
            glare_y = np.random.randint(frame_y_top, frame_y_bottom)
            cv2.ellipse(img, (glare_x, glare_y), (width//6, height//8), 
                       np.random.randint(0, 360), 0, 360, 220, -1)
    
    # Add realistic skin texture and shadows (more variation)
    texture_intensity = np.random.randint(5, 15)
    texture = np.random.randint(-texture_intensity, texture_intensity, (height, width), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + texture, 0, 255).astype(np.uint8)
    
    # Simulate webcam compression artifacts and noise
    # Add salt and pepper noise (simulating low quality webcam)
    if np.random.random() > 0.5:
        noise_amount = np.random.randint(100, 300)
        noise_mask = np.random.random((height, width)) < (noise_amount / (width * height))
        img[noise_mask] = np.random.choice([0, 255], size=np.sum(noise_mask))
    
    # Add Gaussian noise (simulating sensor noise)
    gaussian_noise = np.random.normal(0, np.random.randint(3, 8), (height, width))
    img = np.clip(img.astype(np.float32) + gaussian_noise, 0, 255).astype(np.uint8)
    
    # Simulate lower resolution/resampling (webcam quality)
    if np.random.random() > 0.6:
        scale = np.random.uniform(0.7, 0.95)
        new_h, new_w = int(height * scale), int(width * scale)
        if new_h > 0 and new_w > 0:
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            img = cv2.resize(resized, (width, height), interpolation=cv2.INTER_LINEAR)
    
    # Apply histogram equalization (but not always - more variation)
    if np.random.random() > 0.3:
        img = cv2.equalizeHist(img)
    else:
        # Just normalize
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    
    # Add slight Gaussian blur for realism (simulating camera blur/focus issues)
    blur_prob = np.random.random()
    if blur_prob > 0.5:  # 50% chance of some blur
        ksize = np.random.choice([3, 5])
        img = cv2.GaussianBlur(img, (ksize, ksize), np.random.uniform(0.5, 1.5))
    
    # Add vignetting effect (common in webcams)
    if np.random.random() > 0.7:
        center_x, center_y = width // 2, height // 2
        y, x = np.ogrid[:height, :width]
        mask = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        max_dist = np.sqrt(center_x**2 + center_y**2)
        vignette = 1 - (mask / max_dist) * np.random.uniform(0.1, 0.3)
        img = np.clip(img.astype(np.float32) * vignette, 0, 255).astype(np.uint8)
    
    return img


def augment_image(img):
    """
    Apply extensive data augmentation to an image.
    
    Args:
        img: Input grayscale image
    
    Returns:
        list: List of augmented images
    """
    augmented = [img]  # Include original
    h, w = img.shape
    center = (w // 2, h // 2)
    
    # Brightness variations (more range)
    for factor in [0.7, 0.85, 1.15, 1.3]:
        bright = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        augmented.append(bright)
    
    # Contrast variations
    for alpha in [0.8, 1.2]:
        contrasted = cv2.convertScaleAbs(img, alpha=alpha, beta=0)
        augmented.append(contrasted)
    
    # Small translations (more directions)
    for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)]:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        translated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(translated)
    
    # Slight rotation (more angles)
    for angle in [-3, -1.5, 1.5, 3]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(rotated)
    
    # Gaussian blur variations (simulating different focus)
    for ksize in [3, 5]:
        blurred = cv2.GaussianBlur(img, (ksize, ksize), 0)
        augmented.append(blurred)
    
    # Noise addition (simulating camera noise)
    for noise_level in [5, 10]:
        noise = np.random.randint(-noise_level, noise_level, (h, w), dtype=np.int16)
        noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        augmented.append(noisy)
    
    # Scaling variations (slight zoom)
    for scale in [0.95, 1.05]:
        M = cv2.getRotationMatrix2D(center, 0, scale)
        scaled = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(scaled)
    
    # Gamma correction (different lighting conditions)
    for gamma in [0.8, 1.2]:
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255
                         for i in np.arange(0, 256)]).astype("uint8")
        gamma_corrected = cv2.LUT(img, table)
        augmented.append(gamma_corrected)
    
    return augmented


def generate_training_data(num_samples_per_class=1500):
    """
    Generate extensive synthetic training data with augmentation, including glasses.
    
    Args:
        num_samples_per_class: Number of samples per class (open/closed)
    
    Returns:
        tuple: (X_features, y_labels)
    """
    print("Generating synthetic eye images with variations (including glasses)...")
    X = []
    y = []
    
    eye_variations = ['normal', 'small', 'large', 'narrow', 'wide']
    glasses_probability = 0.4  # 40% of samples will have glasses
    
    # Track generated counts
    open_count = 0
    closed_count = 0
    
    # Generate open eyes with all variations
    print("  Generating open eye samples...")
    while open_count < num_samples_per_class:
        # Random variation
        eye_var = np.random.choice(eye_variations)
        has_glasses = np.random.random() < glasses_probability
        
        base_img = create_synthetic_eye_image('open', 
                                              with_glasses=has_glasses,
                                              eye_variation=eye_var)
        
        # Augment
        augmented = augment_image(base_img)
        
        for aug_img in augmented:
            if open_count >= num_samples_per_class:
                break
            features = extract_hog_features(aug_img)
            X.append(features)
            y.append(0)  # 0 = open
            open_count += 1
        
        # Also add some non-augmented samples for diversity
        if open_count < num_samples_per_class and np.random.random() > 0.7:
            features = extract_hog_features(base_img)
            X.append(features)
            y.append(0)
            open_count += 1
    
    # Generate closed eyes with all variations
    print("  Generating closed eye samples...")
    while closed_count < num_samples_per_class:
        # Random variation
        eye_var = np.random.choice(eye_variations)
        has_glasses = np.random.random() < glasses_probability
        
        base_img = create_synthetic_eye_image('closed',
                                              with_glasses=has_glasses,
                                              eye_variation=eye_var)
        
        # Augment
        augmented = augment_image(base_img)
        
        for aug_img in augmented:
            if closed_count >= num_samples_per_class:
                break
            features = extract_hog_features(aug_img)
            X.append(features)
            y.append(1)  # 1 = closed
            closed_count += 1
        
        # Also add some non-augmented samples
        if closed_count < num_samples_per_class and np.random.random() > 0.7:
            features = extract_hog_features(base_img)
            X.append(features)
            y.append(1)
            closed_count += 1
    
    print(f"\nGenerated {open_count} open eye samples")
    print(f"Generated {closed_count} closed eye samples")
    print(f"  - With glasses: ~{int(len(y) * glasses_probability)} samples")
    print(f"  - Different eye shapes: {len(eye_variations)} variations")
    
    return np.array(X), np.array(y)


def download_and_extract_eyes_from_face_dataset():
    """
    Attempt to download a small public dataset and extract eye regions.
    Falls back to synthetic generation if download fails.
    
    Returns:
        tuple: (X_features, y_labels) or None if fails
    """
    # This is a placeholder - in practice, you'd download from a known source
    # For now, we'll use synthetic generation which is more reliable
    return None


def train_model_from_generated_data(model_path='models/eye_state_svm.joblib'):
    """
    Train the eye state classifier using generated data.
    
    Args:
        model_path: Path to save the trained model
    """
    print("=" * 60)
    print("Training Eye State Classifier")
    print("=" * 60)
    
    # Create models directory
    model_dir = Path(model_path).parent
    model_dir.mkdir(exist_ok=True)
    
    # Generate training data (increased for better accuracy)
    print("\n1. Generating training data...")
    X, y = generate_training_data(num_samples_per_class=1500)
    
    print(f"\n2. Training set: {len(X)} samples")
    print(f"   - Open eyes: {np.sum(y == 0)}")
    print(f"   - Closed eyes: {np.sum(y == 1)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n3. Training SVM classifier...")
    # Create pipeline with scaling and SVM (optimized for better accuracy)
    # Using C=0.5 for better generalization, and increased max_iter
    clf = Pipeline([
        ('scaler', StandardScaler(with_mean=False)),
        ('svm', LinearSVC(C=0.5, class_weight='balanced', max_iter=20000, 
                          random_state=42, dual=False, tol=1e-5))
    ])
    
    clf.fit(X_train, y_train)
    
    # Evaluate
    print("\n4. Evaluating model...")
    y_pred = clf.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['open', 'closed']))
    
    # Save model
    dump(clf, model_path)
    print(f"\n5. Model saved to: {model_path}")
    
    # Calculate accuracy
    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)
    print(f"\nTraining Accuracy: {train_acc:.3f}")
    print(f"Test Accuracy: {test_acc:.3f}")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    print(f"\nYou can now use the detector with:")
    print(f"  python drowsiness_detector.py")
    
    return clf


if __name__ == '__main__':
    import sys
    
    model_path = 'models/eye_state_svm.joblib'
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    
    try:
        train_model_from_generated_data(model_path)
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

