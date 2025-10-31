"""
Train eye state classifier using real images collected from webcam.
Includes data augmentation to improve model generalization.

Usage:
    python train_from_real_images.py
"""

import os
import cv2
import numpy as np
from pathlib import Path
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump
from utils import extract_hog_features
import random


def augment_image(img):
    """
    Apply data augmentation to increase training data diversity.
    
    Args:
        img: Input grayscale image (numpy array)
    
    Returns:
        list: List of augmented images
    """
    if img is None or img.size == 0:
        return []
    
    augmented = [img.copy()]  # Always include original
    h, w = img.shape
    center = (w // 2, h // 2)
    
    # Brightness variations
    for factor in [0.8, 0.9, 1.1, 1.2]:
        bright = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        augmented.append(bright)
    
    # Contrast variations
    for alpha in [0.7, 0.85, 1.15, 1.3]:
        contrasted = cv2.convertScaleAbs(img, alpha=alpha, beta=0)
        augmented.append(contrasted)
    
    # Small translations
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)]:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        translated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(translated)
    
    # Slight rotation
    for angle in [-2, -1, 1, 2]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(rotated)
    
    # Gaussian blur (simulating focus issues)
    for ksize in [3, 5]:
        blurred = cv2.GaussianBlur(img, (ksize, ksize), 0)
        augmented.append(blurred)
    
    # Add noise (simulating camera noise)
    for noise_level in [3, 5, 8]:
        noise = np.random.randint(-noise_level, noise_level, (h, w), dtype=np.int16)
        noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        augmented.append(noisy)
    
    # Slight scaling
    for scale in [0.95, 1.05]:
        M = cv2.getRotationMatrix2D(center, 0, scale)
        scaled = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        augmented.append(scaled)
    
    # Gamma correction (different lighting)
    for gamma in [0.75, 0.9, 1.1, 1.25]:
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255
                         for i in np.arange(0, 256)]).astype("uint8")
        gamma_corrected = cv2.LUT(img, table)
        augmented.append(gamma_corrected)
    
    # Histogram equalization (sometimes)
    if random.random() > 0.5:
        equalized = cv2.equalizeHist(img)
        augmented.append(equalized)
    
    return augmented


def load_training_images(data_dir='training_data', augment=True):
    """
    Load training images from directory structure.
    
    Expected structure:
        training_data/
            open/
                *.png
            closed/
                *.png
    
    Args:
        data_dir: Root directory containing open/ and closed/ subdirectories
        augment: Whether to apply data augmentation
    
    Returns:
        tuple: (X_features, y_labels)
    """
    print("Loading training images...")
    base_path = Path(data_dir)
    open_dir = base_path / 'open'
    closed_dir = base_path / 'closed'
    
    if not open_dir.exists() or not closed_dir.exists():
        raise ValueError(f"Training data directory structure not found. Expected:")
        print(f"  {open_dir}/")
        print(f"  {closed_dir}/")
        print("\nPlease run collect_training_images.py first to collect images.")
    
    X = []
    y = []
    
    # Load open eye images
    open_files = list(open_dir.glob('*.png'))
    print(f"  Found {len(open_files)} open eye images")
    for img_path in open_files:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            if augment:
                augmented_imgs = augment_image(img)
            else:
                augmented_imgs = [img]
            
            for aug_img in augmented_imgs:
                features = extract_hog_features(aug_img)
                X.append(features)
                y.append(0)  # 0 = open
    
    # Load closed eye images
    closed_files = list(closed_dir.glob('*.png'))
    print(f"  Found {len(closed_files)} closed eye images")
    for img_path in closed_files:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            if augment:
                augmented_imgs = augment_image(img)
            else:
                augmented_imgs = [img]
            
            for aug_img in augmented_imgs:
                features = extract_hog_features(aug_img)
                X.append(features)
                y.append(1)  # 1 = closed
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\nLoaded {len(X)} total samples:")
    print(f"  Open eyes: {np.sum(y == 0)} (after augmentation)")
    print(f"  Closed eyes: {np.sum(y == 1)} (after augmentation)")
    
    return X, y


def train_model(model_path='models/eye_state_svm.joblib'):
    """
    Train the eye state classifier using real images.
    
    Args:
        model_path: Path to save the trained model
    """
    print("=" * 60)
    print("Training Eye State Classifier from Real Images")
    print("=" * 60)
    
    # Create models directory
    model_dir = Path(model_path).parent
    model_dir.mkdir(exist_ok=True)
    
    try:
        # Load training data
        print("\n1. Loading training images...")
        X, y = load_training_images(augment=True)
        
        if len(X) == 0:
            raise ValueError("No training images found. Please collect images first using:")
            print("  python collect_training_images.py")
        
        # Check class balance
        open_count = np.sum(y == 0)
        closed_count = np.sum(y == 1)
        
        if open_count == 0 or closed_count == 0:
            raise ValueError(f"Insufficient data: {open_count} open, {closed_count} closed")
        
        # Warn if imbalanced
        if abs(open_count - closed_count) / max(open_count, closed_count) > 0.3:
            print(f"\nWarning: Class imbalance detected ({open_count} vs {closed_count})")
            print("Model will use class_weight='balanced' to compensate")
        
        # Split data
        print("\n2. Splitting data into train/test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"   Training set: {len(X_train)} samples")
        print(f"   Test set: {len(X_test)} samples")
        
        # Train model with optimized parameters
        print("\n3. Training SVM classifier...")
        print("   (This may take a minute...)")
        
        # Use balanced class weights to handle imbalanced data
        # C parameter optimized for better generalization
        clf = Pipeline([
            ('scaler', StandardScaler(with_mean=False)),
            ('svm', LinearSVC(
                C=1.0,
                class_weight='balanced',  # Handle class imbalance
                max_iter=30000,
                random_state=42,
                dual=False,
                tol=1e-5
            ))
        ])
        
        clf.fit(X_train, y_train)
        
        # Evaluate on test set
        print("\n4. Evaluating model on test set...")
        y_pred = clf.predict(X_test)
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['open', 'closed']))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"               Predicted")
        print(f"            Open  Closed")
        print(f"Actual Open   {cm[0][0]:4d}   {cm[0][1]:4d}")
        print(f"       Closed  {cm[1][0]:4d}   {cm[1][1]:4d}")
        
        # Cross-validation score
        print("\n5. Cross-validation score...")
        cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='accuracy')
        print(f"   5-fold CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        
        # Save model
        dump(clf, model_path)
        print(f"\n6. Model saved to: {model_path}")
        
        # Final accuracy
        train_acc = clf.score(X_train, y_train)
        test_acc = clf.score(X_test, y_test)
        print(f"\nFinal Accuracy:")
        print(f"   Training: {train_acc:.3f}")
        print(f"   Test: {test_acc:.3f}")
        
        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print("=" * 60)
        print(f"\nYou can now use the improved detector:")
        print(f"  python drowsiness_detector.py")
        
        return clf
    
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    import sys
    
    model_path = 'models/eye_state_svm.joblib'
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    
    train_model(model_path)

