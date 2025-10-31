"""
Test script to verify the eye state model is working correctly.
Shows what the model predicts for open vs closed eyes.
"""

import cv2
import numpy as np
from pathlib import Path
from joblib import load
from utils import get_eye_regions, crop_and_normalize_eye, extract_hog_features
from sklearn.metrics import classification_report
import os


def test_model_on_training_data():
    """Test model accuracy on collected training data."""
    model_path = Path('models/eye_state_svm.joblib')
    if not model_path.exists():
        print("Error: Model not found!")
        print("Please train the model first:")
        print("  python train_from_real_images.py")
        return None
    
    print("Loading model...")
    model = load(model_path)
    
    training_dir = Path('training_data')
    if not training_dir.exists():
        print("Error: Training data directory not found!")
        print("Please collect images first:")
        print("  python collect_training_images.py")
        return None
    
    open_dir = training_dir / 'open'
    closed_dir = training_dir / 'closed'
    
    if not open_dir.exists() or not closed_dir.exists():
        print("Error: Training data subdirectories not found!")
        return None
    
    print("\nTesting model on training images...")
    print("=" * 60)
    
    X = []
    y = []
    
    # Load open images
    open_files = list(open_dir.glob('*.png'))[:50]  # Test on first 50
    for img_path in open_files:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            feats = extract_hog_features(img)
            X.append(feats)
            y.append(0)  # 0 = open
    
    # Load closed images
    closed_files = list(closed_dir.glob('*.png'))[:50]  # Test on first 50
    for img_path in closed_files:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            feats = extract_hog_features(img)
            X.append(feats)
            y.append(1)  # 1 = closed
    
    if len(X) == 0:
        print("No test images found!")
        return None
    
    X = np.array(X)
    y = np.array(y)
    
    # Predict
    y_pred = model.predict(X)
    
    # Calculate accuracy
    accuracy = np.mean(y_pred == y)
    print(f"\nTest Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
    print(f"\nTested on {len(X)} images:")
    print(f"  Open eyes: {np.sum(y == 0)}")
    print(f"  Closed eyes: {np.sum(y == 1)}")
    
    print("\nClassification Report:")
    print(classification_report(y, y_pred, target_names=['open', 'closed']))
    
    # Count errors
    errors = np.sum(y_pred != y)
    open_errors = np.sum((y == 0) & (y_pred == 1))  # Predicted closed but actually open
    closed_errors = np.sum((y == 1) & (y_pred == 0))  # Predicted open but actually closed
    
    print(f"\nErrors:")
    print(f"  False positives (predicted closed when open): {open_errors}")
    print(f"  False negatives (predicted open when closed): {closed_errors}")
    
    if accuracy < 0.8:
        print("\n⚠️  WARNING: Model accuracy is low!")
        print("   Consider:")
        print("   1. Collecting more training images")
        print("   2. Retraining the model")
        print("   3. Checking if images are properly labeled")
    
    return model


def test_model_live():
    """Test model with live webcam feed."""
    model_path = Path('models/eye_state_svm.joblib')
    if not model_path.exists():
        print("Error: Model not found!")
        print("Please train the model first:")
        print("  python train_from_real_images.py")
        return
    
    print("Loading model...")
    model = load(model_path)
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )
    
    print("\nLive Model Test")
    print("=" * 60)
    print("Close your eyes to test if model detects 'CLOSED'")
    print("Press 'q' to quit")
    print("=" * 60)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
            )
            
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                left_eye, right_eye = get_eye_regions(
                    face_cascade, eye_cascade, gray, (x, y, w, h)
                )
                
                # Test left eye
                if left_eye is not None:
                    left_img = crop_and_normalize_eye(gray, left_eye)
                    if left_img is not None:
                        feats = extract_hog_features(left_img).reshape(1, -1)
                        pred = model.predict(feats)[0]
                        is_closed = bool(pred == 1)
                        
                        ex, ey, ew, eh = left_eye
                        color = (0, 0, 255) if is_closed else (0, 255, 0)
                        cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), color, 2)
                        label = "LEFT: CLOSED" if is_closed else "LEFT: OPEN"
                        cv2.putText(frame, label, (ex, ey - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Test right eye
                if right_eye is not None:
                    right_img = crop_and_normalize_eye(gray, right_eye)
                    if right_img is not None:
                        feats = extract_hog_features(right_img).reshape(1, -1)
                        pred = model.predict(feats)[0]
                        is_closed = bool(pred == 1)
                        
                        ex, ey, ew, eh = right_eye
                        color = (0, 0, 255) if is_closed else (0, 255, 0)
                        cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), color, 2)
                        label = "RIGHT: CLOSED" if is_closed else "RIGHT: OPEN"
                        cv2.putText(frame, label, (ex, ey - 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            cv2.putText(frame, "Close your eyes to test detection", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Model Test - Close Your Eyes', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    import sys
    
    print("=" * 60)
    print("Eye State Model Test")
    print("=" * 60)
    
    if len(sys.argv) > 1 and sys.argv[1] == 'live':
        test_model_live()
    else:
        # Test on training data first
        model = test_model_on_training_data()
        
        if model is not None:
            print("\n" + "=" * 60)
            response = input("\nTest model live with webcam? (y/n): ")
            if response.lower() == 'y':
                test_model_live()

