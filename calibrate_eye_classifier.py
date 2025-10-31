import os
import time
import cv2
import numpy as np
from pathlib import Path
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from joblib import dump
from utils import get_eye_regions, crop_and_normalize_eye, extract_hog_features


def collect_samples(target_count_per_class: int = 200, display_scale: float = 1.0):
    """
    Collect eye samples for 'open' and 'closed' classes using webcam.
    Controls:
      - Press 'o' to record current detected eyes as OPEN sample
      - Press 'c' to record current detected eyes as CLOSED sample
      - Press 'q' to finish collection early
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return None

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    if face_cascade.empty() or eye_cascade.empty():
        print("Error: Failed to load Haar cascades")
        return None

    open_samples = []
    closed_samples = []

    print("Calibration started. Look at the camera in good lighting.")
    print("Press 'o' to save OPEN-eye sample, 'c' to save CLOSED-eye sample, 'q' to finish.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                left_eye, right_eye = get_eye_regions(face_cascade, eye_cascade, gray, (x, y, w, h))

                for eye_bbox, color in [(left_eye, (255, 0, 0)), (right_eye, (255, 0, 0))]:
                    if eye_bbox is not None:
                        ex, ey, ew, eh = eye_bbox
                        cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), color, 1)

                # Prepare displays
                left_img = crop_and_normalize_eye(gray, left_eye) if left_eye is not None else None
                right_img = crop_and_normalize_eye(gray, right_eye) if right_eye is not None else None
                if left_img is not None:
                    cv2.imshow('Left Eye', left_img)
                if right_img is not None:
                    cv2.imshow('Right Eye', right_img)

            # HUD text
            cv2.putText(frame, f"Open: {len(open_samples)}/{target_count_per_class}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Closed: {len(closed_samples)}/{target_count_per_class}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, "o: open, c: closed, q: finish", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow('Calibration', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('o'):
                # Save both eyes if available
                for eye_img in [crop_and_normalize_eye(gray, left_eye), crop_and_normalize_eye(gray, right_eye)]:
                    if eye_img is not None:
                        open_samples.append(eye_img)
            elif key == ord('c'):
                for eye_img in [crop_and_normalize_eye(gray, left_eye), crop_and_normalize_eye(gray, right_eye)]:
                    if eye_img is not None:
                        closed_samples.append(eye_img)

            # Stop when enough samples collected
            if len(open_samples) >= target_count_per_class and len(closed_samples) >= target_count_per_class:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Collected open: {len(open_samples)}, closed: {len(closed_samples)}")
    return open_samples, closed_samples


essential_model_dir = Path('models')
essential_model_dir.mkdir(exist_ok=True)
model_path = essential_model_dir / 'eye_state_svm.joblib'


def train_and_save_model(open_samples, closed_samples, model_out_path=model_path):
    X = []
    y = []
    for img in open_samples:
        X.append(extract_hog_features(img))
        y.append(0)  # 0 = open
    for img in closed_samples:
        X.append(extract_hog_features(img))
        y.append(1)  # 1 = closed

    X = np.array(X)
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = Pipeline([
        ('scaler', StandardScaler(with_mean=False)),  # features are already non-negative
        ('svm', LinearSVC(C=1.0, class_weight='balanced', max_iter=10000))
    ])

    print("Training SVM...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=['open', 'closed']))

    dump(clf, model_out_path)
    print(f"Model saved to {model_out_path}")


if __name__ == '__main__':
    samples = collect_samples(target_count_per_class=150)
    if samples is None:
        raise SystemExit(1)
    open_samples, closed_samples = samples
    if len(open_samples) < 40 or len(closed_samples) < 40:
        print("Not enough samples collected. Please rerun and collect more.")
        raise SystemExit(1)
    train_and_save_model(open_samples, closed_samples)





