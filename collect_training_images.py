"""
Improved image collection script for training the eye state classifier.
Automatically collects and saves eye images when you press keys.

Usage:
    python collect_training_images.py
    
Press 'o' to save OPEN eye samples
Press 'c' to save CLOSED eye samples
Press 'q' to quit and train the model

Images are saved in training_data/open/ and training_data/closed/ directories
"""

import os
import cv2
import numpy as np
from pathlib import Path
from utils import get_eye_regions, crop_and_normalize_eye
import time


def setup_directories():
    """Create directories for storing training images."""
    base_dir = Path('training_data')
    open_dir = base_dir / 'open'
    closed_dir = base_dir / 'closed'
    
    open_dir.mkdir(parents=True, exist_ok=True)
    closed_dir.mkdir(parents=True, exist_ok=True)
    
    return open_dir, closed_dir


def get_next_image_number(directory):
    """Get the next image number for saving."""
    existing_files = list(directory.glob('*.png'))
    if not existing_files:
        return 0
    numbers = [int(f.stem) for f in existing_files if f.stem.isdigit()]
    return max(numbers) + 1 if numbers else 0


def save_eye_images(left_img, right_img, directory, prefix):
    """Save eye images with sequential numbering."""
    if left_img is None and right_img is None:
        return 0
    
    saved_count = 0
    img_num = get_next_image_number(directory)
    
    if left_img is not None:
        left_path = directory / f'{img_num}_left.png'
        cv2.imwrite(str(left_path), left_img)
        saved_count += 1
    
    if right_img is not None:
        right_path = directory / f'{img_num}_right.png'
        cv2.imwrite(str(right_path), right_img)
        saved_count += 1
    
    return saved_count


def collect_training_images():
    """Main function to collect training images from webcam."""
    print("=" * 60)
    print("Eye State Training Image Collection")
    print("=" * 60)
    print("\nInstructions:")
    print("  - Press 'o' to save OPEN eye samples")
    print("  - Press 'c' to save CLOSED eye samples")
    print("  - Press 's' to auto-save (collects 5 samples quickly)")
    print("  - Press 'q' to quit")
    print("\nTips:")
    print("  - Ensure good lighting")
    print("  - Look directly at the camera")
    print("  - Collect at least 100 samples per class for good accuracy")
    print("  - Vary your head position slightly for better training")
    print("=" * 60)
    
    # Setup directories
    open_dir, closed_dir = setup_directories()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Warning: CAP_DSHOW failed, trying default backend")
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return None, None
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Load cascades
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )
    
    if face_cascade.empty() or eye_cascade.empty():
        print("Error: Failed to load Haar cascades")
        cap.release()
        return None, None
    
    open_count = 0
    closed_count = 0
    last_save_time = {'o': 0, 'c': 0}
    auto_save_count = 0
    auto_save_mode = False
    auto_save_target = 0
    auto_save_type = None
    
    print("\nStarting collection...")
    print("Look at the camera and press 'o' for open or 'c' for closed eyes\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            left_eye = None
            right_eye = None
            left_img = None
            right_img = None
            
            if len(faces) > 0:
                # Use largest face
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Get eye regions
                left_eye, right_eye = get_eye_regions(
                    face_cascade, eye_cascade, gray, (x, y, w, h)
                )
                
                # Crop and normalize eyes
                left_img = crop_and_normalize_eye(gray, left_eye) if left_eye else None
                right_img = crop_and_normalize_eye(gray, right_eye) if right_eye else None
                
                # Draw eye boxes
                for eye_bbox, color in [(left_eye, (255, 0, 0)), (right_eye, (255, 0, 0))]:
                    if eye_bbox is not None:
                        ex, ey, ew, eh = eye_bbox
                        cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), color, 1)
                
                # Display eye crops
                if left_img is not None:
                    display_left = cv2.resize(left_img, (136, 104))
                    cv2.imshow('Left Eye', display_left)
                if right_img is not None:
                    display_right = cv2.resize(right_img, (136, 104))
                    cv2.imshow('Right Eye', display_right)
            
            # Status display
            status_y = 30
            cv2.rectangle(frame, (10, 10), (300, 150), (0, 0, 0), -1)
            cv2.putText(frame, f"Open: {open_count}", (20, status_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Closed: {closed_count}", (20, status_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, "o: open | c: closed | s: auto | q: quit",
                       (20, status_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if auto_save_mode:
                cv2.putText(frame, f"Auto-saving {auto_save_type}... ({auto_save_count}/{auto_save_target})",
                           (20, status_y + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            # Check if eyes are detected
            if left_img is None and right_img is None:
                cv2.putText(frame, "NO EYES DETECTED", (20, status_y + 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            cv2.imshow('Collect Training Images', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            current_time = time.time()
            
            if key == ord('q'):
                break
            elif key == ord('o'):
                # Prevent too rapid saving (debounce)
                if current_time - last_save_time['o'] > 0.3:
                    if left_img is not None or right_img is not None:
                        saved = save_eye_images(left_img, right_img, open_dir, 'open')
                        open_count += saved
                        print(f"Saved {saved} OPEN eye image(s). Total: {open_count}")
                        last_save_time['o'] = current_time
                    else:
                        print("Warning: No eyes detected!")
            elif key == ord('c'):
                # Prevent too rapid saving
                if current_time - last_save_time['c'] > 0.3:
                    if left_img is not None or right_img is not None:
                        saved = save_eye_images(left_img, right_img, closed_dir, 'closed')
                        closed_count += saved
                        print(f"Saved {saved} CLOSED eye image(s). Total: {closed_count}")
                        last_save_time['c'] = current_time
                    else:
                        print("Warning: No eyes detected!")
            elif key == ord('s'):
                # Auto-save mode: collect 5 samples quickly
                if not auto_save_mode:
                    # Determine which type based on last pressed
                    auto_save_type = 'o' if open_count < closed_count else 'c'
                    auto_save_mode = True
                    auto_save_target = 5
                    auto_save_count = 0
                    auto_save_start = time.time()
            
            # Handle auto-save
            if auto_save_mode and (left_img is not None or right_img is not None):
                if current_time - auto_save_start > 0.5:  # Save every 0.5 seconds
                    if auto_save_type == 'o':
                        saved = save_eye_images(left_img, right_img, open_dir, 'open')
                        open_count += saved
                        auto_save_count += saved
                    else:
                        saved = save_eye_images(left_img, right_img, closed_dir, 'closed')
                        closed_count += saved
                        auto_save_count += saved
                    
                    print(f"Auto-saved {saved} {('OPEN' if auto_save_type == 'o' else 'CLOSED')} image(s)")
                    auto_save_start = current_time
                    
                    if auto_save_count >= auto_save_target:
                        auto_save_mode = False
                        print(f"Auto-save complete! Collected {auto_save_count} samples.")
    
    except KeyboardInterrupt:
        print("\nCollection interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
    
    print("\n" + "=" * 60)
    print("Collection Summary:")
    print(f"  Open eyes: {open_count} images")
    print(f"  Closed eyes: {closed_count} images")
    print("=" * 60)
    
    if open_count >= 50 and closed_count >= 50:
        print("\nGood! You have enough samples. You can now train the model:")
        print("  python train_from_real_images.py")
    elif open_count > 0 or closed_count > 0:
        print(f"\nNote: For best accuracy, collect at least 100 samples per class.")
        print(f"Current: {open_count} open, {closed_count} closed")
        print("\nYou can continue collecting or train with current data:")
        print("  python train_from_real_images.py")
    else:
        print("\nNo images collected. Please run again and collect some samples.")
    
    return open_count, closed_count


if __name__ == '__main__':
    try:
        collect_training_images()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

