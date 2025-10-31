"""
Utility functions for driver drowsiness detection.
Includes Eye Aspect Ratio (EAR), eye region utilities, and HOG features.
"""

import numpy as np
import cv2
from skimage.feature import hog
from typing import Tuple, Optional


def calculate_ear(eye_region):
    """
    Calculate Eye Aspect Ratio (EAR) for an eye region.
    
    EAR is the ratio of the eye's height to its width.
    When eyes are open, EAR is higher. When closed, EAR approaches 0.
    
    Args:
        eye_region: Bounding box coordinates of the eye (x, y, w, h) or 
                   cropped eye image
    
    Returns:
        float: Eye Aspect Ratio value
    """
    if len(eye_region) == 4:
        # If it's a bounding box (x, y, w, h)
        x, y, w, h = eye_region
        if w == 0 or h == 0:
            return 0.5  # Default for invalid eye
        # Simple aspect ratio
        ear = h / float(w)
        return ear
    else:
        # If it's an image, calculate using contours
        if eye_region is None or eye_region.size == 0:
            return 0.5
        
        # Convert to grayscale if needed
        if len(eye_region.shape) == 3:
            gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_region
        
        # Get height and width
        h, w = gray.shape
        if w == 0:
            return 0.5
        
        ear = h / float(w)
        return ear


def get_eye_regions(face_cascade, eye_cascade, gray_frame, face_rect):
    """
    Extract eye regions from a detected face using Haar Cascades.
    
    Args:
        face_cascade: Haar cascade classifier for faces
        eye_cascade: Haar cascade classifier for eyes
        gray_frame: Grayscale frame
        face_rect: Face bounding box (x, y, w, h)
    
    Returns:
        tuple: (left_eye_region, right_eye_region) as (x, y, w, h)
    """
    x, y, w, h = face_rect
    
    # Define region of interest (upper part of face for eyes)
    roi_gray = gray_frame[y:y+h, x:x+w]
    roi_color = None  # Not needed for this approach
    
    # Detect eyes in the face region
    eyes = eye_cascade.detectMultiScale(
        roi_gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    left_eye = None
    right_eye = None
    
    if len(eyes) >= 2:
        # Sort eyes by x-coordinate (left to right)
        eyes_sorted = sorted(eyes, key=lambda e: e[0])
        left_eye = eyes_sorted[0]  # Leftmost eye
        right_eye = eyes_sorted[1]  # Rightmost eye
        
        # Convert to absolute coordinates
        left_eye = (left_eye[0] + x, left_eye[1] + y, left_eye[2], left_eye[3])
        right_eye = (right_eye[0] + x, right_eye[1] + y, right_eye[2], right_eye[3])
    elif len(eyes) == 1:
        # Only one eye detected, use it for both
        eye = eyes[0]
        eye_center_x = eye[0] + eye[2] // 2
        face_center_x = w // 2
        
        # Determine if it's left or right eye
        eye_abs = (eye[0] + x, eye[1] + y, eye[2], eye[3])
        if eye_center_x < face_center_x:
            left_eye = eye_abs
            # Estimate right eye position
            right_eye = (eye_abs[0] + w//2, eye_abs[1], eye_abs[2], eye_abs[3])
        else:
            right_eye = eye_abs
            # Estimate left eye position
            left_eye = (eye_abs[0] - w//2, eye_abs[1], eye_abs[2], eye_abs[3])
    
    return left_eye, right_eye


def crop_and_normalize_eye(frame: np.ndarray, eye_bbox: Tuple[int, int, int, int], 
                           output_size: Tuple[int, int] = (34, 26)) -> Optional[np.ndarray]:
    """
    Crop an eye region from the frame with padding and normalize size.
    Returns a grayscale image of shape (H, W).
    """
    if eye_bbox is None:
        return None
    x, y, w, h = eye_bbox
    if w <= 0 or h <= 0:
        return None
    pad_x = int(0.2 * w)
    pad_y = int(0.2 * h)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(frame.shape[1], x + w + pad_x)
    y1 = min(frame.shape[0], y + h + pad_y)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    gray = cv2.equalizeHist(gray)
    resized = cv2.resize(gray, output_size)
    return resized


def extract_hog_features(eye_img: np.ndarray) -> np.ndarray:
    """
    Compute HOG features from a grayscale eye image.
    Returns a 1D float32 feature vector.
    """
    if eye_img is None or eye_img.size == 0:
        return np.zeros((1,), dtype=np.float32)
    # Parameters tuned for small eye patches
    feats = hog(
        eye_img,
        orientations=9,
        pixels_per_cell=(6, 6),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        transform_sqrt=True,
        feature_vector=True,
    )
    return feats.astype(np.float32)


def format_time(seconds):
    """
    Format seconds into HH:MM:SS format.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        str: Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
