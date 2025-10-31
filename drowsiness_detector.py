"""
Driver Drowsiness Detection System
Uses webcam feed to detect drowsiness based on Eye Aspect Ratio (EAR)
and triggers an alarm when eyes remain closed for a threshold duration.
"""

import cv2
import numpy as np
import threading
from collections import deque
import time
from datetime import datetime
import logging
import os
from pathlib import Path
from joblib import load
from utils import calculate_ear, get_eye_regions, crop_and_normalize_eye, extract_hog_features


class DrowsinessDetector:
    """
    Main class for detecting driver drowsiness using Haar Cascade classifiers.
    """
    
    def __init__(self, 
                 ear_threshold=0.22,  # Balanced threshold
                 drowsy_duration=2.0,  # Require eyes closed for 2 seconds
                 alarm_file="alarm.wav",
                 log_file="drowsiness_log.txt",
                 closed_window=50,           # Frames in sliding window (~1.7s at 30 FPS)
                 min_closed_in_window=40):   # Trigger if >= this many frames are closed
        """
        Initialize the drowsiness detector.
        
        Args:
            ear_threshold: EAR value below which eye is considered closed (default: 0.25)
            drowsy_duration: Duration in seconds eyes must be closed to trigger alarm (default: 3.0)
            alarm_file: Path to alarm sound file
            log_file: Path to log file for recording alerts
        """
        self.ear_threshold = ear_threshold
        self.drowsy_duration = drowsy_duration
        self.alarm_file = alarm_file
        self.log_file = log_file
        
        # Load Haar Cascade classifiers
        # These are built into OpenCV
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        # Verify cascades loaded successfully
        if self.face_cascade.empty():
            raise RuntimeError("Failed to load face cascade classifier")
        if self.eye_cascade.empty():
            raise RuntimeError("Failed to load eye cascade classifier")
        
        # State variables
        self.eyes_closed_start_time = None
        self.is_drowsy = False
        self.alarm_playing = False
        self.alarm_lock = threading.Lock()
        
        # FPS calculation
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0
        
        # Setup logging
        self.setup_logging()
        
        # Sliding window history of closed-eye booleans for fast response
        self.closed_window = max(5, int(closed_window))
        self.min_closed_in_window = max(1, int(min_closed_in_window))
        self.closed_history = deque(maxlen=self.closed_window)
        
        # Load trained eye state model if available
        self.model = None
        self.model_path = Path('models/eye_state_svm.joblib')
        if self.model_path.exists():
            try:
                self.model = load(self.model_path)
                print(f"Loaded eye state model: {self.model_path}")
            except Exception as e:
                print(f"Warning: Failed to load model: {e}")
    
    def setup_logging(self):
        """
        Setup logging configuration for drowsiness alerts.
        """
        logging.basicConfig(
            filename=self.log_file,
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    
    def log_drowsiness_alert(self):
        """
        Log a drowsiness alert to the log file.
        """
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        logging.info(f"DROWSINESS ALERT TRIGGERED")
        print(f"[LOG] {timestamp} - Drowsiness alert triggered")
    
    def play_alarm(self):
        """
        Play alarm sound in a separate thread to avoid freezing the video feed.
        """
        with self.alarm_lock:
            if self.alarm_playing:
                return
            self.alarm_playing = True
        
        try:
            # Use pygame for alarm playback
            import pygame
            pygame.mixer.init()
            
            if os.path.exists(self.alarm_file):
                pygame.mixer.music.load(self.alarm_file)
                pygame.mixer.music.play()
                
                # Wait for the sound to finish
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
            else:
                print(f"Warning: Alarm file {self.alarm_file} not found")
            
            pygame.mixer.quit()
        except Exception as e:
            print(f"Warning: Could not play alarm sound: {e}")
            # Fallback: print beep sound
            print("\a\a\a")  # System beep
        finally:
            with self.alarm_lock:
                self.alarm_playing = False
    
    def calculate_fps(self):
        """
        Calculate and update FPS counter.
        """
        self.fps_frame_count += 1
        elapsed_time = time.time() - self.fps_start_time
        
        if elapsed_time >= 1.0:  # Update FPS every second
            self.current_fps = self.fps_frame_count / elapsed_time
            self.fps_frame_count = 0
            self.fps_start_time = time.time()
    
    def process_frame(self, frame):
        """
        Process a single frame to detect drowsiness.
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            tuple: (processed_frame, status_text, is_drowsy, ear_value)
        """
        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        status_text = "Awake"
        is_drowsy_frame = False
        ear_value = 0.3  # Default EAR when no face detected
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Draw face bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Get eye regions
            left_eye, right_eye = get_eye_regions(
                self.face_cascade, self.eye_cascade, gray, (x, y, w, h)
            )
            
            # Calculate EAR for both eyes
            left_ear = 0.3
            right_ear = 0.3
            left_closed = None
            right_closed = None
            
            if left_eye is not None:
                left_ear = calculate_ear(left_eye)
                # Draw left eye box
                ex, ey, ew, eh = left_eye
                cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 1)
                # Model prediction if available
                if self.model is not None:
                    left_img = crop_and_normalize_eye(gray, left_eye)
                    if left_img is not None:
                        feats = extract_hog_features(left_img).reshape(1, -1)
                        pred = self.model.predict(feats)[0]
                        left_closed = bool(pred == 1)
                        # Add label on eye box
                        label = "CLOSED" if left_closed else "OPEN"
                        color = (0, 0, 255) if left_closed else (0, 255, 0)
                        cv2.putText(frame, label, (ex, ey - 5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            if right_eye is not None:
                right_ear = calculate_ear(right_eye)
                # Draw right eye box
                ex, ey, ew, eh = right_eye
                cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 1)
                # Model prediction if available
                if self.model is not None:
                    right_img = crop_and_normalize_eye(gray, right_eye)
                    if right_img is not None:
                        feats = extract_hog_features(right_img).reshape(1, -1)
                        pred = self.model.predict(feats)[0]
                        right_closed = bool(pred == 1)
                        # Add label on eye box
                        label = "CLOSED" if right_closed else "OPEN"
                        color = (0, 0, 255) if right_closed else (0, 255, 0)
                        cv2.putText(frame, label, (ex, ey - 5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Decision: Use model if available; else fallback to EAR
            if left_eye is not None or right_eye is not None:
                if left_eye is not None and right_eye is not None:
                    ear_value = (left_ear + right_ear) / 2.0
                elif left_eye is not None:
                    ear_value = left_ear
                else:
                    ear_value = right_ear
                
                # Balanced decision: Use model when available, with EAR as backup
                eyes_closed_now = False
                
                if self.model is not None and (left_closed is not None or right_closed is not None):
                    # Get model predictions for both eyes
                    model_closed_count = 0
                    model_total = 0
                    
                    if left_closed is not None:
                        model_total += 1
                        if left_closed:
                            model_closed_count += 1
                    
                    if right_closed is not None:
                        model_total += 1
                        if right_closed:
                            model_closed_count += 1
                    
                    # Model decision: At least one eye closed (more sensitive for drowsiness)
                    # But prefer both eyes closed when both are detected for better accuracy
                    if model_total == 2:
                        # Both eyes detected - require at least one to be closed
                        # (changed from requiring both - this was too strict)
                        model_says_closed = model_closed_count >= 1
                    elif model_total == 1:
                        # Only one eye detected - accept if that eye is closed
                        model_says_closed = model_closed_count >= 1
                    else:
                        model_says_closed = False
                    
                    # Check EAR threshold (with slightly higher threshold for model mode)
                    ear_says_closed = ear_value < (self.ear_threshold * 1.1)
                    
                    # Balanced approach: Use model as primary, EAR as secondary check
                    # If model says closed, trust it (trained on your images)
                    # If only EAR says closed but model says open, require stronger EAR signal
                    if model_says_closed:
                        # Model says closed - trust it (it was trained on your images)
                        eyes_closed_now = True
                    elif ear_says_closed:
                        # EAR says closed but model says open
                        # Only trigger if EAR is very low (strong signal)
                        eyes_closed_now = ear_value < (self.ear_threshold * 0.85)
                    else:
                        eyes_closed_now = False
                else:
                    # Fallback to EAR threshold only (when no model available)
                    eyes_closed_now = ear_value < self.ear_threshold

                # Update sliding window history
                self.closed_history.append(bool(eyes_closed_now))

                # Check window-based trigger
                window_closed_count = sum(1 for v in self.closed_history if v)
                window_trigger = window_closed_count >= self.min_closed_in_window and len(self.closed_history) == self.closed_window

                if eyes_closed_now:
                    # Eyes are closed
                    if self.eyes_closed_start_time is None:
                        self.eyes_closed_start_time = time.time()
                    
                    closed_duration = time.time() - self.eyes_closed_start_time
                    
                    # Trigger if either duration threshold OR window threshold is met
                    if closed_duration >= self.drowsy_duration or window_trigger:
                        status_text = "Drowsy!"
                        is_drowsy_frame = True
                        
                        # Trigger alarm if not already playing
                        if not self.is_drowsy:
                            self.is_drowsy = True
                            self.log_drowsiness_alert()
                            
                            # Play alarm in separate thread
                            alarm_thread = threading.Thread(target=self.play_alarm)
                            alarm_thread.daemon = True
                            alarm_thread.start()
                else:
                    # Eyes are open
                    self.eyes_closed_start_time = None
                    self.is_drowsy = False
                    status_text = "Awake"
        
        return frame, status_text, is_drowsy_frame, ear_value
    
    def draw_overlay(self, frame, status_text, ear_value, fps):
        """
        Draw status overlay on the frame.
        
        Args:
            frame: Frame to draw on
            status_text: Status text to display
            ear_value: Current EAR value
            fps: Current FPS value
        """
        # Draw status text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        
        # Status background
        if "Drowsy" in status_text:
            color = (0, 0, 255)  # Red
        else:
            color = (0, 255, 0)  # Green
        
        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            status_text, font, font_scale, thickness
        )
        
        # Draw background rectangle
        cv2.rectangle(
            frame,
            (10, 10),
            (text_width + 20, text_height + 80),
            (0, 0, 0),
            -1
        )
        
        # Draw status text
        cv2.putText(
            frame,
            status_text,
            (15, text_height + 15),
            font,
            font_scale,
            color,
            thickness
        )
        
        # Draw EAR value
        ear_text = f"EAR: {ear_value:.2f}"
        cv2.putText(
            frame,
            ear_text,
            (15, text_height + 45),
            font,
            0.6,
            (255, 255, 255),
            1
        )
        
        # Draw model status if available
        if hasattr(self, 'model') and self.model is not None:
            model_text = "Model: Active (Trained)"
            cv2.putText(
                frame,
                model_text,
                (15, text_height + 95),
                font,
                0.5,
                (0, 255, 0),
                1
            )
        else:
            cv2.putText(
                frame,
                "Model: Not loaded (using EAR only)",
                (15, text_height + 95),
                font,
                0.5,
                (0, 0, 255),
                1
            )
        
        # Draw FPS
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            (15, text_height + 70),
            font,
            0.6,
            (255, 255, 255),
            1
        )
        
        # Draw window stats
        if hasattr(self, 'closed_history'):
            window_closed = sum(1 for v in self.closed_history if v)
            win_text = f"ClosedWin: {window_closed}/{self.closed_history.maxlen}"
            cv2.putText(
                frame,
                win_text,
                (15, text_height + 120),
                font,
                0.5,
                (200, 200, 200),
                1
            )
    
    def run(self):
        """
        Main loop to capture video from webcam and detect drowsiness.
        """
        # Initialize webcam with robust fallbacks (Windows often prefers DirectShow)
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Warning: CAP_DSHOW failed, trying default backend")
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Warning: default index 0 failed, trying index 1 (DirectShow)")
            cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Error: Could not open any webcam")
            return
        
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("Driver Drowsiness Detection System Started")
        print("Press 'q' to quit")
        print(f"EAR Threshold: {self.ear_threshold}")
        print(f"Drowsy Duration: {self.drowsy_duration} seconds")
        print("\nTip: Ensure good lighting and face the camera directly for best results")
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("Error: Could not read frame from webcam")
                    break
                
                # Process frame
                processed_frame, status_text, is_drowsy_frame, ear_value = self.process_frame(frame)
                
                # Calculate FPS
                self.calculate_fps()
                
                # Draw overlay
                self.draw_overlay(
                    processed_frame, 
                    status_text, 
                    ear_value, 
                    self.current_fps
                )
                
                # Display frame
                cv2.imshow('Driver Drowsiness Detection', processed_frame)
                
                # Exit on 'q' key press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print("\nStopping detection...")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            print("System stopped")


def main():
    """
    Main entry point for the drowsiness detection system.
    """
    # Create detector instance with balanced settings
    detector = DrowsinessDetector(
        ear_threshold=0.22,      # Balanced threshold
        drowsy_duration=2.0,     # Eyes closed for 2 seconds triggers alarm
        alarm_file="alarm.wav",
        log_file="drowsiness_log.txt"
    )
    
    # Run detection
    detector.run()


if __name__ == "__main__":
    main()
