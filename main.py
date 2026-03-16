import cv2 # for computer vision
import numpy as np # for numerical operations
from collections import defaultdict # For aggregating detections
import os # For file operations
import time # For timing and delays
import pyautogui  # For keyboard simulation and mouse control
import threading  # For running recalibration in background

# Load YOLO models
from ultralytics import YOLO

camera= "http://192.168.0.13:8080/video"

class MotionTracker:
    """Tracks motion and position of circles across frames"""
    
    def __init__(self, max_history=10, motion_threshold=5.0):
        self.max_history = max_history
        self.motion_threshold = motion_threshold
        self.position_history = []  # List of (x, y, w, h, timestamp)
        self.velocity = (0, 0)  # (vx, vy) pixels per frame
        self.smoothed_position = None
        self.tracking_id = None
        self.tracking_confident = False
        self.last_update_time = time.time()
        
        # Add movement detection variables
        self.last_key_position = None  # Store the position where last key was detected
        self.movement_threshold = 10  # Minimum distance to consider as movement
        self.position_stable_frames = 0  # Count frames at current position
        self.stability_required = 1  # if want more fast typing, set to 0
        
    def update(self, circles, frame_timestamp):
        """Update motion tracker with new circle detections"""
        if not circles:
            # No detection - maintain prediction based on velocity
            if self.smoothed_position and self.tracking_confident:
                x, y, w, h = self.smoothed_position
                vx, vy = self.velocity
                # Predict new position based on velocity
                predicted_x = int(x + vx)
                predicted_y = int(y + vy)
                self.smoothed_position = (predicted_x, predicted_y, w, h)
                self.tracking_confident = False  # Less confident without new detection
            return
        
        # Get the best circle detection (highest confidence)
        best_circle = max(circles, key=lambda circle: circle[4])  # circle[4] is confidence
        x, y, w, h, confidence = best_circle
        
        # Calculate center position
        center_x = x + w // 2
        center_y = y + h // 2
        
        if self.smoothed_position is None:
            # First detection
            self.smoothed_position = (x, y, w, h)
            self.position_history = [(center_x, center_y, w, h, frame_timestamp)]
            self.velocity = (0, 0)
            self.tracking_confident = confidence > 0.7
            self.last_key_position = (center_x, center_y)  # Initialize last key position
            self.position_stable_frames = 1
        else:
            # Calculate distance from previous position
            prev_x, prev_y, prev_w, prev_h = self.smoothed_position
            prev_center_x = prev_x + prev_w // 2
            prev_center_y = prev_y + prev_h // 2
            
            distance = np.sqrt((center_x - prev_center_x)**2 + (center_y - prev_center_y)**2)
            
            # Check if position is stable (not moving much)
            if distance < 5:  # Small movement threshold for stability
                self.position_stable_frames += 1
            else:
                self.position_stable_frames = 0
            
            # Only update if movement is reasonable (not a jump)
            if distance < self.motion_threshold * max(w, h) or not self.tracking_confident:
                # Update position with smoothing
                alpha = 0.7  # Smoothing factor
                smooth_x = int(alpha * prev_x + (1 - alpha) * x)
                smooth_y = int(alpha * prev_y + (1 - alpha) * y)
                smooth_w = int(alpha * prev_w + (1 - alpha) * w)
                smooth_h = int(alpha * prev_h + (1 - alpha) * h)
                
                self.smoothed_position = (smooth_x, smooth_y, smooth_w, smooth_h)
                
                # Update velocity
                if self.position_history:
                    last_x, last_y, _, _, last_time = self.position_history[-1]
                    time_diff = frame_timestamp - last_time
                    if time_diff > 0:
                        vx = (center_x - last_x) / time_diff
                        vy = (center_y - last_y) / time_diff
                        self.velocity = (vx, vy)
                
                # Add to history
                self.position_history.append((center_x, center_y, w, h, frame_timestamp))
                if len(self.position_history) > self.max_history:
                    self.position_history.pop(0)
                
                self.tracking_confident = confidence > 0.6
            else:
                # Large jump - possibly new object or false detection
                # Reset tracking
                self.smoothed_position = (x, y, w, h)
                self.position_history = [(center_x, center_y, w, h, frame_timestamp)]
                self.velocity = (0, 0)
                self.tracking_confident = confidence > 0.7
                self.position_stable_frames = 1
        
        self.last_update_time = frame_timestamp
    
    def has_moved_to_new_key_position(self):
        """Check if circle has moved to a significantly new position since last key detection"""
        if self.smoothed_position is None or self.last_key_position is None:
            return True  # First detection, allow typing
        
        # Get current center position
        x, y, w, h = self.smoothed_position
        current_center = (x + w // 2, y + h // 2)
        
        # Calculate distance from last key position
        distance = np.sqrt((current_center[0] - self.last_key_position[0])**2 + 
                          (current_center[1] - self.last_key_position[1])**2)
        
        # Check if moved enough AND position is stable
        has_moved = distance > self.movement_threshold
        is_stable = self.position_stable_frames >= self.stability_required
        
        return has_moved and is_stable
    
    def update_last_key_position(self):
        """Update the last key position to current position after successful key detection"""
        if self.smoothed_position is not None:
            x, y, w, h = self.smoothed_position
            self.last_key_position = (x + w // 2, y + h // 2)
            print(f"Updated last key position to: {self.last_key_position}")
    
    def get_tracked_position(self):
        """Get the current tracked position of the circle"""
        return self.smoothed_position
    
    def get_motion_vector(self):
        """Get the current motion vector (velocity)"""
        return self.velocity
    
    def get_trajectory(self):
        """Get the recent trajectory points"""
        return [(x, y) for x, y, w, h, t in self.position_history]
    
    def is_tracking_confident(self):
        """Check if tracking is currently confident"""
        return self.tracking_confident and self.smoothed_position is not None
    
    def get_movement_speed(self):
        """Get the current movement speed in pixels per second"""
        vx, vy = self.velocity
        speed = np.sqrt(vx**2 + vy**2)
        return speed
    
    def get_movement_status(self):
        """Get detailed movement status for debugging"""
        if self.smoothed_position is None or self.last_key_position is None:
            return "No position data"
        
        x, y, w, h = self.smoothed_position
        current_center = (x + w // 2, y + h // 2)
        distance = np.sqrt((current_center[0] - self.last_key_position[0])**2 + 
                          (current_center[1] - self.last_key_position[1])**2)
        
        return (f"Distance: {distance:.1f}px, Stable: {self.position_stable_frames}/{self.stability_required}, "
                f"Moved: {distance > self.movement_threshold}, "
                f"Can Type: {self.has_moved_to_new_key_position()}")

# Initialize keyboard typing manager with proper event handling
class KeyboardTypingManager:
    """
    Manages keyboard typing simulation to active window (Word Online, etc.)
    with proper event handling
    """
    
    def __init__(self, typing_delay=0.1):
        self.typing_delay = typing_delay
        self.current_line = ""
        self.last_typed_char = None
        self.typing_cooldown = 0
        
        # Track key states
        self.key_states = {
            'del': False,
            'backspace': False,
            'enter': False,
            'space': False,
            'shift': False,
            'ctrl': False,
            'alt': False,
            'tab': False,
            'capslock': False,
            'esc': False,
            'delete': False,
            'home': False,
            'end': False,
            'pageup': False,
            'pagedown': False,
            'insert': False,
            'printscreen': False,
            'up': False,
            'down': False,
            'left': False,
            'right': False
        }
        
        # Configure pyautogui safety settings
        pyautogui.PAUSE = 0.05
        pyautogui.FAILSAFE = True
        
        print("Keyboard Typing Manager initialized")
        print("Make sure Word Online (or target application) window is active!")
    
    def handle_key_press(self, key):
        """Handle key press events"""
        # Normalize key names for special keys
        normalized_key = self.normalize_key_name(key)
        
        if normalized_key in self.key_states:
            self.key_states[normalized_key] = True
            return self.handle_special_key(normalized_key)
        else:
            # For regular keys (letters, numbers)
            return self.type_character(key)
    
    def handle_key_release(self, key):
        """Handle key release events - mainly for state management"""
        normalized_key = self.normalize_key_name(key)
        if normalized_key in self.key_states:
            self.key_states[normalized_key] = False
        print(f"Key released: {key}")
        return True
    
    def normalize_key_name(self, key):
        """Normalize key names to handle different detection labels"""
        if not key:
            return key
            
        key_lower = key.lower().strip()
        
        # Handle different naming variations for special keys
        if 'back' in key_lower:
            return 'backspace'
        elif 'enter' in key_lower or 'return' in key_lower:
            return 'enter'
        elif 'space' in key_lower:
            return 'space'
        elif 'shift' in key_lower:
            return 'shift'
        elif 'ctrl' in key_lower or 'control' in key_lower:
            return 'ctrl'
        elif 'alt' in key_lower:
            return 'alt'
        elif 'tab' in key_lower:
            return 'tab'
        elif 'caps' in key_lower or 'capslock' in key_lower:
            return 'capslock'
        elif 'esc' in key_lower or 'escape' in key_lower:
            return 'esc'
        elif 'delete' in key_lower or 'del' in key_lower:
            return 'delete'
        elif 'home' in key_lower:
            return 'home'
        elif 'end' in key_lower:
            return 'end'
        elif 'pageup' in key_lower or 'pgup' in key_lower:
            return 'pageup'
        elif 'pagedown' in key_lower or 'pgdn' in key_lower:
            return 'pagedown'
        elif 'insert' in key_lower:
            return 'insert'
        elif 'printscreen' in key_lower or 'prtsc' in key_lower:
            return 'printscreen'
        elif key_lower.startswith('f') and key_lower[1:].isdigit():
            return key_lower  # F1, F2, etc.
        elif 'up' in key_lower:
            return 'up'
        elif 'down' in key_lower:
            return 'down'
        elif 'left' in key_lower:
            return 'left'
        elif 'right' in key_lower:
            return 'right'
        else:
            return key_lower
    
    def handle_special_key(self, key):
        """Handle special key functions"""
        if self.typing_cooldown > 0:
            return False
            
        try:
            if key == 'backspace' or key == 'del':
                pyautogui.press('backspace')
                if self.current_line:
                    self.current_line = self.current_line[:-1]
                self.typing_cooldown = 3
                print(f"Backspace pressed - Current line: '{self.current_line}'")
                return True
                
            elif key == 'enter':
                pyautogui.press('enter')
                print(f"Enter pressed - Completed line: '{self.current_line}'")
                self.current_line = ""
                self.typing_cooldown = 3
                return True
                
            elif key == 'space':
                pyautogui.press('space')
                self.current_line += ' '
                self.typing_cooldown = 3
                print(f"Space pressed - Current line: '{self.current_line}'")
                return True
                
            elif key == 'tab':
                pyautogui.press('tab')
                self.current_line += '\t'
                self.typing_cooldown = 3
                print("Tab pressed")
                return True
                
            elif key == 'esc':
                pyautogui.press('esc')
                self.typing_cooldown = 3
                print("Escape pressed")
                return True
                
            elif key == 'delete':
                pyautogui.press('delete')
                self.typing_cooldown = 3
                print("Delete pressed")
                return True
                
            elif key in ['shift', 'ctrl', 'alt']:
                pyautogui.press(key)
                self.typing_cooldown = 3
                print(f"{key.capitalize()} pressed")
                return True
                
            elif key == 'capslock':
                pyautogui.press('capslock')
                self.typing_cooldown = 3
                print("Caps Lock pressed")
                return True
                
            elif key in ['home', 'end', 'pageup', 'pagedown', 'insert', 'printscreen']:
                pyautogui.press(key)
                self.typing_cooldown = 3
                print(f"{key.capitalize()} pressed")
                return True
                
            elif key.startswith('f') and key[1:].isdigit():
                pyautogui.press(key)
                self.typing_cooldown = 3
                print(f"{key.upper()} pressed")
                return True
                
            elif key in ['up', 'down', 'left', 'right']:
                pyautogui.press(key)
                self.typing_cooldown = 3
                print(f"{key.capitalize()} arrow pressed")
                return True
                
        except Exception as e:
            print(f"Error handling special key '{key}': {e}")
            return False
        
        return False
    
    def type_character(self, character):
        """Type a single character to the active window"""
        if character and self.typing_cooldown == 0:
            try:
                # Type the character (no caps/shift functionality)
                character_to_type = character.lower()
                
                # Type the character
                pyautogui.typewrite(character_to_type)
                self.current_line += character_to_type
                self.last_typed_char = character_to_type
                self.typing_cooldown = 8  # Reduced cooldown
                
                print(f"Typed '{character_to_type}' - Current line: '{self.current_line}'")
                return True
                
            except Exception as e:
                print(f"Error typing character '{character}': {e}")
                return False
        return False
    
    def update_cooldown(self):
        """Update cooldown counter"""
        if self.typing_cooldown > 0:
            self.typing_cooldown -= 1
    
    def get_current_line(self):
        """Get current line content"""
        return self.current_line

class AccuracyTracker:
    """Track accuracy metrics for the system"""
    
    def __init__(self):
        self.total_frames = 0
        self.frames_with_circles = 0
        self.start_time = time.time()
        self.motion_data = []
        
    def update(self, predicted_key, motion_tracker=None):
        """Update accuracy metrics"""
        self.total_frames += 1
        if predicted_key:
            self.frames_with_circles += 1
        
        # Record motion data if available
        if motion_tracker and motion_tracker.is_tracking_confident():
            speed = motion_tracker.get_movement_speed()
            self.motion_data.append((time.time(), speed))
    
    def print_summary(self):
        """Print accuracy summary"""
        total_time = time.time() - self.start_time
        print("\n=== ACCURACY SUMMARY ===")
        print(f"Total frames processed: {self.total_frames}")
        print(f"Frames with circles detected: {self.frames_with_circles}")
        print(f"Processing time: {total_time:.2f} seconds")
        print(f"FPS: {self.total_frames / total_time:.2f}")
        
        # Motion statistics
        if self.motion_data:
            speeds = [speed for _, speed in self.motion_data]
            avg_speed = np.mean(speeds)
            max_speed = np.max(speeds)
            print(f"Average movement speed: {avg_speed:.2f} pixels/sec")
            print(f"Maximum movement speed: {max_speed:.2f} pixels/sec")

class KeyMapManager:
    """Manages the key map and handles periodic recalibration"""
    
    def __init__(self, cap, key_model, recalibration_interval=120):  # 120 seconds = 2 minutes
        self.cap = cap
        self.key_model = key_model
        self.keys_dict = {}
        self.recalibration_interval = recalibration_interval
        self.last_recalibration_time = time.time()
        self.is_recalibrating = False
        self.recalibration_thread = None
        
    def initial_key_mapping(self, max_frames=20, min_detections=2):
        """Perform initial key mapping"""
        print("Performing initial key mapping...")
        self.keys_dict = build_stable_key_map(self.cap, self.key_model, max_frames, min_detections)
        self.last_recalibration_time = time.time()
        return self.keys_dict
    
    def check_recalibration_needed(self):
        """Check if it's time to recalibrate"""
        current_time = time.time()
        if (current_time - self.last_recalibration_time >= self.recalibration_interval and 
            not self.is_recalibrating):
            self.start_recalibration()
    
    def start_recalibration(self):
        """Start the recalibration process in a separate thread"""
        if self.is_recalibrating:
            return
            
        self.is_recalibrating = True
        print(f"\n=== Starting automatic recalibration after {self.recalibration_interval} seconds ===")
        
        # Start recalibration in a separate thread to avoid blocking the main loop
        self.recalibration_thread = threading.Thread(target=self._recalibrate_in_thread)
        self.recalibration_thread.daemon = True  # Thread will exit when main program exits
        self.recalibration_thread.start()
    
    def _recalibrate_in_thread(self):
        """Perform recalibration in a separate thread"""
        try:
            # Create a temporary capture for recalibration to avoid interfering with main capture
            temp_cap = cv2.VideoCapture(camera)
            if temp_cap.isOpened():
                temp_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                temp_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                
                # Perform recalibration
                new_keys_dict = build_stable_key_map(temp_cap, self.key_model, max_frames=20, min_detections=3)
                
                if new_keys_dict:
                    self.keys_dict = new_keys_dict
                    print(f"Recalibration complete! Found {len(self.keys_dict)} keys")
                    # Debug: Show what keys were detected
                    print("Recalibrated keys:", sorted(self.keys_dict.keys()))
                else:
                    print("Recalibration failed - keeping previous key map")
                
                temp_cap.release()
            else:
                print("Failed to open temporary camera for recalibration")
                
        except Exception as e:
            print(f"Error during recalibration: {e}")
        finally:
            self.last_recalibration_time = time.time()
            self.is_recalibrating = False
    
    def get_keys_dict(self):
        """Get the current key map"""
        return self.keys_dict.copy()
    
    def is_recalibrating_now(self):
        """Check if recalibration is in progress"""
        return self.is_recalibrating

def load_key_model(key_model_path):
    """Load YOLO model for key detection only"""
    try:
        # Load key detection model (your custom trained model)
        key_model = YOLO(key_model_path)
        key_model.conf = 0.5  # Lower confidence for key detection
        key_model.iou = 0.45  # NMS IoU threshold
        print(f"Successfully loaded key detection model from {key_model_path}")
        print("Using Hough Circle Transform for circle detection")
        
        return key_model
        
    except ImportError:
        print("Error: ultralytics package not installed. Install with: pip install ultralytics")
        return None
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        return None

def detect_keys_with_yolo_debug(frame, key_model, debug=False):
    """
    Detect all keys using custom YOLO model with detailed debugging
    """
    keys_dict = {}
    all_detections = []  # Store all raw detections for debugging
    
    if key_model is None:
        return keys_dict, all_detections
    
    try:
        # Temporarily lower confidence for debugging
        original_conf = key_model.conf
        key_model.conf = 0.30 # Lower threshold to see more detections
        
        # Run inference with YOLO model
        results = key_model(frame, verbose=False)
        
        # Parse YOLO results
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                # Get box coordinates, confidences, and classes
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy()
                
                # Get class names from model
                class_names = key_model.names
                
                for i, (box, conf, cls) in enumerate(zip(xyxy, confs, classes)):
                    x1, y1, x2, y2 = box
                    x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                    
                    # Get class name
                    class_id = int(cls)
                    if class_id in class_names:
                        key_label = class_names[class_id]
                        
                        # Store all detections for debugging
                        all_detections.append({
                            'label': key_label,
                            'confidence': float(conf),
                            'bbox': (x, y, w, h),
                            'center': (x + w//2, y + h//2)
                        })
                        
                        if conf > 0.15:  # Lower confidence threshold
                            # Calculate center coordinates
                            cx = x + w // 2
                            cy = y + h // 2
                            
                            # Store key position
                            if key_label not in keys_dict or conf > keys_dict[key_label][4]:
                                keys_dict[key_label] = (cx, cy, w, h, conf)
        
        # Restore original confidence
        key_model.conf = original_conf
                                
    except Exception as e:
        print(f"Error in YOLO key detection: {e}")
    
    # Convert to format expected by rest of code (remove confidence)
    final_keys = {}
    for key, (cx, cy, w, h, conf) in keys_dict.items():
        final_keys[key] = (cx, cy, w, h)
    
    if debug and all_detections:
        print(f"Raw detections: {[d['label'] for d in all_detections]}")
        for det in all_detections:
            print(f"  {det['label']}: conf={det['confidence']:.2f}, bbox={det['bbox']}")
    
    return final_keys, all_detections


def detect_red_ball_hough(frame):
    """Detect red ball using Hough Circle Transform"""
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Red color range in HSV
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    
    # Create mask for red color
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)
    
    # Apply morphological operations to clean mask
    kernel = np.ones((5,5), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
    
    # Apply Gaussian blur
    red_mask = cv2.GaussianBlur(red_mask, (9, 9), 2)
    
    # Detect circles using HoughCircles
    circles = cv2.HoughCircles(
        red_mask,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=50,
        param1=50,
        param2=30,
        minRadius=10,
        maxRadius=100
    )
    
    detections = []
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            # Convert to bounding box format (x, y, w, h, confidence)
            detections.append((x-r, y-r, 2*r, 2*r, 0.8))
    
    return detections

def find_letter_with_circle(keys_dict, circles, motion_tracker=None):
    """
    Find which key has a circle on it by checking bounding box intersection
    Enhanced with motion tracking for better accuracy
    Returns: (key, overlap_ratio, confidence) or None if no match
    """
    if not circles:
        return None
    
    best_match = None
    max_overlap = 0  # Track maximum overlap ratio
    
    # Use motion tracking to improve detection if available
    tracked_position = motion_tracker.get_tracked_position() if motion_tracker else None
    
    for circle in circles:
        circle_x, circle_y, circle_w, circle_h, confidence = circle
        
        # If we have motion tracking and it's confident, use the tracked position
        if motion_tracker and motion_tracker.is_tracking_confident():
            tracked_x, tracked_y, tracked_w, tracked_h = tracked_position
            # Blend detected position with tracked position
            alpha = 0.1 # Weight for tracked position
            circle_x = int(alpha * tracked_x + (1 - alpha) * circle_x)
            circle_y = int(alpha * tracked_y + (1 - alpha) * circle_y)
            circle_w = int(alpha * tracked_w + (1 - alpha) * circle_w)
            circle_h = int(alpha * tracked_h + (1 - alpha) * circle_h)
        
        # Create circle bounding box
        circle_box = (circle_x, circle_y, circle_x + circle_w, circle_y + circle_h)
        
        # Check for intersection with each key
        for key, (key_x, key_y, key_w, key_h) in keys_dict.items():
            # Create key bounding box
            key_x1 = key_x - key_w // 2
            key_y1 = key_y - key_h // 2
            key_x2 = key_x + key_w // 2
            key_y2 = key_y + key_h // 2
            key_box = (key_x1, key_y1, key_x2, key_y2)
            
            # Calculate intersection area
            x_left = max(circle_box[0], key_box[0])
            y_top = max(circle_box[1], key_box[1])
            x_right = min(circle_box[2], key_box[2])
            y_bottom = min(circle_box[3], key_box[3])
            
            if x_right < x_left or y_bottom < y_top:
                continue  # No intersection
            
            intersection_area = (x_right - x_left) * (y_bottom - y_top)
            circle_area = circle_w * circle_h
            key_area = key_w * key_h
            
            # Calculate overlap ratio relative to circle size
            overlap_ratio = intersection_area / circle_area if circle_area > 0 else 0

            # Only consider it a match if there's significant overlap (at least 15%)
            if overlap_ratio > 0.15 and overlap_ratio > max_overlap:
                max_overlap = overlap_ratio
                best_match = (key, overlap_ratio, confidence)
    
    return best_match

def build_stable_key_map(cap, key_model, max_frames=50, min_detections=2):
    """
    Build a stable map of key positions using YOLO model with enhanced debugging
    """
    print("Building stable key position map with YOLO...")
    detection_history = defaultdict(list)
    frame_count = 0
    stable_keys = {}
    
    # Lower confidence threshold to catch more detections
    original_confidence = key_model.conf
    key_model.conf = 0.15  # Lower threshold for mapping
    
    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Detect keys in current frame using YOLO with debugging
        current_keys, raw_detections = detect_keys_with_yolo_debug(frame, key_model, debug=(frame_count % 10 == 0))
        
        # DEBUG: Print what we detected in this frame
        if current_keys:
            print(f"Frame {frame_count}: Detected {len(current_keys)} keys: {list(current_keys.keys())}")
        elif frame_count % 5 == 0:
            print(f"Frame {frame_count}: No keys detected")
        
        # Add to history
        for key, coords in current_keys.items():
            detection_history[key].append(coords)
        
        # Update stable keys (keys seen in multiple frames)
        temp_stable = {}
        for key, coords_list in detection_history.items():
            if len(coords_list) >= min_detections:
                # Average coordinates and dimensions for stability
                avg_cx = int(np.mean([coord[0] for coord in coords_list]))
                avg_cy = int(np.mean([coord[1] for coord in coords_list]))
                avg_w = int(np.mean([coord[2] for coord in coords_list]))
                avg_h = int(np.mean([coord[3] for coord in coords_list]))
                temp_stable[key] = (avg_cx, avg_cy, avg_w, avg_h)
        
        # Update stable keys if we found more
        if len(temp_stable) > len(stable_keys):
            stable_keys = temp_stable.copy()
        
        # Progress feedback
        if frame_count % 5 == 0:  # More frequent updates
            letters_count = len([k for k in stable_keys.keys() if k.isalpha() and len(k) == 1])
            numbers_count = len([k for k in stable_keys.keys() if k.isdigit()])
            special_count = len([k for k in stable_keys.keys() if any(x in k.lower() for x in ['back', 'space', 'enter', 'up', 'down', 'left', 'right'])])
            
            print(f"Frame {frame_count}/{max_frames}: Found {len(stable_keys)} keys")
            print(f"  Letters: {letters_count}, Numbers: {numbers_count}, Special: {special_count}")
        
        # Show progress
        output = frame.copy()
        for key, (cx, cy, w, h) in stable_keys.items():
            # Calculate box coordinates
            x1 = cx - w // 2
            y1 = cy - h // 2
            x2 = cx + w // 2
            y2 = cy + h // 2
            
            # Different colors for different key types
            if key.isalpha() and len(key) == 1:
                color = (0, 255, 0)  # Green for letters
            elif key.isdigit():
                color = (255, 255, 0)  # Yellow for numbers
            else:
                color = (255, 0, 255)  # Magenta for special keys
            
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Shorten long labels for display
            display_label = key
            if 'back' in key.lower(): display_label = 'BACK'
            elif 'space' in key.lower(): display_label = 'SPC'
            elif 'enter' in key.lower(): display_label = 'ENT'
            elif 'up' in key.lower(): display_label = 'UP'
            elif 'down' in key.lower(): display_label = 'DOWN'
            elif 'left' in key.lower(): display_label = 'LEFT'
            elif 'right' in key.lower(): display_label = 'RIGHT'
            
            cv2.putText(output, display_label, (cx-15, cy+5), cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (255, 255, 255), 2)
        
        status_text = f"Mapping: {len(stable_keys)} keys found"
        cv2.putText(output, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   1, (0, 255, 255), 2)
        
        cv2.imshow("Key Mapping Progress", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Restore original confidence
    key_model.conf = original_confidence
    
    cv2.destroyWindow("Key Mapping Progress")
    
    print(f"Key mapping complete! Found {len(stable_keys)} keys in {frame_count} frames")
    
    # Debug: Show what keys were detected
    if stable_keys:
        print("Detected keys:", sorted(stable_keys.keys()))
    
    return stable_keys

def draw_detections_with_circles(frame, keys_dict, circles, target_key=None, recalibrating=False, motion_tracker=None):
    """Draw detected keys and circles on frame using boxes with motion tracking visualization"""
    output = frame.copy()
    
    # Draw recalibration status if applicable
    if recalibrating:
        cv2.putText(output, "RECALIBRATING KEY MAP...", (output.shape[1]//2 - 200, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    
    # Draw all detected keys as boxes
    for key, coords in keys_dict.items():
        cx, cy, w, h = coords
            
        # Different colors for different key types
        if key.isalpha() and len(key) == 1:
            color = (0, 255, 0)  # Green for letters
            # Calculate box coordinates
            x1 = cx - w // 2
            y1 = cy - h // 2
            x2 = cx + w // 2
            y2 = cy + h // 2
            
            if key == target_key:
                color = (0, 0, 255)  # Red for the key with circle
                # Draw thicker box for target key
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
            else:
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Draw key text
            font_size = 0.6
            text_offset_x = -len(key) * 5
            text_offset_y = 5
            cv2.putText(output, key, (cx + text_offset_x, cy + text_offset_y), cv2.FONT_HERSHEY_SIMPLEX,
                       font_size, (255, 255, 255), 2)
            
        elif key.isdigit():
            color = (255, 255, 0)  # Yellow for numbers
            # Calculate box coordinates
            x1 = cx - w // 2
            y1 = cy - h // 2
            x2 = cx + w // 2
            y2 = cy + h // 2
            
            if key == target_key:
                color = (0, 0, 255)  # Red for the key with circle
                # Draw thicker box for target key
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
            else:
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Draw key text
            font_size = 0.6
            text_offset_x = -len(key) * 5
            text_offset_y = 5
            cv2.putText(output, key, (cx + text_offset_x, cy + text_offset_y), cv2.FONT_HERSHEY_SIMPLEX,
                       font_size, (255, 255, 255), 2)
            
        else:
            color = (255, 0, 255)  # Magenta for special keys
            # Calculate box coordinates
            x1 = cx - w // 2
            y1 = cy - h // 2
            x2 = cx + w // 2
            y2 = cy + h // 2
            
            if key == target_key:
                color = (0, 0, 255)  # Red for the key with circle
                # Draw thicker box for target key
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
            else:
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Shorten long labels for display
            display_label = key
            if 'back' in key.lower(): display_label = 'BACK'
            elif 'space' in key.lower(): display_label = 'SPACE'
            elif 'enter' in key.lower(): display_label = 'ENTER'
            elif 'shift' in key.lower(): display_label = 'SHIFT'
            elif 'ctrl' in key.lower() or 'control' in key.lower(): display_label = 'CTRL'
            elif 'alt' in key.lower(): display_label = 'ALT'
            elif 'tab' in key.lower(): display_label = 'TAB'
            elif 'caps' in key.lower(): display_label = 'CAPS'
            elif 'esc' in key.lower(): display_label = 'ESC'
            elif 'delete' in key.lower() or 'del' in key.lower(): display_label = 'DEL'
            elif 'home' in key.lower(): display_label = 'HOME'
            elif 'end' in key.lower(): display_label = 'END'
            elif 'pageup' in key.lower() or 'pgup' in key.lower(): display_label = 'PGUP'
            elif 'pagedown' in key.lower() or 'pgdn' in key.lower(): display_label = 'PGDN'
            elif 'insert' in key.lower(): display_label = 'INS'
            elif 'printscreen' in key.lower() or 'prtsc' in key.lower(): display_label = 'PRTSC'
            elif key.lower().startswith('f') and key[1:].isdigit(): display_label = key.upper()
            elif 'up' in key.lower(): display_label = 'UP'
            elif 'down' in key.lower(): display_label = 'DOWN'
            elif 'left' in key.lower(): display_label = 'LEFT'
            elif 'right' in key.lower(): display_label = 'RIGHT'
            
            # Draw key text
            font_size = 0.6
            text_offset_x = -len(display_label) * 5
            text_offset_y = 5
            cv2.putText(output, display_label, (cx + text_offset_x, cy + text_offset_y), cv2.FONT_HERSHEY_SIMPLEX,
                       font_size, (255, 255, 255), 2)
    
    # Draw circle detections
    for circle in circles:
        x, y, w, h, confidence = circle
        # Draw circle as rectangle for consistency
        cv2.rectangle(output, (x, y), (x + w, y + h), (255, 0, 255), 2)  # Magenta for circle
        # Also draw actual circle
        center_x = x + w // 2
        center_y = y + h // 2
        radius = w // 2
        cv2.circle(output, (center_x, center_y), radius, (0, 255, 255), 2)  # Cyan circle
        cv2.putText(output, f"Circle {confidence:.2f}", (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    
    # Draw motion tracking information if available
    if motion_tracker and motion_tracker.is_tracking_confident():
        tracked_pos = motion_tracker.get_tracked_position()
        if tracked_pos:
            x, y, w, h = tracked_pos
            # Draw tracked position (blue)
            cv2.rectangle(output, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(output, "TRACKED", (x, y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # Draw velocity vector
            vx, vy = motion_tracker.get_motion_vector()
            center_x = x + w // 2
            center_y = y + h // 2
            end_x = int(center_x + vx * 5)  # Scale for visibility
            end_y = int(center_y + vy * 5)
            cv2.arrowedLine(output, (center_x, center_y), (end_x, end_y), (0, 255, 255), 2)
            
            # Draw trajectory
            trajectory = motion_tracker.get_trajectory()
            for i in range(1, len(trajectory)):
                cv2.line(output, trajectory[i-1], trajectory[i], (0, 255, 0), 1)
            
            # Display tracking info
            speed = motion_tracker.get_movement_speed()
            cv2.putText(output, f"Speed: {speed:.1f} px/s", (10, output.shape[0] - 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(output, f"Tracking: {'CONFIDENT' if motion_tracker.is_tracking_confident() else 'UNCERTAIN'}", 
                       (10, output.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                       (0, 255, 0) if motion_tracker.is_tracking_confident() else (0, 0, 255), 2)
            
            # Display movement status
            movement_status = motion_tracker.get_movement_status()
            cv2.putText(output, movement_status, (10, output.shape[0] - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return output

def main():
    # Initialize camera
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Load YOLO model for key detection only
    key_model_path = "alphabet.pt"  # Path to your custom key detection model
    
    key_model = load_key_model(key_model_path)
    if key_model is None:
        print("Failed to load YOLO model. Please check the model path.")
        cap.release()
        return
    
    # Initialize managers
    key_map_manager = KeyMapManager(cap, key_model)
    keyboard_manager = KeyboardTypingManager()
    accuracy_tracker = AccuracyTracker()
    motion_tracker = MotionTracker()
    
    # Perform initial key mapping
    keys_dict = key_map_manager.initial_key_mapping(max_frames=20, min_detections=2)
    
    if not keys_dict:
        print("Failed to detect any keys. Please check camera positioning and lighting.")
        cap.release()
        return
    
    print(f"Successfully mapped {len(keys_dict)} keys")
    print("Starting real-time detection...")
    print("Press 'q' to quit, 'r' to force recalibration")
    print("\n=== MOVEMENT-BASED TYPING ENABLED ===")
    print("Key will only be typed when circle MOVES to a new position!")
    
    last_predicted_key = None
    consecutive_detections = 0
    required_consecutive = 2  # Require 2 consecutive detections for stability
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame")
                break
            
            # Check if recalibration is needed
            key_map_manager.check_recalibration_needed()
            recalibrating = key_map_manager.is_recalibrating_now()
            
            # Get current key map (might be updated by recalibration)
            current_keys_dict = key_map_manager.get_keys_dict()
            
            # Detect circles using Hough Transform
            circles = detect_red_ball_hough(frame)
            
            # Update motion tracker
            current_time = time.time()
            motion_tracker.update(circles, current_time)
            
            # Find which key has the circle
            match_result = find_letter_with_circle(current_keys_dict, circles, motion_tracker)
            
            predicted_key = None
            if match_result:
                key, overlap_ratio, confidence = match_result
                
                # Use motion tracking confidence to improve detection
                motion_confidence = 1.0 if motion_tracker.is_tracking_confident() else 0.5
                combined_confidence = confidence * motion_confidence
                
                if combined_confidence > 0.4:  # Adjusted threshold
                    if key == last_predicted_key:
                        consecutive_detections += 1
                    else:
                        consecutive_detections = 1
                        last_predicted_key = key
                    
                    # Only predict if we have consecutive detections
                    if consecutive_detections >= required_consecutive:
                        predicted_key = key
                        print(f"Detected key: {key} (overlap: {overlap_ratio:.2f}, conf: {confidence:.2f})")
                else:
                    consecutive_detections = 0
                    last_predicted_key = None
            else:
                consecutive_detections = 0
                last_predicted_key = None
            
            # MAIN CHANGE: Only handle keyboard input if the circle has moved to a new position
            if predicted_key and not recalibrating:
                # Check if circle has moved to a new key position
                if motion_tracker.has_moved_to_new_key_position():
                    print(f"*** CIRCLE MOVED TO NEW POSITION - TYPING KEY: {predicted_key} ***")
                    successful_type = keyboard_manager.handle_key_press(predicted_key)
                    
                    # If typing was successful, update the last key position
                    if successful_type:
                        motion_tracker.update_last_key_position()
                else:
                    # Circle hasn't moved enough or isn't stable enough - don't type
                    print(f"Circle on {predicted_key} but hasn't moved enough or isn't stable - no typing")
            
            # Update cooldown
            keyboard_manager.update_cooldown()
            
            # Update accuracy tracking
            accuracy_tracker.update(predicted_key, motion_tracker)
            
            # Draw detections on frame
            output_frame = draw_detections_with_circles(
                frame, current_keys_dict, circles, predicted_key, 
                recalibrating, motion_tracker
            )
            
            # Display status information
            status_text = f"Keys: {len(current_keys_dict)} | Circles: {len(circles)} | Key: {predicted_key or 'None'}"
            cv2.putText(output_frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (255, 255, 255), 2)
            
            # Display movement-based typing status
            can_type = motion_tracker.has_moved_to_new_key_position() if predicted_key else False
            typing_status = f"Movement Typing: {'READY' if can_type else 'BLOCKED'}"
            color = (0, 255, 0) if can_type else (0, 0, 255)
            cv2.putText(output_frame, typing_status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, color, 2)
            
            # Display current line being typed
            current_line = keyboard_manager.get_current_line()[-50:]  # Show last 50 chars
            cv2.putText(output_frame, f"Typing: {current_line}", (10, output_frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow("Circle Keyboard - Movement Based", output_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                key_map_manager.start_recalibration()
            elif key == ord('c'):
                # Clear current line
                keyboard_manager.current_line = ""
                print("Current line cleared")
            elif key == ord('m'):
                # Reset motion tracker (for debugging)
                motion_tracker.last_key_position = None
                print("Motion tracker reset - next detection will be allowed")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error in main loop: {e}")
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        accuracy_tracker.print_summary()
        print("Application closed")

if __name__ == "__main__":
    main()