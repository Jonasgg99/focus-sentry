"""
Focus Sentry

A real-time head pose estimation tool that detects when the user is looking
away from the screen for too long and triggers an audio alert. Useful for
maintaining focus during work or study sessions.

Uses MediaPipe Face Landmarker for facial landmark detection and OpenCV for
head pose estimation via PnP (Perspective-n-Point) solving.

Requirements:
    - opencv-python
    - mediapipe
    - numpy

Usage:
    python focus_sentry.py [--yaw-threshold 20] [--duration 3] [--camera 0]

Controls:
    - ESC: Exit the application
    - Toggle file: Create 'toggle_tracking.flag' to pause/resume tracking

Environment Variables:
    - FOCUS_SENTRY_SOUND_FILE: Path to warning sound file
    - FOCUS_SENTRY_TOGGLE_FILE: Path to toggle flag file
    - FOCUS_SENTRY_MODEL_PATH: Path to face_landmarker.task model file

On first run, the script will automatically download the required model file.
"""

import argparse
import logging
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Default paths relative to script location
SCRIPT_DIR = Path(__file__).parent.resolve()
DEFAULT_SOUND_FILE = SCRIPT_DIR / "sounds" / "warning.wav"
DEFAULT_TOGGLE_FILE = SCRIPT_DIR / "toggle_tracking.flag"
DEFAULT_MODEL_FILE = SCRIPT_DIR / "models" / "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def download_model(model_path: Path) -> bool:
    """Download the face landmarker model if it doesn't exist."""
    if model_path.exists():
        return True
    
    logger.info(f"Downloading face landmarker model to {model_path}...")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        urllib.request.urlretrieve(MODEL_URL, model_path)
        logger.info("Model downloaded successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to download model: {e}")
        return False


@dataclass
class Config:
    """Configuration settings for the head pose tracker."""
    
    yaw_threshold: float = 20.0
    distraction_duration: float = 3.0
    camera_index: int = 0
    window_name: str = "Focus Sentry"
    check_both_sides: bool = False  # If True, checks both left and right; if False, only right
    
    # Paths resolved from environment variables or defaults
    sound_file_path: Path = field(default_factory=lambda: Path(
        os.environ.get("FOCUS_SENTRY_SOUND_FILE", DEFAULT_SOUND_FILE)
    ))
    toggle_flag_path: Path = field(default_factory=lambda: Path(
        os.environ.get("FOCUS_SENTRY_TOGGLE_FILE", DEFAULT_TOGGLE_FILE)
    ))
    model_path: Path = field(default_factory=lambda: Path(
        os.environ.get("FOCUS_SENTRY_MODEL_PATH", DEFAULT_MODEL_FILE)
    ))
    
    def validate(self) -> list[str]:
        """Validate configuration and return list of warnings."""
        warnings = []
        
        if not self.sound_file_path.exists():
            warnings.append(
                f"Sound file not found: {self.sound_file_path}. "
                "Audio alerts will not work."
            )
        
        if self.yaw_threshold <= 0:
            warnings.append("Yaw threshold should be positive")
        
        if self.distraction_duration <= 0:
            warnings.append("Distraction duration should be positive")
        
        return warnings


class AudioAlert:
    """Manages audio alert playback using Windows PowerShell."""
    
    def __init__(self, sound_file: Path):
        self.sound_file = sound_file
        self._process: Optional[subprocess.Popen] = None
        self._enabled = sound_file.exists()
        
        if not self._enabled:
            logger.warning(f"Sound file not found: {sound_file}. Audio alerts disabled.")
    
    def start(self) -> None:
        """Start playing the alert sound in a loop."""
        if not self._enabled:
            return
        
        if self._process is None or self._process.poll() is not None:
            logger.info("Starting audio alert")
            self._process = subprocess.Popen(
                [
                    "powershell", "-c",
                    f"while ($true) {{ (New-Object Media.SoundPlayer '{self.sound_file}').PlaySync() }}"
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
    
    def stop(self) -> None:
        """Stop the alert sound if playing."""
        if self._process is not None:
            logger.info("Stopping audio alert")
            self._process.terminate()
            self._process = None
    
    def cleanup(self) -> None:
        """Ensure the audio process is terminated."""
        self.stop()


class HeadPoseEstimator:
    """
    Estimates head pose (yaw, pitch, roll) from facial landmarks.
    
    Uses MediaPipe Face Landmarker (Tasks API) and PnP solving to determine 
    head orientation from 2D facial landmark positions.
    """
    
    # 3D model points for head pose estimation (generic face model)
    MODEL_POINTS = np.array([
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye outer corner
        (225.0, 170.0, -135.0),   # Right eye outer corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0)   # Right mouth corner
    ], dtype=np.float64)
    
    # MediaPipe landmark indices corresponding to MODEL_POINTS
    # Reference: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
    LANDMARK_INDICES = [1, 152, 263, 33, 287, 57]
    
    def __init__(self, model_path: Path):
        """
        Initialize the head pose estimator.
        
        Args:
            model_path: Path to the face_landmarker.task model file
        """
        base_options = mp_tasks.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._face_landmarker = vision.FaceLandmarker.create_from_options(options)
        self._dist_coeffs = np.zeros((4, 1))
        self._frame_timestamp_ms = 0
    
    def _build_camera_matrix(self, frame_width: int, frame_height: int) -> np.ndarray:
        """Build camera intrinsic matrix based on frame dimensions."""
        focal_length = frame_width
        center = (frame_width / 2, frame_height / 2)
        return np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
    
    def _extract_image_points(
        self, 
        landmarks, 
        frame_width: int, 
        frame_height: int
    ) -> np.ndarray:
        """Extract 2D image points from MediaPipe landmarks."""
        return np.array([
            (landmarks[idx].x * frame_width, landmarks[idx].y * frame_height)
            for idx in self.LANDMARK_INDICES
        ], dtype=np.float64)
    
    def estimate(self, frame: np.ndarray) -> Optional[tuple[float, float, float]]:
        """
        Estimate head pose from a video frame.
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            Tuple of (yaw, pitch, roll) in degrees, or None if no face detected
        """
        frame_height, frame_width = frame.shape[:2]
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Increment timestamp for video mode
        self._frame_timestamp_ms += 33  # ~30 FPS
        
        # Detect face landmarks
        results = self._face_landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)
        
        if not results.face_landmarks:
            return None
        
        landmarks = results.face_landmarks[0]
        image_points = self._extract_image_points(landmarks, frame_width, frame_height)
        camera_matrix = self._build_camera_matrix(frame_width, frame_height)
        
        # Solve PnP to get rotation and translation vectors
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.MODEL_POINTS,
            image_points,
            camera_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if not success:
            return None
        
        # Convert rotation vector to euler angles
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        projection_matrix = np.hstack((rotation_matrix, translation_vector))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)
        
        pitch = euler_angles[0][0]
        yaw = euler_angles[1][0]
        roll = euler_angles[2][0]
        
        return yaw, pitch, roll
    
    def close(self) -> None:
        """Release MediaPipe resources."""
        self._face_landmarker.close()


class DistractionDetector:
    """Tracks distraction state based on head pose over time."""
    
    def __init__(self, yaw_threshold: float, duration_threshold: float, check_both_sides: bool = False):
        self.yaw_threshold = yaw_threshold
        self.duration_threshold = duration_threshold
        self.check_both_sides = check_both_sides
        self._looking_away_since: Optional[float] = None
    
    def _is_looking_away(self, yaw: float) -> bool:
        """Check if the yaw angle indicates looking away."""
        if self.check_both_sides:
            return abs(yaw) > self.yaw_threshold
        else:
            return yaw > self.yaw_threshold  # Only check right side
    
    def update(self, yaw: float) -> bool:
        """
        Update distraction state based on current yaw angle.
        
        Args:
            yaw: Current yaw angle in degrees (positive = looking right, negative = looking left)
            
        Returns:
            True if distracted (looking away too long), False otherwise
        """
        if self._is_looking_away(yaw):
            if self._looking_away_since is None:
                self._looking_away_since = time.time()
            elif time.time() - self._looking_away_since > self.duration_threshold:
                return True
        else:
            self._looking_away_since = None
        
        return False
    
    def reset(self) -> None:
        """Reset the distraction timer."""
        self._looking_away_since = None


class HeadPoseTracker:
    """
    Main application class for head pose tracking.
    
    Coordinates camera capture, pose estimation, distraction detection,
    and audio alerts.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self._tracking_enabled = True
        
        # Initialize components
        self._pose_estimator = HeadPoseEstimator(config.model_path)
        self._distraction_detector = DistractionDetector(
            config.yaw_threshold,
            config.distraction_duration,
            config.check_both_sides
        )
        self._audio_alert = AudioAlert(config.sound_file_path)
        self._cap: Optional[cv2.VideoCapture] = None
    
    def _init_camera(self) -> bool:
        """Initialize the camera capture."""
        self._cap = cv2.VideoCapture(self.config.camera_index)
        if not self._cap.isOpened():
            logger.error(f"Failed to open camera {self.config.camera_index}")
            return False
        logger.info(f"Camera {self.config.camera_index} initialized")
        return True
    
    def _check_toggle_file(self) -> None:
        """Check for toggle file and update tracking state."""
        if self.config.toggle_flag_path.exists():
            self._tracking_enabled = not self._tracking_enabled
            self.config.toggle_flag_path.unlink()
            
            status = "enabled" if self._tracking_enabled else "paused"
            logger.info(f"Tracking {status}")
            
            if not self._tracking_enabled:
                self._audio_alert.stop()
                self._distraction_detector.reset()
            
            time.sleep(0.5)  # Debounce
    
    def _draw_overlay(self, frame: np.ndarray, yaw: Optional[float], distracted: bool) -> None:
        """Draw status information on the frame."""
        # Draw yaw angle
        if yaw is not None:
            cv2.putText(
                frame,
                f"Yaw: {yaw:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
        
        # Draw tracking status
        mode_text = "both sides" if self.config.check_both_sides else "right only"
        status_text = f"Tracking: ON ({mode_text})" if self._tracking_enabled else "Tracking: PAUSED"
        status_color = (255, 255, 0) if self._tracking_enabled else (128, 128, 128)
        cv2.putText(
            frame,
            status_text,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )
        
        # Draw distraction warning
        if distracted and self._tracking_enabled:
            warning_text = "WARNING: LOOKING AWAY TOO LONG" if self.config.check_both_sides else "WARNING: LOOKING RIGHT TOO LONG"
            cv2.putText(
                frame,
                warning_text,
                (100, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3
            )
    
    def _process_frame(self, frame: np.ndarray) -> None:
        """Process a single frame."""
        # Estimate head pose
        pose = self._pose_estimator.estimate(frame)
        yaw = pose[0] if pose else None
        
        # Check for distraction
        distracted = False
        if self._tracking_enabled and yaw is not None:
            distracted = self._distraction_detector.update(yaw)
            
            if distracted:
                self._audio_alert.start()
            else:
                self._audio_alert.stop()
        
        # Draw overlay
        self._draw_overlay(frame, yaw, distracted)
    
    def run(self) -> None:
        """Run the main tracking loop."""
        if not self._init_camera():
            return
        
        logger.info("Starting Focus Sentry. Press ESC to exit.")
        
        try:
            while self._cap.isOpened():
                # Check for toggle file
                self._check_toggle_file()
                
                # Check for ESC key
                if cv2.waitKey(1) == 27:
                    logger.info("ESC pressed, exiting")
                    break
                
                # Read frame
                success, frame = self._cap.read()
                if not success:
                    logger.warning("Failed to read frame")
                    break
                
                # Process frame
                self._process_frame(frame)
                
                # Display frame
                cv2.imshow(self.config.window_name, frame)
        
        finally:
            self._cleanup()
    
    def _cleanup(self) -> None:
        """Clean up resources."""
        logger.info("Cleaning up resources")
        self._audio_alert.cleanup()
        self._pose_estimator.close()
        
        if self._cap is not None:
            self._cap.release()
        
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Focus Sentry - Detects when you're looking away from the screen"
    )
    parser.add_argument(
        "--yaw-threshold",
        type=float,
        default=20.0,
        help="Yaw angle threshold in degrees (default: 20)"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Duration in seconds before triggering alert (default: 3)"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index (default: 0)"
    )
    parser.add_argument(
        "--sound-file",
        type=Path,
        default=None,
        help="Path to warning sound file (default: ./sounds/warning.wav or FOCUS_SENTRY_SOUND_FILE env var)"
    )
    parser.add_argument(
        "--toggle-file",
        type=Path,
        default=None,
        help="Path to toggle flag file (default: ./toggle_tracking.flag or FOCUS_SENTRY_TOGGLE_FILE env var)"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to face_landmarker.task model (default: ./models/face_landmarker.task or FOCUS_SENTRY_MODEL_PATH env var)"
    )
    parser.add_argument(
        "--both-sides",
        action="store_true",
        help="Check both left and right sides for distraction (default: right side only)"
    )
    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()
    
    # Build config, allowing CLI args to override defaults
    config = Config(
        yaw_threshold=args.yaw_threshold,
        distraction_duration=args.duration,
        camera_index=args.camera,
        check_both_sides=args.both_sides,
    )
    
    # Override paths if provided via CLI
    if args.sound_file is not None:
        config.sound_file_path = args.sound_file
    if args.toggle_file is not None:
        config.toggle_flag_path = args.toggle_file
    if args.model_path is not None:
        config.model_path = args.model_path
    
    # Ensure model is downloaded
    if not download_model(config.model_path):
        logger.error("Cannot proceed without the face landmarker model")
        return 1
    
    # Validate and log warnings
    warnings = config.validate()
    for warning in warnings:
        logger.warning(warning)
    
    tracker = HeadPoseTracker(config)
    
    try:
        tracker.run()
        return 0
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        return 0
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
