"""
Detection Module - MediaPipe Landmark Detection.

Uses the MediaPipe Tasks API (0.10.30+) with FaceLandmarker, PoseLandmarker,
and HandLandmarker to detect face, body, and hand landmarks from webcam frames.

Model files (.task) are stored in models/mediapipe/ directory.
"""

import cv2
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Path to downloaded model files
_MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models', 'mediapipe')

_FACE_MODEL = os.path.join(_MODEL_DIR, 'face_landmarker.task')
_POSE_MODEL = os.path.join(_MODEL_DIR, 'pose_landmarker.task')
_HAND_MODEL = os.path.join(_MODEL_DIR, 'hand_landmarker.task')

# Initialize models globally to avoid reloading on each frame
# Using VIDEO running mode for sequential frame processing

face_landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=_FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False
    )
)

pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=_POSE_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
)

hand_landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=_HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
)

# Frame timestamp counter (MediaPipe VIDEO mode requires increasing timestamps)
_frame_timestamp_ms = 0


def detect_landmarks(frame):
    """Converts BGR frame to MediaPipe Image, runs face, pose, and hand models.
    
    Args:
        frame: BGR numpy array from OpenCV.
        
    Returns:
        Tuple of (face_results, pose_results, hands_results) from each landmarker.
    """
    global _frame_timestamp_ms
    _frame_timestamp_ms += 33  # ~30fps interval in ms

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    # Run all three models
    face_results = face_landmarker.detect_for_video(mp_image, _frame_timestamp_ms)
    pose_results = pose_landmarker.detect_for_video(mp_image, _frame_timestamp_ms)
    hands_results = hand_landmarker.detect_for_video(mp_image, _frame_timestamp_ms)

    return face_results, pose_results, hands_results
