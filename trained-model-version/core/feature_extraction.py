"""
Shared Feature Extraction Module
Extracts numerical features from MediaPipe Tasks API landmarks for both
data collection (training) and real-time inference.

Compatible with MediaPipe Tasks API (0.10.30+).
Landmarks are accessed as lists of NormalizedLandmark objects with .x, .y, .z attributes.

All features use RATIO-based calculations to ensure distance-invariance
(works the same regardless of how close/far from the camera).
"""

import numpy as np
from mediapipe.tasks.python.vision import PoseLandmark

# Hand landmark indices
HAND_WRIST = 0

# --- Eye landmark indices for 6-point EAR ---
# Left eye
L_EYE_P1 = 33    # Left corner
L_EYE_P2 = 160   # Upper-outer
L_EYE_P3 = 158   # Upper-inner
L_EYE_P4 = 133   # Right corner
L_EYE_P5 = 153   # Lower-inner
L_EYE_P6 = 144   # Lower-outer

# Right eye
R_EYE_P1 = 362   # Right corner
R_EYE_P2 = 385   # Upper-outer
R_EYE_P3 = 387   # Upper-inner
R_EYE_P4 = 263   # Left corner
R_EYE_P5 = 380   # Lower-inner
R_EYE_P6 = 373   # Lower-outer


def _dist(p1, p2):
    """Euclidean distance between two landmarks."""
    return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def _compute_ear(face_landmarks, p1, p2, p3, p4, p5, p6):
    """Compute the standard 6-point Eye Aspect Ratio.
    
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    
    This is SCALE-INVARIANT: works the same at any distance from camera
    because both numerator and denominator scale equally.
    """
    vertical_1 = _dist(face_landmarks[p2], face_landmarks[p6])
    vertical_2 = _dist(face_landmarks[p3], face_landmarks[p5])
    horizontal = _dist(face_landmarks[p1], face_landmarks[p4])
    
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6)
    return ear


def extract_eye_features(face_landmarks):
    """Extract Eye Aspect Ratio (EAR) features from face mesh landmarks.
    
    Uses the standard 6-point EAR formula which is DISTANCE-INVARIANT:
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    
    This fixes the issue where being close/far from camera gave wrong results.
    
    Args:
        face_landmarks: List of NormalizedLandmark objects from FaceLandmarker.
    """
    # Compute proper ratio-based EAR for each eye
    l_ear = _compute_ear(face_landmarks,
                         L_EYE_P1, L_EYE_P2, L_EYE_P3,
                         L_EYE_P4, L_EYE_P5, L_EYE_P6)
    
    r_ear = _compute_ear(face_landmarks,
                         R_EYE_P1, R_EYE_P2, R_EYE_P3,
                         R_EYE_P4, R_EYE_P5, R_EYE_P6)
    
    avg_ear = (l_ear + r_ear) / 2.0

    return {
        'left_ear': round(l_ear, 6),
        'right_ear': round(r_ear, 6),
        'avg_ear': round(avg_ear, 6)
    }


def extract_shoulder_features(pose_landmarks):
    """Extract shoulder alignment features from pose landmarks.
    
    All measurements normalized by shoulder width for distance-invariance.
    
    Args:
        pose_landmarks: List of NormalizedLandmark objects from PoseLandmarker.
    """
    left_shoulder = pose_landmarks[PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = pose_landmarks[PoseLandmark.RIGHT_SHOULDER.value]
    nose = pose_landmarks[PoseLandmark.NOSE.value]

    shoulder_width = abs(left_shoulder.x - right_shoulder.x) + 1e-6
    shoulder_diff = abs(left_shoulder.y - right_shoulder.y)
    diff_ratio = shoulder_diff / shoulder_width

    # Nose-to-shoulder vertical ratio (how far head droops relative to shoulders)
    shoulder_mid_y = (left_shoulder.y + right_shoulder.y) / 2.0
    nose_shoulder_ratio = (shoulder_mid_y - nose.y) / shoulder_width

    # Shoulder angle (tilt in degrees, normalized)
    shoulder_angle = np.degrees(np.arctan2(shoulder_diff, shoulder_width))

    return {
        'shoulder_diff_ratio': round(diff_ratio, 6),
        'nose_shoulder_ratio': round(nose_shoulder_ratio, 6),
        'shoulder_angle': round(shoulder_angle, 6),
        'left_shoulder_y': round(left_shoulder.y, 6),
        'right_shoulder_y': round(right_shoulder.y, 6)
    }


def extract_head_features(pose_landmarks, prev_nose=None):
    """Extract head posture features from pose landmarks.
    
    All measurements normalized by shoulder width for distance-invariance.
    
    Args:
        pose_landmarks: List of NormalizedLandmark objects from PoseLandmarker.
        prev_nose: Previous nose position as numpy array, or None.
    
    Returns:
        Tuple of (features_dict, current_nose_position).
    """
    left_shoulder = pose_landmarks[PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = pose_landmarks[PoseLandmark.RIGHT_SHOULDER.value]
    nose = pose_landmarks[PoseLandmark.NOSE.value]
    left_ear = pose_landmarks[PoseLandmark.LEFT_EAR.value]
    right_ear = pose_landmarks[PoseLandmark.RIGHT_EAR.value]

    curr_nose = np.array([nose.x, nose.y])
    shoulder_width = abs(left_shoulder.x - right_shoulder.x) + 1e-6
    shoulder_mid_x = (left_shoulder.x + right_shoulder.x) / 2.0

    # Nose offset from shoulder centerline (normalized)
    nose_offset_ratio = (nose.x - shoulder_mid_x) / shoulder_width

    # Nose velocity between frames (normalized)
    nose_velocity = 0.0
    if prev_nose is not None:
        nose_velocity = np.linalg.norm(curr_nose - prev_nose) / shoulder_width

    # Ear symmetry ratio — helps detect head tilt
    ear_diff_ratio = (left_ear.y - right_ear.y) / shoulder_width

    features = {
        'nose_velocity': round(nose_velocity, 6),
        'nose_offset_ratio': round(nose_offset_ratio, 6),
        'ear_diff_ratio': round(ear_diff_ratio, 6),
        'nose_y_ratio': round((nose.y - (left_shoulder.y + right_shoulder.y) / 2.0) / shoulder_width, 6)
    }

    return features, curr_nose


def extract_hand_features(hands_results, previous_hand_centers=None):
    """Extract hand activity features from hand landmarks.
    
    Measures wrist velocity between frames. High velocity = fidgeting.
    
    Args:
        hands_results: HandLandmarkerResult from HandLandmarker.
        previous_hand_centers: List of previous hand center numpy arrays.
    
    Returns:
        Tuple of (features_dict, current_hand_centers).
    """
    if not hands_results.hand_landmarks:
        return {'hand_velocity': 0.0, 'num_hands': 0}, []

    current_centers = []
    total_movement = 0.0

    for hand_lms in hands_results.hand_landmarks:
        wrist = hand_lms[HAND_WRIST]
        current_centers.append(np.array([wrist.x, wrist.y]))

    if previous_hand_centers:
        for curr in current_centers:
            dists = [np.linalg.norm(curr - prev) for prev in previous_hand_centers]
            total_movement += min(dists) if dists else 0

    velocity = total_movement / max(len(current_centers), 1)

    features = {
        'hand_velocity': round(velocity, 6),
        'num_hands': len(current_centers)
    }

    return features, current_centers
