"""
Scoring Module for Interview Body Language Detection.

Uses trained ML classifiers (if available) to evaluate body language,
with fallback to threshold-based heuristics when models are not yet trained.

Compatible with MediaPipe Tasks API (0.10.30+).
All features use RATIO-based calculations for distance-invariance.
"""

import numpy as np
import os
from mediapipe.tasks.python.vision import PoseLandmark

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

# Hand landmark index
HAND_WRIST = 0

# Eye landmark indices for 6-point EAR
L_EYE_P1, L_EYE_P2, L_EYE_P3 = 33, 160, 158
L_EYE_P4, L_EYE_P5, L_EYE_P6 = 133, 153, 144
R_EYE_P1, R_EYE_P2, R_EYE_P3 = 362, 385, 387
R_EYE_P4, R_EYE_P5, R_EYE_P6 = 263, 380, 373

# --- Trained Model Loading ---
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
_models = {}
_scalers = {}
_ml_mode = False


def _load_trained_models():
    global _models, _scalers, _ml_mode
    if not JOBLIB_AVAILABLE:
        return
    loaded_count = 0
    for feature in ['eye', 'shoulder', 'head', 'hand']:
        model_path = os.path.join(MODEL_DIR, f'{feature}_model.pkl')
        scaler_path = os.path.join(MODEL_DIR, f'{feature}_scaler.pkl')
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            try:
                _models[feature] = joblib.load(model_path)
                _scalers[feature] = joblib.load(scaler_path)
                loaded_count += 1
                print(f"  [ML] Loaded trained model for: {feature}")
            except Exception as e:
                print(f"  [!] Failed to load model for {feature}: {e}")
        else:
            print(f"  [--] No trained model for: {feature} (using threshold)")
    _ml_mode = loaded_count > 0
    if _ml_mode:
        print(f"  [ML] {loaded_count}/4 trained models active.")
    else:
        print("  [--] No trained models found. Using threshold-based fallback.")


_load_trained_models()


# ============================================================
# Helper
# ============================================================

def _dist(p1, p2):
    return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def _compute_ear(fl, p1, p2, p3, p4, p5, p6):
    """Standard 6-point EAR: (|p2-p6| + |p3-p5|) / (2 * |p1-p4|). Distance-invariant."""
    v1 = _dist(fl[p2], fl[p6])
    v2 = _dist(fl[p3], fl[p5])
    h = _dist(fl[p1], fl[p4])
    return (v1 + v2) / (2.0 * h + 1e-6)


# ============================================================
# SCORING FUNCTIONS
# ============================================================

def get_eye_contact(face_landmarks):
    """Evaluate eye contact using ratio-based EAR (distance-invariant)."""
    l_ear = _compute_ear(face_landmarks,
                         L_EYE_P1, L_EYE_P2, L_EYE_P3,
                         L_EYE_P4, L_EYE_P5, L_EYE_P6)
    r_ear = _compute_ear(face_landmarks,
                         R_EYE_P1, R_EYE_P2, R_EYE_P3,
                         R_EYE_P4, R_EYE_P5, R_EYE_P6)
    avg_ear = (l_ear + r_ear) / 2.0

    if 'eye' in _models:
        features = np.array([[l_ear, r_ear, avg_ear]])
        features_scaled = _scalers['eye'].transform(features)
        prediction = _models['eye'].predict(features_scaled)[0]
        return ("Eyes Open", True) if prediction == 1 else ("Eyes Closed", False)

    # Threshold fallback (ratio-based: ~0.20 = open, < 0.15 = closed)
    if avg_ear < 0.18:
        return ("Eyes Closed", False)
    return ("Eyes Open", True)


def get_shoulder_alignment(pose_landmarks):
    """Evaluate shoulder alignment using normalized features."""
    left_shoulder = pose_landmarks[PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = pose_landmarks[PoseLandmark.RIGHT_SHOULDER.value]
    nose = pose_landmarks[PoseLandmark.NOSE.value]

    shoulder_width = abs(left_shoulder.x - right_shoulder.x) + 1e-6
    shoulder_diff = abs(left_shoulder.y - right_shoulder.y)
    diff_ratio = shoulder_diff / shoulder_width

    shoulder_mid_y = (left_shoulder.y + right_shoulder.y) / 2.0
    nose_shoulder_ratio = (shoulder_mid_y - nose.y) / shoulder_width
    shoulder_angle = np.degrees(np.arctan2(shoulder_diff, shoulder_width))

    if 'shoulder' in _models:
        features = np.array([[diff_ratio, nose_shoulder_ratio, shoulder_angle]])
        features_scaled = _scalers['shoulder'].transform(features)
        prediction = _models['shoulder'].predict(features_scaled)[0]
        return ("Shoulders Upright", True) if prediction == 1 else ("Slanted / Slouching", False)

    if diff_ratio > 0.15:
        return ("Slanted / Slouching", False)
    return ("Shoulders Upright", True)


def get_head_posture(pose_landmarks, prev_nose):
    """Evaluate head posture using normalized features."""
    left_shoulder = pose_landmarks[PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = pose_landmarks[PoseLandmark.RIGHT_SHOULDER.value]
    nose = pose_landmarks[PoseLandmark.NOSE.value]
    left_ear = pose_landmarks[PoseLandmark.LEFT_EAR.value]
    right_ear = pose_landmarks[PoseLandmark.RIGHT_EAR.value]

    curr_nose = np.array([nose.x, nose.y])
    shoulder_width = abs(left_shoulder.x - right_shoulder.x) + 1e-6
    shoulder_mid_x = (left_shoulder.x + right_shoulder.x) / 2.0

    nose_offset_ratio = (nose.x - shoulder_mid_x) / shoulder_width

    nose_velocity = 0.0
    if prev_nose is not None:
        nose_velocity = np.linalg.norm(curr_nose - prev_nose) / shoulder_width

    ear_diff_ratio = (left_ear.y - right_ear.y) / shoulder_width
    nose_y_ratio = (nose.y - (left_shoulder.y + right_shoulder.y) / 2.0) / shoulder_width

    if 'head' in _models:
        features = np.array([[nose_velocity, nose_offset_ratio, ear_diff_ratio, nose_y_ratio]])
        features_scaled = _scalers['head'].transform(features)
        prediction = _models['head'].predict(features_scaled)[0]
        if prediction == 1:
            return ("Head Stable", True, curr_nose)
        else:
            return ("Head Unstable", False, curr_nose)

    label, is_good = "Head Stable", True
    if prev_nose is not None and nose_velocity > 0.035:
        label, is_good = "Head Unstable", False
    if abs(nose_offset_ratio) > 0.25:
        label, is_good = "Head Turned", False
    return label, is_good, curr_nose


def get_hand_activity(hands_results, previous_hand_centers):
    """Evaluate hand activity: stable vs fidgeting."""
    if not hands_results.hand_landmarks:
        return ("Stable", True, previous_hand_centers)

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

    if 'hand' in _models:
        features = np.array([[velocity, len(current_centers)]])
        features_scaled = _scalers['hand'].transform(features)
        prediction = _models['hand'].predict(features_scaled)[0]
        if prediction == 1:
            return ("Stable", True, current_centers)
        else:
            return ("Frantic/Fidgeting", False, current_centers)

    if velocity > 0.035:
        return ("Frantic/Fidgeting", False, current_centers)
    return ("Stable", True, current_centers)
