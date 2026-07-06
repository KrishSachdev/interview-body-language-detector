import numpy as np
import mediapipe as mp

# Constants for landmarks
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE_CORNERS = [33, 133]
RIGHT_EYE_CORNERS = [362, 263]

# Approximate EAR landmarks
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374

def get_eye_contact(face_landmarks):
    """Check if eyes are strictly open or closed."""
    # Very basic absolute vertical distance to check if eyes are closed
    l_top = face_landmarks.landmark[159].y
    l_bot = face_landmarks.landmark[145].y
    l_ear = abs(l_top - l_bot)
    
    r_top = face_landmarks.landmark[386].y
    r_bot = face_landmarks.landmark[374].y
    r_ear = abs(r_top - r_bot)
    
    # In normalized screen space, an eye is usually 0.01 to 0.03 tall. 0.006 is essentially touching.
    if (l_ear + r_ear) / 2.0 < 0.006: 
        return ("Eyes Closed", False)
        
    return ("Eyes Open", True)

def get_shoulder_alignment(pose_landmarks):
    """Check if shoulders are slouched or slanted based on body proportions."""
    mp_pose = mp.solutions.pose
    left_shoulder = pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    
    shoulder_width = abs(left_shoulder.x - right_shoulder.x) + 1e-6
    shoulder_diff = abs(left_shoulder.y - right_shoulder.y)
    
    if (shoulder_diff / shoulder_width) > 0.15: # Slanted more than 15% of width
        return ("Slanted / Slouching", False)
    return ("Shoulders Upright", True)

def get_head_posture(pose_landmarks, prev_nose):
    """Check if head is stable (not swiveling wildly)."""
    mp_pose = mp.solutions.pose
    left_shoulder = pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    nose = pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE.value]
    
    curr_nose = np.array([nose.x, nose.y])
    shoulder_width = abs(left_shoulder.x - right_shoulder.x) + 1e-6
    
    label = "Head Stable"
    is_good = True
    
    if prev_nose is not None:
        nose_velocity = np.linalg.norm(curr_nose - prev_nose) / shoulder_width
        if nose_velocity > 0.035: # Medium threshold: flags fast jerks but tolerates subtle bobbing
            label, is_good = ("Head Unstable", False)
            
    # Also check if head is drastically tilted offset
    shoulder_mid_x = (left_shoulder.x + right_shoulder.x) / 2.0
    if abs(nose.x - shoulder_mid_x) / shoulder_width > 0.25: # Medium turn tolerance
        label, is_good = ("Head Turned", False)
        
    return label, is_good, curr_nose

def get_hand_activity(hands_results, previous_hand_centers):
    """Measure instantaneous velocity of hands to check for fidgeting."""
    if not hands_results.multi_hand_landmarks:
        return ("Stable", True, previous_hand_centers)
        
    current_centers = []
    total_movement = 0.0
    
    for hand_landmarks in hands_results.multi_hand_landmarks:
        wrist = hand_landmarks.landmark[mp.solutions.hands.HandLandmark.WRIST]
        current_centers.append(np.array([wrist.x, wrist.y]))
        
    if previous_hand_centers:
        for curr in current_centers:
            dists = [np.linalg.norm(curr - prev) for prev in previous_hand_centers]
            total_movement += min(dists) if dists else 0
            
    velocity = total_movement / max(len(current_centers), 1)
    
    label, is_good = "Stable", True
    if velocity > 0.035: # Rapid movement threshold corresponding to frantic gesturing or fidgeting
        label, is_good = "Frantic/Fidgeting", False
        
    return label, is_good, current_centers
