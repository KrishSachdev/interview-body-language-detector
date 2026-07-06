import cv2
import mediapipe as mp

# Initialize models globally to avoid reloading on each frame
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True, 
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def detect_landmarks(frame):
    """Converts BGR to RGB, runs face, pose, and hand models."""
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Improve performance by marking image as not writeable before passing to models
    image_rgb.flags.writeable = False
    
    face_results = face_mesh.process(image_rgb)
    pose_results = pose.process(image_rgb)
    hands_results = hands.process(image_rgb)
    
    return face_results, pose_results, hands_results
