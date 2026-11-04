"""
Data Collection Script for Interview Body Language Detection.

Guides the user through recording 'good' and 'bad' body language segments
using the webcam. MediaPipe extracts landmarks, and this script converts
them into numerical features saved as CSV files for training.

Usage:
    python training/collect_data.py

The script will open the webcam and guide you through ~3.5 minutes of recording:
    1. Good body language (60s)
    2. Bad eyes - close/look away (30s)
    3. Bad shoulders - slouch/lean (30s)
    4. Bad head posture - move head around (30s)
    5. Bad hand movement - fidget (30s)
"""

import cv2
import time
import sys
import os
import csv

# Ensure root package is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.detection import detect_landmarks
from core.feature_extraction import (
    extract_eye_features,
    extract_shoulder_features,
    extract_head_features,
    extract_hand_features
)

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

# Define recording segments with labels for each feature
SEGMENTS = [
    {
        'name': 'GOOD BODY LANGUAGE',
        'duration': 60,
        'instruction': 'Sit upright, look at camera, keep hands still, good posture.',
        'labels': {'eye': 1, 'shoulder': 1, 'head': 1, 'hand': 1},
        'color': (0, 255, 0)  # Green
    },
    {
        'name': 'BAD EYES',
        'duration': 30,
        'instruction': 'Close eyes frequently, look away, blink excessively.',
        'labels': {'eye': 0, 'shoulder': 1, 'head': 1, 'hand': 1},
        'color': (0, 0, 255)  # Red
    },
    {
        'name': 'BAD SHOULDERS',
        'duration': 30,
        'instruction': 'Slouch down, lean to one side, drop a shoulder.',
        'labels': {'eye': 1, 'shoulder': 0, 'head': 1, 'hand': 1},
        'color': (0, 0, 255)
    },
    {
        'name': 'BAD HEAD POSTURE',
        'duration': 30,
        'instruction': 'Move head around, look left/right, nod rapidly.',
        'labels': {'eye': 1, 'shoulder': 1, 'head': 0, 'hand': 1},
        'color': (0, 0, 255)
    },
    {
        'name': 'BAD HAND MOVEMENT',
        'duration': 30,
        'instruction': 'Fidget with hands, wave them, tap the desk rapidly.',
        'labels': {'eye': 1, 'shoulder': 1, 'head': 1, 'hand': 0},
        'color': (0, 0, 255)
    }
]

# CSV column headers for each feature
EYE_HEADERS = ['left_ear', 'right_ear', 'avg_ear', 'label']
SHOULDER_HEADERS = ['shoulder_diff_ratio', 'nose_shoulder_ratio', 'shoulder_angle',
                    'left_shoulder_y', 'right_shoulder_y', 'label']
HEAD_HEADERS = ['nose_velocity', 'nose_offset_ratio', 'ear_diff_ratio', 'nose_y_ratio', 'label']
HAND_HEADERS = ['hand_velocity', 'num_hands', 'label']


def collect_data():
    """Main data collection loop."""
    os.makedirs(DATA_DIR, exist_ok=True)

    # Open CSV writers for each feature
    files = {}
    writers = {}

    header_map = {
        'eye': EYE_HEADERS,
        'shoulder': SHOULDER_HEADERS,
        'head': HEAD_HEADERS,
        'hand': HAND_HEADERS
    }

    for feature, headers in header_map.items():
        filepath = os.path.join(DATA_DIR, f'{feature}_data.csv')
        file_exists = os.path.exists(filepath) and os.path.getsize(filepath) > 0
        f = open(filepath, 'a', newline='')
        files[feature] = f
        writers[feature] = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writers[feature].writeheader()

    # Open webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[ERROR] Could not open camera.")
        return

    print("\n" + "=" * 60)
    print("  INTERVIEW BODY LANGUAGE - DATA COLLECTION")
    print("=" * 60)
    print("\nThis will guide you through ~3.5 minutes of recording.")
    print("A webcam window will open. Follow the on-screen instructions.")
    print("Press 'q' at any time to quit early.\n")

    prev_nose = None
    prev_hands = []
    total_frames = 0

    for seg_idx, segment in enumerate(SEGMENTS):
        print(f"\n--- Segment {seg_idx + 1}/{len(SEGMENTS)}: {segment['name']} ---")
        print(f"    Duration: {segment['duration']}s")
        print(f"    Action:   {segment['instruction']}")

        # Show countdown on screen before starting
        countdown = 5
        while countdown > 0:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Dark overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

            cv2.putText(frame, f"NEXT: {segment['name']}", (40, h // 2 - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(frame, segment['instruction'], (40, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            cv2.putText(frame, f"Starting in {countdown}...", (40, h // 2 + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

            cv2.imshow('Data Collection', frame)
            cv2.waitKey(1000)
            countdown -= 1

        # Record this segment
        start_time = time.time()
        frame_count = 0

        while True:
            elapsed = time.time() - start_time
            remaining = segment['duration'] - elapsed
            if remaining <= 0:
                break

            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Lost camera connection.")
                break

            frame = cv2.flip(frame, 1)
            face_res, pose_res, hands_res = detect_landmarks(frame)

            # Draw UI on frame
            h, w = frame.shape[:2]
            # Status bar at the top
            cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 30), -1)
            cv2.putText(frame, f"{segment['name']}  |  {remaining:.0f}s remaining  |  Frames: {frame_count}",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, segment['color'], 2)
            # Instruction at the bottom
            cv2.rectangle(frame, (0, h - 40), (w, h), (30, 30, 30), -1)
            cv2.putText(frame, segment['instruction'],
                        (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            # Progress bar
            progress = elapsed / segment['duration']
            bar_width = int(w * progress)
            cv2.rectangle(frame, (0, 50), (bar_width, 55), segment['color'], -1)

            cv2.imshow('Data Collection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[!] Quit early by user.")
                cap.release()
                cv2.destroyAllWindows()
                for f in files.values():
                    f.close()
                print(f"[+] Partial data saved ({total_frames} total frames).")
                return

            # --- Extract features and write to CSV ---

            # Eye features
            if face_res.face_landmarks:
                eye_feats = extract_eye_features(face_res.face_landmarks[0])
                eye_feats['label'] = segment['labels']['eye']
                writers['eye'].writerow(eye_feats)

            # Shoulder features
            if pose_res.pose_landmarks:
                shoulder_feats = extract_shoulder_features(pose_res.pose_landmarks[0])
                shoulder_feats['label'] = segment['labels']['shoulder']
                writers['shoulder'].writerow(shoulder_feats)

                # Head features
                head_feats, prev_nose = extract_head_features(pose_res.pose_landmarks[0], prev_nose)
                head_feats['label'] = segment['labels']['head']
                writers['head'].writerow(head_feats)

            # Hand features
            hand_feats, prev_hands = extract_hand_features(hands_res, prev_hands)
            hand_feats['label'] = segment['labels']['hand']
            writers['hand'].writerow(hand_feats)

            frame_count += 1

        total_frames += frame_count
        print(f"    Collected {frame_count} frames (total so far: {total_frames})")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    for f in files.values():
        f.close()

    print(f"\n{'=' * 60}")
    print(f"  DATA COLLECTION COMPLETE")
    print(f"  Total frames: {total_frames}")
    print(f"  Files saved to: {os.path.abspath(DATA_DIR)}")
    print(f"    - eye_data.csv")
    print(f"    - shoulder_data.csv")
    print(f"    - head_data.csv")
    print(f"    - hand_data.csv")
    print(f"{'=' * 60}")
    print(f"\nNext step: Run 'python training/train_model.py' to train classifiers.")


if __name__ == '__main__':
    collect_data()
