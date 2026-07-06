import streamlit as st
import cv2
import time
import sys
import os

# Ensure the root package is in Python's path regardless of where Streamlit is run from
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.capture import open_camera, read_frame, release_camera
from core.detection import detect_landmarks
from core.scoring import get_eye_contact, get_shoulder_alignment, get_head_posture, get_hand_activity
from ui.theme import generate_metric_card, get_waiting_overlay
from reporting.generator import generate_report_html, save_report

# Streamlit Page Config MUST be the very first Streamlit command
st.set_page_config(page_title="Professional Interview Copilot", page_icon="🎥", layout="wide")

def inject_styles():
    st.markdown("""
    <style>
    /* Styling to make the app look clean and premium */
    .stButton>button {
        height: 60px;
        font-size: 20px;
        font-weight: 600;
        border-radius: 8px;
        border: none;
        transition: all 0.3s;
    }
    .btn-start {
        background-color: #2ecc71 !important;
        color: white !important;
    }
    .btn-stop {
        background-color: #e74c3c !important;
        color: white !important;
    }
    .main-header {
        font-size: 2.5em;
        font-weight: 800;
        color: #2c3e50;
        margin-bottom: 0px;
        padding-bottom: 0px;
    }
    .sub-header {
        font-size: 1.2em;
        color: #7f8fa6;
        margin-bottom: 30px;
    }
    </style>
    """, unsafe_allow_html=True)

def main():
    inject_styles()

    st.markdown('<div class="main-header">Professional Interview</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Practice your interview non-verbal communication with real-time feedback.</div>', unsafe_allow_html=True)
    
    # Initialize Session State Variables
    if "app_state" not in st.session_state:
        st.session_state.app_state = "WAITING"
    if "eye_log" not in st.session_state:
        st.session_state.eye_log = []
        st.session_state.head_log = []
        st.session_state.shoulder_log = []
        st.session_state.hand_log = []
    if "start_time" not in st.session_state:
        st.session_state.start_time = None
    if "report_html" not in st.session_state:
        st.session_state.report_html = None
        
    st.sidebar.title("Controls")
    st.sidebar.markdown("---")
    
    # Start and Stop Buttons in the Sidebar or Main Page
    if st.sidebar.button("▶️ START INTERVIEW", use_container_width=True, type="primary", disabled=st.session_state.app_state == "RECORDING"):
        st.session_state.app_state = "RECORDING"
        st.session_state.start_time = time.time()
        st.session_state.eye_log.clear()
        st.session_state.head_log.clear()
        st.session_state.shoulder_log.clear()
        st.session_state.hand_log.clear()
        st.session_state.report_html = None
        st.rerun()

    if st.sidebar.button("⏹️ END INTERVIEW", use_container_width=True, disabled=st.session_state.app_state != "RECORDING"):
        st.session_state.app_state = "DONE"
        st.rerun()
        
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Instructions:**\n"
        "1. Position yourself strictly in front of the camera.\n"
        "2. Click **Start Interview**.\n"
        "3. Look at the camera, avoid fidgeting, keep head upright.\n"
        "4. Click **End Interview** to generate your final AI report."
    )

    # 1. Output Report Mode
    if st.session_state.app_state == "DONE":
        if len(st.session_state.eye_log) > 0:
            duration = time.time() - st.session_state.start_time
            html_content = generate_report_html(
                st.session_state.eye_log, 
                st.session_state.head_log, 
                st.session_state.shoulder_log, 
                st.session_state.hand_log, 
                duration
            )
            st.session_state.report_html = html_content
            save_report(html_content)
        
        st.session_state.app_state = "WAITING"
        
    if st.session_state.report_html:
        st.success("Session Completed Successfully!")
        st.markdown(st.session_state.report_html, unsafe_allow_html=True)
        st.download_button(
            label="Download HTML Report",
            data=st.session_state.report_html,
            file_name="Interview_Report.html",
            mime="text/html"
        )
        # We don't render the camera when showing the report
        if st.button("Start New Session"):
            st.session_state.report_html = None
            st.rerun()
        return

    # 2. Live Camera Mode
    col1, col2, col3 = st.columns([1, 10, 1])
    with col2:
        if st.session_state.app_state == "RECORDING":
            m1, m2, m3, m4 = st.columns(4)
            eye_ph = m1.empty()
            shoulder_ph = m2.empty()
            head_ph = m3.empty()
            hands_ph = m4.empty()
            rec_ph = st.empty()
            
            # Initial states to force first render
            prev_states = {
                'eye': None, 'shoulder': None, 'head': None, 'hands': None
            }
            
            # Animated recording dot
            rec_ph.markdown('''
            <div style="display: flex; align-items: center; justify-content: flex-end; margin-bottom: -15px; position:relative; z-index: 10;">
                <div style="width: 12px; height: 12px; background-color: #ef4444; border-radius: 50%; opacity: 1; animation: blinker 1.5s linear infinite; box-shadow: 0 0 8px rgba(239, 68, 68, 0.8);"></div>
                <span style="color: #ef4444; font-weight: 700; margin-left: 8px; font-size: 0.9rem; letter-spacing: 1px;">RECORDING</span>
            </div>
            <style>
            @keyframes blinker {
              50% { opacity: 0.3; }
            }
            </style>
            ''', unsafe_allow_html=True)

        image_placeholder = st.empty()
        st.markdown("<p style='text-align: center; color: gray; margin-top: 10px;'>Live Secure Feed • No video is recorded or sent to servers</p>", unsafe_allow_html=True)
        
    # Open Camera natively
    cap = open_camera(0)
    if not cap or not cap.isOpened():
        st.error("Error: Could not open camera. Please check browser permissions or camera usage.")
        return
        
    prev_hands = []
    prev_nose = None
    
    # Warning: Standard Streamlit blocking video stream
    # Execution will loop here until user halts or changes state via a button click which forces a rerun exception
    while st.session_state.app_state in ["WAITING", "RECORDING"]:
        frame = read_frame(cap)
        if frame is None:
            st.error("Lost connection to Camera.")
            break
            
        frame = cv2.flip(frame, 1) # Mirror
        
        face_res, pose_res, hands_res = detect_landmarks(frame)
        
        eye_lbl, eye_ok = "Waiting...", False
        shoulder_lbl, shoulder_ok = "Waiting...", False
        head_lbl, head_ok = "Waiting...", False
        hands_lbl, hands_ok = "Waiting...", False
        
        hands_lbl, hands_ok, prev_hands = get_hand_activity(hands_res, prev_hands)
        
        if face_res.multi_face_landmarks:
            eye_lbl, eye_ok = get_eye_contact(face_res.multi_face_landmarks[0])
            
        if pose_res.pose_landmarks:
            shoulder_lbl, shoulder_ok = get_shoulder_alignment(pose_res.pose_landmarks)
            head_lbl, head_ok, prev_nose = get_head_posture(pose_res.pose_landmarks, prev_nose)
            
        if st.session_state.app_state == "RECORDING":
            st.session_state.eye_log.append(1 if eye_ok else 0)
            st.session_state.shoulder_log.append(1 if shoulder_ok else 0)
            st.session_state.head_log.append(1 if head_ok else 0)
            st.session_state.hand_log.append(1 if hands_ok else 0)
            
            if (eye_lbl, eye_ok) != prev_states['eye']:
                eye_ph.markdown(generate_metric_card("Eyes", eye_lbl, eye_ok), unsafe_allow_html=True)
                prev_states['eye'] = (eye_lbl, eye_ok)
                
            if (shoulder_lbl, shoulder_ok) != prev_states['shoulder']:
                shoulder_ph.markdown(generate_metric_card("Shoulders", shoulder_lbl, shoulder_ok), unsafe_allow_html=True)
                prev_states['shoulder'] = (shoulder_lbl, shoulder_ok)
                
            if (head_lbl, head_ok) != prev_states['head']:
                head_ph.markdown(generate_metric_card("Head Position", head_lbl, head_ok), unsafe_allow_html=True)
                prev_states['head'] = (head_lbl, head_ok)
                
            if (hands_lbl, hands_ok) != prev_states['hands']:
                hands_ph.markdown(generate_metric_card("Hand Movement", hands_lbl, hands_ok), unsafe_allow_html=True)
                prev_states['hands'] = (hands_lbl, hands_ok)
                
        elif st.session_state.app_state == "WAITING":
            frame = get_waiting_overlay(frame)
        
        # Streamlit Image accepts BGR frames seamlessly if channels="BGR" is explicitly stated
        image_placeholder.image(frame, channels="BGR", use_container_width=True)
        
        # 30 fps cap
        time.sleep(0.03)

    release_camera(cap)

if __name__ == "__main__":
    main()
