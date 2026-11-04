# Interview Body Language Detection System

An AI-powered system that analyzes body language during interviews and generates automated performance reports. This tool detects and analyzes candidate non-verbal communication to provide actionable interview feedback through a streamlined web interface.

## Project Structure
- `main.py`: The entry point script that boots up the application.
- `ui/`: Contains the Streamlit web application components.
- `core/`: Core logic and AI models for body language detection.
- `reporting/`: Logic for generating interview performance reports.

## Setup Instructions

1. Ensure you have Python installed.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python main.py
   ```
   *(This will automatically start the Streamlit server and open the web app in your browser).*

## More in this repo

| Path | What it is |
|---|---|
| `trained-model-version/` | the version that uses trained models: MediaPipe landmarks feed per-feature classifiers (eye, hand, head, shoulder). Holds the code, the training data (`data/*.csv`), the training scripts (`training/collect_data.py`, `training/train_model.py`) and the trained models (`models/*_model.pkl`, `*_scaler.pkl`) |
| `docs/` | business requirements document (docx + pdf), project proposal (E002, E029, E030), the two presentations and `generate_ppt.py`, which builds a deck |

## Where every part of this project is

| Part | Where it is | How to get it back |
|---|---|---|
| App, trained-model version, training data, trained models, documents | this repo | `git clone` |
| MediaPipe models used by `trained-model-version/` (`models/mediapipe/`) | not kept here (Google's public models) | download into `trained-model-version/models/mediapipe/`: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task`, `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`, and `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task` saved as `pose_landmarker.task` |
| The original project folders | the Sem 10 folder on the laptop and on the NAS (Synology Drive copy): `\\192.168.1.10\home\Omen_Laptop\NMIMS\SEM 10\Projects\CVA` | copy |
