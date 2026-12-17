# SafeDrive Vision AI — Driver Drowsiness & Distraction Detector

A real-time Python computer vision application that monitors a driver's live video feed to detect **Alert**, **Yawning**, **Texting**, and **Falling Asleep** states, paired with a dark-mode `CustomTkinter` dashboard, live threshold sliders, custom alarm audio, and CSV session logging.

## How It Works

- **Facial Landmark Analysis (MediaPipe Face Mesh):** Computes **Eye Aspect Ratio (EAR)** and **Mouth Aspect Ratio (MAR)** to track sustained eye closure and yawning.
- **Phone Distraction Detection (YOLOv8n):** Runs `yolov8n.pt` (filtered to cell phones) across frames to detect phone usage while driving.
- **Temporal Filtering & Priority Logic:** Uses duration timers and frame persistence to reduce false alarms from blinking, talking, or brief detections, prioritizing **Falling Asleep** > **Texting** > **Yawning** > **Alert**.

## Setup & Run

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   Install dependencies:
   pip install -r requirements.txt
   Run the application:
   python app.py
   ```
