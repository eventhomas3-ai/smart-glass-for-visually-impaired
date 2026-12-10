# Smart Glass for Visually Impaired

An assistive vision system that captures real-time video from a wearable camera mounted on glasses and converts environmental cues—**objects**, **known/unknown faces**, and **printed text**—into spoken audio feedback delivered to a connected headset or Bluetooth earbud.

## Features

- **Real-Time Object Detection (`YOLOv11`)**: Detects everyday objects, obstacles, and people (`yolo11s.pt`) at regular scan intervals.
- **Face Identification (`face_recognition`)**: Matches detected people against reference images stored in `known_faces/` and announces recognized names (or alerts on unknown individuals above `UNKNOWN_THRESHOLD`).
- **Optical Character Recognition (`EasyOCR`)**: Extracts text from detected books/reading regions, logs timestamped entries to `ocr_output_log.txt`, and reads new text aloud without repeating unchanged content.
- **Non-Blocking Audio Feedback (`pyttsx3`)**: Dedicated background TTS worker thread with a speech queue so audio announcements never block video capture.

## Project Structure

```text
.
├── main.py              # Core real-time vision, OCR, face recognition & TTS pipeline
├── known_faces/         # Reference face images (e.g. Sarah.jpg, John(1).png)
├── requirements.txt     # Python dependencies
├── .gitignore
└── README.md
```

## Setup

1. **Create and activate a virtual environment** (Python 3.10+ recommended):
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux/macOS
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   > **Note:** `face-recognition` depends on `dlib`. On Windows, you may need CMake / Visual Studio C++ Build Tools (or a prebuilt `dlib` wheel) before installing `face-recognition`.

3. **Add known faces**:
   Place clear front-facing images inside `known_faces/`. The filename (excluding extension and any `(1)` suffix) is used as the spoken name—for example `known_faces/sarah.jpg` announces `"I see Sarah"`.

4. **Run the application**:
   ```bash
   python main.py
   ```
   Optional flags:
   - `--camera 0` — select camera index (defaults to `1` for an external glasses camera, automatically falling back to `0`).
   - `--scan-interval 5.0` — interval in seconds between environment scans.
   - `--no-display` — run headless without an OpenCV preview window.

   Press `q` in the preview window (or `Ctrl+C` in the terminal) to shut down cleanly.

## Credits

Submitted to APJ Abdul Kalam Technological University (Department of ECE, St. Thomas College of Engineering & Technology, Chengannur, March 2026):
- **Ben John Mathew** (`STC22EC010`)
- **Issac Jose** (`STC22EC012`)
- **Rohan Mathew Varghese** (`STC22EC027`)
- **Guide:** Asst. Prof. Anuja R Mathew
