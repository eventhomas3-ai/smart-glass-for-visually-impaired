"""Smart Glass for Visually Impaired.

Real-time assistive vision system combining YOLOv11 object detection,
face recognition, EasyOCR text extraction, and non-blocking TTS audio feedback.
"""

import argparse
from difflib import SequenceMatcher
import os
import queue
import threading
import time

import cv2
import easyocr
import face_recognition
import numpy as np
import pyttsx3
import torch
from ultralytics import YOLO

IMAGE_FOLDER = "known_faces"
FACE_CONFIDENCE = 0.5
PERSON_CONFIDENCE = 0.5
UNKNOWN_THRESHOLD = 0.85
OBJECT_CONFIDENCE = 0.60

SCAN_INTERVAL = 5.0

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

OCR_TRIGGER_LABELS = {"book"}
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# SPEECH THREAD ENGINE
speech_queue: queue.Queue = queue.Queue()
ocr_lock = threading.Lock()
last_spoken_text = ""
last_spoken_objects = ""


def speech_worker() -> None:
    """Drain the speech queue and speak each message via pyttsx3."""
    while True:
        text = speech_queue.get()
        if text is None:
            speech_queue.task_done()
            break
        try:
            print(f" Speaking: {text}")
            # Re-init engine per sentence to prevent freezing
            engine = pyttsx3.init()
            engine.setProperty("rate", 160)
            engine.setProperty("volume", 1.0)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            del engine
        except Exception as exc:
            print(f"TTS Error: {exc}")
        speech_queue.task_done()


def speak_non_blocking(text: str) -> None:
    """Queue text for asynchronous speech output."""
    speech_queue.put(text)


# HELPER FUNCTIONS
def get_name_from_filename(filename: str) -> str:
    """Extract a formatted person name from an image filename."""
    name = os.path.splitext(filename)[0]
    if "(" in name:
        name = name.split("(")[0]
    return name.strip().title()


def load_known_faces(folder: str = IMAGE_FOLDER) -> tuple[list, list[str]]:
    """Load and encode known face images from the target directory."""
    os.makedirs(folder, exist_ok=True)
    encodings = []
    names = []

    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS):
            continue
        path = os.path.join(folder, filename)
        try:
            image = face_recognition.load_image_file(path)
            face_encs = face_recognition.face_encodings(image)
            if face_encs:
                encodings.append(face_encs[0])
                names.append(get_name_from_filename(filename))
            else:
                print(f" Warning: No face found in {filename}, skipping.")
        except Exception as exc:
            print(f" Error loading face {filename}: {exc}")

    print(f" Loaded {len(names)} known face(s) from '{folder}'.")
    return encodings, names


def preprocess_for_ocr(img: np.ndarray) -> np.ndarray:
    """Convert frame crop to grayscale for EasyOCR."""
    try:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    except Exception:
        return img


def process_text_easyocr(full_frame: np.ndarray, reader: easyocr.Reader) -> None:
    """Run EasyOCR on a frame/crop, log new text, and speak it aloud."""
    global last_spoken_text
    if not ocr_lock.acquire(timeout=0.1):
        return
    try:
        processed = preprocess_for_ocr(full_frame)
        results = reader.readtext(processed, detail=1)

        # Filter noise
        valid_text_list = [d[1] for d in results if d[2] > 0.35 and len(d[1]) > 1]

        if valid_text_list:
            full_text = " ".join(valid_text_list)
            similarity = SequenceMatcher(None, last_spoken_text, full_text).ratio()

            if similarity <= 0.7:
                print(f" EasyOCR Found: {full_text}")
                last_spoken_text = full_text

                with open("ocr_output_log.txt", "a", encoding="utf-8") as log_file:
                    log_file.write(
                        f"\nTime: {time.strftime('%Y-%m-%d %H:%M:%S')} | {full_text}\n"
                    )

                speak_non_blocking(f"Reading: {full_text}")
    except Exception as exc:
        print(f"OCR Error: {exc}")
    finally:
        ocr_lock.release()


def open_camera(camera_index: int) -> cv2.VideoCapture:
    """Open the configured camera, falling back to index 0 if unavailable."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened() and camera_index != 0:
        print(f" Camera {camera_index} unavailable, falling back to camera 0...")
        cap.release()
        cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    return cap


def draw_annotations(
    frame: np.ndarray, annotations: list[tuple[int, int, int, int, str, tuple[int, int, int]]]
) -> None:
    """Draw bounding boxes and labels onto the preview frame."""
    for x1, y1, x2, y2, text, color in annotations:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            text,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )


def parse_args() -> argparse.Namespace:
    """Parse optional runtime overrides."""
    parser = argparse.ArgumentParser(
        description="Smart Glass for Visually Impaired assistive vision pipeline."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=1,
        help="Camera device index (default: 1, falls back to 0 if unavailable).",
    )
    parser.add_argument(
        "--scan-interval",
        type=float,
        default=SCAN_INTERVAL,
        help=f"Seconds between environment scans (default: {SCAN_INTERVAL}).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening the OpenCV preview window.",
    )
    return parser.parse_args()


def main() -> None:
    """Initialize models, start TTS worker, and run the real-time vision loop."""
    global last_spoken_objects
    args = parse_args()

    threading.Thread(target=speech_worker, daemon=True).start()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f" Running on {device.upper()}")

    # --- LOAD YOLO11 ---
    print(" Loading YOLO11s...")
    try:
        yolo_model = YOLO("yolo11s.pt")
        yolo_model.to(device)
        yolo_classes = yolo_model.names
        print(" YOLO11 Loaded")
    except Exception as exc:
        print(f" Error loading YOLO11: {exc}")
        speech_queue.put(None)
        return

    # --- LOAD EASYOCR ---
    print(" Loading EasyOCR...")
    reader = None
    try:
        reader = easyocr.Reader(["en"], gpu=(device == "cuda"))
        print(" EasyOCR Loaded")
    except Exception as exc:
        print(f" Error loading EasyOCR: {exc}")

    # --- LOAD KNOWN FACES ---
    known_face_encodings, known_face_names = load_known_faces(IMAGE_FOLDER)

    # --- MAIN LOOP ---
    cap = open_camera(args.camera)
    if not cap.isOpened():
        print(" CRITICAL ERROR: Unable to open camera.")
        speech_queue.put(None)
        return

    last_scan_time = 0.0
    last_annotations: list[tuple[int, int, int, int, str, tuple[int, int, int]]] = []
    print(f"\n System Ready. Scanning every {args.scan_interval}s... Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            display_frame = frame.copy()
            current_time = time.time()

            # --- SCAN LOGIC (Every SCAN_INTERVAL secs) ---
            if current_time - last_scan_time >= args.scan_interval:
                last_scan_time = current_time
                print("\n Scanning Environment...")
                results = yolo_model(frame, verbose=False, device=device, conf=0.3)

                found_known_person = False
                found_unknown_person = False
                detected_objects: list[str] = []
                new_annotations: list[
                    tuple[int, int, int, int, str, tuple[int, int, int]]
                ] = []

                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cls = int(box.cls[0])
                        label = yolo_classes[cls]
                        conf = float(box.conf[0])

                        # 1. PERSON LOGIC
                        if label == "person" and conf > PERSON_CONFIDENCE:
                            person_crop = frame[y1:y2, x1:x2]
                            person_name = "Unknown"

                            if person_crop.size > 0 and known_face_encodings:
                                rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
                                face_encs = face_recognition.face_encodings(rgb_crop)
                                if face_encs:
                                    matches = face_recognition.compare_faces(
                                        known_face_encodings,
                                        face_encs[0],
                                        tolerance=FACE_CONFIDENCE,
                                    )
                                    dists = face_recognition.face_distance(
                                        known_face_encodings, face_encs[0]
                                    )
                                    if len(dists) > 0:
                                        best = int(np.argmin(dists))
                                        if matches[best]:
                                            person_name = known_face_names[best]
                                            print(f" Known: {person_name}")
                                            speak_non_blocking(f"I see {person_name}")
                                            found_known_person = True

                            if person_name == "Unknown" and conf >= UNKNOWN_THRESHOLD:
                                found_unknown_person = True

                            box_color = (
                                (0, 255, 0)
                                if person_name != "Unknown"
                                else (0, 165, 255)
                            )
                            new_annotations.append(
                                (x1, y1, x2, y2, f"{person_name} {conf:.2f}", box_color)
                            )
                            continue

                        # 2. BOOK / TEXT OCR LOGIC
                        if (
                            label in OCR_TRIGGER_LABELS
                            and conf > OBJECT_CONFIDENCE
                            and reader is not None
                        ):
                            book_crop = frame[y1:y2, x1:x2].copy()
                            if book_crop.size > 0:
                                threading.Thread(
                                    target=process_text_easyocr,
                                    args=(book_crop, reader),
                                    daemon=True,
                                ).start()

                        # 3. GENERAL OBJECT LOGIC
                        if conf > OBJECT_CONFIDENCE:
                            detected_objects.append(label)
                            new_annotations.append(
                                (x1, y1, x2, y2, f"{label} {conf:.2f}", (255, 165, 0))
                            )

                if found_unknown_person and not found_known_person:
                    print(" Unknown person detected.")
                    speak_non_blocking("I see an unknown person")

                if detected_objects:
                    unique_objects = list(dict.fromkeys(detected_objects))
                    objects_text = ", ".join(unique_objects)
                    if objects_text != last_spoken_objects:
                        print(f" Objects: {objects_text}")
                        last_spoken_objects = objects_text
                        speak_non_blocking(f"I see {objects_text}")
                else:
                    last_spoken_objects = ""

                last_annotations = new_annotations

            if not args.no_display:
                draw_annotations(display_frame, last_annotations)
                cv2.imshow("Smart Glass for Visually Impaired", display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\n Interrupted by user.")
    except Exception as exc:
        print(f"CRITICAL ERROR: {exc}")
    finally:
        speech_queue.put(None)
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if device == "cuda":
            torch.cuda.empty_cache()
        print(" System shutdown.")


if __name__ == "__main__":
    main()
