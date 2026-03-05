import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pandas as pd
import os
import time

# 1. Configuration
GESTURE_NAME = "random"  # Change to palm, point, etc.
MODEL_PATH = 'models/hand_landmarker.task'
DATA_PATH = f"data/raw/{GESTURE_NAME}.csv"
os.makedirs("data/raw", exist_ok=True)

# 2. Setup MediaPipe Task
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
data = []

print(f"--- RECORDING GESTURE: {GESTURE_NAME} ---")
print("Press 's' to save landmarks, 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    # Convert BGR to RGB and create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Run Detection (using current timestamp for Video mode)
    timestamp = int(time.time() * 1000)
    result = detector.detect_for_video(mp_image, timestamp)

    # If hands are detected, draw them and allow saving
    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            # Draw logic (Simplified for data collection)
            for lm in hand_landmarks:
                ih, iw, _ = frame.shape
                x, y = int(lm.x * iw), int(lm.y * ih)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

            if cv2.waitKey(1) & 0xFF == ord('s'):
                landmarks = []
                for lm in hand_landmarks:
                    landmarks.extend([lm.x, lm.y, lm.z])
                data.append(landmarks)
                print(f"Captured samples: {len(data)}")

    cv2.imshow("MediaPipe Tasks - Data Collection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# 3. Save to CSV
if data:
    columns = [f"{axis}{i}" for i in range(21) for axis in ['x', 'y', 'z']]
    pd.DataFrame(data, columns=columns).to_csv(DATA_PATH, index=False)
    print(f"Saved {len(data)} samples to {DATA_PATH}")

cap.release()
cv2.destroyAllWindows()