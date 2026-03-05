import cv2
import torch
import numpy as np
import pickle
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- 1. Load your trained "Brain" ---
# Make sure your class definition matches the one in train_model.py exactly
class GestureNet(torch.nn.Module):
    def __init__(self, input_size, num_classes):
        super(GestureNet, self).__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_size, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, num_classes)
        )
    def forward(self, x): return self.network(x)

# Load the encoder and model
with open("models/label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

model = GestureNet(input_size=63, num_classes=len(encoder.classes_))
model.load_state_dict(torch.load("models/gesture_model.pth", weights_only=True))
model.eval()

# --- 2. Setup MediaPipe Tasks API ---
MODEL_PATH = 'models/hand_landmarker.task'
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

# Mapping gestures to Robotic Commands
COMMAND_MAP = {
    "fist": "STOP / GRAB",
    "palm": "IDLE / RELEASE",
    "point": "MOVE FORWARD"
}

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    timestamp = int(time.time() * 1000)
    result = detector.detect_for_video(mp_image, timestamp)

    if result.hand_landmarks:
        for landmarks in result.hand_landmarks:
            # 1. Preprocess: Extract and Normalize
            raw_coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            wrist = raw_coords[0]
            normalized = (raw_coords - wrist).flatten().astype(np.float32)
            
            # 2. Inference: Predict Gesture
            input_tensor = torch.tensor(normalized).unsqueeze(0)
            with torch.no_grad():
                output = model(input_tensor)
                prediction = torch.argmax(output, dim=1).item()
            
            gesture_name = str(encoder.inverse_transform([prediction])[0]).split("\\")[1]  # Clean up class name
            robot_cmd = COMMAND_MAP.get(gesture_name, "UNKNOWN")

            # 3. Visuals
            cv2.putText(frame, f"GESTURE: {gesture_name}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"ROBOT: {robot_cmd}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Flo Labs R&D - Gesture Controller", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()