# Real‑Time Hand Gesture Recognition Engine for Human‑Robot Interaction (HRI)

A lightweight, offline‑capable gesture recognition engine designed for humanoid robotics internships and research.  
It enables robots to infer human intent using a standard webcam and a four‑class hand‑pose vocabulary – no markers, gloves or external sensors required.

---

## Features

- **Low‑latency inference:** <15 ms per frame on a CPU.
- **Offline operation:** No cloud or internet dependency, ideal for embedded systems.
- **Translation‑invariant input:** Normalizes 21 hand landmarks relative to the wrist.
- **Three intuitive commands:** 
  - **Fist** → Stop/Grab  
  - **Palm** → Idle/Release  
  - **Point** → Move forward

- **Simple Python stack:** PyTorch, MediaPipe Tasks API, OpenCV and Pandas.
- **Ready for ROS2 integration:** Gesture outputs can be mapped to robotics nodes.

---

## Installation

```bash
git clone https://github.com/Mayenmein/Gesture-Robot-Control
cd Gesture-Robot-Control
python -m venv venv          # optional but recommended
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Dependencies include:

- Python 3.8+
- `torch` / `torchvision`
- `mediapipe` (Tasks API v0.10.x)
- `opencv-python`
- `pandas`, `numpy`, `scikit-learn`

---

## Data Collection

Capture your own gesture dataset using the provided script:

```bash
python src/collect_data.py
```

- Set `GESTURE_NAME` in the script to `fist`, `palm`, `point` or `random`.
- Hit **s** to save each detection; **q** to quit.
- Each recording stores 21 `(x, y, z)` landmarks in `data/raw/<gesture>.csv`.
  
~600 samples across the three categories were collected for training.

---

## Model Architecture

A simple feed‑forward neural network (MLP) implemented with PyTorch:

- **Input size:** 63 features (21 points × 3 coords), normalized to the wrist.
- **Hidden layers:** 128 → 64 units with ReLU and dropout.
- **Output:** Softmax over 3 gesture classes.

Translation invariance is achieved by subtracting the wrist coordinates from all landmarks before feeding the network.

Training scripts (`src/train_model.py`) handle dataset encoding, loss/accuracy logging, and model serialization.

---

## How to Run

### Training

```bash
python src/train_model.py
```

Model and label encoder are saved to `models/gesture_model.pth` and
`models/label_encoder.pkl`.

### Inference

```bash
python src/main_inference.py
```

- Uses webcam input.
- Visualizes predicted gesture and mapped robot command.
- The model runs entirely on CPU for real‑time performance.

---

## Future Scope

- **ROS2 Integration:** Publish recognized gestures to ROS2 topics for physical humanoid control.
- **Additional classes:** Expand vocabulary beyond the initial four commands.
- **Edge deployment:** Convert to TorchScript/ONNX for microcontroller inference.

---

Feel free to fork, experiment, or extend the system for your humanoid robotics projects!
