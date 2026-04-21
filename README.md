# 🚁 UAV Obstacle Detection — RootedAI

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)](https://github.com/ultralytics/ultralytics)
[![VisDrone Dataset](https://img.shields.io/badge/Dataset-VisDrone-green.svg)](http://aiskyeye.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A high-performance computer vision system designed for Unmanned Aerial Vehicles (UAVs) to detect and classify obstacles in complex urban environments. Built using the **VisDrone** dataset and **YOLOv8**, this project implements state-of-the-art techniques for small object detection and real-time tracking.

---

## 🌟 Key Features

*   **Deep Small Object Detection**: Optimized for aerial views where objects (pedestrians, cars) are often smaller than 20x20 pixels.
*   **SAHI (Sliced Aided Hyper Inference)**: Implements overlapping tiling to ensure tiny objects are detected even at high altitudes.
*   **Focal Loss Optimization**: Handles extreme class imbalance (e.g., thousands of pedestrians vs. few buses).
*   **Real-time Tracking**: Integrated with **ByteTrack** for consistent object ID persistence across frames.
*   **Edge Optimized**: Export pathways for **Apple Silicon (CoreML)** and **NVIDIA Jetson (TensorRT)**.

---

## 🗺️ Project Roadmap

This project is structured as a **10-day intensive sprint**:

1.  **Day 1-2**: Environment Setup & Dataset EDA.
2.  **Day 3-4**: Baseline Training & Augmentation Pipeline.
3.  **Day 5-6**: Class Imbalance Tuning & High-Resolution Scaling.
4.  **Day 7-8**: Sliced Inference (SAHI) & Failure Mode Analysis.
5.  **Day 9-10**: Optimization, Export, and Professional Model Card.

> [!TIP]
> See the full roadmap details in [docs/UAV_ML_Project_10Day_Plan.md](docs/UAV_ML_Project_10Day_Plan.md).

---

## 🛠️ Installation (macOS Native)

Designed for Apple Silicon (M1/M2/M3) using Metal Performance Shaders (MPS).

```bash
# 1. Create a virtual environment
conda create -n uav python=3.10
conda activate uav

# 2. Install Ultralytics and dependencies
pip install ultralytics sahi albumentations wandb roboflow

# 3. Verify Metal GPU acceleration
python -c "import torch; print(f'MPS Available: {torch.backends.mps.is_available()}')"
```

---

## 🚀 Quick Usage

### Training
```bash
# Start 1280px high-resolution training
yolo detect train data=config/data/visdrone.yaml model=yolov8m.pt imgsz=1280 epochs=50 device=mps
```

### Sliced Inference (SAHI)
```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained(
    model_type='yolov8',
    model_path='models/trained/final_production/best.pt',
    device='mps'
)

result = get_sliced_prediction(
    "demo_image.jpg",
    model,
    slice_height=640,
    slice_width=640,
    overlap_height_ratio=0.2,
    overlap_width_ratio=0.2
)
```

---

## 📁 Repository Structure

We follow a professional ML-Ops structure for scalability:

*   `config/`: Data and hyperparameter YAMLs.
*   `datasets/`: Raw and processed VisDrone data (Git ignored).
*   `docs/`: Analysis, roadmap, and project structure documentation.
*   `models/`: Pretrained and fine-tuned weight storage.
*   `scripts/`: Core logic for training, evaluation, and tracking.

> [!NOTE]
> For a full directory map, see [docs/Project_Detailed_Structure.md](docs/Project_Detailed_Structure.md).

---

## 📊 Evaluation & Metrics

The system targets a ~50% mAP@0.5 on the VisDrone-DET-val set using a combination of high-resolution training and SAHI inference. Detailed failure analysis and confusion matrices are logged to **Weights & Biases**.

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

**Prepared by [RootedAI]**  
*Building robust intelligence for the next generation of robotics.*
