# UAV Obstacle Detection Project — Professional File Structure

This document outlines the complete, production-grade file structure for the **RootedAI UAV Obstacle Detection Project**. This structure is designed for scalability, reproducibility, and professional handover.

```text
rootedai-uav-project/
├── .github/                        # GitHub Actions for CI/CD (automation)
│   └── workflows/
│       └── validate_data.yml       # Auto-check dataset integrity on push
│
├── config/                         # Configuration and Hyperparameters
│   ├── data/
│   │   └── visdrone.yaml           # YOLOv8 data config (paths, classes)
│   ├── hyps/
│   │   ├── augmentation.yaml       # Specific augmentation hyperparams
│   │   ├── baseline.yaml           # Baseline training settings
│   │   └── high_res.yaml           # Settings for 1280px training
│   └── tracking/
│       └── bytetrack.yaml          # Tracker configuration (ByteTrack/BoT-SORT)
│
├── datasets/                       # ALL DATA LIVES HERE (Ignored by Git)
│   ├── raw/                        # Original downloads
│   │   └── VisDrone2019-DET-train/
│   ├── processed/                  # Formatted for YOLOv8
│   │   └── visdrone/
│   │       ├── images/
│   │       │   ├── train/          # ~6,471 images
│   │       │   ├── val/            # 548 images
│   │       │   └── test/           # Held-out test set
│   │       └── labels/
│   │           ├── train/          # .txt files in YOLO format
│   │           ├── val/
│   │           └── test/
│   └── slices/                     # SAHI generated tiles (Day 7)
│       ├── train_640_overlapping/
│       └── val_640_overlapping/
│
├── docs/                           # Project Knowledge Base
│   ├── architecture/               # Diagram files (Mermaid/Excalidraw)
│   ├── research/                   # PDF papers (VisDrone, YOLOv8, SAHI)
│   ├── model_cards/
│   │   └── v1_baseline_card.md     # Narrative documentation of first model
│   └── case_study/
│       └── final_case_study.md     # Professional RootedAI project summary
│
├── models/                         # Model Weight Storage
│   ├── pretrained/                 # Official Ultralytics weights
│   │   ├── yolov8n.pt
│   │   └── yolov8m.pt
│   └── trained/                    # Your trained weights
│       ├── baseline/
│       │   └── best.pt
│       ├── high_res_v1/
│       │   └── best.pt
│       └── final_production/
│           └── best.pt
│
├── notebooks/                      # Development & Exploration
│   ├── 01_eda_distribution.ipynb   # Class & size distribution analysis
│   ├── 02_augmentation_tests.ipynb # Visualizing Albumentations output
│   └── 03_sahi_demo.ipynb          # Testing sliced inference logic
│
├── outputs/                        # Non-model artifacts
│   ├── evaluations/                # Validation results
│   │   ├── confusion_matrices/
│   │   ├── pr_curves/
│   │   └── failure_analysis/       # Cropped images of model errors
│   ├── exports/                    # Production formats
│   │   ├── onnx/                   # Generic cross-platform
│   │   ├── tensorrt/               # NVIDIA Edge optimization
│   │   └── coreml/                 # Apple Silicon optimization
│   └── visualizations/             # High-quality renders for clients
│       ├── demo_video_output.mp4
│       └── inference_samples.jpg
│
├── scripts/                        # Core Logic (The engine room)
│   ├── data_prep/
│   │   ├── download_visdrone.py    # Roboflow/API automation
│   │   └── create_slices.py        # SAHI slicing automation
│   ├── modeling/
│   │   ├── train.py                # Main entry point for training
│   │   ├── validate.py             # Rigorous mAP evaluation
│   │   └── export.py               # Weight conversion logic
│   ├── inference/
│   │   ├── detect.py               # Standard image/video detection
│   │   ├── track.py                # Real-time multi-object tracking
│   │   └── stream_sahi.py          # Sliced inference on live streams
│   └── utils/
│       ├── logger.py               # W&B / local logging setup
│       └── visualization_utils.py  # Custom plotting for bounding boxes
│
├── tests/                          # Automated Testing
│   ├── test_data_loading.py        # Ensure labels aren't corrupted
│   └── test_model_inference.py     # Unit test for weight loading/output
│
├── .gitignore                      # Exclude datasets/ and runs/ from Git
├── environment.yml                 # Conda environment definition
├── requirements.txt                # Pip dependencies
├── LICENSE                         # Project licensing (Proprietary/MIT)
├── README.md                       # The main technical entry point
├── UAV_ML_Project_10Day_Plan.md    # The sprint roadmap
└── setup.py                        # Make project installable as a package
```

---

### Key Directory Explanations

#### 1. `datasets/processed/`
This is critical. You never modify the `raw/` data. All formatting (VisDrone to YOLO), normalization, and splitting happens in the `processed/` folder. This ensures if you make a mistake in preprocessing, you can always revert to the source.

#### 2. `scripts/modeling/`
This contains modularized Python files rather than one giant script. This allows you to run training in the background (using `nohup` or `screen`) and perform validation separately.

#### 3. `outputs/exports/`
A professional project never delivers just the `.pt` file. This folder contains the **CoreML** versions for your Mac and **TensorRT** versions for the drone's onboard NVIDIA Jetson.

#### 4. `config/data/visdrone.yaml`
This file is the "Source of Truth" for your classes.
Example content:
```yaml
path: ../datasets/visdrone
train: images/train
val: images/val
names:
  0: pedestrian
  1: people
  2: bicycle
  ...
```

#### 5. `docs/model_cards/`
Instead of just saying "it's 50% accurate," these cards document **Intended Use**, **Factors** (light, weather), and **Ethical Considerations**, which elevate the professionalism of RootedAI.
