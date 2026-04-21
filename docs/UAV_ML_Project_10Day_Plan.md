# UAV Obstacle Detection — Complete 10-Day Project Documentation
### A Beginner-Friendly Technical Guide to Building a Real ML System
**Project:** VisDrone Obstacle Detection using YOLOv8  
**Goal:** Take a raw aerial dataset → trained, optimized, documented ML model  
**Audience:** Beginners with basic Python knowledge  
**Outcome:** A professional model card and case study for RootedAI

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [What You Will Build](#what-you-will-build)
3. [Technical Architecture](#technical-architecture)
4. [Day-by-Day Plan](#day-by-day-plan)
   - [Day 1 — Environment Setup](#day-1--environment-setup)
   - [Day 2 — Dataset Download and Exploration](#day-2--dataset-download-and-exploration)
   - [Day 3 — Baseline Training Run](#day-3--baseline-training-run)
   - [Day 4 — Augmentation Pipeline](#day-4--augmentation-pipeline)
   - [Day 5 — Class Imbalance and Focal Loss](#day-5--class-imbalance-and-focal-loss)
   - [Day 6 — High Resolution Training](#day-6--high-resolution-training)
   - [Day 7 — SAHI Sliced Inference](#day-7--sahi-sliced-inference)
   - [Day 8 — Evaluation and Failure Analysis](#day-8--evaluation-and-failure-analysis)
   - [Day 9 — Model Export and Optimization](#day-9--model-export-and-optimization)
   - [Day 10 — Model Card and Case Study](#day-10--model-card-and-case-study)
5. [Glossary of Terms](#glossary-of-terms)
6. [Expected Results Summary](#expected-results-summary)

---

## Project Overview

This project simulates a real client engagement for RootedAI. The scenario is: a UAV (Unmanned Aerial Vehicle) manufacturer needs a computer vision model that can detect and classify objects — pedestrians, cars, buses, trucks, bicycles — from an aerial camera mounted on their drone. They do not have an internal ML team. You are building that system for them.

By the end of 10 days, you will have gone through every major stage of a professional ML pipeline: data acquisition, exploration, augmentation, model training, iterative improvement, optimization, evaluation, and documentation. Each stage teaches you something you will use on every future project.

### Why VisDrone?

VisDrone is a publicly available dataset collected by drone cameras at various altitudes and locations. It contains over 6,000 training images, each densely annotated with bounding boxes for 10 object categories. It is used in academic research and real-world robotics projects, which means your results are directly comparable to published benchmarks. It is hard enough to challenge you — tiny objects, severe class imbalance, variable lighting — but tractable within a 10-day sprint.

### Why YOLOv8?

YOLO stands for "You Only Look Once." It is a family of real-time object detection models that have become the industry standard for robotics and embedded systems. YOLOv8, developed by Ultralytics, is the current production-grade version. It is fast, well-documented, supports edge deployment, and integrates natively with all the tools in this pipeline. When a UAV client asks "what model are you using," YOLOv8 is a credible, respected answer.

---

## What You Will Build

```
INPUT                          PIPELINE                        OUTPUT
─────────────────────────────────────────────────────────────────────
UAV aerial image    →   [Preprocessing + Augmentation]   →   Detected objects
(raw .jpg frame)    →   [YOLOv8 fine-tuned model]        →   with bounding boxes
                    →   [SAHI sliced inference]           →   and class labels
                    →   [TensorRT optimized export]       →   at <50ms latency
```

The final deliverable is:
- A trained `.pt` model file (PyTorch weights)
- An `.onnx` export for hardware-portable deployment
- A W&B experiment dashboard showing all training runs
- A model card document suitable for a client handoff

---

## Technical Architecture

Before diving into the days, it helps to understand how all the components connect.

```
┌─────────────────────────────────────────────────────────────────┐
│                        TRAINING PIPELINE                        │
│                                                                 │
│  VisDrone Dataset                                               │
│       │                                                         │
│       ▼                                                         │
│  Data Preprocessing  ──►  Albumentations Augmentation           │
│       │                         │                               │
│       └──────────┬──────────────┘                               │
│                  ▼                                               │
│           YOLOv8 Model                                          │
│        (pretrained on COCO)                                     │
│                  │                                               │
│         Fine-tuning Loop  ◄──── W&B Experiment Tracker          │
│                  │                                               │
│           Trained Weights (.pt)                                 │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       INFERENCE PIPELINE                        │
│                                                                 │
│  New UAV Frame                                                  │
│       │                                                         │
│       ▼                                                         │
│  SAHI Slicer  →  [tile 1][tile 2][tile 3]...[tile N]           │
│                        │                                        │
│               YOLOv8 Inference (per tile)                       │
│                        │                                        │
│              NMS Merge (combine tile results)                   │
│                        │                                        │
│              Final Predictions with Bounding Boxes             │
└─────────────────────────────────────────────────────────────────┘
```

### Tools and Their Roles

| Tool | What it does | Why you need it |
|---|---|---|
| Ultralytics YOLOv8 | The detection model framework | Core training and inference engine |
| Weights & Biases (W&B) | Experiment tracking and logging | Visualise training, compare runs, build reports |
| Roboflow | Dataset management and download | Simplest way to get VisDrone in YOLO format |
| Albumentations | Image augmentation library | Apply transformations during training |
| SAHI | Sliced inference library | Detect tiny objects by tiling the image |
| ONNX | Model export format | Hardware-portable model for deployment |
| Google Colab | Cloud GPU environment | Free GPU if your machine has none |

---

## Day-by-Day Plan

---

## Day 1 — Environment Setup

**Goal:** Have a fully working Python environment with all tools installed and verified.  
**Time estimate:** 2–3 hours  
**Key concepts:** Python environments, package managers, GPU access

---

### 1.1 Understanding Why Environments Matter

A Python environment is an isolated workspace where your project's libraries live without conflicting with other projects on your machine. Think of it like a separate room for each project — what happens in one room does not affect the others.

We use **Anaconda** to manage environments because it handles both Python versions and package dependencies cleanly.

### 1.2 Installation Sequence

The order of installation matters. Follow this sequence exactly:

**Step 1 — Install Anaconda**  
Download from anaconda.com/download. Choose the Python 3.10 version for your operating system. During installation, allow it to add Anaconda to your PATH variable when prompted.

**Step 2 — Create a dedicated environment**  
Open your terminal (Mac/Linux) or Anaconda Prompt (Windows) and create a new environment specifically for this project. Name it `uav`. Specify Python 3.10 explicitly because some libraries have compatibility issues with newer Python versions.

**Step 3 — Activate the environment**  
Every time you open a new terminal session and want to work on this project, you must activate this environment. Your terminal prompt will change to show `(uav)` at the start when it is active.

**Step 4 — Install the core libraries**  
Install in this specific order to avoid dependency conflicts:
1. `ultralytics` — this installs YOLOv8 and its dependencies (PyTorch, OpenCV, etc.)
2. `wandb` — Weights & Biases experiment tracker
3. `roboflow` — dataset management
4. `albumentations` — image augmentations
5. `sahi` — sliced inference

**Step 5 — Verify GPU access**  
After installation, open Python and check whether PyTorch can see your GPU. If `torch.cuda.is_available()` returns `True`, you have GPU access. If it returns `False` on a machine with a GPU, you may need to install CUDA drivers separately. If you have no GPU, use Google Colab (see Section 1.3).

### 1.3 Setting Up Google Colab (If No Local GPU)

Google Colab provides free cloud GPU access. Navigate to colab.research.google.com and create a new notebook. Before running anything:

1. Go to **Runtime → Change runtime type → GPU**
2. Select **T4 GPU** (free tier)
3. Run `!nvidia-smi` in the first cell to confirm the GPU is available
4. Install all libraries in the first cell using pip with the `!` prefix

Mount your Google Drive so that trained models are saved persistently and not lost when the Colab session ends.

### 1.4 Account Setup

Create accounts on these platforms before Day 2:

- **wandb.ai** — free account, this is where all your experiment results live
- **roboflow.com** — free account, this is how you download the dataset
- **colab.research.google.com** — sign in with a Google account

### 1.5 Project Folder Structure

Create this folder structure on your machine or in your Google Drive:

```
rootedai-uav/
├── datasets/
│   └── visdrone/
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       └── labels/
│           ├── train/
│           └── val/
├── runs/
│   ├── baseline/
│   └── improved/
├── outputs/
│   ├── evaluations/
│   └── exports/
├── scripts/
└── visdrone.yaml
```

This structure mirrors what professional ML teams use. Every file has a logical home, making your project reproducible by anyone who receives it.

---

## Day 2 — Dataset Download and Exploration

**Goal:** Understand exactly what data you have before touching any model.  
**Time estimate:** 3–4 hours  
**Key concepts:** Bounding boxes, class distribution, data imbalance, exploratory data analysis

---

### 2.1 What is VisDrone?

VisDrone is a dataset created by the AISKYEYE team at Tianjin University. It was collected using drone cameras across 14 different cities in China, covering urban, suburban, and rural environments. The training set contains 6,471 images. The validation set contains 548 images.

Each image comes with a corresponding annotation file. The annotation file contains one line per object in the image. Each line encodes the object's class and its bounding box location.

### 2.2 The YOLO Label Format

Understanding the label format is essential. Each annotation line contains five numbers:

```
class_id  x_center  y_center  width  height
```

All values except `class_id` are normalised between 0 and 1 relative to the image dimensions. So if a car's bounding box starts at pixel 200 in a 1000px wide image, the x value stored is 0.2, not 200. This normalisation makes the format hardware-independent.

**The 10 classes in VisDrone:**

| ID | Class Name | Description |
|---|---|---|
| 0 | pedestrian | Single standing or walking person |
| 1 | people | Group of people together |
| 2 | bicycle | Bicycle with or without rider |
| 3 | car | Passenger car |
| 4 | van | Van or minibus |
| 5 | truck | Large goods vehicle |
| 6 | tricycle | Motorised three-wheeler |
| 7 | awning-tricycle | Covered three-wheeler |
| 8 | bus | Full-size bus |
| 9 | motor | Motorcycle or scooter |

### 2.3 Downloading via Roboflow

Log into Roboflow, search for VisDrone, and download in **YOLOv8 format**. Roboflow handles the format conversion for you. After download, the dataset will be structured exactly as shown in the folder diagram above, with matching image and label files.

### 2.4 Exploratory Data Analysis — What to Look For

Exploration before training is a professional discipline. You are looking to understand the data's characteristics so you can make informed modelling decisions later.

**Analysis 1 — Class distribution count**  
Count how many instances of each class exist in the training set. You will find something like this:

```
pedestrian       : ~40,000 instances
car              : ~25,000 instances
motor            : ~15,000 instances
people           : ~12,000 instances
bicycle          :  ~8,000 instances
van              :  ~5,000 instances
truck            :  ~3,000 instances
tricycle         :  ~2,500 instances
awning-tricycle  :  ~1,500 instances
bus              :    ~800 instances
```

This extreme imbalance — 50x more pedestrians than buses — is your first major technical challenge. A naive model will learn to detect pedestrians extremely well and largely ignore buses. You will address this directly on Day 5.

**Analysis 2 — Object size distribution**  
In aerial imagery, objects are tiny. Calculate the average bounding box size in pixels. You will find that many objects are under 20x20 pixels. Some are under 10x10. This is the second major challenge: standard object detection models are not designed for objects this small. You will address this on Days 6 and 7.

**Analysis 3 — Visual inspection**  
Open 20–30 images manually in any image viewer. Observe:
- How do objects look from altitude? Cars look like rectangles, not cars.
- Are there lighting variations between images?
- Are there images with hundreds of tiny objects packed tightly?
- Can you spot objects you would struggle to classify even as a human?

This visual intuition will make every subsequent technical decision more grounded.

**Analysis 4 — Images per scene type**  
VisDrone spans urban streets, highways, markets, and parking lots. Note whether your training set covers all these scenes or concentrates on some. Gaps in scene diversity will cause accuracy drops in deployment.

### 2.5 Creating the Configuration File

Create `visdrone.yaml` in your project root. This file tells YOLOv8 where your data lives and what the class names are. Every training run will reference this file. It contains the path to your dataset, the number of classes (10), and the list of class names in order of their ID.

---

## Day 3 — Baseline Training Run

**Goal:** Train a first model with zero optimisations to establish a baseline accuracy.  
**Time estimate:** 4–6 hours (most of it is waiting for training)  
**Key concepts:** Transfer learning, training loop, loss curves, mAP, W&B dashboard

---

### 3.1 What is Transfer Learning?

Training a neural network from scratch requires millions of images and weeks of compute time. Transfer learning is the practice of starting from a model that has already been trained on a large general dataset, then fine-tuning it on your specific data.

YOLOv8 is pretrained on **COCO** — a dataset of 330,000 images covering 80 everyday object categories. Although COCO does not contain aerial imagery, the low-level features the model learned (edges, textures, shapes) are universally useful. Fine-tuning on VisDrone takes these features and teaches the model the specific appearance of objects from above.

This is why fine-tuning takes hours rather than weeks.

### 3.2 Model Size Selection — Start Small

YOLOv8 comes in five sizes: nano (n), small (s), medium (m), large (l), and extra-large (x). For the baseline, use **nano** deliberately. It is the fastest to train, fits on any GPU, and will give you a clear low-accuracy starting point to improve upon.

```
Model Size  Parameters  Speed (Jetson)  mAP (COCO)
──────────────────────────────────────────────────
yolov8n     3.2M        ~120fps        37.3%
yolov8m     25.9M       ~45fps         50.2%
yolov8x     68.2M       ~15fps         53.9%
```

The baseline run uses `yolov8n.pt` at 640px input resolution for 30 epochs.

### 3.3 Understanding the Training Loop

When you call `model.train()`, the following process repeats for each epoch:

```
For each epoch:
  ├── Forward pass: feed a batch of images through the model
  ├── Loss calculation: compare predictions to ground truth labels
  ├── Backward pass: calculate how much each weight contributed to the error
  └── Weight update: adjust weights to reduce the error

After all epochs:
  └── Save best weights (the epoch with lowest validation loss)
```

**Loss** is a number that measures how wrong the model is. YOLOv8 tracks three types:

- **Box loss** — how accurately the bounding box positions are predicted
- **Class loss** — how accurately the object type is classified
- **Object loss** (also called DFL loss) — how confidently the model assigns objectness scores

All three should decrease steadily during training. If any of them plateaus or increases, training has a problem.

### 3.4 Connecting W&B

Before starting training, log into W&B in your terminal with `wandb login`. After entering your API key (found on your W&B account settings page), every subsequent `model.train()` call will automatically stream metrics to your W&B dashboard in real time.

Name each run descriptively. The baseline run should be named something like `baseline-yolov8n-640px-30ep`. You will have many runs by the end and the name is how you tell them apart.

### 3.5 What to Watch During Training

Open your W&B dashboard on a second screen while training runs. Watch:

- **Box loss** should decrease smoothly. Jagged loss means the learning rate is too high.
- **mAP@0.5** should increase gradually and plateau near the end.
- **Precision and Recall** often trade off. High precision + low recall = cautious model. Low precision + high recall = trigger-happy model.

The baseline run will likely converge around **18–22% mAP@0.5**. This number will feel low. That is the point. You now have a documented starting point.

Record this number. It is the foundation of your case study.

---

## Day 4 — Augmentation Pipeline

**Goal:** Apply image augmentations to make the model more robust to real-world variation.  
**Time estimate:** 3–4 hours  
**Key concepts:** Data augmentation, Albumentations, overfitting, generalisation

---

### 4.1 Why Augmentation Matters

A model that only sees clean, well-lit, right-side-up aerial images will fail the moment it encounters a foggy morning, a banking drone, or motion blur from high speed. Augmentation artificially creates these variations during training so the model learns to handle them.

Augmentation does not create new information — it creates new perspectives on existing information.

### 4.2 The Augmentations You Will Apply

**Rotation (0°–360°)**  
Ground-based cameras mostly see the world upright. UAV cameras rotate freely. A car looks identical from above whether you are flying north or east — but without rotation augmentation, the model has only seen it from one orientation. Apply full 360-degree rotation to teach orientation invariance.

**Scale variation (zoom out 0.5x)**  
Objects at 30m altitude look larger than the same object at 120m altitude. Scale augmentation randomly zooms images in and out during training, simulating different flight altitudes. This single augmentation has a major impact on altitude generalisation.

**Horizontal flip**  
A simple 50% probability horizontal flip doubles the effective dataset size with no information loss. A pedestrian walking left is the same as a pedestrian walking right, mirror-flipped.

**Motion blur (kernel 3–7px)**  
Fast UAV movement blurs the camera feed. Apply random motion blur with a kernel size between 3 and 7 pixels, in a random direction. This is one of the most important augmentations for real-world UAV deployment.

**Brightness and contrast variation**  
Cloud shadows, sunrise, and sunset all change image brightness dramatically mid-flight. Randomly vary brightness by ±20% and contrast by ±15%.

**Mosaic augmentation**  
This is YOLOv8's built-in augmentation strategy. It combines 4 training images into a single composite image, with each occupying one quadrant. The effect is that the model sees more objects per training step, which significantly helps with class imbalance by increasing the relative appearance of rare classes. Keep this enabled (it is on by default in YOLOv8).

### 4.3 What Augmentation Does NOT Do

Augmentation does not replace real data. If your dataset has zero images of a particular object type, augmentation cannot invent it. Augmentation enhances and diversifies what already exists. It also does not fix fundamental quality problems — blurry, mislabelled, or low-resolution source images remain problematic regardless of augmentation.

### 4.4 Expected Outcome

After adding augmentation, retrain for 30 epochs and log as a new W&B run named `augmented-yolov8n-640px-30ep`. Compare the mAP to the baseline. Expect an improvement of **+3 to 5% mAP**.

---

## Day 5 — Class Imbalance and Focal Loss

**Goal:** Teach the model to detect rare classes (bus, tricycle) by addressing the imbalance problem directly.  
**Time estimate:** 3–4 hours  
**Key concepts:** Class imbalance, focal loss, class weights, precision-recall tradeoff per class

---

### 5.1 The Class Imbalance Problem in Depth

When 40,000 training examples are pedestrians and only 800 are buses, the model faces an unfair optimisation problem. During training, it can achieve a very low loss simply by getting pedestrian detections right, because pedestrians dominate the loss calculation. Buses contribute so little to the total loss that the model effectively ignores them.

The consequence in deployment: the model detects pedestrians and cars reliably, but misses buses and tricycles. For a UAV collision avoidance system, missing a bus is catastrophically worse than missing a pedestrian.

### 5.2 Focal Loss — The Technical Solution

Standard object detection uses **cross-entropy loss**, which treats every misclassification with equal weight. **Focal loss** is a modification of cross-entropy that reduces the weight of easy, well-classified examples and increases the weight of hard, misclassified ones.

The focal loss formula introduces a parameter called **gamma (γ)**. When γ = 0, focal loss is identical to standard cross-entropy. As γ increases, the loss contribution from easy examples decreases more steeply.

```
Standard loss:  Loss = -log(p)
Focal loss:     Loss = -(1 - p)^γ × log(p)

Where p = predicted probability of the correct class
      γ = focusing parameter (we use 1.5)

When the model is confident (p close to 1), (1-p)^γ is small → loss contribution is small
When the model is uncertain (p close to 0), (1-p)^γ is close to 1 → normal loss contribution
```

In practice, setting `fl_gamma=1.5` in YOLOv8's training configuration enables focal loss and significantly improves rare-class detection.

### 5.3 Class Weights

As a complementary technique, you can manually increase the loss weight for underrepresented classes. By assigning a higher weight to "bus" and "tricycle" predictions during loss calculation, you are explicitly telling the model: "getting these classes right matters more than it appears from the data distribution."

### 5.4 Evaluating Per-Class Improvement

After this training run, evaluate **per-class Average Precision (AP)** rather than just overall mAP. You want to see:
- Pedestrian AP: may slightly decrease (acceptable trade-off)
- Bus AP: should increase significantly (+5–15% is typical)
- Tricycle AP: should increase significantly

Log this as a new W&B run and use the per-class metrics table to document the change. This is exactly the kind of analysis a real client expects to see.

---

## Day 6 — High Resolution Training

**Goal:** Dramatically improve small object detection by training at 1280px instead of 640px.  
**Time estimate:** 6–8 hours (longer training time)  
**Key concepts:** Input resolution, feature pyramids, GPU memory, small object detection

---

### 6.1 Why Resolution is the Single Biggest Lever for UAV Models

At 640px input resolution, a person at 80m altitude might occupy 6x8 pixels in the image. YOLOv8's detection head struggles to reliably detect objects below roughly 12x12 pixels. Simply increasing the input resolution to 1280px doubles the pixel representation of every object, immediately putting more of your dataset's tiny objects above the reliable detection threshold.

The tradeoff is memory. Processing a 1280px image requires approximately 4x the GPU memory of a 640px image (because memory scales with image area). This means you must reduce batch size from 16 to around 8.

### 6.2 The Feature Pyramid Network

YOLOv8 uses a **Feature Pyramid Network (FPN)** to detect objects at multiple scales simultaneously. The FPN creates feature maps at three resolutions:

```
Input image (1280x1280)
        │
        ▼
  Backbone network
        │
   ┌────┴────┐
   │         │
P3 (160x160)  ←── detects small objects  (pedestrians, cyclists at altitude)
P4 (80x80)   ←── detects medium objects (cars, vans)
P5 (40x40)   ←── detects large objects  (buses, trucks at low altitude)
```

Higher input resolution pushes more objects into the P3 detection head's effective range, which is why resolution improvement has such a strong effect on VisDrone specifically.

### 6.3 Switching to YOLOv8m

On Day 6, switch from `yolov8n` to `yolov8m`. The medium model has 8x more parameters and a more powerful backbone, which extracts richer features from the higher-resolution input. The combination of 1280px resolution and the medium model architecture typically yields the largest single accuracy jump in the entire project.

Train for 50 epochs at this resolution. Expect this to take 4–6 hours on a T4 GPU.

### 6.4 Managing Google Colab for Long Runs

Colab sessions disconnect after ~90 minutes of inactivity. For a 6-hour training run, use one of these strategies:
1. Enable callbacks that save checkpoints every 10 epochs to Google Drive — if disconnected, resume from the last checkpoint
2. Use a simple browser extension to prevent Colab from going idle
3. Upgrade to Colab Pro ($10/month) for longer runtimes and better GPUs

---

## Day 7 — SAHI Sliced Inference

**Goal:** Apply sliced inference to detect objects the trained model still misses at full image scale.  
**Time estimate:** 3–4 hours  
**Key concepts:** Inference tiling, SAHI, Non-Maximum Suppression, recall improvement

---

### 7.1 The Fundamental Problem with Full-Image Inference

Even with 1280px training, some objects remain too small for reliable detection. A 4K aerial image (3840x2160px) viewed at model scale has objects occupying just a few pixels. No amount of resolution increase solves this completely.

**SAHI (Slicing Aided Hyper Inference)** takes a completely different approach: instead of resizing the whole image to fit the model, it cuts the image into overlapping tiles and runs the model separately on each tile.

### 7.2 How SAHI Works

```
Original image: 3840 x 2160px
                      │
          ┌───────────┼───────────┐
          │           │           │
    ┌─────▼─────┐ ┌───▼───┐ ┌────▼────┐
    │  640x640  │ │640x640│ │ 640x640 │   ← row 1 of tiles
    └───────────┘ └───────┘ └─────────┘
    ┌───────────┐ ┌───────┐ ┌─────────┐
    │  640x640  │ │640x640│ │ 640x640 │   ← row 2 of tiles
    └───────────┘ └───────┘ └─────────┘
          │           │           │
          └───────────┼───────────┘
                      │
              Merge all predictions
                      │
              NMS to remove duplicates
                      │
              Final output with all objects
```

Each tile is the same size the model was trained on (640px), so every tiny object appears at full model-compatible resolution. SAHI uses a 20% overlap between tiles so objects that sit on a tile boundary are still fully visible in at least one tile.

### 7.3 Non-Maximum Suppression After Slicing

When you merge predictions from all tiles, the same object may have been detected in multiple overlapping tiles, producing duplicate bounding boxes. **Non-Maximum Suppression (NMS)** resolves this by keeping only the highest-confidence prediction for each object and discarding all lower-confidence overlapping boxes.

NMS uses an **IoU threshold** (Intersection over Union). Two bounding boxes are considered duplicates if their overlap area divided by their union area exceeds this threshold (typically 0.5).

### 7.4 Comparing Standard vs SAHI Inference

Run both inference methods on the same 5 validation images and visually compare the output. Save both result images side by side. The difference is often dramatic — SAHI will find pedestrians and cyclists that standard inference completely missed. This visual comparison is the most compelling slide in your model card.

---

## Day 8 — Evaluation and Failure Analysis

**Goal:** Rigorously evaluate the model and document exactly what it does and does not do well.  
**Time estimate:** 4–5 hours  
**Key concepts:** mAP, precision, recall, confusion matrix, failure mode analysis

---

### 8.1 The Metrics You Must Understand

**mAP@0.5 (mean Average Precision at IoU threshold 0.5)**  
This is the primary benchmark for object detection. For each class, the model generates predictions at varying confidence thresholds, and the area under the precision-recall curve is the Average Precision (AP). mAP is the mean of AP across all classes.

The @0.5 means a prediction is counted as correct only if the predicted bounding box overlaps the ground truth box by at least 50%.

**mAP@0.5:0.95**  
This stricter metric averages mAP across 10 IoU thresholds from 0.5 to 0.95. A model that gets good boxes scores well here; a model that draws loose boxes around objects does not. This is the metric COCO uses and is the harder, more realistic benchmark.

**Precision**  
Of all the objects the model detected, what percentage were real objects? Low precision = many false alarms.

**Recall**  
Of all the real objects in the images, what percentage did the model find? Low recall = many missed objects.

For UAV collision avoidance, recall is more important than precision. Missing a real obstacle is more dangerous than a false alarm.

### 8.2 Reading the Confusion Matrix

The confusion matrix shows which classes get confused with each other. A correctly predicted "car" adds a count to the (car, car) cell. A car predicted as "van" adds a count to the (car, van) cell.

Common confusions in aerial imagery:
- Car ↔ Van (similar shape from above)
- Tricycle ↔ Motor (similar size and shape)
- Pedestrian ↔ People (ambiguous when people are close together)

Understanding these confusions tells you where to collect more discriminative training data in future projects.

### 8.3 Systematic Failure Mode Documentation

After generating the confusion matrix, manually examine the model's worst predictions. Sort predictions by cases where the model was most confident but most wrong. Extract at least 10 failure images.

For each failure category, document:
- **What the model predicted** (e.g., car)
- **What the ground truth was** (e.g., van)
- **Environmental context** (e.g., shadows, partial occlusion, unusual angle)
- **Whether more data would fix it** or whether it is an architectural limit

This failure analysis is one of the most valuable outputs of the entire project. It shows the client you understand the model's limits honestly, which builds more trust than overclaiming accuracy.

---

## Day 9 — Model Export and Optimization

**Goal:** Export the trained model into deployment-ready formats and measure speed on target hardware.  
**Time estimate:** 3–4 hours  
**Key concepts:** ONNX, TensorRT, quantization, INT8, latency benchmarking

---

### 9.1 Why Export Matters

A `.pt` PyTorch file is for training environments. For deployment on UAV hardware, you need formats that:
- Run without PyTorch installed
- Run efficiently on specialised hardware accelerators
- Have minimal memory footprint

### 9.2 The Export Chain

```
Training weights (.pt)
        │
        ▼ Export
   ONNX format (.onnx)
        │
        ├── Runs on any hardware via ONNX Runtime
        │
        ▼ TensorRT conversion (NVIDIA hardware only)
   TensorRT engine (.engine)
        │
        └── Runs on Jetson / NVIDIA GPU at maximum speed
```

**ONNX (Open Neural Network Exchange)** is an open standard that decouples the model from its training framework. An ONNX model can run on Intel CPUs, AMD GPUs, ARM processors, and NVIDIA hardware using the appropriate ONNX Runtime backend.

**TensorRT** is NVIDIA's inference optimisation engine. It takes an ONNX model and compiles it specifically for the NVIDIA GPU it will run on, applying kernel fusion, layer optimisation, and precision reduction.

### 9.3 Quantization — Trading Precision for Speed

Neural networks are typically stored as 32-bit floating point (FP32) numbers. Quantization reduces this to 16-bit (FP16) or 8-bit integer (INT8).

```
FP32: 4 bytes per weight × 25M weights = 100MB model
FP16: 2 bytes per weight × 25M weights = 50MB model
INT8: 1 byte  per weight × 25M weights = 25MB model
```

INT8 quantization requires a **calibration dataset** — a small set of representative images (300–500 is sufficient) that the engine uses to calculate the optimal scaling factors for converting the floating point weights to integers. Without calibration, INT8 accuracy degrades significantly.

### 9.4 Benchmarking Results to Record

For your model card, record these numbers for each export format:

| Format | Model size (MB) | FPS on T4 | FPS estimate on Jetson Orin | mAP@0.5 |
|---|---|---|---|---|
| PyTorch (.pt) | ~50MB | baseline | ~25fps | your result |
| ONNX FP32 | ~50MB | +10–15% | ~28fps | same |
| ONNX FP16 | ~25MB | +25–30% | ~40fps | ~same |
| TensorRT INT8 | ~12MB | +80–100% | ~60fps | -1–2% |

---

## Day 10 — Model Card and Case Study

**Goal:** Document the entire project into a professional deliverable.  
**Time estimate:** 4–5 hours  
**Key concepts:** Model card, W&B reports, client documentation, portfolio

---

### 10.1 What is a Model Card?

A model card is a standardised documentation format for ML models, introduced by Google in 2018. It answers the questions any responsible user of the model needs to know:
- What does the model do?
- What data was it trained on?
- How accurate is it, and under what conditions?
- What does it fail at?
- What hardware does it need?

Your model card is what you hand to the UAV client alongside the model weights. It is the document that separates professional delivery from a file drop.

### 10.2 W&B Report Structure

Create a W&B Report (their documentation feature, accessible from the Workspace view). Structure it as follows:

**Section 1 — Executive summary (1 paragraph)**  
State what the model does, the dataset it was trained on, and the headline accuracy result. Keep this to 3–4 sentences that a non-technical client can understand.

**Section 2 — Dataset summary**  
Embed your class distribution chart from Day 2. Note the imbalance challenge. Show sample images with annotations.

**Section 3 — Training progression**  
Embed the W&B chart showing all training runs side by side. This is the most visually compelling part of your report — it shows a clear upward trajectory of mAP across every technique you applied.

**Section 4 — Technique contributions table**  
Create a table showing exactly what each technique contributed to the final mAP. This demonstrates technical rigour.

```
Technique              | Cumulative mAP@0.5 | Improvement
───────────────────────┼────────────────────┼────────────
Baseline               | ~20%               | —
+ Augmentation         | ~25%               | +5%
+ Focal loss           | ~30%               | +5%
+ 1280px resolution    | ~40%               | +10%
+ SAHI inference       | ~50%               | +10%
```

**Section 5 — Per-class results**  
Show precision and recall for each of the 10 classes. Highlight which classes improved most from your imbalance interventions.

**Section 6 — Failure analysis**  
Show the 6–8 failure case images from Day 8. For each, write one sentence explaining why the model failed and whether it is fixable. Honest failure documentation is rare in ML deliverables and immediately signals professionalism.

**Section 7 — Deployment specifications**  
List: model format, file size, inference speed, required hardware, minimum RAM, compatible operating systems, ROS2 integration notes.

**Section 8 — Known limitations**  
List conditions where the model's accuracy degrades:
- Night-time or very low-light scenes (not in training data)
- Dense crowds where objects heavily overlap
- Objects at extreme altitudes outside the training distribution
- Weather conditions (rain, snow, fog) not represented in VisDrone

**Section 9 — Recommended next steps**  
Suggest what would improve the model further:
- Collect night-time flight data
- Add synthetic fog/rain augmentation
- Expand to thermal camera input
- Active learning loop with deployment data

### 10.3 Publishing and Sharing

Set the W&B report to **public** and copy the shareable link. This link is your portfolio piece. Add it to:
- Your LinkedIn profile (post about the project)
- Your RootedAI company Notion or website
- Cold outreach emails to UAV client prospects

A public W&B report with documented methodology is concrete proof of ML expertise that most offshore vendors simply do not provide.

---

## Glossary of Terms

| Term | Plain English Explanation |
|---|---|
| **mAP** | Your model's overall accuracy score, from 0 to 1. Higher is better. mAP@0.5 of 0.5 means the model is correct about half the time across all classes. |
| **Epoch** | One complete pass through your entire training dataset. Training runs for many epochs, each time learning a little more. |
| **Batch size** | How many images the model processes simultaneously before updating its internal weights. Larger batches are faster but need more memory. |
| **Bounding box** | A rectangle drawn around a detected object in the image, defined by its centre point, width, and height. |
| **Inference** | The process of running a trained model on new images to get predictions. Training is learning; inference is applying what was learned. |
| **Precision** | Of everything the model said was an object, what percentage was actually an object. A low-precision model raises many false alarms. |
| **Recall** | Of all the real objects in the scene, what percentage did the model detect. A low-recall model misses many real objects. |
| **IoU** | Intersection over Union. A measure of how much a predicted bounding box overlaps the real bounding box. 1.0 = perfect overlap, 0 = no overlap. |
| **Transfer learning** | Starting training from a model already trained on a large dataset, rather than starting from random weights. Faster and more accurate than training from scratch. |
| **Augmentation** | Artificially modifying training images (rotating, blurring, flipping) to create variation and prevent overfitting. |
| **Overfitting** | When a model memorises the training data instead of learning general patterns. It performs well on training data but poorly on new images. |
| **Focal loss** | A modified loss function that focuses training on hard, misclassified examples, helping rare classes get learned despite their low frequency. |
| **ONNX** | A portable model format that lets a trained model run on different hardware and software platforms without PyTorch. |
| **TensorRT** | NVIDIA's inference engine that compiles a model specifically for NVIDIA GPUs, dramatically increasing inference speed. |
| **Quantization** | Reducing the precision of model weights from 32-bit to 16-bit or 8-bit to reduce model size and increase speed, with minimal accuracy loss. |
| **SAHI** | A technique that cuts an image into overlapping tiles, runs the model on each tile, then merges the results. Dramatically improves detection of tiny objects. |
| **NMS** | Non-Maximum Suppression. An algorithm that removes duplicate bounding box predictions for the same object, keeping only the most confident one. |
| **FPN** | Feature Pyramid Network. An architecture inside YOLOv8 that detects objects at multiple scales simultaneously, critical for detecting both tiny and large objects in the same image. |
| **W&B** | Weights & Biases. An experiment tracking platform that automatically logs your training metrics and lets you compare runs visually. |

---

## Expected Results Summary

The following table summarises the expected progression across the 10 days. Your exact numbers will vary based on training duration, random seeds, and hardware, but the trajectory should match this pattern.

| Stage | Change Applied | Expected mAP@0.5 | Key Takeaway |
|---|---|---|---|
| Day 3 baseline | YOLOv8n, 640px, 30 epochs | 18–22% | Starting point. This is what a naive approach achieves. |
| Day 4 augmentation | Rotation, blur, scale, mosaic | 22–27% | Augmentation alone adds meaningful robustness. |
| Day 5 focal loss | fl_gamma=1.5, class weights | 26–32% | Rare classes (bus, tricycle) improve significantly. |
| Day 6 high resolution | YOLOv8m, 1280px, 50 epochs | 34–42% | Biggest single jump. Tiny objects go from invisible to detectable. |
| Day 7 SAHI inference | Sliced inference at test time | 44–54% | Catches objects the model still misses at full image scale. |

**Total improvement: ~20% baseline → ~50% final**

This 2.5x improvement, achieved entirely through systematic application of known techniques — without any novel research — is your core value proposition as RootedAI. You did not invent anything new. You applied the right techniques in the right order, documented everything, and delivered a professional result. That is exactly what a UAV client without an internal ML team needs.

---

*Documentation prepared by RootedAI*  
*Project: VisDrone UAV Obstacle Detection Benchmark*  
*Version: 1.0*
