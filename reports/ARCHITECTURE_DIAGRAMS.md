# 🏗️ Autism Detection AI System - Complete Architecture Diagrams

This document contains comprehensive architectural diagrams explaining the entire autism detection system from multiple perspectives.

---

## 📋 Table of Contents
1. [System Architecture Overview](#1-system-architecture-overview)
2. [Data Flow Pipeline](#2-data-flow-pipeline)
3. [Neural Network Architecture](#3-neural-network-architecture)
4. [Component Interactions](#4-component-interactions)
5. [Technology Stack Layers](#5-technology-stack-layers)

---

## 1. System Architecture Overview

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    🌐 USER INTERFACE LAYER                       │
│  ┌──────────┬──────────┬──────────┬──────────┬──────────────┐  │
│  │Dashboard │  Live    │  Batch   │ AI Brain │   Analytics  │  │
│  │   Page   │ Analysis │ Analysis │   View   │   Dashboard  │  │
│  └──────────┴──────────┴──────────┴──────────┴──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                   ⚙️ APPLICATION LOGIC LAYER                     │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  app.py (Main Controller) → autism_predictor.py          │  │
│  │  • Image Upload Handler    → AutismDetector Class        │  │
│  │  • Validation Logic        → Preprocessing Functions     │  │
│  │  • Result Formatting       → Risk Assessment Logic       │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    🤖 MACHINE LEARNING LAYER                     │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  autism_detection_model.h5                               │  │
│  │  ┌────────────────┐        ┌───────────────────────┐    │  │
│  │  │  MobileNetV2   │   →    │  Custom Head          │    │  │
│  │  │  (ImageNet)    │        │  • GlobalAvgPool      │    │  │
│  │  │  Feature       │        │  • Dense (128)        │    │  │
│  │  │  Extraction    │        │  • Dropout (0.2)      │    │  │
│  │  └────────────────┘        │  • Sigmoid Output     │    │  │
│  │                            └───────────────────────┘    │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      💾 DATA STORAGE LAYER                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  AutismDataset/                                          │  │
│  │  ├── train/ (70%)  → Autistic/ + Non_Autistic/          │  │
│  │  ├── test/  (15%)  → Autistic/ + Non_Autistic/          │  │
│  │  └── valid/ (15%)  → Autistic/ + Non_Autistic/          │  │
│  │  Total: 6,600 images                                     │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. Data Flow Pipeline

### Real-Time Prediction Flow

```
   USER INTERACTION
        │
        ▼
   ┌─────────────┐
   │ Upload      │
   │ Image File  │
   └─────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ IMAGE VALIDATION                │
   │ • Check file format             │
   │ • Verify file size              │
   │ • Validate image integrity      │
   └─────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ IMAGE PREPROCESSING             │
   │ Step 1: Resize to 224x224       │
   │ Step 2: Normalize (÷ 255)       │
   │ Step 3: Add batch dimension     │
   │ Output: [1, 224, 224, 3]        │
   └─────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ MOBILENETV2 FEATURE EXTRACTION  │
   │ • Convolutional layers          │
   │ • Inverted residual blocks      │
   │ • Extract 1280 features         │
   │ Output: [1, 7, 7, 1280]         │
   └─────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ GLOBAL AVERAGE POOLING          │
   │ • Reduce spatial dimensions     │
   │ • Prevent overfitting           │
   │ Output: [1, 1280]               │
   └─────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ DENSE LAYER (128 neurons)       │
   │ • ReLU activation               │
   │ • Feature learning              │
   │ Output: [1, 128]                │
   └─────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ DROPOUT (0.2)                   │
   │ • Regularization                │
   │ • Reduce overfitting            │
   │ Output: [1, 128]                │
   └─────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ SIGMOID OUTPUT                  │
   │ • Binary classification         │
   │ • Probability score             │
   │ Output: [1, 1] (0.0 - 1.0)      │
   └─────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ RISK ASSESSMENT ALGORITHM       │
   │ if score ≥ 0.8:  HIGH 🔴        │
   │ if 0.6 ≤ score < 0.8: MODERATE 🟡│
   │ if score < 0.6:  LOW 🟢         │
   └─────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ RESULT GENERATION               │
   │ • Classification label          │
   │ • Confidence score              │
   │ • Risk level                    │
   │ • Clinical recommendations      │
   └─────────────────────────────────┘
        │
        ▼
   ┌─────────────────────────────────┐
   │ VISUALIZATION                   │
   │ • Confidence bar chart          │
   │ • Risk gauge                    │
   │ • Probability distribution      │
   │ • Feature activation map        │
   └─────────────────────────────────┘
        │
        ▼
   DISPLAY TO USER
```

---

## 3. Neural Network Architecture

### Detailed Model Structure

```
INPUT IMAGE: 224 × 224 × 3
        │
        ▼
┌────────────────────────────────────┐
│  MOBILENETV2 BASE MODEL            │
│  (Pre-trained on ImageNet)         │
│  Total Parameters: 2,257,984       │
│  Trainable: False (Frozen)         │
├────────────────────────────────────┤
│  Conv2D (32 filters, 3×3)          │
│  BatchNorm + ReLU6                 │
├────────────────────────────────────┤
│  Inverted Residual Block (16)      │
│  • Expansion factor: 1             │
│  • Depthwise separable conv        │
├────────────────────────────────────┤
│  Inverted Residual Block (24)      │
│  • Expansion factor: 6             │
│  • Stride: 2 (downsampling)        │
├────────────────────────────────────┤
│  Inverted Residual Block (32)      │
│  • Expansion factor: 6             │
│  • Stride: 2                       │
├────────────────────────────────────┤
│  Inverted Residual Block (64)      │
│  • Expansion factor: 6             │
│  • 4 blocks                        │
├────────────────────────────────────┤
│  Inverted Residual Block (96)      │
│  • Expansion factor: 6             │
│  • 3 blocks                        │
├────────────────────────────────────┤
│  Inverted Residual Block (160)     │
│  • Expansion factor: 6             │
│  • 3 blocks                        │
│  • Stride: 2                       │
├────────────────────────────────────┤
│  Inverted Residual Block (320)     │
│  • Expansion factor: 6             │
│  • 1 block                         │
├────────────────────────────────────┤
│  Conv2D (1280 filters, 1×1)        │
│  BatchNorm + ReLU6                 │
└────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────┐
│  CUSTOM CLASSIFICATION HEAD        │
│  Trainable Parameters: 165,633     │
├────────────────────────────────────┤
│  Global Average Pooling 2D         │
│  Input:  7 × 7 × 1280              │
│  Output: 1280                      │
├────────────────────────────────────┤
│  Dense Layer                       │
│  Units: 128                        │
│  Activation: ReLU                  │
│  Parameters: 163,968               │
├────────────────────────────────────┤
│  Dropout Layer                     │
│  Rate: 0.2 (20% dropout)           │
│  Purpose: Regularization           │
├────────────────────────────────────┤
│  Dense Layer (Output)              │
│  Units: 1                          │
│  Activation: Sigmoid               │
│  Parameters: 129                   │
└────────────────────────────────────┘
        │
        ▼
OUTPUT: Probability [0.0 - 1.0]
```

### Model Summary Statistics
```
Total Parameters:      2,423,617
Trainable Parameters:    165,633
Non-trainable:         2,257,984
Model Size:            ~9.3 MB
```

---

## 4. Component Interactions

### File Structure and Dependencies

```
Project Root
│
├── 📱 app.py
│   ├── Imports: streamlit, cv2, numpy, pandas, plotly
│   ├── Uses: autism_predictor.py
│   └── Loads: autism_detection_model.h5
│
├── 🎯 autism_predictor.py
│   ├── Class: AutismDetector
│   ├── Imports: tensorflow, numpy, cv2, PIL
│   ├── Methods:
│   │   ├── __init__(model_path)
│   │   ├── preprocess_image(img_input)
│   │   ├── predict_autism(img_input)
│   │   └── assess_risk_level(confidence)
│   └── Loads: autism_detection_model.h5
│
├── 🏋️ simple_train.py
│   ├── Purpose: Model training script
│   ├── Imports: tensorflow, numpy
│   ├── Uses: AutismDataset/
│   └── Outputs: autism_detection_model.h5
│
├── 🧠 autism_detection_model.h5
│   ├── Type: Keras HDF5 Model
│   ├── Architecture: MobileNetV2 + Custom Head
│   └── Size: ~9.3 MB
│
├── 💾 AutismDataset/
│   ├── train/
│   │   ├── Autistic/
│   │   └── Non_Autistic/
│   ├── test/
│   │   ├── Autistic/
│   │   └── Non_Autistic/
│   └── valid/
│       ├── Autistic/
│       └── Non_Autistic/
│
└── 📋 requirements.txt
    └── Dependencies:
        ├── tensorflow==2.13.0
        ├── streamlit==1.28.0
        ├── opencv-python==4.8.1.78
        ├── numpy==1.24.3
        ├── plotly==5.15.0
        └── [other packages]
```

---

## 5. Technology Stack Layers

### Layer-by-Layer Breakdown

```
┌─────────────────────────────────────────────────────────────┐
│                     PRESENTATION LAYER                      │
├─────────────────────────────────────────────────────────────┤
│  • Streamlit 1.28.0          → Web UI Framework             │
│  • Plotly 5.15.0             → Interactive Visualizations   │
│  • Matplotlib 3.7.2          → Static Plots                 │
│  • Seaborn 0.12.2            → Statistical Graphics         │
│  • Altair 5.1.1              → Declarative Visualizations   │
│  • streamlit-option-menu     → Navigation Menu              │
└─────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────┐
│                    APPLICATION LAYER                        │
├─────────────────────────────────────────────────────────────┤
│  • Python 3.x                → Core Language                │
│  • Requests 2.31.0           → HTTP Library                 │
│  • Custom Business Logic     → Risk Assessment              │
│  • Session Management        → State Handling               │
└─────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────┐
│                   COMPUTER VISION LAYER                     │
├─────────────────────────────────────────────────────────────┤
│  • OpenCV 4.8.1.78           → Image Processing             │
│  • Pillow 10.0.0             → Image Loading/Conversion     │
│  • Image Preprocessing       → Resize, Normalize            │
│  • Format Conversion         → BGR ↔ RGB                    │
└─────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────┐
│                  MACHINE LEARNING LAYER                     │
├─────────────────────────────────────────────────────────────┤
│  • TensorFlow 2.13.0         → Deep Learning Framework      │
│  • Keras (TF)                → High-Level API               │
│  • MobileNetV2               → CNN Architecture             │
│  • Transfer Learning         → Pre-trained Weights          │
│  • Model Optimization        → Training Callbacks           │
└─────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────┐
│                      DATA LAYER                             │
├─────────────────────────────────────────────────────────────┤
│  • NumPy 1.24.3              → Numerical Arrays             │
│  • Pandas 2.0.3              → Structured Data              │
│  • Scikit-learn 1.3.0        → ML Utilities                 │
│  • ImageDataGenerator        → Data Augmentation            │
│  • File System               → Local Storage                │
└─────────────────────────────────────────────────────────────┘
```

---

## 6. Training vs. Inference Architecture

### Training Phase (Offline)

```
┌──────────────────────────────────────┐
│  INPUT: AutismDataset                │
│  • 6,600 total images                │
│  • Train: ~4,620 (70%)               │
│  • Valid: ~990 (15%)                 │
│  • Test:  ~990 (15%)                 │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  IMAGE DATA GENERATOR                │
│  • Rescale: 1/255                    │
│  • Batch size: 16                    │
│  • Shuffle: True (train only)        │
│  • Class mode: Binary                │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  MODEL INITIALIZATION                │
│  • Base: MobileNetV2 (frozen)        │
│  • Head: Custom layers               │
│  • Optimizer: Adam (lr=0.001)        │
│  • Loss: Binary Crossentropy         │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  TRAINING LOOP                       │
│  • Epochs: 5                         │
│  • Steps per epoch: ~289             │
│  • Validation steps: ~62             │
│  • Callbacks: ModelCheckpoint        │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  MODEL EVALUATION                    │
│  • Validation accuracy: 81.85%       │
│  • Loss tracking                     │
│  • Performance metrics               │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  OUTPUT: autism_detection_model.h5   │
│  • Saved weights                     │
│  • Model architecture                │
│  • Ready for deployment              │
└──────────────────────────────────────┘
```

### Inference Phase (Runtime)

```
┌──────────────────────────────────────┐
│  INPUT: User-uploaded image          │
│  • Any format (JPEG, PNG, etc.)      │
│  • Any size                          │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  LOAD TRAINED MODEL                  │
│  • Load autism_detection_model.h5    │
│  • Initialize AutismDetector         │
│  • Ready for predictions             │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  IMAGE PREPROCESSING                 │
│  • Resize to 224×224                 │
│  • Normalize pixels                  │
│  • Add batch dimension               │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  MODEL PREDICTION                    │
│  • Forward pass through network      │
│  • Extract probability score         │
│  • Time: <3 seconds                  │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  POST-PROCESSING                     │
│  • Risk level assessment             │
│  • Clinical recommendations          │
│  • Visualization preparation         │
└──────────────────────────────────────┘
              ↓
┌──────────────────────────────────────┐
│  OUTPUT: Prediction results          │
│  • Classification                    │
│  • Confidence score                  │
│  • Risk level                        │
│  • Visual reports                    │
└──────────────────────────────────────┘
```

---

## 7. Risk Assessment Decision Tree

```
                    PREDICTION SCORE
                          │
                          ▼
            ┌─────────────────────────┐
            │  Is score ≥ 0.8?        │
            └─────────────────────────┘
                    │         │
              YES   │         │  NO
                    ▼         ▼
            ┌─────────┐   Is score ≥ 0.6?
            │  HIGH   │       │         │
            │  RISK   │  YES  │         │  NO
            │   🔴    │       ▼         ▼
            │         │   MODERATE    LOW
            │ 80-100% │     RISK      RISK
            │         │      🟡        🟢
            │         │   60-79%    0-59%
            └─────────┘
                 │
                 ▼
    "Recommend immediate clinical
     evaluation by qualified
     healthcare professional"
```

---

## 8. Batch Processing Architecture

```
┌────────────────────────────────────────────┐
│  USER UPLOADS MULTIPLE IMAGES              │
│  Images: [img1, img2, img3, ..., imgN]     │
└────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────┐
│  PARALLEL PROCESSING QUEUE                 │
│  • Create task queue                       │
│  • Distribute images                       │
└────────────────────────────────────────────┘
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
    ┌────────┐             ┌────────┐
    │ Image1 │   ...       │ ImageN │
    └────────┘             └────────┘
        │                       │
        ▼                       ▼
    Predict()              Predict()
        │                       │
        ▼                       ▼
    Result1                ResultN
        │                       │
        └───────────┬───────────┘
                    ▼
┌────────────────────────────────────────────┐
│  AGGREGATE RESULTS                         │
│  • Collect all predictions                 │
│  • Calculate statistics                    │
│  • Generate summary metrics                │
└────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────┐
│  BATCH REPORT GENERATION                   │
│  • Total images processed                  │
│  • Distribution of risk levels             │
│  • Average confidence scores               │
│  • Visual analytics dashboard              │
└────────────────────────────────────────────┘
```

---

## 9. Performance Optimization Flow

```
┌─────────────────────────────────────┐
│  MODEL OPTIMIZATION STRATEGIES      │
├─────────────────────────────────────┤
│  1. TRANSFER LEARNING               │
│     • Use pre-trained ImageNet      │
│     • Freeze base layers            │
│     • Reduce training time          │
├─────────────────────────────────────┤
│  2. EFFICIENT ARCHITECTURE          │
│     • MobileNetV2 (lightweight)     │
│     • Depthwise separable conv      │
│     • Reduced parameters            │
├─────────────────────────────────────┤
│  3. REGULARIZATION                  │
│     • Dropout (0.2)                 │
│     • Prevent overfitting           │
│     • Improve generalization        │
├─────────────────────────────────────┤
│  4. BATCH PROCESSING                │
│     • Batch size: 16                │
│     • Optimize GPU utilization      │
│     • Efficient memory use          │
├─────────────────────────────────────┤
│  5. IMAGE PREPROCESSING             │
│     • Normalize once                │
│     • Consistent input size         │
│     • Vectorized operations         │
└─────────────────────────────────────┘
              ↓
        RESULT: 81.85% Accuracy
                <3 second inference
```

---

## 📊 Key Metrics Summary

| Metric | Value |
|--------|-------|
| **Model Accuracy** | 81.85% |
| **Processing Time** | < 3 seconds |
| **Total Parameters** | 2,423,617 |
| **Trainable Parameters** | 165,633 |
| **Model Size** | ~9.3 MB |
| **Input Size** | 224 × 224 × 3 |
| **Training Dataset** | 6,600 images |
| **Training Epochs** | 5 |
| **Batch Size** | 16 |

---

*These architecture diagrams provide a comprehensive understanding of how the autism detection system is structured, how data flows through the system, and how all components interact to deliver fast, accurate predictions.*