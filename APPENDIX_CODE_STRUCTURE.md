# Appendix: Code Structure & Architecture

## Project Overview
Autism Emotion Recognition System - AI-based detection system using deep learning for autism classification and emotion recognition from images.

---

## 📁 Project Structure

```
Autism emotion recogition dataset/
├── Core Application
│   ├── app.py                    # Main Streamlit web interface
│   ├── autism_predictor.py       # Classification logic & model inference
│   ├── additional_functions.py   # Helper utilities (live analysis, analytics)
│   └── predict.py                # Standalone prediction module
│
├── Training & Models
│   ├── train_model.py            # Emotion model training pipeline
│   ├── train_autism_model.py     # Autism detection model training
│   ├── simple_train.py           # Simplified training script
│   ├── autism_detection_model.h5 # Pre-trained autism model (binary)
│   └── autism_emotion_model.h5   # Pre-trained emotion model
│
├── Datasets
│   ├── AutismDataset/           # Structured dataset
│   │   ├── train/  (Autistic, Non_Autistic)
│   │   ├── test/   (Autistic, Non_Autistic)
│   │   └── valid/  (Autistic, Non_Autistic)
│   └── train/ & test/           # Emotion emotion classes
│       ├── anger, fear, joy, Natural, sadness, surprise
│
└── Documentation & Configuration
    ├── requirements.txt
    └── reports/                 # Comprehensive documentation
```

---

## 🔧 Core Modules

### 1. **autism_predictor.py** - Classification Engine
**Purpose**: Main prediction and risk assessment module

**Key Class**: `AutismDetector`
- `__init(model_path)` - Load pre-trained model
- `preprocess_image(img_input)` - Normalize & resize images to 224×224
- `predict_autism(img_input)` - Return classification with confidence
- `_assess_risk_level()` - Calculate risk scores
- `_get_recommendation()` - Provide clinical insights

**Supported Input Formats**: File paths, PIL Images, NumPy arrays

**Output Schema**:
```python
{
    'prediction': str,              # "Autistic" or "Non_Autistic"
    'confidence': float,            # 0-100%
    'autistic_probability': float,  # Probability %
    'is_autistic': bool,
    'risk_level': str,              # Risk classification
    'recommendation': str           # Clinical guidance
}
```

---

### 2. **app.py** - Web Interface (Streamlit)
**Purpose**: Interactive dashboard for autism detection and emotion analysis

**Key Features**:
- **Live Analysis Page**: Image upload for real-time predictions
- **Batch Processing**: Multiple image analysis
- **Analytics Dashboard**: Historical predictions & trends
- **Risk Assessment Visualization**: Color-coded risk levels
- **Session State Management**: Prediction history storage (max 20 predictions)

**Core Functions**:
- `live_analysis_page()` - Real-time detection interface
- Data visualization using Plotly, Altair, Matplotlib
- Custom CSS styling with gradient animations

---

### 3. **additional_functions.py** - Utilities
**Purpose**: Supporting functions for app.py

**Functions**:
- `live_analysis_page()` - Live analysis simulation
- `assess_autism_risk()` - Risk level calculation
- Analytics helper functions
- Visualization utilities

---

### 4. **train_model.py** - Emotion Model Training
**Purpose**: Train emotion recognition model

**Architecture**:
- **Base Model**: ResNet50 (ImageNet weights)
- **Pooling**: Global Average Pooling
- **Classifier Head**:
  - Dense(256, relu)
  - Dropout(0.5)
  - Dense(num_classes, softmax)

**Training Configuration**:
- **Optimizer**: Adam (lr=0.0001)
- **Loss**: Categorical Crossentropy
- **Image Size**: 224×224
- **Batch Size**: 32
- **Epochs**: 25
- **Data Augmentation**: Rotation, zoom, shifts, horizontal flip

**Classes**: anger, fear, joy, Natural, sadness, surprise

---

### 5. **predict.py** - Standalone Predictor
**Purpose**: Simple prediction utility

**Function**: `predict_image(img_path)`
- Input: Image file path
- Returns: (class_name, confidence_score)

---

## 📊 Model Architecture Summary

### Autism Detection Model
- **Input**: 224×224×3 RGB image
- **Output**: Binary classification (Autistic / Non_Autistic)
- **Backbone**: ResNet50 with frozen lower layers
- **Training Data**: AutismDataset (train/test/valid splits)

### Emotion Recognition Model
- **Input**: 224×224×3 RGB image
- **Output**: 6-class softmax (anger, fear, joy, Natural, sadness, surprise)
- **Backbone**: ResNet50 with frozen lower layers
- **Training Data**: 6 emotion classes in train/test directories

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `tensorflow` | 2.13.0 | Deep learning framework |
| `opencv-python` | 4.8.1.78 | Image processing |
| `streamlit` | 1.28.0 | Web UI framework |
| `numpy` | 1.24.3 | Numerical computing |
| `scikit-learn` | 1.3.0 | ML utilities |
| `pandas` | 2.0.3 | Data manipulation |
| `plotly` | 5.15.0 | Interactive visualizations |
| `matplotlib` | 3.7.2 | Static visualizations |
| `seaborn` | 0.12.2 | Statistical plots |
| `Pillow` | 10.0.0 | Image processing (PIL) |
| `altair` | 5.1.1 | Declarative visualization |
| `streamlit-option-menu` | 0.3.6 | Navigation menu |
| `requests` | 2.31.0 | HTTP requests |

---

## 🚀 Workflow

1. **Image Input** → Uploaded via Streamlit UI or file path
2. **Preprocessing** → Resize to 224×224, normalize (0-1)
3. **Model Inference** → TensorFlow prediction
4. **Risk Assessment** → Risk level calculation based on probability
5. **Output Display** → Confidence %, risk level, recommendations
6. **History Storage** → Session state maintains last 20 predictions

---

## 🎯 Key Capabilities

✅ Binary autism classification  
✅ 6-class emotion recognition  
✅ Real-time image prediction  
✅ Batch processing  
✅ Risk level assessment  
✅ Prediction history tracking  
✅ Interactive visualizations  
✅ Clinical recommendations  

---

## 📝 Session State Variables

```python
st.session_state.predictions_history  # List of recent predictions
# Structure: [{'Autistic': float, 'Non_Autistic': float, 'timestamp': float}, ...]
```

---

## ⚙️ Configuration Parameters

```python
IMG_SIZE = (224, 224)           # Input image dimensions
BATCH_SIZE = 32                 # Training batch size
LEARNING_RATE = 0.0001          # Adam optimizer rate
EPOCHS = 25                      # Training epochs
DROPOUT_RATE = 0.5              # Dropout regularization
MAX_PREDICTION_HISTORY = 20      # Session storage limit
```

---

## 📋 File Dependencies

| File | Requires | Produces |
|------|----------|----------|
| `train_model.py` | train/, test/ dirs | autism_emotion_model.h5 |
| `train_autism_model.py` | AutismDataset/ | autism_detection_model.h5 |
| `app.py` | *.h5 models, additional_functions.py | Streamlit UI |
| `autism_predictor.py` | TensorFlow | Predictions |
| `predict.py` | autism_emotion_model.h5 | Class predictions |

