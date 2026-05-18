# IMPLEMENTATION GUIDE
## Autism Emotion Recognition Detection System

---

## TABLE OF CONTENTS

1. [Setup & Installation](#setup--installation)
2. [Directory Structure](#directory-structure)
3. [Module Implementation Details](#module-implementation-details)
4. [Configuration & Customization](#configuration--customization)
5. [Running the System](#running-the-system)
6. [Troubleshooting](#troubleshooting)

---

## SETUP & INSTALLATION

### Prerequisites
- Python 3.8+ (3.10 recommended)
- Git
- Virtual Environment Tool (venv or conda)

### Step 1: Environment Setup

```bash
# Create virtual environment
python -m venv autism_env

# Activate virtual environment
# On Windows:
autism_env\Scripts\activate
# On Linux/Mac:
source autism_env/bin/activate

# Verify activation (should show 'autism_env' in prompt)
```

### Step 2: Clone Repository & Install Dependencies

```bash
# Clone project
git clone [repository_url]
cd autism-emotion-recognition-system

# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

# For GPU support (optional):
pip install tensorflow[and-cuda]
```

### Step 3: Verify Installation

```bash
# Test imports
python -c "import tensorflow; print(f'TensorFlow: {tensorflow.__version__}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "import streamlit; print(f'Streamlit: {streamlit.__version__}')"

# Test GPU (if applicable)
python -c "import tensorflow as tf; print(f'GPU available: {tf.test.is_built_with_cuda()}')"
```

---

## DIRECTORY STRUCTURE

```
autism-emotion-recognition-system/
│
├── data/
│   ├── raw/
│   │   ├── AutismDataset/
│   │   │   ├── train/
│   │   │   │   ├── Autistic/
│   │   │   │   └── Non_Autistic/
│   │   │   ├── valid/
│   │   │   │   ├── Autistic/
│   │   │   │   └── Non_Autistic/
│   │   │   └── test/
│   │   │       ├── Autistic/
│   │   │       └── Non_Autistic/
│   │   │
│   │   └── emotion_dataset/
│   │       ├── train/
│   │       │   ├── anger/
│   │       │   ├── fear/
│   │       │   ├── joy/
│   │       │   ├── sadness/
│   │       │   ├── surprise/
│   │       │   └── Natural/
│   │       ├── valid/
│   │       └── test/
│   │
│   ├── processed/
│   │   ├── autism_processed.npy
│   │   ├── emotion_processed.npy
│   │   ├── metadata.csv
│   │   └── augmented_images/
│   │
│   └── validation/
│       └── data_quality_report.json
│
├── models/
│   ├── autism_detection/
│   │   ├── vgg16_autism_weights.h5
│   │   ├── resnet50_autism_weights.h5
│   │   ├── custom_cnn_autism_weights.h5
│   │   └── model_metadata.json
│   │
│   ├── emotion_recognition/
│   │   ├── vgg16_emotion_weights.h5
│   │   ├── resnet50_emotion_weights.h5
│   │   ├── custom_cnn_emotion_weights.h5
│   │   └── model_metadata.json
│   │
│   └── ensemble/
│       └── ensemble_weights.json
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Load datasets
│   ├── preprocessing.py         # Face detection, alignment, normalization
│   ├── feature_extraction.py    # Extract features from images
│   ├── model_builder.py         # Define model architectures
│   ├── training.py              # Training loops
│   ├── inference.py             # Prediction pipeline
│   ├── ensemble.py              # Ensemble voting
│   ├── evaluation.py            # Metrics & validation
│   ├── visualization.py         # Plotting & reporting
│   ├── explainability.py        # Grad-CAM, attention maps
│   ├── config.py                # Configuration variables
│   └── utils.py                 # Helper functions
│
├── app/
│   ├── streamlit_app.py         # Main web interface
│   ├── pages/
│   │   ├── 1_SinglePrediction.py
│   │   ├── 2_BatchProcessing.py
│   │   ├── 3_PatientHistory.py
│   │   ├── 4_ModelComparison.py
│   │   └── 5_Analytics.py
│   ├── config/
│   │   ├── app_config.yaml
│   │   └── styles.css
│   └── assets/
│       ├── logos/
│       └── icons/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_autism_model_eval.ipynb
│   ├── 04_emotion_model_eval.ipynb
│   ├── 05_ensemble_analysis.ipynb
│   └── 06_results_visualization.ipynb
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   ├── test_inference.py
│   ├── test_evaluation.py
│   └── test_end_to_end.py
│
├── scripts/
│   ├── download_data.py
│   ├── preprocess_dataset.py
│   ├── train_models.py
│   ├── generate_predictions.py
│   └── create_reports.py
│
├── docs/
│   ├── API_REFERENCE.md
│   ├── MODEL_DETAILS.md
│   ├── TROUBLESHOOTING.md
│   └── DEPLOYMENT.md
│
├── requirements.txt
├── setup.py
├── README.md
├── LICENSE
└── .gitignore
```

---

## MODULE IMPLEMENTATION DETAILS

### 1. Data Loader Module

**File:** `src/data_loader.py`

```python
class DataLoader:
    """Load and manage autism and emotion datasets"""
    
    def __init__(self, data_dir, batch_size=32):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.train_data = None
        self.val_data = None
        self.test_data = None
    
    def load_autism_dataset(self):
        """Load autism detection dataset"""
        # Implementation details
        pass
    
    def load_emotion_dataset(self):
        """Load emotion recognition dataset"""
        # Implementation details
        pass
    
    def create_batch_generator(self):
        """Create batch generators for training"""
        # Implementation details
        pass
```

### 2. Preprocessing Module

**File:** `src/preprocessing.py`

```python
class PreprocessingPipeline:
    """Face detection, alignment, normalization"""
    
    def __init__(self):
        self.face_detector = FaceDetector()  # MTCNN
        self.face_aligner = FaceAligner()    # Landmark-based
    
    def detect_faces(self, image):
        """Detect faces in image"""
        # Returns: face bounding boxes
        pass
    
    def align_face(self, image, landmarks):
        """Align face to canonical pose"""
        # Returns: aligned face image
        pass
    
    def normalize_image(self, image):
        """Normalize using ImageNet statistics"""
        # Returns: normalized image
        pass
    
    def augment_image(self, image, augmentation_params):
        """Apply data augmentation"""
        # Returns: augmented image
        pass
```

### 3. Feature Extraction Module

**File:** `src/feature_extraction.py`

```python
class FeatureExtractor:
    """Extract features from preprocessed images"""
    
    def __init__(self, model_type='vgg16'):
        self.model = self._load_model(model_type)
        self.feature_layer = model.get_layer('features')
    
    def extract_cnn_features(self, image):
        """Extract CNN features from image"""
        # Returns: feature vector
        pass
    
    def extract_landmark_features(self, landmarks):
        """Calculate geometric features from landmarks"""
        # Returns: geometric feature vector
        pass
    
    def extract_texture_features(self, image):
        """Extract Local Binary Pattern features"""
        # Returns: texture feature vector
        pass
```

### 4. Model Builder Module

**File:** `src/model_builder.py`

```python
class ModelBuilder:
    """Build different model architectures"""
    
    @staticmethod
    def build_vgg16_model(input_shape=(224, 224, 3)):
        """Build VGG16 with transfer learning"""
        base_model = VGG16(weights='imagenet', include_top=False)
        # Fine-tuning layers
        # Dual output heads (autism + emotion)
        return model
    
    @staticmethod
    def build_resnet50_model(input_shape=(224, 224, 3)):
        """Build ResNet50 with transfer learning"""
        # Implementation
        pass
    
    @staticmethod
    def build_custom_cnn(input_shape=(224, 224, 3)):
        """Build custom CNN from scratch"""
        # Implementation
        pass
```

### 5. Training Module

**File:** `src/training.py`

```python
class ModelTrainer:
    """Handle model training and validation"""
    
    def __init__(self, model, config):
        self.model = model
        self.config = config
    
    def train(self, train_data, val_data, epochs=100):
        """Train model with validation"""
        # Training loop with early stopping
        pass
    
    def validate(self, val_data):
        """Validate model on validation set"""
        # Calculate metrics
        pass
    
    def save_model(self, save_path):
        """Save trained model"""
        pass
```

### 6. Inference Module

**File:** `src/inference.py`

```python
class InferencePipeline:
    """Single image prediction pipeline"""
    
    def __init__(self, model_paths):
        self.models = {}
        self._load_models(model_paths)
    
    def predict_autism(self, image_path):
        """Predict autism probability"""
        # Returns: probability, confidence
        pass
    
    def predict_emotion(self, image_path):
        """Classify emotion"""
        # Returns: emotion class, confidence scores
        pass
    
    def full_prediction(self, image_path):
        """Generate both predictions"""
        # Returns: all predictions and metadata
        pass
```

### 7. Ensemble Module

**File:** `src/ensemble.py`

```python
class EnsemblePredictor:
    """Combine predictions from multiple models"""
    
    def __init__(self, weights=None):
        self.weights = weights or {'vgg16': 0.4, 'resnet50': 0.4, 'custom': 0.2}
    
    def combine_predictions(self, predictions_dict):
        """Weighted average of predictions"""
        pass
    
    def calculate_confidence(self, predictions_dict):
        """Uncertainty quantification"""
        pass
    
    def stratify_risk(self, autism_prob, emotion_confidence):
        """Risk level assignment"""
        pass
```

---

## CONFIGURATION & CUSTOMIZATION

### Configuration File: `src/config.py`

```python
# Data paths
DATA_DIR = './data/raw/'
PROCESSED_DATA_DIR = './data/processed/'
MODEL_DIR = './models/'

# Model parameters
MODEL_INPUT_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001

# Autism detection thresholds
AUTISM_PROB_HIGH = 0.75
AUTISM_PROB_MEDIUM = 0.50
AUTISM_PROB_LOW = 0.25

# Data augmentation parameters
AUGMENTATION_PARAMS = {
    'rotation_range': 15,
    'width_shift_range': 0.1,
    'height_shift_range': 0.1,
    'zoom_range': 0.1,
    'horizontal_flip': True,
    'fill_mode': 'nearest'
}

# Ensemble weights
ENSEMBLE_WEIGHTS = {
    'vgg16': 0.4,
    'resnet50': 0.4,
    'custom_cnn': 0.2
}

# Training parameters
TRAIN_VAL_TEST_SPLIT = (0.7, 0.15, 0.15)
EARLY_STOPPING_PATIENCE = 10
LEARNING_RATE_REDUCTION_FACTOR = 0.1
```

---

## RUNNING THE SYSTEM

### Option 1: Run Web Interface

```bash
# Activate virtual environment
source autism_env/bin/activate

# Run Streamlit app
streamlit run app/streamlit_app.py

# Access at http://localhost:8501
```

### Option 2: Train Models

```bash
# Preprocess dataset
python scripts/preprocess_dataset.py --data_dir ./data/raw/

# Train autismdetection models
python scripts/train_models.py --task autism --model vgg16

# Train emotion recognition models
python scripts/train_models.py --task emotion --model resnet50

# Generate predictions on test set
python scripts/generate_predictions.py --model_path ./models/ --data_path ./data/test/
```

### Option 3: Batch Processing

```bash
python scripts/batch_process.py \
    --input_dir ./images/to_process/ \
    --output_dir ./results/ \
    --export_format json,csv,pdf
```

### Option 4: Run Tests

```bash
# Run all tests
pytest tests/

# Run specific test module
pytest tests/test_inference.py -v

# Run with coverage
pytest --cov=src tests/
```

---

## TROUBLESHOOTING

### Common Issues

**Issue 1: CUDA/GPU Not Detected**
```bash
# Check TensorFlow GPU support
python -c "import tensorflow as tf; print(tf.sysconfig.get_build_info()['cuda_version'])"

# Force CPU mode
export CUDA_VISIBLE_DEVICES=-1
python app/streamlit_app.py
```

**Issue 2: Out of Memory**
```python
# In config.py, reduce batch size
BATCH_SIZE = 16  # or 8

# Or use gradient accumulation in training
# (accumulate gradients before updating weights)
```

**Issue 3: Model Loading Fails**
```bash
# Verify model file exists and is not corrupted
ls -lh models/

# Re-download pre-trained weights
python scripts/download_models.py
```

**Issue 4: Face Detection Failing**
```python
# Use alternative face detector
# In preprocessing.py, switch from MTCNN to Dlib
from detector import DlibFaceDetector
face_detector = DlibFaceDetector()
```

**Issue 5: Streamlit Port Already in Use**
```bash
# Use different port
streamlit run app/streamlit_app.py --server.port 8502
```

---

**Document Version:** 1.0  
**Last Updated:** March 19, 2026
