# API REFERENCE
## Autism Emotion Recognition Detection System

---

## TABLE OF CONTENTS

1. [Overview](#overview)
2. [Authentication](#authentication)
3. [Core Classes & Methods](#core-classes--methods)
4. [REST Endpoints](#rest-endpoints)
5. [Data Structures](#data-structures)
6. [Error Handling](#error-handling)
7. [Examples](#examples)

---

## OVERVIEW

The Autism Emotion Recognition Detection System provides both Python APIs for programmatic access and REST endpoints for web-based integration. All APIs support synchronous operations with timeout handling.

**Base URL (REST API):** `http://localhost:8000/api/v1/`

---

## AUTHENTICATION

### API Key Authentication

```python
# Python API
from src.inference import InferencePipeline

# Initialize with API key
pipeline = InferencePipeline(
    api_key="your-api-key-here",
    timeout=30
)
```

### REST API Authentication

```bash
# Include API key in headers
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json"
```

---

## CORE CLASSES & METHODS

### 1. InferencePipeline

Main class for generating predictions.

#### Initialization

```python
from src.inference import InferencePipeline

inference = InferencePipeline(
    model_paths={
        'vgg16_autism': './models/autism_detection/vgg16_weights.h5',
        'resnet50_autism': './models/autism_detection/resnet50_weights.h5',
        'custom_cnn_autism': './models/autism_detection/custom_cnn_weights.h5',
        'vgg16_emotion': './models/emotion_recognition/vgg16_weights.h5',
        'resnet50_emotion': './models/emotion_recognition/resnet50_weights.h5',
        'custom_cnn_emotion': './models/emotion_recognition/custom_cnn_weights.h5',
    },
    device='auto',  # 'auto', 'cpu', 'gpu'
    batch_size=32,
    timeout=30
)
```

#### Methods

**predict_autism(image_path: str) → Dict**

Predict autism probability from image.

```python
result = inference.predict_autism('path/to/image.jpg')

# Returns:
{
    'autism_probability': 0.783,      # 0-1 range
    'non_autism_probability': 0.217,
    'confidence': 0.945,              # 0-1 range
    'model_predictions': {
        'vgg16': 0.78,
        'resnet50': 0.81,
        'custom_cnn': 0.759
    },
    'processing_time': 2.34           # seconds
}
```

**predict_emotion(image_path: str) → Dict**

Classify emotion from image.

```python
result = inference.predict_emotion('path/to/image.jpg')

# Returns:
{
    'emotion_class': 'joy',
    'confidence': 0.893,
    'all_emotions': {
        'anger': 0.009,
        'fear': 0.003,
        'joy': 0.893,
        'sadness': 0.005,
        'surprise': 0.028,
        'neutral': 0.062
    },
    'model_predictions': {
        'vgg16': 'joy',
        'resnet50': 'joy',
        'custom_cnn': 'joy'
    },
    'processing_time': 2.34
}
```

**full_prediction(image_path: str) → Dict**

Complete autism detection and emotion recognition.

```python
result = inference.full_prediction('path/to/image.jpg')

# Returns:
{
    'image_path': 'path/to/image.jpg',
    'face_detected': True,
    'autism': {
        'probability': 0.783,
        'confidence': 0.945,
        'risk_level': 'medium-high',
        'model_breakdown': {...}
    },
    'emotion': {
        'class': 'joy',
        'confidence': 0.893,
        'all_emotions': {...}
    },
    'recommendations': [
        'Clinical evaluation recommended',
        'Schedule formal ADOS assessment'
    ],
    'processing_time': 2.34,
    'timestamp': '2026-03-19T15:30:00Z'
}
```

**batch_predict(image_dir: str, **kwargs) → List[Dict]**

Process multiple images.

```python
results = inference.batch_predict(
    image_dir='./images/',
    file_pattern='*.jpg',
    return_confidence=True,
    return_attention_map=True
)

# Returns: List of prediction dictionaries
```

### 2. PreprocessingPipeline

Handle image preprocessing and face detection.

#### Initialization

```python
from src.preprocessing import PreprocessingPipeline

preprocessor = PreprocessingPipeline(
    face_detector='mtcnn',  # 'mtcnn' or 'dlib'
    face_aligner='dlib',
    target_size=(224, 224)
)
```

#### Methods

**process_image(image_path: str) → np.ndarray**

Complete preprocessing pipeline.

```python
processed_image = preprocessor.process_image('image.jpg')
# Returns: Normalized numpy array (224, 224, 3), ready for model input
```

**detect_faces(image_path: str) → List[Tuple]**

Detect faces in image.

```python
faces = preprocessor.detect_faces('image.jpg')
# Returns: [(x1, y1, x2, y2), ...] bounding boxes
```

**align_face(image_path: str) → np.ndarray**

Detect and align face.

```python
aligned = preprocessor.align_face('image.jpg')
# Returns: Aligned face image
```

**augment_batch(images: List, n_augmentations: int = 5) → List**

Data augmentation.

```python
augmented = preprocessor.augment_batch(
    images=[img1, img2, img3],
    n_augmentations=5
)
# Returns: Original + 5 augmentations per image
```

### 3. FeatureExtractor

Extract deep learning features.

#### Initialization

```python
from src.feature_extraction import FeatureExtractor

extractor = FeatureExtractor(
    model_type='vgg16',  # 'vgg16', 'resnet50', 'custom_cnn'
    layer_name='features'  # Feature extraction layer
)
```

#### Methods

**extract_features(image: np.ndarray) → np.ndarray**

Extract CNN features.

```python
features = extractor.extract_features(preprocessed_image)
# Returns: Feature vector (flatten)
```

**extract_attention_map(image: np.ndarray) → np.ndarray**

Generate attention/saliency map.

```python
attention = extractor.extract_attention_map(preprocessed_image)
# Returns: Heatmap showing important regions (224, 224)
```

### 4. EnsemblePredictor

Combine predictions from multiple models.

#### Initialization

```python
from src.ensemble import EnsemblePredictor

ensemble = EnsemblePredictor(
    weights={
        'vgg16': 0.4,
        'resnet50': 0.4,
        'custom_cnn': 0.2
    }
)
```

#### Methods

**combine_predictions(predictions_dict: Dict) → Dict**

Ensemble multiple model predictions.

```python
combined = ensemble.combine_predictions({
    'vgg16': 0.78,
    'resnet50': 0.81,
    'custom_cnn': 0.759
})

# Returns:
{
    'ensemble_prediction': 0.783,
    'confidence': 0.945,
    'variance': 0.0024
}
```

---

## REST ENDPOINTS

### Predict Autism

**POST** `/predict/autism`

Request:
```json
{
    "image_path": "/path/to/image.jpg",
    "return_explanation": true
}
```

Response:
```json
{
    "status": "success",
    "data": {
        "autism_probability": 0.783,
        "confidence": 0.945,
        "risk_level": "medium-high",
        "model_breakdown": {...}
    },
    "processing_time": 2.34
}
```

### Predict Emotion

**POST** `/predict/emotion`

Request:
```json
{
    "image_path": "/path/to/image.jpg"
}
```

Response:
```json
{
    "status": "success",
    "data": {
        "emotion_class": "joy",
        "confidence": 0.893,
        "all_emotions": {...}
    },
    "processing_time": 2.34
}
```

### Full Prediction

**POST** `/predict/full`

Request:
```json
{
    "image_path": "/path/to/image.jpg",
    "return_attention_map": true,
    "return_recommendations": true
}
```

Response:
```json
{
    "status": "success",
    "data": {
        "autism": {...},
        "emotion": {...},
        "attention_map": "data:image/png;base64,...",
        "recommendations": [...]
    },
    "processing_time": 2.34
}
```

### Batch Processing

**POST** `/predict/batch`

Request:
```json
{
    "image_directory": "/path/to/images/",
    "file_pattern": "*.jpg",
    "export_format": "json"
}
```

Response:
```json
{
    "status": "success",
    "data": {
        "total_processed": 10,
        "successful": 10,
        "failed": 0,
        "results": [...],
        "export_url": "/downloads/results_20260319_153000.json"
    }
}
```

### Model Information

**GET** `/models/info`

Response:
```json
{
    "models": {
        "autism_detection": {
            "vgg16": {
                "version": "1.0",
                "accuracy": 0.912,
                "parameters": 15300000
            },
            ...
        }
    }
}
```

---

## DATA STRUCTURES

### Prediction Result

```python
{
    'image_path': str,
    'face_detected': bool,
    'autism': {
        'probability': float,        # 0-1
        'confidence': float,         # 0-1
        'risk_level': str,          # 'low', 'medium', 'high'
        'confidence_interval': [float, float],  # 95% CI
        'model_predictions': {
            'vgg16': float,
            'resnet50': float,
            'custom_cnn': float
        },
        'processing_time': float
    },
    'emotion': {
        'class': str,               # emotion category
        'confidence': float,        # 0-1
        'all_emotions': {
            'anger': float,
            'fear': float,
            'joy': float,
            'sadness': float,
            'surprise': float,
            'neutral': float
        },
        'model_predictions': {
            'vgg16': str,
            'resnet50': str,
            'custom_cnn': str
        }
    },
    'recommendations': List[str],
    'timestamp': str,
    'metadata': {
        'age_estimate': int,
        'gender_estimate': str,
        'lighting_quality': str
    }
}
```

### Error Response

```python
{
    'status': 'error',
    'error_code': int,          # 400, 404, 500, etc.
    'error_message': str,
    'details': {
        'field': str,           # which field caused error
        'reason': str
    }
}
```

---

## ERROR HANDLING

### Error Codes

| Code | Error | Description |
|------|-------|-------------|
| 400 | BadRequest | Invalid input parameters |
| 401 | Unauthorized | Missing or invalid API key |
| 404 | NotFound | Image file not found |
| 413 | PayloadTooLarge | Image exceeds size limit |
| 500 | InternalError | Server processing error |
| 503 | ServiceUnavailable | Model loading failed |

### Python Exception Handling

```python
from src.inference import InferencePipeline
from src.exceptions import (
    FaceNotDetectedError,
    ImageProcessingError,
    ModelLoadError
)

try:
    result = inference.full_prediction('image.jpg')
except FaceNotDetectedError as e:
    print(f"No face detected: {e}")
except ImageProcessingError as e:
    print(f"Processing error: {e}")
except ModelLoadError as e:
    print(f"Model error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

---

## EXAMPLES

### Example 1: Single Image Prediction (Python)

```python
from src.inference import InferencePipeline
import json

# Initialize
pipeline = InferencePipeline()

# Predict
result = pipeline.full_prediction('patient_image.jpg')

# Access results
if result['face_detected']:
    autism_prob = result['autism']['probability']
    emotion = result['emotion']['class']
    
    print(f"Autism Probability: {autism_prob:.1%}")
    print(f"Emotion: {emotion}")
    print(f"Risk Level: {result['autism']['risk_level']}")
    
    # Export
    with open('prediction.json', 'w') as f:
        json.dump(result, f, indent=2)
else:
    print("No face detected in image")
```

### Example 2: Batch Processing

```python
from src.inference import InferencePipeline
import pandas as pd

pipeline = InferencePipeline()

# Process folder
results = pipeline.batch_predict(
    image_dir='./patient_images/',
    file_pattern='*.jpg'
)

# Convert to DataFrame
df = pd.DataFrame([
    {
        'patient_id': r['image_path'].split('/')[-1],
        'autism_prob': r['autism']['probability'],
        'emotion': r['emotion']['class'],
        'risk_level': r['autism']['risk_level']
    }
    for r in results
])

# Export
df.to_csv('predictions.csv', index=False)
print(f"Processed {len(results)} images")
```

### Example 3: REST API Usage

```bash
# Single prediction
curl -X POST http://localhost:8000/api/v1/predict/full \
  -H "Authorization: Bearer API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "image_path": "/path/to/image.jpg",
    "return_attention_map": true
  }'

# Batch processing
curl -X POST http://localhost:8000/api/v1/predict/batch \
  -H "Authorization: Bearer API_KEY" \
  -F "images=@image1.jpg" \
  -F "images=@image2.jpg" \
  -F "export_format=json"
```

### Example 4: Patient Tracking

```python
from src.inference import InferencePipeline
from src.database import PatientDatabase

pipeline = InferencePipeline()
db = PatientDatabase()

# Register patient
patient_id = db.register_patient({
    'name': 'John Doe',
    'age': 8,
    'gender': 'M'
})

# Analyze image
result = pipeline.full_prediction('patient_image.jpg')

# Store result
db.store_prediction(patient_id, result)

# Get history
history = db.get_patient_history(patient_id)

# Analyze trends
for record in history:
    print(f"Date: {record['timestamp']}")
    print(f"Autism Prob: {record['autism_probability']}")
    print(f"Emotion: {record['emotion']}")
```

### Example 5: Custom Model Integration

```python
from src.model_builder import ModelBuilder
from src.training import ModelTrainer

# Build custom model
model = ModelBuilder.build_custom_cnn(input_shape=(224, 224, 3))

# Train on custom data
trainer = ModelTrainer(model, config={
    'epochs': 50,
    'batch_size': 32,
    'learning_rate': 0.001
})

# Train
trainer.train(
    train_data='./custom_data/train/',
    val_data='./custom_data/val/'
)

# Save
trainer.save_model('./models/custom_cnn_v2.h5')
```

---

## PERFORMANCE TIPS

1. **Batch Processing:** Use batch_predict() for multiple images
2. **GPU Acceleration:** Ensure NVIDIA drivers installed for speedup
3. **Caching:** Results are cached automatically
4. **Timeout Settings:** Adjust for slow networks

```python
# Slow network
pipeline = InferencePipeline(timeout=60)

# Fast batch processing
results = pipeline.batch_predict(
    image_dir='./images/',
    batch_size=64,  # Increase for GPU
    num_workers=4
)
```

---

## SUPPORT

- **Documentation:** See full project report
- **Issues:** Check GitHub issues
- **Email:** support@autismdetection.com

---

**API Version:** 1.0  
**Last Updated:** March 19, 2026
