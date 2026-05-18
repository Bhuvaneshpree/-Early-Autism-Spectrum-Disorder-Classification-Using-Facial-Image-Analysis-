# QUICK START GUIDE
## Autism Emotion Recognition Detection System

---

## ⚡ 5-MINUTE QUICK START

### Prerequisites
- Python 3.8+
- 8GB RAM minimum
- 10GB free disk space

### Step 1: Install (2 minutes)

```bash
# Create and activate environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Download Models (2 minutes)

```bash
# Models are pre-trained and included in /models/ directory
# If missing, download using:
python scripts/download_models.py
```

### Step 3: Run Application (1 minute)

```bash
streamlit run app/streamlit_app.py
```

**Open browser to:** `http://localhost:8501`

---

## 🎯 USING THE APPLICATION

### Single Image Prediction

1. **Upload Image**
   - Click "Upload Image" button
   - Select JPG/PNG file (preferably frontal face)
   - Wait for face detection

2. **View Results**
   - **Autism Detection Probability** (0-100%)
   - **Emotion Classification** (6 categories)
   - **Confidence Scores** for each prediction
   - **Risk Level** indication (Low/Medium/High)

3. **Interpretation Guide**
   - **Probability > 75%**: High likelihood, recommend clinical evaluation
   - **Probability 50-75%**: Medium likelihood, requires further assessment
   - **Probability < 50%**: Lower probability, but not definitive

### Batch Processing

1. **Go to Batch Processing Tab**
2. **Select Folder** with multiple images
3. **Processing Options:**
   - Select models to use
   - Choose export format (CSV, JSON, PDF)
   - Set confidence threshold

4. **Download Results**
   - Results exported automatically
   - Includes batch summary report

### View Patient History

1. **Open Patient History Tab**
2. **Search by Patient ID**
3. **View longitudinal trends**
4. **Compare predictions over time**

---

## 💻 USING VIA PYTHON API

### Basic Usage

```python
from src.inference import InferencePipeline

# Initialize inference
pipeline = InferencePipeline(
    model_paths={
        'vgg16_autism': 'models/autism_detection/vgg16_autism_weights.h5',
        'resnet50_autism': 'models/autism_detection/resnet50_autism_weights.h5',
        'custom_cnn_autism': 'models/autism_detection/custom_cnn_autism_weights.h5',
    }
)

# Make prediction
result = pipeline.full_prediction('path/to/image.jpg')

# Access results
print(f"Autism Probability: {result['autism_probability']:.2%}")
print(f"Emotion: {result['emotion_class']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Risk Level: {result['risk_level']}")
```

### Batch Processing

```python
from src.inference import InferencePipeline
import os

pipeline = InferencePipeline(model_paths={...})

# Process folder
image_dir = './images_to_process/'
results = {}

for image_file in os.listdir(image_dir):
    if image_file.endswith(('.jpg', '.png')):
        image_path = os.path.join(image_dir, image_file)
        results[image_file] = pipeline.full_prediction(image_path)

# Export results
import json
with open('predictions.json', 'w') as f:
    json.dump(results, f, indent=2)
```

### Accessing Individual Models

```python
from src.preprocessing import PreprocessingPipeline
from src.inference import InferencePipeline
from tensorflow.keras.models import load_model

# Load preprocessing
prep = PreprocessingPipeline()
image = prep.process('path/to/image.jpg')

# Load individual models
vgg_model = load_model('models/autism_detection/vgg16_autism_weights.h5')
resnet_model = load_model('models/autism_detection/resnet50_autism_weights.h5')
custom_model = load_model('models/autism_detection/custom_cnn_autism_weights.h5')

# Make predictions
vgg_pred = vgg_model.predict(image.reshape(1, 224, 224, 3))
print(f"VGG16 Autism Probability: {vgg_pred[0][1]:.2%}")
```

---

## 📊 EXAMPLE OUTPUTS

### Example 1: Positive Autism Detection

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AUTISM DETECTION RESULTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Autism Probability: 78.3%
Confidence: 94.5%
Risk Level: MEDIUM-HIGH ⚠️

Model Breakdown:
• VGG16:     78.0% (92% confidence)
• ResNet50:  81.0% (94% confidence)  
• Custom CNN: 75.9% (88% confidence)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EMOTION RECOGNITION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Primary: JOY (89.3%)
Secondary: Neutral (6.2%)
Other: Surprise (2.8%), Anger (0.9%)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RECOMMENDATIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✓ Further clinical evaluation recommended
✓ Schedule formal ADOS assessment
✓ Contact developmental pediatrician
```

### Example 2: Negative Autism Detection

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AUTISM DETECTION RESULTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Non-Autistic Probability: 92.1%
Confidence: 96.2%
Risk Level: LOW ✓

Model Breakdown:
• VGG16:     91.8% (95% confidence)
• ResNet50:  92.5% (97% confidence)
• Custom CNN: 91.8% (93% confidence)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EMOTION RECOGNITION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Primary: JOY (94.2%)
Secondary: Neutral (3.8%)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RECOMMENDATIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✓ No immediate concerns detected
✓ System confidence is HIGH
✓ Regular developmental monitoring recommended
```

---

## 🔧 CONFIGURATION TIPS

### Customize Thresholds

Edit `src/config.py`:

```python
# Adjust autism probability thresholds
AUTISM_THRESHOLD_HIGH = 0.80      # Was 0.75
AUTISM_THRESHOLD_MEDIUM = 0.55    # Was 0.50

# Adjust model weights in ensemble
ENSEMBLE_WEIGHTS = {
    'vgg16': 0.5,           # Increase VGG16 weight
    'resnet50': 0.3,
    'custom_cnn': 0.2
}

# Adjust inference parameters
CONFIDENCE_MIN = 0.60    # Minimum confidence to report
EMOTION_TOP_K = 3        # Show top 3 emotions
```

### Change Model Source

```python
# Use different pre-trained models
# In model_builder.py:

from tensorflow.keras.applications import EfficientNetB0

def build_efficientnet_model():
    base_model = EfficientNetB0(weights='imagenet', include_top=False)
    # Add custom layers
    return model
```

---

## 📈 IMPROVING RESULTS

### Input Image Quality

✓ **Good Quality:**
- Frontal face, clearly visible
- Good lighting, minimal shadows
- High resolution (200×200 pixels minimum)
- Clear facial features

✗ **Poor Quality:**
- Blurry or low resolution
- Side profile or extreme angles
- Poor lighting or harsh shadows
- Face partially obscured

### Model Fine-tuning

```bash
# Fine-tune on your specific dataset
python scripts/train_models.py \
    --task autism \
    --model vgg16 \
    --fine_tune \
    --data_dir ./custom_data/ \
    --epochs 50
```

### Data Augmentation

```python
# In src/config.py, increase augmentation
AUGMENTATION_PARAMS = {
    'rotation_range': 20,       # Increase from 15
    'zoom_range': 0.2,          # Increase from 0.1
    'brightness_range': [0.8, 1.2],  # Add brightness variation
    'horizontal_flip': True,
}
```

---

## 🐛 DEBUGGING TIPS

### Enable Verbose Logging

```bash
# Set environment variable
export TF_CPP_MIN_LOG_LEVEL=2    # Only show warnings/errors
export DEBUG_MODE=1               # Enable debug prints

streamlit run app/streamlit_app.py
```

### Check Model Performance

```python
from src.evaluation import ModelEvaluator

evaluator = ModelEvaluator()

# Test on known samples
results = evaluator.evaluate_on_test_set('./data/test/')
print(evaluator.get_metrics_report())
```

### Profile Performance

```bash
# Profile inference speed
python -m cProfile -s cumtime scripts/generate_predictions.py

# Memory profiling
pip install memory-profiler
python -m memory_profiler scripts/generate_predictions.py
```

---

## 📞 SUPPORT & RESOURCES

### Documentation
- **Full Project Report:** `PROJECT_REPORT_COMPLETE.md`
- **API Reference:** `docs/API_REFERENCE.md`
- **Model Details:** `docs/MODEL_DETAILS.md`
- **Troubleshooting:** `docs/TROUBLESHOOTING.md`

### Key Files
```
app/streamlit_app.py          ← Main application
src/inference.py               ← Prediction API
src/preprocessing.py           ← Image preprocessing
models/*/...                   ← Trained model weights
```

### Common Commands

```bash
# Update dependencies
pip install -r requirements.txt --upgrade

# Run tests
pytest tests/

# Generate report
python scripts/create_reports.py

# Backup models
tar -czf models_backup.tar.gz models/

# Clear cache
rm -rf __pycache__
find . -type d -name ".streamlit_cache" -exec rm -rf {} +
```

---

## ✅ CHECKLIST

- [ ] Python 3.8+ installed
- [ ] Virtual environment created & activated
- [ ] Dependencies installed (pip install -r requirements.txt)
- [ ] Models downloaded/verified in `models/` directory
- [ ] Sample image prepared for testing
- [ ] Streamlit application runs without errors
- [ ] Single prediction test successful
- [ ] Results format matches expectations
- [ ] Performance acceptable (<3 seconds per image)

---

## 📝 NEXT STEPS

1. **Explore Web Interface:** Experiment with different images
2. **Review Results:** Understand output formats and interpretations
3. **Read Full Documentation:** `PROJECT_REPORT_COMPLETE.md`
4. **Run Training Script:** `python scripts/train_models.py` (optional)
5. **Integrate into Your Workflow:** Use API or web interface

---

**Need Help?** See `docs/TROUBLESHOOTING.md` or check logs with verbose mode enabled.

**Version:** 1.0 | **Last Updated:** March 19, 2026
