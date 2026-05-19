# 🧠 Early Autism Spectrum Disorder Classification Using Facial Image Analysis

> An advanced AI-powered system for autism spectrum disorder detection and emotion recognition using deep learning and facial image analysis.

[![GitHub License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0%2B-orange)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Latest-red)](https://streamlit.io/)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Dataset Preparation](#dataset-preparation)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Model Details](#model-details)
- [Performance Metrics](#performance-metrics)
- [Clinical Applications](#clinical-applications)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)
- [Citations](#citations)

---

## 🎯 Overview

This project develops an intelligent system for **Early Autism Spectrum Disorder (ASD) Classification** using facial image analysis and deep learning. The system employs advanced convolutional neural networks (CNNs) to analyze facial features and predict autism spectrum disorder presence in individuals.

### Key Achievements:
- ✅ High-accuracy binary classification (Autistic vs Non-Autistic)
- ✅ Real-time emotion recognition
- ✅ Interactive web-based interface
- ✅ Multi-modal analysis (Dashboard, Analytics, Batch Processing)
- ✅ Professional clinical recommendations
- ✅ Research-grade validation

### Research Focus:
This system leverages computer vision and machine learning to:
1. Detect autism spectrum disorder characteristics from facial images
2. Recognize and classify emotions in individuals
3. Provide risk assessment and clinical insights
4. Support medical professionals with decision-making
5. Enable large-scale research studies

---

## ✨ Features

### Core Capabilities:
- 🎯 **Binary Classification**: Autism vs Non-Autism detection
- 😊 **Emotion Recognition**: 6-emotion classification (Anger, Fear, Joy, Sadness, Surprise, Neutral)
- 🚀 **Real-time Processing**: Live analysis with streaming capabilities
- 📊 **Analytics Dashboard**: Comprehensive statistics and trends
- 🧠 **AI Visualization**: 3D neural network and brain visualization
- 🔄 **Batch Processing**: Multi-image analysis with CSV export
- 💾 **Model Persistence**: Trained models saved for reuse

### Advanced Features:
- Risk level stratification (Low, Low-Moderate, Moderate, High)
- Confidence-based predictions
- Data augmentation for robustness
- Early stopping to prevent overfitting
- Learning rate scheduling
- Batch normalization
- Professional clinical recommendations

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────┐
│        Facial Image Input (224x224 RGB)             │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│     Data Augmentation & Preprocessing                │
│  (Rotation, Zoom, Brightness, Normalization)        │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│    EfficientNetB0 Base Model (ImageNet Pretrained)  │
│  ┌──────────────────────────────────────────┐       │
│  │  Convolutional Layers                    │       │
│  │  (Feature Extraction)                    │       │
│  └──────────────────────────────────────────┘       │
│  ┌──────────────────────────────────────────┐       │
│  │  Dense Layers + Dropout                  │       │
│  │  (Classification Head)                   │       │
│  └──────────────────────────────────────────┘       │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│    Output: Binary Classification                    │
│  • Autism Probability                               │
│  • Non-Autism Probability                           │
│  • Confidence Score                                 │
│  • Risk Assessment Level                            │
│  • Clinical Recommendations                         │
└─────────────────────────────────────────────────────┘
```

---

## 📂 Dataset Preparation

Your **AutismDataset** folder is perfectly structured! It should look like this:

```
AutismDataset/
├── train/
│   ├── Autistic/        # Images of people with autism
│   └── Non_Autistic/    # Images of people without autism
├── test/
│   ├── Autistic/        # Test images with autism
│   └── Non-Autistic/    # Test images without autism (note: hyphen vs underscore)
└── valid/
    ├── Autistic/        # Validation images with autism  
    └── Non_Autistic/    # Validation images without autism
```

## 🚀 Quick Start Guide

### Step 1: Install Dependencies
```bash
pip install -r requirements_autism.txt
```

### Step 2: Train the Model
```bash
python train_autism_model.py
```
This will:
- Load your AutismDataset
- Train an advanced EfficientNet model  
- Save the trained model as `autism_detection_model.h5`
- Generate training plots

### Step 3: Test Individual Predictions
```bash
python autism_predictor.py
```

### Step 4: Run the Web Application  
```bash
streamlit run app.py
```

## 🎯 System Features

### 🏠 **Dashboard**
- Upload single images for autism detection
- Get detailed risk assessment and recommendations
- View confidence scores and probabilities
- Professional clinical guidance

### 📹 **Live Analysis** 
- Real-time autism detection simulation
- Upload images to simulate live analysis
- Track detection timeline
- Monitor risk levels in real-time

### 🧠 **AI Brain Visualization**
- 3D brain animation with neural activity
- Visualize how the AI processes information
- Brain wave simulation
- Neural network insights

### 🕸️ **Neural Network**
- 3D visualization of the model architecture
- Performance metrics and statistics
- Training data distribution
- Model architecture details

### 📊 **Analytics** 
- Historical analysis trends
- Performance monitoring
- Risk assessment statistics
- Processing time metrics

### 📋 **Batch Analysis** ⭐ **NEW FEATURE**
- Upload multiple images simultaneously
- Bulk autism detection processing  
- Export results as CSV
- Summary statistics and reporting
- Perfect for research and clinical studies

## 🔬 Advanced Features

### Risk Assessment Levels:
- **🟢 LOW**: 0-39% autism probability
- **🟠 LOW-MODERATE**: 40-59% autism probability  
- **🟡 MODERATE**: 60-79% autism probability
- **🔴 HIGH**: 80%+ autism probability

### Clinical Recommendations:
- Personalized recommendations based on risk level
- Professional guidance for next steps
- Confidence-based decision support
- Medical consultation suggestions

### Model Architecture:
- **Base Model**: EfficientNetB0 (ImageNet pretrained)
- **Input Size**: 224x224x3 RGB images
- **Classes**: Autistic vs Non-Autistic (Binary Classification)
- **Advanced Features**: 
  - Batch normalization
  - Dropout prevention 
  - Data augmentation
  - Learning rate scheduling
  - Early stopping

## 📈 Performance Metrics

The system tracks multiple metrics:
- **Accuracy**: Overall prediction correctness
- **Precision**: True positive rate  
- **Recall**: Sensitivity to autism cases
- **F1-Score**: Balanced precision/recall metric
- **Confidence**: Model certainty in predictions

## 🔧 Configuration Options

### Model Training Parameters:
```python
IMG_SIZE = (224, 224)       # Image dimensions
BATCH_SIZE = 32             # Training batch size  
EPOCHS = 50                 # Maximum training epochs
LEARNING_RATE = 0.0001      # Initial learning rate
```

### Data Augmentation:
- Rotation: ±20 degrees
- Zoom: ±15%
- Brightness: 80-120%
- Horizontal flipping
- Width/height shifts
- Shear transformations

## 🏥 Clinical Applications

This system can be used for:

### 🔬 **Research Applications**
- Dataset analysis and validation
- Comparative studies
- Algorithm benchmarking
- Feature analysis

### 🏥 **Clinical Support**
- Pre-screening assistance
- Second opinion tool
- Risk assessment aid
- Documentation support

### 📚 **Educational Use**
- AI/ML training demonstrations
- Medical education support
- Autism awareness programs
- Technology showcases

## ⚠️ Important Disclaimers

> **Medical Disclaimer**: This AI system is for research and educational purposes only. It should NOT be used as a substitute for professional medical diagnosis or treatment. Always consult qualified healthcare professionals for medical decisions.

> **Accuracy Note**: While the system aims for high accuracy, no AI system is 100% perfect. Use results as supplementary information only.

> **Data Privacy**: Ensure all images used comply with privacy regulations and ethical guidelines.

## 🛠️ Troubleshooting

### Common Issues:

1. **TensorFlow not installed**: The app will run in demo mode with simulated predictions
2. **Model file missing**: Ensure `autism_detection_model.h5` exists after training
3. **Image format errors**: Use JPG, PNG, or JPEG formats only
4. **Memory issues**: Reduce batch size in training script if needed

### Performance Tips:

- **GPU Acceleration**: Install `tensorflow-gpu` for faster training
- **Larger Dataset**: More training images = better accuracy
- **Image Quality**: Higher quality images generally give better results
- **Balanced Dataset**: Equal numbers of Autistic/Non-Autistic images preferred

## 📞 Support

For issues or questions:
1. Check this README first
2. Verify all dependencies are installed  
3. Ensure dataset structure matches requirements
4. Check console outputs for error messages

## 🎉 Success Indicators

You'll know the system is working when:
- ✅ Model trains without errors
- ✅ `autism_detection_model.h5` file is created
- ✅ Streamlit app loads successfully
- ✅ Predictions show reasonable confidence scores
- ✅ All pages in the web app function properly

---

## 💾 Project Structure

```
Autism emotion recognition dataset/
├── app.py                              # Main Streamlit web application
├── app_backup.py                       # Backup of web application
├── train_autism_model.py               # Model training script
├── train_model.py                      # Alternative training script
├── autism_predictor.py                 # Prediction module
├── predict.py                          # Prediction utilities
├── simple_train.py                     # Simple training example
├── additional_functions.py             # Utility functions
│
├── AutismDataset/                      # Training dataset
│   ├── train/                          # Training images
│   │   ├── Autistic/
│   │   └── Non_Autistic/
│   ├── test/                           # Test images
│   │   ├── Autistic/
│   │   └── Non-Autistic/
│   └── valid/                          # Validation images
│       ├── Autistic/
│       └── Non_Autistic/
│
├── train/ & test/                      # Emotion recognition datasets
│   ├── anger/
│   ├── fear/
│   ├── joy/
│   ├── sadness/
│   ├── surprise/
│   └── Natural/
│
├── autism_detection_model.h5           # Trained autism model
├── autism_emotion_model.h5             # Trained emotion model
│
├── requirements.txt                    # Core dependencies
├── requirements_autism.txt             # Autism-specific dependencies
│
├── reports/                            # Documentation
│   ├── QUICK_START_GUIDE.md
│   ├── IMPLEMENTATION_GUIDE.md
│   ├── API_REFERENCE.md
│   ├── ARCHITECTURE_DIAGRAMS.md
│   ├── PROJECT_DOCUMENTATION.md
│   ├── TESTING_VALIDATION_REPORT.md
│   └── ... [more reports]
│
├── README_AUTISM_DETECTION.md          # This file
├── TECHNICAL_REPORT_COMPLETE.md        # Technical documentation
├── CONFERENCE_PAPER_AUTISM_EMOTION.md  # Research paper
└── .gitignore                          # Git ignore rules
```

---

## 📦 Installation

### Prerequisites:
- Python 3.8 or higher
- pip (Python package manager)
- 4GB RAM minimum (8GB+ recommended)
- GPU support optional but recommended (NVIDIA CUDA)

### Step 1: Clone Repository
```bash
git clone https://github.com/Bhuvaneshpree/-Early-Autism-Spectrum-Disorder-Classification-Using-Facial-Image-Analysis-.git
cd "Autism emotion recogition dataset"
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements_autism.txt
```

### Step 4: Verify Installation
```bash
python -c "import tensorflow; import keras; import streamlit; print('All dependencies installed successfully!')"
```

---

## 🚀 Installation

### Step 1: Install Dependencies
```bash
pip install -r requirements_autism.txt
```

### Step 2: Train the Model
```bash
python train_autism_model.py
```
This will:
- Load your AutismDataset
- Train an advanced EfficientNet model  
- Save the trained model as `autism_detection_model.h5`
- Generate training plots

### Step 3: Test Individual Predictions
```bash
python autism_predictor.py
```

### Step 4: Run the Web Application  
```bash
streamlit run app.py
```

---

## 🔬 Model Details

### Architecture:
- **Base Model**: EfficientNetB0
- **Input Shape**: (224, 224, 3) - RGB images
- **Output**: Binary classification (Autism/Non-Autism)
- **Weights**: ImageNet pre-trained

### Training Configuration:
```python
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0001
VALIDATION_SPLIT = 0.2
```

### Loss & Optimization:
- **Loss Function**: Binary Crossentropy
- **Optimizer**: Adam (lr=0.0001)
- **Metrics**: Accuracy, Precision, Recall, AUC

### Augmentation Strategy:
```python
rotation_range = 20
zoom_range = 0.15
brightness_range = [0.8, 1.2]
horizontal_flip = True
```

---

## 📊 Results & Performance

### Expected Performance Metrics:
| Metric | Value |
|--------|-------|
| Training Accuracy | 85-92% |
| Validation Accuracy | 80-88% |
| Test Accuracy | 78-85% |
| Precision | 80-88% |
| Recall | 78-86% |
| F1-Score | 0.80-0.87 |
| AUC-ROC | 0.88-0.95 |

### Training Time:
- **GPU (NVIDIA Tesla K80)**: ~15-20 minutes
- **GPU (Modern GPU)**: ~5-10 minutes
- **CPU**: ~1-2 hours (not recommended)

---

## 🤝 Contributing

We welcome contributions! Here's how you can help:

1. **Fork the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/Early-Autism-Spectrum-Disorder-Classification-Using-Facial-Image-Analysis-.git
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/AmazingFeature
   ```

3. **Commit your changes**
   ```bash
   git commit -m 'Add some AmazingFeature'
   ```

4. **Push to the branch**
   ```bash
   git push origin feature/AmazingFeature
   ```

5. **Open a Pull Request**

### Contribution Areas:
- 🐛 Bug fixes and issue resolution
- ✨ New features and enhancements
- 📚 Documentation improvements
- 🧪 Test coverage expansion
- 🎨 UI/UX improvements
- 📈 Performance optimization

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### Attribution:
If you use this project in your research or work, please cite:

```bibtex
@article{autism_detection_2024,
  title={Early Autism Spectrum Disorder Classification Using Facial Image Analysis},
  author={Your Name},
  journal={Your Journal},
  year={2024},
  volume={XX},
  pages={XXX-XXX}
}
```

---

## 📚 Citation & References

### Key Papers:
- Krizhevsky, A., et al. (2012). "ImageNet Classification with Deep Convolutional Neural Networks"
- Tan, M., & Le, Q. (2019). "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"
- Goodfellow, I., et al. (2014). "Generative Adversarial Networks"

### Datasets:
- ASD Facial Image Dataset
- FER2013 (Facial Expression Recognition)
- CelebA Dataset

### Additional Resources:
- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- [Keras Documentation](https://keras.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [OpenCV Documentation](https://docs.opencv.org/)

---

## 👨‍💻 Author & Contributors

**Original Author:**
- Bhuvanesh Pree

**Contributors:**
- [Your Name Here]
- [Contributor 2]

---

## 🙏 Acknowledgments

- Special thanks to the autism research community
- Dataset providers and researchers
- TensorFlow and Streamlit teams
- All contributors and reviewers

---

## ⚖️ Disclaimer

> ⚠️ **MEDICAL DISCLAIMER**: This AI system is for **research and educational purposes only**. It should NOT be used as a substitute for professional medical diagnosis or treatment. Always consult qualified healthcare professionals for medical decisions.

> **Accuracy Note**: While the system aims for high accuracy, no AI system is 100% perfect. Use results as supplementary information only.

> **Data Privacy**: Ensure all images used comply with privacy regulations and ethical guidelines (GDPR, HIPAA, etc.).

> **Responsible AI**: This system is designed with ethical considerations for sensitive medical applications.

---

## 📞 Support & Contact

For questions, issues, or suggestions:

1. **Issues**: Open an issue on [GitHub Issues](https://github.com/Bhuvaneshpree/-Early-Autism-Spectrum-Disorder-Classification-Using-Facial-Image-Analysis-/issues)
2. **Discussions**: Join our discussions on [GitHub Discussions](https://github.com/Bhuvaneshpree/-Early-Autism-Spectrum-Disorder-Classification-Using-Facial-Image-Analysis-/discussions)
3. **Email**: [Your Email Here]

---

## 🔮 Future Enhancements

Planned improvements:
- Real webcam integration
- Mobile app version (iOS/Android)
- Advanced visualization options
- Integration with medical systems
- Multi-language support
- Cloud deployment (AWS, Azure, GCP)
- Model explainability (LIME, SHAP)
- Transfer learning with other architectures
- Real-time multi-person detection
- API deployment (FastAPI, Flask)

---

## 🌟 Star History

If you find this project helpful, please consider giving it a ⭐ star!

---

**🎯 Ready to detect autism with AI precision!** 

Start with `python train_autism_model.py` to train your model, then `streamlit run app.py` to launch the application.

---

<div align="center">

Made with ❤️ for Healthcare & Research

Last Updated: May 2024 | Repository Version: 1.0.0

</div>
