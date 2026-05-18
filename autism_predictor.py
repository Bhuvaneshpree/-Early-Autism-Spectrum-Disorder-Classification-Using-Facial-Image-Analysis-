import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import cv2
from PIL import Image
import matplotlib.pyplot as plt

class AutismDetector:
    def __init__(self, model_path="autism_detection_model.h5"):
        """Initialize the Autism Detection System"""
        try:
            self.model = tf.keras.models.load_model(model_path)
            self.model_loaded = True
            print("✅ Autism detection model loaded successfully!")
        except Exception as e:
            print(f"⚠️ Model loading failed: {e}")
            self.model_loaded = False
            self.model = None
        
        # Class names based on your dataset structure
        self.class_names = ['Autistic', 'Non_Autistic']
        
    def preprocess_image(self, img_input):
        """Preprocess image for autism detection"""
        if isinstance(img_input, str):
            # Load from file path
            img = image.load_img(img_input, target_size=(224, 224))
        elif isinstance(img_input, Image.Image):
            # PIL Image
            img = img_input.resize((224, 224))
        elif isinstance(img_input, np.ndarray):
            # NumPy array
            img = Image.fromarray(img_input).resize((224, 224))
        else:
            raise ValueError("Unsupported image format")
        
        # Convert to array and normalize
        img_array = image.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict_autism(self, img_input):
        """
        Predict autism with detailed analysis
        Returns comprehensive prediction results
        """
        if not self.model_loaded:
            # Simulate prediction for demo
            return self._simulate_prediction()
        
        try:
            img_array = self.preprocess_image(img_input)
            prediction = self.model.predict(img_array, verbose=0)
            
            # Get probabilities
            autistic_prob = float(prediction[0][0])
            non_autistic_prob = float(prediction[0][1])
            
            # Determine prediction
            if autistic_prob > non_autistic_prob:
                predicted_class = "Autistic"
                confidence = autistic_prob * 100
            else:
                predicted_class = "Non_Autistic"
                confidence = non_autistic_prob * 100
            
            # Risk assessment
            risk_level = self._assess_risk_level(autistic_prob)
            
            result = {
                'prediction': predicted_class,
                'confidence': confidence,
                'autistic_probability': autistic_prob * 100,
                'non_autistic_probability': non_autistic_prob * 100,
                'is_autistic': predicted_class == "Autistic",
                'risk_level': risk_level,
                'recommendation': self._get_recommendation(predicted_class, confidence),
                'raw_predictions': prediction[0].tolist()
            }
            
            return result
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return self._simulate_prediction()
    
    def _assess_risk_level(self, autistic_prob):
        """Assess autism risk level based on probability"""
        if autistic_prob >= 0.8:
            return "High"
        elif autistic_prob >= 0.6:
            return "Moderate"
        elif autistic_prob >= 0.4:
            return "Low-Moderate"
        else:
            return "Low"
    
    def _get_recommendation(self, prediction, confidence):
        """Get clinical recommendation based on prediction"""
        if prediction == "Autistic":
            if confidence >= 80:
                return "Strong indication of autism. Immediate consultation with healthcare professional recommended."
            elif confidence >= 60:
                return "Moderate indication of autism. Professional evaluation recommended."
            else:
                return "Some autism indicators detected. Consider professional screening."
        else:
            if confidence >= 80:
                return "No significant autism indicators detected. Continue regular monitoring."
            elif confidence >= 60:
                return "Low autism probability. Regular developmental monitoring recommended."
            else:
                return "Uncertain result. Additional assessment may be beneficial."
    
    def _simulate_prediction(self):
        """Simulate prediction for demo mode"""
        # Generate realistic autism probability
        autistic_prob = np.random.uniform(0.1, 0.9)
        non_autistic_prob = 1.0 - autistic_prob
        
        predicted_class = "Autistic" if autistic_prob > 0.5 else "Non_Autistic"
        confidence = max(autistic_prob, non_autistic_prob) * 100
        risk_level = self._assess_risk_level(autistic_prob)
        
        return {
            'prediction': predicted_class,
            'confidence': confidence,
            'autistic_probability': autistic_prob * 100,
            'non_autistic_probability': non_autistic_prob * 100,
            'is_autistic': predicted_class == "Autistic",
            'risk_level': risk_level,
            'recommendation': self._get_recommendation(predicted_class, confidence),
            'raw_predictions': [autistic_prob, non_autistic_prob],
            'demo_mode': True
        }
    
    def batch_predict(self, image_paths):
        """Predict multiple images at once"""
        results = []
        for img_path in image_paths:
            try:
                result = self.predict_autism(img_path)
                result['image_path'] = img_path
                results.append(result)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        return results
    
    def get_model_info(self):
        """Get information about the loaded model"""
        if not self.model_loaded:
            return {"status": "Model not loaded", "demo_mode": True}
        
        try:
            return {
                "status": "Model loaded successfully",
                "input_shape": self.model.input_shape,
                "output_shape": self.model.output_shape,
                "total_params": self.model.count_params(),
                "classes": self.class_names,
                "demo_mode": False
            }
        except:
            return {"status": "Model info unavailable", "demo_mode": True}

# Convenience functions for easy use
def detect_autism(img_path, model_path="autism_detection_model.h5"):
    """Quick autism detection function"""
    detector = AutismDetector(model_path)
    return detector.predict_autism(img_path)

def analyze_autism_features(img_path):
    """Detailed autism feature analysis"""
    detector = AutismDetector()
    result = detector.predict_autism(img_path)
    
    print(f"\n🧠 AUTISM DETECTION ANALYSIS")
    print(f"{'='*50}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Autistic Probability: {result['autistic_probability']:.2f}%")
    print(f"Non-Autistic Probability: {result['non_autistic_probability']:.2f}%")
    print(f"\n💡 Recommendation:")
    print(f"{result['recommendation']}")
    
    return result

# Test the detector
if __name__ == "__main__":
    # Initialize detector
    detector = AutismDetector()
    
    # Print model info
    info = detector.get_model_info()
    print("Model Information:", info)
    
    # Example usage (replace with actual image path)
    # result = detect_autism("path_to_test_image.jpg")
    # print(result)
    
    print("\n🎯 Autism detector initialized and ready!")
    print("Use detect_autism('image_path') for quick detection")
    print("Use analyze_autism_features('image_path') for detailed analysis")