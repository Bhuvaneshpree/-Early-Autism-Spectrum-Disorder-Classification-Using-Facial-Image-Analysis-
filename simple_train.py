import tensorflow as tf
import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

print("🧠 Starting Simple Autism Detection Model Training...")
print(f"TensorFlow version: {tf.__version__}")

# Check if AutismDataset exists
dataset_path = "AutismDataset"
if not os.path.exists(dataset_path):
    print(f"❌ Error: {dataset_path} not found!")
    exit(1)

train_dir = os.path.join(dataset_path, "train")
test_dir = os.path.join(dataset_path, "test")
valid_dir = os.path.join(dataset_path, "valid")

print(f"✅ Dataset found at: {dataset_path}")
print(f"Train dir: {train_dir}")
print(f"Test dir: {test_dir}")
print(f"Valid dir: {valid_dir}")

# Simple data generators
train_gen = ImageDataGenerator(rescale=1./255)
valid_gen = ImageDataGenerator(rescale=1./255)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# Load data
print("📊 Loading training data...")
train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True
)

print("📊 Loading validation data...")
valid_data = valid_gen.flow_from_directory(
    valid_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print(f"Found {train_data.samples} training images")
print(f"Found {valid_data.samples} validation images")
print(f"Classes: {train_data.class_indices}")

# Simple model using MobileNetV2 (lighter than EfficientNet)
print("🏗️ Building model...")
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze base model
base_model.trainable = False

# Add custom head
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation='relu')(x)
x = Dropout(0.2)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("✅ Model compiled successfully!")
print(f"Total parameters: {model.count_params():,}")

# Train for just a few epochs to test
print("🚀 Starting training (5 epochs)...")
history = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=5,
    verbose=1
)

# Save model
model_name = "autism_detection_model.h5"
model.save(model_name)
print(f"✅ Model saved as {model_name}")

print("🎉 Training completed successfully!")