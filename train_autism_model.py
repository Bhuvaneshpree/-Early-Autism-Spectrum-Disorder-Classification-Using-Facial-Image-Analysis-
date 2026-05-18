import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import numpy as np
import os

# Dataset paths
dataset_path = "AutismDataset"
train_dir = os.path.join(dataset_path, "train")
test_dir = os.path.join(dataset_path, "test") 
valid_dir = os.path.join(dataset_path, "valid")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50

print("🧠 Initializing Autism Detection Training System...")
print(f"Dataset path: {dataset_path}")
print(f"Training directory: {train_dir}")
print(f"Validation directory: {valid_dir}")
print(f"Test directory: {test_dir}")

# Enhanced data augmentation for autism detection
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    shear_range=0.1,
    channel_shift_range=20.0
)

valid_gen = ImageDataGenerator(rescale=1./255)
test_gen = ImageDataGenerator(rescale=1./255)

# Load training data
train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=42
)

# Load validation data
valid_data = valid_gen.flow_from_directory(
    valid_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    seed=42
)

# Load test data
test_data = test_gen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    seed=42
)

print(f"\n📊 Dataset Information:")
print(f"Training samples: {train_data.samples}")
print(f"Validation samples: {valid_data.samples}")
print(f"Test samples: {test_data.samples}")
print(f"Classes: {train_data.class_indices}")
print(f"Number of classes: {train_data.num_classes}")

# Advanced model architecture using EfficientNet
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Fine-tune the last layers for better autism detection
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Custom classification head for autism detection
x = GlobalAveragePooling2D()(base_model.output)
x = BatchNormalization()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.4)(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.2)(x)
output = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# Compile with advanced metrics
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy', 'precision', 'recall']
)

print("\n🏗️ Model Architecture:")
model.summary()

# Advanced callbacks for optimal training
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=4,
        min_lr=1e-8,
        verbose=1
    ),
    ModelCheckpoint(
        'best_autism_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

print("\n🚀 Starting training process...")

# Train the model
history = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Load the best model
model = tf.keras.models.load_model('best_autism_model.h5')

print("\n📈 Evaluating model on test data...")
test_results = model.evaluate(test_data, verbose=1)
test_loss, test_accuracy, test_precision, test_recall = test_results

print(f"\n🎯 Final Test Results:")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"F1-Score: {2 * (test_precision * test_recall) / (test_precision + test_recall):.4f}")

# Save the final model
model.save("autism_detection_model.h5")
print("\n✅ Autism detection model saved as 'autism_detection_model.h5'")

# Plot training history
plt.figure(figsize=(15, 5))

# Plot accuracy
plt.subplot(1, 3, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', color='#00FFFF')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='#FF00FF')
plt.title('Model Accuracy', color='white', fontsize=14)
plt.xlabel('Epoch', color='white')
plt.ylabel('Accuracy', color='white')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot loss
plt.subplot(1, 3, 2)
plt.plot(history.history['loss'], label='Training Loss', color='#00FFFF')
plt.plot(history.history['val_loss'], label='Validation Loss', color='#FF00FF')
plt.title('Model Loss', color='white', fontsize=14)
plt.xlabel('Epoch', color='white')
plt.ylabel('Loss', color='white')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot precision and recall
plt.subplot(1, 3, 3)
plt.plot(history.history['precision'], label='Training Precision', color='#FFFF00')
plt.plot(history.history['recall'], label='Training Recall', color='#FFA500')
plt.plot(history.history['val_precision'], label='Val Precision', color='#00FF00')
plt.plot(history.history['val_recall'], label='Val Recall', color='#FF0000')
plt.title('Precision & Recall', color='white', fontsize=14)
plt.xlabel('Epoch', color='white')
plt.ylabel('Score', color='white')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('autism_training_history.png', facecolor='black', dpi=300)
plt.show()

print("\n📊 Training history plot saved as 'autism_training_history.png'")
print("🎉 Autism detection system training completed successfully!")