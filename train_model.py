#!/usr/bin/env python3
"""
Simple training script for TB Detection Model
This script trains the model using your dataset and saves it for use in the web application.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from data_preprocessing import TBDataPreprocessor
from model_architecture import TBDetectionModel
from training_pipeline import TBTrainingPipeline
import matplotlib.pyplot as plt

def main():
    print("Starting TB Detection Model Training...")
    
    # Initialize data preprocessor
    print("Loading and preprocessing data...")
    preprocessor = TBDataPreprocessor(img_size=(224, 224))
    
    # Load the dataset
    X, y = preprocessor.load_dataset()
    
    if X is None or y is None:
        print("Error: Could not load dataset. Please check that your dataset folder contains 'Normal' and 'Tuberculosis' subfolders with images.")
        return
    
    print(f"Dataset loaded successfully!")
    print(f"Total images: {len(X)}")
    print(f"Normal images: {np.sum(y == 0)}")
    print(f"Tuberculosis images: {np.sum(y == 1)}")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    
    print(f"Training set: {len(X_train)} images")
    print(f"Validation set: {len(X_val)} images") 
    print(f"Test set: {len(X_test)} images")
    
    # Create data generators with augmentation for training
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode='nearest'
    )
    
    # No augmentation for validation and test
    val_test_datagen = ImageDataGenerator()
    
    # Create generators
    train_generator = train_datagen.flow(
        X_train, y_train, 
        batch_size=32, 
        shuffle=True
    )
    
    val_generator = val_test_datagen.flow(
        X_val, y_val,
        batch_size=32,
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow(
        X_test, y_test,
        batch_size=32,
        shuffle=False
    )
    
    # Build the model
    print("\nBuilding model...")
    model_builder = TBDetectionModel(input_shape=(224, 224, 1), num_classes=1)
    model = model_builder.build_custom_cnn()
    
    # Compile the model
    model_builder.compile_model(learning_rate=0.001, optimizer='adam')
    
    print("Model built and compiled successfully!")
    model.summary()
    
    # Setup training pipeline
    print("\nSetting up training pipeline...")
    pipeline = TBTrainingPipeline(model, model_name="TB_Detection_Model")
    
    # Train the model
    print("\nStarting training...")
    history = pipeline.train_model(
        train_generator=train_generator,
        val_generator=val_generator,
        epochs=50,  # You can increase this for better results
        steps_per_epoch=len(train_generator),
        validation_steps=len(val_generator),
        verbose=1
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy, test_precision, test_recall, test_auc = model.evaluate(test_generator, steps=len(test_generator))
    
    print(f"Test Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_accuracy:.4f}")
    print(f"  Precision: {test_precision:.4f}")
    print(f"  Recall: {test_recall:.4f}")
    print(f"  AUC: {test_auc:.4f}")
    
    # Save the final model
    final_model_path = "results/TB_Detection_Model/final_model.h5"
    os.makedirs(os.path.dirname(final_model_path), exist_ok=True)
    model.save(final_model_path)
    
    print(f"\nTraining completed!")
    print(f"Final model saved to: {final_model_path}")
    print(f"Training time: {pipeline.training_time:.2f} seconds")
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.plot(history.history['auc'], label='Training AUC')
    plt.plot(history.history['val_auc'], label='Validation AUC')
    plt.title('Model AUC')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('results/TB_Detection_Model/training_history.png')
    print(f"Training history plot saved to: results/TB_Detection_Model/training_history.png")
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)
    print("You can now restart the Flask application and it will use")
    print("the trained model instead of the default untrained model.")
    print("="*50)

if __name__ == "__main__":
    main()