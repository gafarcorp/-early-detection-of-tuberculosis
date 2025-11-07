import os
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.utils import shuffle
import matplotlib.pyplot as plt
import seaborn as sns

class TBDataPreprocessor:
    def __init__(self, img_size=(224, 224), batch_size=32):
        self.img_size = img_size
        self.batch_size = batch_size
        self.data_dir = "dataset"
        self.normal_dir = os.path.join(self.data_dir, "Normal")
        self.tb_dir = os.path.join(self.data_dir, "Tuberculosis")
        
    def load_dataset(self):
        """Load and preprocess the TB dataset"""
        print("Loading TB dataset...")
        
        # Initialize lists to store images and labels
        images = []
        labels = []
        
        # Load Normal images
        print(f"Loading Normal images from {self.normal_dir}")
        normal_images = os.listdir(self.normal_dir)
        for img_name in normal_images:
            if img_name.endswith('.png'):
                img_path = os.path.join(self.normal_dir, img_name)
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, self.img_size)
                        img = img / 255.0  # Normalize pixel values
                        img = np.expand_dims(img, axis=-1)  # Add channel dimension
                        images.append(img)
                        labels.append(0)  # 0 for Normal
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        # Load Tuberculosis images
        print(f"Loading Tuberculosis images from {self.tb_dir}")
        tb_images = os.listdir(self.tb_dir)
        for img_name in tb_images:
            if img_name.endswith('.png'):
                img_path = os.path.join(self.tb_dir, img_name)
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, self.img_size)
                        img = img / 255.0  # Normalize pixel values
                        img = np.expand_dims(img, axis=-1)  # Add channel dimension
                        images.append(img)
                        labels.append(1)  # 1 for Tuberculosis
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        # Convert to numpy arrays
        images = np.array(images)
        labels = np.array(labels)
        
        print(f"Dataset loaded successfully!")
        print(f"Total images: {len(images)}")
        print(f"Normal images: {np.sum(labels == 0)}")
        print(f"TB images: {np.sum(labels == 1)}")
        
        return images, labels
    
    def create_data_augmentation(self):
        """Create data augmentation generator for medical images"""
        datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            fill_mode='nearest',
            validation_split=0.2
        )
        return datagen
    
    def preprocess_images(self, images):
        """Apply preprocessing to images"""
        processed_images = []
        
        for img in images:
            # Apply histogram equalization for better contrast
            img_uint8 = (img * 255).astype(np.uint8)
            img_equalized = cv2.equalizeHist(img_uint8.squeeze())
            img_equalized = img_equalized.astype(np.float32) / 255.0
            img_equalized = np.expand_dims(img_equalized, axis=-1)
            processed_images.append(img_equalized)
        
        return np.array(processed_images)
    
    def split_dataset(self, images, labels, test_size=0.2, val_size=0.2, random_state=42):
        """Split dataset into train, validation, and test sets"""
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            images, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
        
        # Second split: separate train and validation sets
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
        )
        
        print(f"Dataset split completed:")
        print(f"Training set: {len(X_train)} samples")
        print(f"Validation set: {len(X_val)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def create_balanced_dataset(self, images, labels):
        """Create balanced dataset by oversampling minority class"""
        from sklearn.utils import resample
        
        # Separate classes
        normal_indices = np.where(labels == 0)[0]
        tb_indices = np.where(labels == 1)[0]
        
        normal_images = images[normal_indices]
        tb_images = images[tb_indices]
        normal_labels = labels[normal_indices]
        tb_labels = labels[tb_indices]
        
        # Determine majority and minority classes
        if len(normal_images) > len(tb_images):
            majority_images, majority_labels = normal_images, normal_labels
            minority_images, minority_labels = tb_images, tb_labels
        else:
            majority_images, majority_labels = tb_images, tb_labels
            minority_images, minority_labels = normal_images, normal_labels
        
        # Oversample minority class
        minority_oversampled, minority_labels_oversampled = resample(
            minority_images, minority_labels,
            replace=True,
            n_samples=len(majority_images),
            random_state=42
        )
        
        # Combine balanced dataset
        balanced_images = np.concatenate([majority_images, minority_oversampled])
        balanced_labels = np.concatenate([majority_labels, minority_labels_oversampled])
        
        # Shuffle the balanced dataset
        balanced_images, balanced_labels = shuffle(balanced_images, balanced_labels, random_state=42)
        
        print(f"Balanced dataset created:")
        print(f"Total samples: {len(balanced_images)}")
        print(f"Class distribution: {np.bincount(balanced_labels)}")
        
        return balanced_images, balanced_labels
    
    def visualize_dataset(self, images, labels, num_samples=8):
        """Visualize sample images from the dataset"""
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        
        # Get random samples from each class
        normal_indices = np.where(labels == 0)[0]
        tb_indices = np.where(labels == 1)[0]
        
        for i in range(num_samples // 2):
            # Normal samples
            if i < len(normal_indices):
                normal_idx = np.random.choice(normal_indices)
                axes[i].imshow(images[normal_idx].squeeze(), cmap='gray')
                axes[i].set_title('Normal')
                axes[i].axis('off')
            
            # TB samples
            if i < len(tb_indices):
                tb_idx = np.random.choice(tb_indices)
                axes[i + num_samples // 2].imshow(images[tb_idx].squeeze(), cmap='gray')
                axes[i + num_samples // 2].set_title('Tuberculosis')
                axes[i + num_samples // 2].axis('off')
        
        plt.tight_layout()
        plt.savefig('dataset_samples.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_class_weights(self, labels):
        """Calculate class weights for imbalanced dataset"""
        from sklearn.utils.class_weight import compute_class_weight
        
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(labels),
            y=labels
        )
        
        class_weight_dict = dict(enumerate(class_weights))
        print(f"Class weights: {class_weight_dict}")
        
        return class_weight_dict

if __name__ == "__main__":
    # Example usage
    preprocessor = TBDataPreprocessor(img_size=(224, 224))
    
    # Load dataset
    images, labels = preprocessor.load_dataset()
    
    # Visualize samples
    preprocessor.visualize_dataset(images, labels)
    
    # Preprocess images
    processed_images = preprocessor.preprocess_images(images)
    
    # Create balanced dataset
    balanced_images, balanced_labels = preprocessor.create_balanced_dataset(processed_images, labels)
    
    # Split dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.split_dataset(balanced_images, balanced_labels)
    
    # Get class weights
    class_weights = preprocessor.get_class_weights(y_train)
    
    print("Data preprocessing completed successfully!")