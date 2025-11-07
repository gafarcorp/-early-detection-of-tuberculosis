import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import StratifiedKFold
import os
import json
import time
from datetime import datetime
import pandas as pd
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, 
    TensorBoard, CSVLogger, LearningRateScheduler
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

class TBTrainingPipeline:
    def __init__(self, model, model_name="TB_Detection_Model"):
        self.model = model
        self.model_name = model_name
        self.history = None
        self.training_time = None
        self.callbacks = []
        self.best_model_path = None
        
        # Create directories for saving models and logs
        self.checkpoint_dir = f"checkpoints/{model_name}"
        self.logs_dir = f"logs/{model_name}"
        self.results_dir = f"results/{model_name}"
        
        for directory in [self.checkpoint_dir, self.logs_dir, self.results_dir]:
            os.makedirs(directory, exist_ok=True)
    
    def setup_callbacks(self, patience=10, min_lr=1e-7, factor=0.5):
        """Setup training callbacks"""
        
        # Model checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, "best_model.h5")
        checkpoint_callback = ModelCheckpoint(
            checkpoint_path,
            monitor='val_auc',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_auc',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        )
        
        # Learning rate reduction
        lr_scheduler = ReduceLROnPlateau(
            monitor='val_loss',
            factor=factor,
            patience=patience//2,
            min_lr=min_lr,
            verbose=1
        )
        
        # TensorBoard logging
        log_dir = os.path.join(self.logs_dir, datetime.now().strftime("%Y%m%d-%H%M%S"))
        tensorboard = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True
        )
        
        # CSV Logger
        csv_logger = CSVLogger(
            os.path.join(self.logs_dir, "training_log.csv")
        )
        
        self.callbacks = [
            checkpoint_callback,
            early_stopping,
            lr_scheduler,
            tensorboard,
            csv_logger
        ]
        
        self.best_model_path = checkpoint_path
        
        return self.callbacks
    
    def train_model(self, train_generator, val_generator, epochs=100, 
                   steps_per_epoch=None, validation_steps=None, 
                   class_weights=None, verbose=1):
        """Train the model with given generators"""
        
        print(f"Starting training for {self.model_name}...")
        start_time = time.time()
        
        # Setup callbacks
        self.setup_callbacks()
        
        # Calculate steps if not provided
        if steps_per_epoch is None:
            steps_per_epoch = len(train_generator)
        if validation_steps is None:
            validation_steps = len(val_generator)
        
        # Train the model
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=val_generator,
            validation_steps=validation_steps,
            callbacks=self.callbacks,
            class_weight=class_weights,
            verbose=verbose
        )
        
        end_time = time.time()
        self.training_time = end_time - start_time
        
        print(f"Training completed in {self.training_time:.2f} seconds")
        print(f"Best model saved at: {self.best_model_path}")
        
        return self.history
    
    def train_with_cross_validation(self, X, y, n_splits=5, epochs=50, 
                                   batch_size=32, verbose=1):
        """Train model using k-fold cross-validation"""
        
        print(f"Starting {n_splits}-fold cross-validation...")
        
        # Create stratified k-fold
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        fold_histories = []
        fold_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\nTraining fold {fold + 1}/{n_splits}")
            
            # Split data
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Create data generators
            train_datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                horizontal_flip=True,
                zoom_range=0.2,
                fill_mode='nearest'
            )
            
            val_datagen = ImageDataGenerator()
            
            train_generator = train_datagen.flow(
                X_train, y_train, batch_size=batch_size, shuffle=True
            )
            val_generator = val_datagen.flow(
                X_val, y_val, batch_size=batch_size, shuffle=False
            )
            
            # Setup callbacks for this fold
            fold_checkpoint_path = os.path.join(
                self.checkpoint_dir, f"fold_{fold+1}_best_model.h5"
            )
            
            fold_callbacks = [
                ModelCheckpoint(
                    fold_checkpoint_path,
                    monitor='val_auc',
                    save_best_only=True,
                    mode='max',
                    verbose=1
                ),
                EarlyStopping(
                    monitor='val_auc',
                    patience=10,
                    restore_best_weights=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-7,
                    verbose=1
                )
            ]
            
            # Train model for this fold
            fold_history = self.model.fit(
                train_generator,
                steps_per_epoch=len(train_generator),
                epochs=epochs,
                validation_data=val_generator,
                validation_steps=len(val_generator),
                callbacks=fold_callbacks,
                verbose=verbose
            )
            
            fold_histories.append(fold_history)
            
            # Evaluate on validation set
            val_loss, val_accuracy, val_precision, val_recall, val_auc = self.model.evaluate(
                val_generator, verbose=0
            )
            
            fold_scores.append({
                'fold': fold + 1,
                'val_loss': val_loss,
                'val_accuracy': val_accuracy,
                'val_precision': val_precision,
                'val_recall': val_recall,
                'val_auc': val_auc
            })
            
            print(f"Fold {fold + 1} - AUC: {val_auc:.4f}, Accuracy: {val_accuracy:.4f}")
        
        # Calculate average scores
        avg_scores = pd.DataFrame(fold_scores).mean()
        print(f"\nCross-validation results:")
        print(f"Average AUC: {avg_scores['val_auc']:.4f} ± {pd.DataFrame(fold_scores).std()['val_auc']:.4f}")
        print(f"Average Accuracy: {avg_scores['val_accuracy']:.4f} ± {pd.DataFrame(fold_scores).std()['val_accuracy']:.4f}")
        
        return fold_histories, fold_scores
    
    def plot_training_history(self, save_plot=True):
        """Plot training history"""
        
        if self.history is None:
            print("No training history available. Train the model first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot training & validation accuracy
        axes[0, 0].plot(self.history.history['accuracy'])
        axes[0, 0].plot(self.history.history['val_accuracy'])
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend(['Train', 'Validation'])
        axes[0, 0].grid(True)
        
        # Plot training & validation loss
        axes[0, 1].plot(self.history.history['loss'])
        axes[0, 1].plot(self.history.history['val_loss'])
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].legend(['Train', 'Validation'])
        axes[0, 1].grid(True)
        
        # Plot training & validation AUC
        if 'auc' in self.history.history:
            axes[1, 0].plot(self.history.history['auc'])
            axes[1, 0].plot(self.history.history['val_auc'])
            axes[1, 0].set_title('Model AUC')
            axes[1, 0].set_ylabel('AUC')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].legend(['Train', 'Validation'])
            axes[1, 0].grid(True)
        
        # Plot training & validation precision
        if 'precision' in self.history.history:
            axes[1, 1].plot(self.history.history['precision'])
            axes[1, 1].plot(self.history.history['val_precision'])
            axes[1, 1].set_title('Model Precision')
            axes[1, 1].set_ylabel('Precision')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].legend(['Train', 'Validation'])
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = os.path.join(self.results_dir, "training_history.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to: {plot_path}")
        
        plt.show()
        
        return fig
    
    def evaluate_model(self, test_generator, save_results=True):
        """Evaluate model on test set"""
        
        print("Evaluating model on test set...")
        
        # Get predictions
        y_pred = self.model.predict(test_generator)
        y_true = test_generator.classes
        
        # Convert predictions to binary
        y_pred_binary = (y_pred > 0.5).astype(int)
        
        # Calculate metrics
        test_loss, test_accuracy, test_precision, test_recall, test_auc = self.model.evaluate(
            test_generator, verbose=0
        )
        
        # Classification report
        class_report = classification_report(
            y_true, y_pred_binary, 
            target_names=['Normal', 'Tuberculosis'],
            output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(y_true, y_pred_binary)
        
        # ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc = auc(fpr, tpr)
        
        # Print results
        print(f"\nTest Results:")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Precision: {test_precision:.4f}")
        print(f"Test Recall: {test_recall:.4f}")
        print(f"Test AUC: {test_auc:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_true, y_pred_binary, target_names=['Normal', 'Tuberculosis']))
        
        # Save results
        if save_results:
            results = {
                'test_loss': test_loss,
                'test_accuracy': test_accuracy,
                'test_precision': test_precision,
                'test_recall': test_recall,
                'test_auc': test_auc,
                'roc_auc': roc_auc,
                'classification_report': class_report,
                'confusion_matrix': conf_matrix.tolist(),
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist()
            }
            
            results_path = os.path.join(self.results_dir, "test_results.json")
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=4)
            
            print(f"Test results saved to: {results_path}")
        
        return {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_auc': test_auc,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'fpr': fpr,
            'tpr': tpr,
            'roc_auc': roc_auc
        }
    
    def plot_evaluation_results(self, evaluation_results, save_plot=True):
        """Plot evaluation results"""
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot confusion matrix
        conf_matrix = evaluation_results['confusion_matrix']
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Normal', 'Tuberculosis'],
                   yticklabels=['Normal', 'Tuberculosis'],
                   ax=axes[0])
        axes[0].set_title('Confusion Matrix')
        axes[0].set_ylabel('True Label')
        axes[0].set_xlabel('Predicted Label')
        
        # Plot ROC curve
        fpr = evaluation_results['fpr']
        tpr = evaluation_results['tpr']
        roc_auc = evaluation_results['roc_auc']
        
        axes[1].plot(fpr, tpr, color='darkorange', lw=2,
                    label=f'ROC curve (AUC = {roc_auc:.4f})')
        axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[1].set_xlim([0.0, 1.0])
        axes[1].set_ylim([0.0, 1.05])
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curve')
        axes[1].legend(loc="lower right")
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = os.path.join(self.results_dir, "evaluation_results.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Evaluation results plot saved to: {plot_path}")
        
        plt.show()
        
        return fig
    
    def save_model(self, model_path=None):
        """Save the trained model"""
        
        if model_path is None:
            model_path = os.path.join(self.results_dir, "final_model.h5")
        
        self.model.save(model_path)
        print(f"Model saved to: {model_path}")
        
        return model_path
    
    def load_model(self, model_path):
        """Load a trained model"""
        
        self.model = tf.keras.models.load_model(model_path)
        print(f"Model loaded from: {model_path}")
        
        return self.model
    
    def get_training_summary(self):
        """Get training summary"""
        
        if self.history is None:
            print("No training history available.")
            return None
        
        summary = {
            'model_name': self.model_name,
            'training_time': self.training_time,
            'total_epochs': len(self.history.history['loss']),
            'best_epoch': np.argmin(self.history.history['val_loss']) + 1,
            'final_train_loss': self.history.history['loss'][-1],
            'final_val_loss': self.history.history['val_loss'][-1],
            'final_train_accuracy': self.history.history['accuracy'][-1],
            'final_val_accuracy': self.history.history['val_accuracy'][-1],
            'best_val_auc': max(self.history.history['val_auc']) if 'val_auc' in self.history.history else None
        }
        
        return summary

class LearningRateScheduler:
    """Custom learning rate scheduler"""
    
    @staticmethod
    def exponential_decay(epoch, initial_lr=0.001, decay_rate=0.95):
        """Exponential decay learning rate schedule"""
        return initial_lr * (decay_rate ** epoch)
    
    @staticmethod
    def cosine_annealing(epoch, total_epochs, initial_lr=0.001, min_lr=1e-7):
        """Cosine annealing learning rate schedule"""
        return min_lr + (initial_lr - min_lr) * (1 + np.cos(np.pi * epoch / total_epochs)) / 2
    
    @staticmethod
    def step_decay(epoch, initial_lr=0.001, drop_rate=0.5, epochs_drop=10):
        """Step decay learning rate schedule"""
        return initial_lr * (drop_rate ** (epoch // epochs_drop))

if __name__ == "__main__":
    print("TB Training Pipeline initialized successfully!")
    print("This module provides comprehensive training capabilities for TB detection models.")
    print("\nAvailable classes:")
    print("- TBTrainingPipeline: Main training pipeline")
    print("- LearningRateScheduler: Custom learning rate scheduling")
    print("\nExample usage:")
    print("pipeline = TBTrainingPipeline(model, 'TB_Custom_CNN')")
    print("history = pipeline.train_model(train_generator, val_generator)")
    print("results = pipeline.evaluate_model(test_generator)")