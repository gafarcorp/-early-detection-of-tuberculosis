import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.calibration import calibration_curve
import pandas as pd
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class TBModelEvaluator:
    def __init__(self, model, model_name="TB_Detection_Model"):
        self.model = model
        self.model_name = model_name
        self.evaluation_results = {}
        self.results_dir = f"results/{model_name}"
        os.makedirs(self.results_dir, exist_ok=True)
    
    def evaluate_model(self, X_test, y_test, batch_size=32, save_results=True):
        """Comprehensive model evaluation"""
        
        print(f"Evaluating {self.model_name}...")
        
        # Get predictions
        y_pred_prob = self.model.predict(X_test, batch_size=batch_size)
        y_pred_binary = (y_pred_prob > 0.5).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred_binary)
        precision = precision_score(y_test, y_pred_binary)
        recall = recall_score(y_test, y_pred_binary)
        f1 = f1_score(y_test, y_pred_binary)
        
        # ROC curve and AUC
        fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_prob)
        roc_auc = auc(fpr, tpr)
        
        # Precision-Recall curve and AUC
        precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, y_pred_prob)
        pr_auc = average_precision_score(y_test, y_pred_prob)
        
        # Classification report
        class_report = classification_report(
            y_test, y_pred_binary,
            target_names=['Normal', 'Tuberculosis'],
            output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(y_test, y_pred_binary)
        
        # Sensitivity and Specificity
        tn, fp, fn, tp = conf_matrix.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Store results
        self.evaluation_results = {
            'model_name': self.model_name,
            'evaluation_date': datetime.now().isoformat(),
            'test_samples': len(y_test),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'roc_thresholds': roc_thresholds.tolist(),
            'precision_curve': precision_curve.tolist(),
            'recall_curve': recall_curve.tolist(),
            'pr_thresholds': pr_thresholds.tolist(),
            'classification_report': class_report,
            'confusion_matrix': conf_matrix.tolist(),
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'y_true': y_test.tolist(),
            'y_pred_prob': y_pred_prob.flatten().tolist(),
            'y_pred_binary': y_pred_binary.flatten().tolist()
        }
        
        # Print summary
        self.print_evaluation_summary()
        
        # Save results
        if save_results:
            self.save_evaluation_results()
        
        return self.evaluation_results
    
    def print_evaluation_summary(self):
        """Print evaluation summary"""
        
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_model() first.")
            return
        
        results = self.evaluation_results
        
        print("\n" + "="*60)
        print(f"EVALUATION SUMMARY - {self.model_name}")
        print("="*60)
        print(f"Test Samples: {results['test_samples']}")
        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall (Sensitivity): {results['recall']:.4f}")
        print(f"F1-Score: {results['f1_score']:.4f}")
        print(f"Specificity: {results['specificity']:.4f}")
        print(f"ROC AUC: {results['roc_auc']:.4f}")
        print(f"PR AUC: {results['pr_auc']:.4f}")
        print("\nConfusion Matrix:")
        conf_matrix = np.array(results['confusion_matrix'])
        print(f"True Negatives: {results['true_negatives']}")
        print(f"False Positives: {results['false_positives']}")
        print(f"False Negatives: {results['false_negatives']}")
        print(f"True Positives: {results['true_positives']}")
        print("="*60)
    
    def save_evaluation_results(self):
        """Save evaluation results to JSON file"""
        
        if not self.evaluation_results:
            print("No evaluation results to save.")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(self.results_dir, f"evaluation_results_{timestamp}.json")
        
        with open(results_file, 'w') as f:
            json.dump(self.evaluation_results, f, indent=4)
        
        print(f"Evaluation results saved to: {results_file}")
    
    def plot_confusion_matrix(self, save_plot=True):
        """Plot confusion matrix"""
        
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_model() first.")
            return
        
        conf_matrix = np.array(self.evaluation_results['confusion_matrix'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Normal', 'Tuberculosis'],
                   yticklabels=['Normal', 'Tuberculosis'])
        plt.title(f'Confusion Matrix - {self.model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_plot:
            plot_path = os.path.join(self.results_dir, "confusion_matrix.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix plot saved to: {plot_path}")
        
        plt.show()
    
    def plot_roc_curve(self, save_plot=True):
        """Plot ROC curve"""
        
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_model() first.")
            return
        
        fpr = np.array(self.evaluation_results['fpr'])
        tpr = np.array(self.evaluation_results['tpr'])
        roc_auc = self.evaluation_results['roc_auc']
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                label='Random classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {self.model_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plot_path = os.path.join(self.results_dir, "roc_curve.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve plot saved to: {plot_path}")
        
        plt.show()
    
    def plot_precision_recall_curve(self, save_plot=True):
        """Plot Precision-Recall curve"""
        
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_model() first.")
            return
        
        precision_curve = np.array(self.evaluation_results['precision_curve'])
        recall_curve = np.array(self.evaluation_results['recall_curve'])
        pr_auc = self.evaluation_results['pr_auc']
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall_curve, precision_curve, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.4f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {self.model_name}')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plot_path = os.path.join(self.results_dir, "precision_recall_curve.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Precision-Recall curve plot saved to: {plot_path}")
        
        plt.show()
    
    def plot_calibration_curve(self, n_bins=10, save_plot=True):
        """Plot calibration curve"""
        
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_model() first.")
            return
        
        y_true = np.array(self.evaluation_results['y_true'])
        y_prob = np.array(self.evaluation_results['y_pred_prob'])
        
        # Calculate calibration
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_prob, n_bins=n_bins
        )
        
        plt.figure(figsize=(8, 6))
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        plt.ylabel('Fraction of Positives')
        plt.xlabel('Mean Predicted Value')
        plt.title(f'Calibration Plot - {self.model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plot_path = os.path.join(self.results_dir, "calibration_curve.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Calibration curve plot saved to: {plot_path}")
        
        plt.show()
    
    def plot_probability_distribution(self, save_plot=True):
        """Plot probability distribution"""
        
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_model() first.")
            return
        
        y_true = np.array(self.evaluation_results['y_true'])
        y_prob = np.array(self.evaluation_results['y_pred_prob'])
        
        # Separate probabilities by class
        normal_probs = y_prob[y_true == 0]
        tb_probs = y_prob[y_true == 1]
        
        plt.figure(figsize=(10, 6))
        plt.hist(normal_probs, bins=30, alpha=0.7, label='Normal', color='blue')
        plt.hist(tb_probs, bins=30, alpha=0.7, label='Tuberculosis', color='red')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title(f'Probability Distribution - {self.model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plot_path = os.path.join(self.results_dir, "probability_distribution.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Probability distribution plot saved to: {plot_path}")
        
        plt.show()
    
    def generate_evaluation_report(self):
        """Generate comprehensive evaluation report"""
        
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_model() first.")
            return
        
        report = f"""
# TB Detection Model Evaluation Report

## Model Information
- Model Name: {self.model_name}
- Evaluation Date: {self.evaluation_results['evaluation_date']}
- Test Samples: {self.evaluation_results['test_samples']}

## Performance Metrics
- Accuracy: {self.evaluation_results['accuracy']:.4f}
- Precision: {self.evaluation_results['precision']:.4f}
- Recall (Sensitivity): {self.evaluation_results['recall']:.4f}
- F1-Score: {self.evaluation_results['f1_score']:.4f}
- Specificity: {self.evaluation_results['specificity']:.4f}
- ROC AUC: {self.evaluation_results['roc_auc']:.4f}
- PR AUC: {self.evaluation_results['pr_auc']:.4f}

## Confusion Matrix
```
True Negatives:  {self.evaluation_results['true_negatives']}
False Positives: {self.evaluation_results['false_positives']}
False Negatives: {self.evaluation_results['false_negatives']}
True Positives:  {self.evaluation_results['true_positives']}
```

## Classification Report
```
Normal:
  Precision: {self.evaluation_results['classification_report']['Normal']['precision']:.4f}
  Recall:    {self.evaluation_results['classification_report']['Normal']['recall']:.4f}
  F1-Score:  {self.evaluation_results['classification_report']['Normal']['f1-score']:.4f}

Tuberculosis:
  Precision: {self.evaluation_results['classification_report']['Tuberculosis']['precision']:.4f}
  Recall:    {self.evaluation_results['classification_report']['Tuberculosis']['recall']:.4f}
  F1-Score:  {self.evaluation_results['classification_report']['Tuberculosis']['f1-score']:.4f}
```

## Clinical Interpretation
- **Sensitivity (Recall):** {self.evaluation_results['sensitivity']:.4f} - Ability to correctly identify TB cases
- **Specificity:** {self.evaluation_results['specificity']:.4f} - Ability to correctly identify normal cases
- **ROC AUC:** {self.evaluation_results['roc_auc']:.4f} - Overall discriminative ability (1.0 = perfect)
- **PR AUC:** {self.evaluation_results['pr_auc']:.4f} - Performance on imbalanced dataset

## Recommendations
1. Model shows {'excellent' if self.evaluation_results['roc_auc'] > 0.9 else 'good' if self.evaluation_results['roc_auc'] > 0.8 else 'moderate'} discriminative ability
2. Sensitivity of {self.evaluation_results['sensitivity']:.4f} indicates {'high' if self.evaluation_results['sensitivity'] > 0.9 else 'moderate' if self.evaluation_results['sensitivity'] > 0.8 else 'low'} ability to detect TB cases
3. Specificity of {self.evaluation_results['specificity']:.4f} indicates {'high' if self.evaluation_results['specificity'] > 0.9 else 'moderate' if self.evaluation_results['specificity'] > 0.8 else 'low'} ability to avoid false positives
"""
        
        # Save report
        report_path = os.path.join(self.results_dir, "evaluation_report.md")
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"Evaluation report saved to: {report_path}")
        
        return report
    
    def plot_all_metrics(self, save_plots=True):
        """Plot all evaluation metrics"""
        
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate_model() first.")
            return
        
        print("Generating all evaluation plots...")
        
        self.plot_confusion_matrix(save_plot=save_plots)
        self.plot_roc_curve(save_plot=save_plots)
        self.plot_precision_recall_curve(save_plot=save_plots)
        self.plot_calibration_curve(save_plot=save_plots)
        self.plot_probability_distribution(save_plot=save_plots)
        
        print("All evaluation plots generated successfully!")
    
    def compare_models(self, other_evaluator, save_comparison=True):
        """Compare this model with another model"""
        
        if not self.evaluation_results or not other_evaluator.evaluation_results:
            print("Both models need to be evaluated first.")
            return
        
        model1_results = self.evaluation_results
        model2_results = other_evaluator.evaluation_results
        model2_name = other_evaluator.model_name
        
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # ROC Curves comparison
        axes[0, 0].plot(model1_results['fpr'], model1_results['tpr'], 
                       label=f"{self.model_name} (AUC = {model1_results['roc_auc']:.4f})")
        axes[0, 0].plot(model2_results['fpr'], model2_results['tpr'], 
                       label=f"{model2_name} (AUC = {model2_results['roc_auc']:.4f})")
        axes[0, 0].plot([0, 1], [0, 1], 'k--', label='Random classifier')
        axes[0, 0].set_xlabel('False Positive Rate')
        axes[0, 0].set_ylabel('True Positive Rate')
        axes[0, 0].set_title('ROC Curves Comparison')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Precision-Recall Curves comparison
        axes[0, 1].plot(model1_results['recall_curve'], model1_results['precision_curve'],
                       label=f"{self.model_name} (AUC = {model1_results['pr_auc']:.4f})")
        axes[0, 1].plot(model2_results['recall_curve'], model2_results['precision_curve'],
                       label=f"{model2_name} (AUC = {model2_results['pr_auc']:.4f})")
        axes[0, 1].set_xlabel('Recall')
        axes[0, 1].set_ylabel('Precision')
        axes[0, 1].set_title('Precision-Recall Curves Comparison')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Metrics comparison bar chart
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'sensitivity', 'specificity']
        model1_values = [model1_results[metric] for metric in metrics]
        model2_values = [model2_results[metric] for metric in metrics]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, model1_values, width, label=self.model_name)
        axes[1, 0].bar(x + width/2, model2_values, width, label=model2_name)
        axes[1, 0].set_xlabel('Metrics')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_title('Metrics Comparison')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(metrics, rotation=45)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Confusion matrices comparison
        conf_matrix1 = np.array(model1_results['confusion_matrix'])
        conf_matrix2 = np.array(model2_results['confusion_matrix'])
        
        axes[1, 1].axis('off')
        axes[1, 1].text(0.1, 0.8, f"{self.model_name} Confusion Matrix:", 
                       fontsize=12, weight='bold', transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.6, f"TN: {model1_results['true_negatives']}, FP: {model1_results['false_positives']}", 
                       fontsize=10, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.5, f"FN: {model1_results['false_negatives']}, TP: {model1_results['true_positives']}", 
                       fontsize=10, transform=axes[1, 1].transAxes)
        
        axes[1, 1].text(0.1, 0.3, f"{model2_name} Confusion Matrix:", 
                       fontsize=12, weight='bold', transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.1, f"TN: {model2_results['true_negatives']}, FP: {model2_results['false_positives']}", 
                       fontsize=10, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.0, f"FN: {model2_results['false_negatives']}, TP: {model2_results['true_positives']}", 
                       fontsize=10, transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        
        if save_comparison:
            comparison_path = os.path.join(self.results_dir, "model_comparison.png")
            plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
            print(f"Model comparison plot saved to: {comparison_path}")
        
        plt.show()
        
        return fig

if __name__ == "__main__":
    print("TB Model Evaluator initialized successfully!")
    print("This module provides comprehensive evaluation capabilities for TB detection models.")
    print("\nAvailable methods:")
    print("- evaluate_model(): Comprehensive model evaluation")
    print("- plot_confusion_matrix(): Plot confusion matrix")
    print("- plot_roc_curve(): Plot ROC curve")
    print("- plot_precision_recall_curve(): Plot PR curve")
    print("- plot_calibration_curve(): Plot calibration curve")
    print("- plot_probability_distribution(): Plot probability distribution")
    print("- generate_evaluation_report(): Generate evaluation report")
    print("- plot_all_metrics(): Generate all evaluation plots")
    print("- compare_models(): Compare with another model")