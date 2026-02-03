# Training pipeline and evaluation for sentiment classification models.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import pickle
import json
from datetime import datetime

from data_loader import DataLoader
from models import LSTMSentimentModel, BaselineModel


class ModelTrainer:
    """Handles training and evaluation of sentiment classification models."""
    
    def __init__(self, output_dir="outputs", random_state=42):
        """
        Initialize ModelTrainer.
        
        Args:
            output_dir (str): Directory to save outputs
            random_state (int): Random seed for reproducibility
        """
        self.output_dir = output_dir
        self.random_state = random_state
        self.results = {}
        
        np.random.seed(random_state)
        import tensorflow as tf
        tf.random.set_seed(random_state)
        
        os.makedirs(output_dir, exist_ok=True)
    
    def calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary'),
            'recall': recall_score(y_true, y_pred, average='binary'),
            'f1': f1_score(y_true, y_pred, average='binary')
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name, save_path=None):
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.close()
        return cm
    
    def plot_training_history(self, history, save_path=None):
        """Plot training history for LSTM model."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # loss
        axes[0, 1].plot(history.history['loss'], label='Training Loss')
        axes[0, 1].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # precision
        axes[1, 0].plot(history.history['precision'], label='Training Precision')
        axes[1, 0].plot(history.history['val_precision'], label='Validation Precision')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # recall
        axes[1, 1].plot(history.history['recall'], label='Training Recall')
        axes[1, 1].plot(history.history['val_recall'], label='Validation Recall')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.close()
    
    def train_lstm_model(self, X_train, y_train, X_val, y_val, X_test, y_test,
                        epochs=15, batch_size=32):
        """Train and evaluate LSTM model."""
        print("=" * 50)
        print("TRAINING LSTM MODEL")
        print("=" * 50)
        
        lstm_model = LSTMSentimentModel(
            max_features=10000,
            max_length=500,
            embedding_dim=128,
            lstm_units=64,
            dropout_rate=0.5,
            learning_rate=0.001
        )
        
        lstm_model.build_model()
        print("LSTM model architecture:")
        lstm_model.get_model_summary()
        
        print("\nStarting training...")
        history = lstm_model.train(
            X_train, y_train, X_val, y_val,
            epochs=epochs, batch_size=batch_size,
            early_stopping_patience=3
        )
        
        self.plot_training_history(
            history, 
            save_path=os.path.join(self.output_dir, 'lstm_training_history.png')
        )
        
        print("\nEvaluating LSTM model...")
        test_loss, test_acc, test_precision, test_recall = lstm_model.evaluate(X_test, y_test)
        
        y_pred_proba = lstm_model.predict(X_test).flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        lstm_metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)
        lstm_metrics['test_loss'] = test_loss
        
        self.plot_confusion_matrix(
            y_test, y_pred, "LSTM",
            save_path=os.path.join(self.output_dir, 'lstm_confusion_matrix.png')
        )
        
        print(f"\nLSTM Model Results:")
        for metric, value in lstm_metrics.items():
            print(f"{metric.capitalize()}: {value:.4f}")
        
        model_path = os.path.join("models", "lstm_sentiment_model.h5")
        lstm_model.save_model(model_path)
        
        self.results['lstm'] = lstm_metrics
        return lstm_model, lstm_metrics
    
    def train_baseline_model(self, X_train, y_train, X_val, y_val, X_test, y_test, word_index):
        """Train and evaluate baseline model."""
        print("=" * 50)
        print("TRAINING BASELINE MODEL")
        print("=" * 50)
        
        baseline_model = BaselineModel(max_features=10000, ngram_range=(1, 2))
        
        print("Training baseline logistic regression model...")
        baseline_model.train(X_train, y_train, word_index)
        
        print("Evaluating baseline model on validation set...")
        val_predictions, val_probabilities = baseline_model.predict(X_val, word_index)
        val_metrics = self.calculate_metrics(y_val, val_predictions, val_probabilities)
        
        print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
        
        print("Evaluating baseline model on test set...")
        test_predictions, test_probabilities = baseline_model.predict(X_test, word_index)
        baseline_metrics = self.calculate_metrics(y_test, test_predictions, test_probabilities)
        
        self.plot_confusion_matrix(
            y_test, test_predictions, "Baseline (Logistic Regression)",
            save_path=os.path.join(self.output_dir, 'baseline_confusion_matrix.png')
        )
        
        print(f"\nBaseline Model Results:")
        for metric, value in baseline_metrics.items():
            print(f"{metric.capitalize()}: {value:.4f}")
        
        self.results['baseline'] = baseline_metrics
        return baseline_model, baseline_metrics
    
    def compare_models(self):
        """Compare LSTM and baseline models."""
        if 'lstm' not in self.results or 'baseline' not in self.results:
            print("Both models must be trained before comparison")
            return
        
        print("=" * 50)
        print("MODEL COMPARISON")
        print("=" * 50)
        
        comparison_df = pd.DataFrame({
            'LSTM': self.results['lstm'],
            'Baseline': self.results['baseline']
        })
        
        # Calculate improvement
        improvement = {}
        for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
            if metric in self.results['lstm'] and metric in self.results['baseline']:
                improvement[metric] = (
                    self.results['lstm'][metric] - self.results['baseline'][metric]
                ) * 100
        
        comparison_df['Improvement (%)'] = improvement
        
        print(comparison_df.round(4))
        
        comparison_path = os.path.join(self.output_dir, 'model_comparison.csv')
        comparison_df.to_csv(comparison_path)
        print(f"\nModel comparison saved to {comparison_path}")
        
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        lstm_values = [self.results['lstm'].get(m, 0) for m in metrics_to_plot]
        baseline_values = [self.results['baseline'].get(m, 0) for m in metrics_to_plot]
        
        x = np.arange(len(metrics_to_plot))
        width = 0.35
        
        plt.figure(figsize=(12, 6))
        plt.bar(x - width/2, lstm_values, width, label='LSTM', alpha=0.8)
        plt.bar(x + width/2, baseline_values, width, label='Baseline', alpha=0.8)
        
        plt.xlabel('Metrics')
        plt.ylabel('Score')
        plt.title('Model Performance Comparison')
        plt.xticks(x, [m.replace('_', ' ').title() for m in metrics_to_plot])
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        comparison_plot_path = os.path.join(self.output_dir, 'model_comparison.png')
        plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {comparison_plot_path}")
        plt.close()  
    
    def save_results(self):
        """Save all results to JSON file."""
        results_path = os.path.join(self.output_dir, 'results.json')
        
        self.results['metadata'] = {
            'timestamp': datetime.now().isoformat(),
            'random_state': self.random_state,
            'dataset': 'IMDB Movie Reviews'
        }
        
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"Results saved to {results_path}")


def main():
    """Main training pipeline."""
    print("Starting Sentiment Classification Training Pipeline")
    print("=" * 60)
    
    data_loader = DataLoader(max_features=10000, max_length=500, random_state=42)
    
    X_train, X_val, X_test, y_train, y_val, y_test = data_loader.load_imdb_data()
    
    preprocessing_path = os.path.join("models", "preprocessing_info.pkl")
    data_loader.save_preprocessing_info(preprocessing_path)
    
    trainer = ModelTrainer(output_dir="outputs", random_state=42)
    
    lstm_model, lstm_metrics = trainer.train_lstm_model(
        X_train, y_train, X_val, y_val, X_test, y_test,
        epochs=15, batch_size=32
    )
    
    baseline_model, baseline_metrics = trainer.train_baseline_model(
        X_train, y_train, X_val, y_val, X_test, y_test, 
        data_loader.word_index
    )
    
    trainer.compare_models()
    
    trainer.save_results()
    
    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("Check the 'outputs' directory for:")
    print("- Training history plots")
    print("- Confusion matrices")
    print("- Model comparison")
    print("- Results summary (JSON)")
    print("\nTrained models saved in 'models' directory")


if __name__ == "__main__":
    main()