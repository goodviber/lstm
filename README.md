# Sentiment Classification with LSTM

A complete implementation of sentiment classification using LSTM neural networks on the IMDB movie reviews dataset. This project compares LSTM performance against a baseline logistic regression model and provides comprehensive evaluation metrics and visualizations.

## Dataset

**Dataset**: IMDB Movie Reviews  
**Source**: Keras datasets (originally from Stanford)  
**License**: Academic use permitted  
**Task**: Binary sentiment classification (positive/negative)  
**Size**: 50,000 movie reviews (25,000 for training, 25,000 for testing)  
**Preprocessing**: Reviews are tokenized and converted to sequences of word indices  

The dataset contains movie reviews labeled as positive (1) or negative (0) sentiment. Reviews are preprocessed by:
- Converting text to sequences of word indices
- Using the 10,000 most frequent words
- Padding sequences to a maximum length of 500 words

## Project Structure

```
sentiment_classification_lstm/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Data loading and preprocessing
│   ├── models.py           # LSTM and baseline model definitions
│   └── train.py            # Training pipeline and evaluation
├── models/                 # Saved models and preprocessing info
├── outputs/               # Results, plots, and metrics
└── data/                  # Dataset (downloaded automatically)
```

## Environment Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download this project**
   ```bash
   cd sentiment_classification_lstm
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\\Scripts\\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Project

### Quick Start

To train both models and generate all results:

```bash
python src/train.py
```

This will:
- Load and preprocess the IMDB dataset
- Train an LSTM sentiment classification model
- Train a baseline logistic regression model
- Generate comprehensive evaluation metrics
- Create visualizations (training curves, confusion matrices)
- Save models and results

### Individual Components

You can also run individual components:

```bash
# Test data loading
python src/data_loader.py

# Test model architectures
python src/models.py
```

## Expected Outputs

After running the training pipeline, you will find:

### In `outputs/` directory:
- `lstm_training_history.png` - Training and validation curves
- `lstm_confusion_matrix.png` - LSTM model confusion matrix
- `baseline_confusion_matrix.png` - Baseline model confusion matrix
- `model_comparison.png` - Side-by-side model comparison
- `model_comparison.csv` - Detailed metrics comparison
- `results.json` - Complete results summary with metadata

### In `models/` directory:
- `lstm_sentiment_model.h5` - Trained LSTM model
- `preprocessing_info.pkl` - Preprocessing parameters for reproducibility

### Console Output:
- Dataset information and statistics
- Model architectures
- Training progress with metrics
- Comprehensive evaluation results
- Model comparison summary

## Model Architecture

### LSTM Model
- **Embedding Layer**: 128-dimensional word embeddings
- **LSTM Layer**: 64 units with dropout (0.5) and recurrent dropout (0.5)
- **Dense Layers**: 32-unit hidden layer with ReLU activation and L2 regularization
- **Output Layer**: Single sigmoid unit for binary classification
- **Optimizer**: Adam with learning rate 0.001
- **Regularization**: Dropout, batch normalization, early stopping

### Baseline Model
- **Feature Extraction**: TF-IDF vectorization (10,000 features, 1-2 grams)
- **Classifier**: Logistic regression with L2 regularization
- **Preprocessing**: Stop word removal, text normalization

## Key Features

- **Reproducibility**: Fixed random seeds for consistent results
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-score, ROC-AUC
- **Visualization**: Training curves, confusion matrices, model comparisons
- **Clean Code**: Modular design with separate data loading, models, and training
- **Error Handling**: Robust preprocessing and model validation
- **Documentation**: Extensive comments and docstrings

## Expected Performance

Typical results on the IMDB dataset:

**LSTM Model:**
- Accuracy: ~87-90%
- F1-Score: ~87-90%
- ROC-AUC: ~95-97%

**Baseline Model:**
- Accuracy: ~85-88%
- F1-Score: ~85-88%
- ROC-AUC: ~92-94%

The LSTM model generally outperforms the baseline, particularly in capturing sequential patterns and context in text.

## Technical Details

- **Text Preprocessing**: Tokenization, sequence padding, vocabulary limiting
- **Train/Validation/Test Split**: 60%/20%/20% stratified split
- **Early Stopping**: Prevents overfitting with patience of 3 epochs
- **Learning Rate Scheduling**: Reduces LR on plateau for better convergence
- **Memory Efficiency**: Batch processing and masked padding

## Troubleshooting

**Common Issues:**

1. **Memory Error**: Reduce batch size in `train.py` (default: 32)
2. **Long Training Time**: Reduce epochs or use GPU acceleration
3. **Import Errors**: Ensure all requirements are installed correctly
4. **Permission Errors**: Check write permissions for `models/` and `outputs/` directories

**Performance Tuning:**

- Adjust hyperparameters in `models.py`
- Modify sequence length and vocabulary size in `data_loader.py`
- Experiment with different LSTM architectures
- Try different optimizers and learning rates

## Files Description

- **`data_loader.py`**: Handles IMDB dataset loading, preprocessing, and text-to-sequence conversion
- **`models.py`**: Defines LSTM and baseline model architectures with comprehensive configuration
- **`train.py`**: Main training pipeline with evaluation, visualization, and comparison logic

## Extension Ideas

- Add attention mechanisms to the LSTM model
- Implement bidirectional LSTM
- Experiment with pre-trained embeddings (GloVe, Word2Vec)
- Add cross-validation for more robust evaluation
- Implement ensemble methods

## References

- IMDB Dataset: Maas et al. (2011) - Learning Word Vectors for Sentiment Analysis
- Keras Documentation: https://keras.io/
- TensorFlow Documentation: https://tensorflow.org/