"""
Data loading and preprocessing for sentiment classification.
"""

import os
import numpy as np
import pandas as pd
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import pickle


class DataLoader:
    
    def __init__(self, max_features=10000, max_length=500, test_size=0.2, random_state=42):
        self.max_features = max_features
        self.max_length = max_length
        self.test_size = test_size
        self.random_state = random_state
        self.word_index = None
        
    def load_imdb_data(self):
        print("Loading IMDB dataset...")
        
        (X_train_full, y_train_full), (X_test, y_test) = imdb.load_data(
            num_words=self.max_features,
            seed=self.random_state
        )
        
        self.word_index = imdb.get_word_index()
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, 
            test_size=self.test_size, 
            random_state=self.random_state,
            stratify=y_train_full
        )
        
        X_train = pad_sequences(X_train, maxlen=self.max_length)
        X_val = pad_sequences(X_val, maxlen=self.max_length)
        X_test = pad_sequences(X_test, maxlen=self.max_length)
        
        print(f"Training data shape: {X_train.shape}")
        print(f"Validation data shape: {X_val.shape}")
        print(f"Test data shape: {X_test.shape}")
        print(f"Training labels distribution: {np.bincount(y_train)}")
        print(f"Validation labels distribution: {np.bincount(y_val)}")
        print(f"Test labels distribution: {np.bincount(y_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def decode_review(self, encoded_review):
        
        if self.word_index is None:
            self.word_index = imdb.get_word_index()
            
        reverse_word_index = {value: key for key, value in self.word_index.items()}
        decoded_review = ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])
        return decoded_review
    
    def save_preprocessing_info(self, filepath):
        info = {
            'max_features': self.max_features,
            'max_length': self.max_length,
            'word_index': self.word_index
        }
        with open(filepath, 'wb') as f:
            pickle.dump(info, f)
        print(f"Preprocessing info saved to {filepath}")
    
    def load_preprocessing_info(self, filepath):
        """Load preprocessing parameters."""
        with open(filepath, 'rb') as f:
            info = pickle.load(f)
        self.max_features = info['max_features']
        self.max_length = info['max_length']
        self.word_index = info['word_index']
        print(f"Preprocessing info loaded from {filepath}")


def get_data_info():
    """Print information about the IMDB dataset."""
    print("Dataset Information:")
    print("===================")
    print("Dataset: IMDB Movie Reviews")
    print("Task: Binary sentiment classification (positive/negative)")
    print("Source: Keras datasets (originally from Stanford)")
    print("License: Academic use")
    print("Size: 50,000 movie reviews (25,000 train, 25,000 test)")
    print("Classes: 2 (positive: 1, negative: 0)")
    print("Preprocessing: Reviews are encoded as sequences of word indices")
    print("Vocabulary size: 10,000 most frequent words")
    print("Maximum sequence length: 500 words")


if __name__ == "__main__":
    get_data_info()
    
    data_loader = DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = data_loader.load_imdb_data()
    
    print("\nExample review (decoded):")
    print(data_loader.decode_review(X_train[0]))
    print(f"Sentiment: {'Positive' if y_train[0] == 1 else 'Negative'}")