import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, Dense, Dropout, 
    GlobalMaxPooling1D, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


class LSTMSentimentModel:
    
    def __init__(self, max_features=10000, max_length=500, embedding_dim=128, 
                 lstm_units=64, dropout_rate=0.5, learning_rate=0.001):

        self.max_features = max_features
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
    
    def build_model(self):
        self.model = Sequential([
            Embedding(
                input_dim=self.max_features,
                output_dim=self.embedding_dim,
                input_length=self.max_length,
                mask_zero=True,  # Mask padded values
                name='embedding'
            ),
            
            Dropout(self.dropout_rate, name='dropout_embedding'),
            
            LSTM(
                self.lstm_units,
                dropout=self.dropout_rate,
                recurrent_dropout=self.dropout_rate,
                name='lstm'
            ),
            
            BatchNormalization(name='batch_norm'),
            
            Dense(
                32, 
                activation='relu',
                kernel_regularizer=l2(0.01),
                name='dense_hidden'
            ),
            
            Dropout(self.dropout_rate, name='dropout_final'),
            
            Dense(1, activation='sigmoid', name='output')
        ])
        
        self.model.build(input_shape=(None, self.max_length))
        
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return self.model
    
    def get_model_summary(self):
        """Get model architecture summary."""
        if self.model is None:
            self.build_model()
        return self.model.summary()
    
    def train(self, X_train, y_train, X_val, y_val, epochs=10, batch_size=32, 
              early_stopping_patience=3, verbose=1):

        if self.model is None:
            self.build_model()
        
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=verbose
        )
        
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=2,
            min_lr=0.00001,
            verbose=verbose
        )
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=verbose
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        if self.model is None:
            raise ValueError("Model must be trained before evaluation")
        
        return self.model.evaluate(X_test, y_test, verbose=0)
    
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model must be trained before prediction")
        
        return self.model.predict(X)
    
    def save_model(self, filepath):
        if self.model is None:
            raise ValueError("Model must be trained before saving")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")


class BaselineModel:
    
    def __init__(self, max_features=10000, ngram_range=(1, 2)):
        
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english'
        )
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.is_fitted = False
    
    def preprocess_sequences_to_text(self, sequences, word_index):
        reverse_word_index = {v: k for k, v in word_index.items()}
        texts = []
        
        for sequence in sequences:
            words = []
            for idx in sequence:
                if idx > 0:  
                    word = reverse_word_index.get(idx - 3, '')  
                    if word:
                        words.append(word)
            texts.append(' '.join(words))
        
        return texts
    
    def train(self, X_train, y_train, word_index):
        
        X_train_text = self.preprocess_sequences_to_text(X_train, word_index)
        
        X_train_tfidf = self.vectorizer.fit_transform(X_train_text)
        
        self.model.fit(X_train_tfidf, y_train)
        self.is_fitted = True
        
        print("Baseline model training completed")
    
    def predict(self, X, word_index):
        if not self.is_fitted:
            raise ValueError("Model must be trained before prediction")
        
        X_text = self.preprocess_sequences_to_text(X, word_index)
        
        X_tfidf = self.vectorizer.transform(X_text)
        
        predictions = self.model.predict(X_tfidf)
        probabilities = self.model.predict_proba(X_tfidf)[:, 1]
        
        return predictions, probabilities
    
    def evaluate(self, X, y, word_index):
        predictions, _ = self.predict(X, word_index)
        accuracy = np.mean(predictions == y)
        return accuracy


if __name__ == "__main__":
    print("Testing LSTM model architecture...")
    
    lstm_model = LSTMSentimentModel()
    lstm_model.build_model()
    lstm_model.get_model_summary()
    
    print("\nLSTM model architecture created successfully!")
    
    print("\nTesting baseline model...")
    baseline_model = BaselineModel()
    print("Baseline model created successfully!")