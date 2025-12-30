"""
Complete IMDB Sentiment Analysis - Full Notebook Execution
This script runs all cells from the notebook with Windows-compatible paths
"""
import os
import json
import numpy as np
from zipfile import ZipFile
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam
import subprocess
import sys
import re
import argparse

# Parse command-line arguments
parser = argparse.ArgumentParser(description='IMDB Sentiment Analysis Training')
parser.add_argument('--use-optimized', action='store_true',
                    help='Use GA-optimized hyperparameters from best_config.json')
args = parser.parse_args()

print("=" * 70)
print("IMDB SENTIMENT ANALYSIS - LSTM MODEL")
print("=" * 70)

# Load optimized configuration if requested
if args.use_optimized:
    best_config_path = os.path.join('models', 'best_config.json')
    if os.path.exists(best_config_path):
        print("\n🧬 Loading GA-optimized hyperparameters...")
        with open(best_config_path, 'r') as f:
            config_data = json.load(f)
            optimized_config = config_data['genes']
        print(f"✓ Loaded configuration with fitness: {config_data['fitness']:.4f}")
        print(f"  Optimized on: {config_data.get('timestamp', 'N/A')}")
    else:
        print(f"\n⚠️  {best_config_path} not found. Using default hyperparameters.")
        print("   Run 'python src/genetic_optimizer.py' first to optimize.")
        optimized_config = None
else:
    optimized_config = None

# Set working directory to project root (assumed to be one level up from src/)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)
print(f"\nWorking directory: {os.getcwd()}\n")

# ============================================================================
# PART 1: DATA PREPARATION
# ============================================================================
print("\n" + "=" * 70)
print("PART 1: DATA PREPARATION")
print("=" * 70)

# Load Kaggle credentials
print("\n[1/8] Loading Kaggle credentials...")
kaggle_json_path = os.path.join(project_root, "kaggle.json")
kaggle_dictionary = json.load(open(kaggle_json_path))
os.environ["KAGGLE_USERNAME"] = kaggle_dictionary["username"]
os.environ["KAGGLE_KEY"] = kaggle_dictionary["key"]
print(f"✓ Credentials set for user: {kaggle_dictionary['username']}")

# Download and extract dataset
dataset_csv = os.path.join("data", "IMDB Dataset.csv")
if not os.path.exists(dataset_csv):
    print("\n[2/8] Downloading dataset from Kaggle...")
    subprocess.run(["kaggle", "datasets", "download", "-d", "lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"])
    
    print("\n[3/8] Extracting dataset...")
    with ZipFile("imdb-dataset-of-50k-movie-reviews.zip", "r") as zip_ref:
        zip_ref.extractall()
    print("✓ Dataset extracted")
else:
    print("\n[2/8] Dataset already exists, skipping download")
    print("[3/8] Dataset already extracted")

# Load dataset
print("\n[4/8] Loading dataset...")
data = pd.read_csv(dataset_csv)
print(f"✓ Dataset loaded: {data.shape[0]} reviews, {data.shape[1]} columns")
print(f"\nSentiment distribution:")
print(data['sentiment'].value_counts())
print(f"\nFirst few rows:")
print(data.head())

# ============================================================================
# PART 2: DATA PREPROCESSING
# ============================================================================
print("\n" + "=" * 70)
print("PART 2: DATA PREPROCESSING")
print("=" * 70)

print("\n[5/8] Preprocessing text data...")

# Clean the text data
def clean_text(text):
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Convert to lowercase
    text = text.lower()
    return text

data['review'] = data['review'].apply(clean_text)
print("✓ Text cleaned (removed HTML tags, special characters)")

# Encode sentiment labels
data['sentiment'] = data['sentiment'].map({'positive': 1, 'negative': 0})
print("✓ Sentiment labels encoded (positive=1, negative=0)")

# Split features and labels
X = data['review'].values
y = data['sentiment'].values
print(f"✓ Features (X): {X.shape}, Labels (y): {y.shape}")

# ============================================================================
# PART 3: TOKENIZATION AND PADDING
# ============================================================================
print("\n" + "=" * 70)
print("PART 3: TOKENIZATION AND PADDING")
print("=" * 70)

print("\n[6/8] Tokenizing and padding sequences...")

# Hyperparameters - use optimized values if available
if optimized_config:
    max_words = optimized_config['max_words']
    max_len = optimized_config['max_len']
    embedding_dim = optimized_config['embedding_dim']
    lstm_units = optimized_config['lstm_units']
    dropout = optimized_config['dropout']
    batch_size = optimized_config['batch_size']
    learning_rate = optimized_config['learning_rate']
    print(f"\n🧬 Using GA-optimized hyperparameters:")
    print(f"  max_words: {max_words}")
    print(f"  max_len: {max_len}")
    print(f"  embedding_dim: {embedding_dim}")
    print(f"  lstm_units: {lstm_units}")
    print(f"  dropout: {dropout}")
    print(f"  batch_size: {batch_size}")
    print(f"  learning_rate: {learning_rate}")
else:
    max_words = 5000
    max_len = 200
    embedding_dim = 128
    lstm_units = 128
    dropout = 0.2
    batch_size = 64
    learning_rate = 0.001
    print(f"\nUsing default hyperparameters")

# Tokenization
tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(X)
sequences = tokenizer.texts_to_sequences(X)
print(f"✓ Tokenization complete (vocabulary size: {len(tokenizer.word_index)})")

# Padding
X_padded = pad_sequences(sequences, maxlen=max_len)
print(f"✓ Sequences padded to length: {max_len}")
print(f"  Shape after padding: {X_padded.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_padded, y, test_size=0.2, random_state=42)
print(f"\n✓ Data split:")
print(f"  Training set: {X_train.shape[0]} samples")
print(f"  Test set: {X_test.shape[0]} samples")

# ============================================================================
# PART 4: MODEL BUILDING
# ============================================================================
print("\n" + "=" * 70)
print("PART 4: BUILDING LSTM MODEL")
print("=" * 70)

print("\n[7/8] Building LSTM model...")

model = Sequential([
    Embedding(input_dim=max_words, output_dim=embedding_dim, input_length=max_len),
    LSTM(lstm_units, dropout=dropout, recurrent_dropout=dropout),
    Dense(1, activation='sigmoid')
])

optimizer = Adam(learning_rate=learning_rate)
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("✓ Model architecture:")
model.summary()

# ============================================================================
# PART 5: MODEL TRAINING
# ============================================================================
print("\n" + "=" * 70)
print("PART 5: TRAINING MODEL")
print("=" * 70)

print("\n[8/8] Training model (this may take several minutes)...")

history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=batch_size,
    validation_split=0.2,
    verbose=1
)

print("\n✓ Training complete!")

# ============================================================================
# PART 6: MODEL EVALUATION
# ============================================================================
print("\n" + "=" * 70)
print("PART 6: MODEL EVALUATION")
print("=" * 70)

print("\nEvaluating model on test set...")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n✓ Test Results:")
print(f"  Loss: {test_loss:.4f}")
print(f"  Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# ============================================================================
# PART 7: SAVE MODEL
# ============================================================================
print("\n" + "=" * 70)
print("PART 7: SAVING MODEL")
print("=" * 70)

model_path = os.path.join("models", "imdb_sentiment_lstm_model.h5")
model.save(model_path)
print(f"\n✓ Model saved to: {os.path.abspath(model_path)}")

# Save tokenizer
import pickle
tokenizer_path = os.path.join("models", "tokenizer.pkl")
with open(tokenizer_path, 'wb') as f:
    pickle.dump(tokenizer, f)
print(f"✓ Tokenizer saved to: {os.path.abspath(tokenizer_path)}")

# ============================================================================
# PART 8: TEST PREDICTIONS
# ============================================================================
print("\n" + "=" * 70)
print("PART 8: SAMPLE PREDICTIONS")
print("=" * 70)

def predict_sentiment(text):
    cleaned = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(sequence, maxlen=max_len)
    prediction = model.predict(padded, verbose=0)[0][0]
    sentiment = "POSITIVE" if prediction > 0.5 else "NEGATIVE"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    return sentiment, confidence

# Test with sample reviews
test_reviews = [
    "This movie was absolutely fantastic! I loved every minute of it.",
    "Terrible film. Waste of time and money.",
    "It was okay, nothing special but not bad either."
]

print("\nTesting with sample reviews:\n")
for i, review in enumerate(test_reviews, 1):
    sentiment, confidence = predict_sentiment(review)
    print(f"{i}. Review: \"{review}\"")
    print(f"   Prediction: {sentiment} (confidence: {confidence*100:.2f}%)\n")

# ============================================================================
# SUMMARY
# ============================================================================
print("=" * 70)
print("EXECUTION COMPLETE!")
print("=" * 70)
print(f"\n✓ Dataset: {data.shape[0]} IMDB reviews")
print(f"✓ Model: LSTM with {max_words} vocabulary, {max_len} sequence length")
print(f"✓ Test Accuracy: {test_accuracy*100:.2f}%")
print(f"✓ Model saved: {model_path}")
print(f"✓ Tokenizer saved: {tokenizer_path}")
print("\n" + "=" * 70)
