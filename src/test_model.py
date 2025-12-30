"""
Quick script to load and test the trained IMDB sentiment analysis model
"""
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
import os
import json
import sys

# Keras compatibility patch for Tokenizer pickle loading
try:
    import types
    from tensorflow.keras.preprocessing.text import Tokenizer as KerasTokenizer
    if 'keras.src.preprocessing.text' not in sys.modules:
        m_src = types.ModuleType('keras.src')
        m_prep = types.ModuleType('keras.src.preprocessing')
        m_text = types.ModuleType('keras.src.preprocessing.text')
        m_text.Tokenizer = KerasTokenizer
        m_prep.text = m_text
        m_src.preprocessing = m_prep
        sys.modules['keras.src'] = m_src
        sys.modules['keras.src.preprocessing'] = m_prep
        sys.modules['keras.src.preprocessing.text'] = m_text
except ImportError:
    pass

print("=" * 70)
print("IMDB SENTIMENT ANALYSIS - MODEL TESTING")
print("=" * 70)

# Detect project root
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if os.path.basename(script_dir) == 'src' else script_dir
os.chdir(project_root)

# Load the trained model
print("\nLoading trained model...")
model_path = os.path.join("models", "imdb_sentiment_lstm_model.h5")
model = load_model(model_path)
print("[OK] Model loaded successfully")

# Load the tokenizer
print("\nLoading tokenizer...")
tokenizer_path = os.path.join("models", "tokenizer.pkl")
with open(tokenizer_path, "rb") as f:
    tokenizer = pickle.load(f)
print("[OK] Tokenizer loaded successfully")

# Load configuration for max_len
print("\nLoading configuration...")
config_path = os.path.join("models", "best_config.json")
try:
    with open(config_path, "r") as f:
        config = json.load(f)
    MAX_LEN = config['genes']['max_len']
    print(f"[OK] Configuration loaded. Model max_len: {MAX_LEN}")
except Exception as e:
    MAX_LEN = 200  # Fallback
    print(f"[!] Warning: Could not load config, using default max_len={MAX_LEN}. Error: {e}")

# Model summary
print("\n" + "=" * 70)
print("MODEL ARCHITECTURE")
print("=" * 70)
model.summary()

# Clean text function
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    return text

# Prediction function
def predict_sentiment(text, max_len=None):
    if max_len is None:
        max_len = MAX_LEN
    cleaned = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(sequence, maxlen=max_len)
    prediction = model.predict(padded, verbose=0)[0][0]
    sentiment = "POSITIVE" if prediction > 0.5 else "NEGATIVE"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    return sentiment, confidence, prediction

# Test with various reviews
print("\n" + "=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)

test_reviews = [
    "This movie was absolutely fantastic! Best film I've seen all year. The acting was superb and the plot kept me engaged throughout.",
    "Terrible waste of time. Poor acting, boring plot, and awful special effects. I want my money back!",
    "It was okay, nothing special but not terrible either. Average movie experience.",
    "Brilliant masterpiece! A must-watch for everyone. The cinematography was stunning.",
    "Worst movie ever made. Complete garbage from start to finish.",
    "Decent film with some good moments, though it could have been better.",
    "Absolutely loved it! The story was compelling and the characters were well-developed.",
    "Boring and predictable. I fell asleep halfway through.",
]

for i, review in enumerate(test_reviews, 1):
    sentiment, confidence, raw_score = predict_sentiment(review)
    print(f"\n{i}. Review: \"{review[:80]}{'...' if len(review) > 80 else ''}\"")
    print(f"   Prediction: {sentiment}")
    print(f"   Confidence: {confidence*100:.2f}%")
    print(f"   Raw Score: {raw_score:.4f}")

print("\n" + "=" * 70)
print("MODEL READY FOR USE!")
print("=" * 70)
print("\nFiles created:")
print("  • imdb_sentiment_lstm_model.h5 (9.3 MB) - Trained LSTM model")
print("  • tokenizer.pkl (10 MB) - Text tokenizer")
print("  • IMDB Dataset.csv (66 MB) - Training dataset")
print("\n" + "=" * 70)
