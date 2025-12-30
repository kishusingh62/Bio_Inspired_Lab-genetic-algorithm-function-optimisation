"""
Interactive IMDB Sentiment Analysis
Type your own movie reviews and get instant predictions!
"""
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
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings

import pickle
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

print("=" * 70)
print("INTERACTIVE IMDB SENTIMENT ANALYSIS")
print("=" * 70)

# Detect project root
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if os.path.basename(script_dir) == 'src' else script_dir
os.chdir(project_root)

# Load model and tokenizer
print("\nLoading model... ", end="")
model_path = os.path.join("models", "imdb_sentiment_lstm_model.h5")
model = load_model(model_path)
print("[OK]")

print("Loading tokenizer... ", end="")
tokenizer_path = os.path.join("models", "tokenizer.pkl")
with open(tokenizer_path, "rb") as f:
    tokenizer = pickle.load(f)
print("[OK]")

# Load configuration for max_len
print("Loading configuration... ", end="")
config_path = os.path.join("models", "best_config.json")
try:
    with open(config_path, "r") as f:
        config = json.load(f)
    MAX_LEN = config['genes']['max_len']
    print("[OK]")
except Exception as e:
    MAX_LEN = 200  # Fallback
    print(f"[!] Warning: Could not load config, using default max_len={MAX_LEN}")

print("\n" + "=" * 70)
print("Ready! Type your movie review and press Enter to get prediction.")
print("Type 'quit' or 'exit' to stop.")
print("=" * 70)

# Clean text function
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.lower()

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

# Interactive loop
while True:
    print("\n" + "-" * 70)
    user_input = input("\nEnter your movie review: ").strip()
    
    if user_input.lower() in ['quit', 'exit', 'q']:
        print("\nThank you for using IMDB Sentiment Analysis!")
        print("=" * 70)
        break
    
    if not user_input:
        print("Please enter a review!")
        continue
    
    # Make prediction
    sentiment, confidence, raw_score = predict_sentiment(user_input)
    
    # Display result
    print("\n" + "=" * 70)
    print(f"Review: \"{user_input}\"")
    print("-" * 70)
    print(f"Sentiment: {sentiment}")
    print(f"Confidence: {confidence*100:.2f}%")
    print(f"Raw Score: {raw_score:.4f} (0=Negative, 1=Positive)")
    print("=" * 70)
