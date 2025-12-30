# 🧬 Bio-Inspired IMDB Sentiment Analysis

[![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow)](https://www.tensorflow.org/)
[![Accuracy](https://img.shields.io/badge/Accuracy-88.27%25-green?style=for-the-badge)](docs/ga_performance_report.md)

A high-performance sentiment classification system that uses **LSTM Neural Networks** evolved through **Genetic Algorithms**. This "Bio-Inspired" approach automatically discovers the optimal architecture for understanding human emotion in text.

---

## 🚀 Key Achievements

- 🏆 **88.27% Accuracy**: Achieving state-of-the-art performance for a standalone LSTM on the IMDB dataset.
- 🧬 **Evolutionary Optimization**: Automated hyperparameter tuning using principles of natural selection.
- 🧹 **Clean Architecture**: Modular directory structure for production-ready deployment.
- ⚡ **GPU Ready**: Compatible with GPU acceleration and Mixed Precision training.

---

## 📁 Project Structure

```text
.
├── 📊 data/                # Dataset (IMDB 50K) and Kaggle API keys
├── 🤖 models/              # Trained LSTM models and GA configurations
├── 🧬 src/                 # Core source code (GA, training, inference)
├── 📓 research/            # Exploratory analysis and Notebooks
├── 📈 logs/                # Evolutionary progress history (CSV)
├── 📚 docs/                # Detailed performance reports
└── 🔧 .venv/               # Virtual environment
```

---

## ⚡ Quick Start

### 1. Installation
```bash
# Activate environment
.venv\Scripts\activate

# Install dependencies (if not already installed)
pip install tensorflow pandas numpy scikit-learn
```

### 2. Run Interactive Prediction
Instantly classify any movie review:
```bash
python src/predict_sentiment.py
```

### 3. Evolutionary Training (Quick Mode)
Re-evolve the model with GA-optimized settings:
```bash
# Find best settings (15-30 min)
python src/genetic_optimizer.py --quick

# Train the final model using those settings
python src/run_notebook.py --use-optimized
```

---

## 🧬 Bio-Inspired Optimization

Instead of manual guessing, this project uses a **Genetic Algorithm** to "breed" the best model:

1.  **Population**: Starts with 10 random configurations (genes).
2.  **Fitness**: Each configuration is trained; those with highest accuracy survive.
3.  **Crossover**: Survival-of-the-fittest traits are mixed to create a new generation.
4.  **Mutation**: Random "mutations" prevent the AI from getting stuck in local optima.

**Result**: We automatically found that a vocabulary of **6,703 words** and a sequence length of **290 tokens** reached the peak efficiency for this data.

---

## 📈 Performance

| Stage | Accuracy | Method |
| :--- | :--- | :--- |
| **Baseline** | ~80.5% | Manual Config |
| **Optimized** | **88.27%** | **Genetic Algorithm (GA)** |

Detailed logs and hyperparameter breakdowns can be found in the [GA Performance Report](docs/ga_performance_report.md).

---

## 🛠️ Components

| Script | Purpose |
| :--- | :--- |
| `genetic_optimizer.py` | The "Brain" - executes the evolutionary search. |
| `run_notebook.py` | The "Trainer" - handles full dataset training. |
| `predict_sentiment.py` | The "Interface" - interactive CLI utility. |
| `test_model.py` | The "Validator" - batch tests the model on samples. |
| `fix_model.py` | The "Repairman" - patches Keras metadata for older versions. |

---

## 🔧 Maintenance & Troubleshooting

### Keras Version Compatibility
The model was optimized to handle potential `ValueError` and `ModuleNotFoundError` issues arising from cross-version Keras loading (e.g., Keras 2 vs Keras 3). All inference scripts include an automatic "bridge" for the Tokenizer. 

If you encounter an LSTM metadata error, run:
```bash
python src/fix_model.py
```

### Path Independence
All scripts are designed to work from either the **root** directory or the `src/` directory. They will automatically detect the project layout and find the models/data.

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

*Last Optimized: December 30, 2025*
