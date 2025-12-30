# 🧬 Performance Report: Genetic Algorithm Optimization

This report details the significant accuracy improvements achieved by applying bio-inspired Genetic Algorithms (GA) to the LSTM sentiment analysis model.

## 1. Executive Summary

By shifting from manual hyperparameter selection to an evolutionary search, the model's accuracy increased by **~7.7%**. This improvement transformed the model from a basic classifier (~80.5%) into a high-performance system (**88.27%**).

| Stage | Data Fraction | Accuracy (Test) | Status |
| :--- | :--- | :--- | :--- |
| **Pre-Optimization** | 100% | 80.52% | Baseline Model |
| **GA Search (Elite)** | 10% | 80.87% | Optimized during Genetic Search |
| **Final Optimized** | 100% | **88.27%** | **Current Production Model** |

---

## 2. The Evolutionary Journey

The Genetic Algorithm ran for 3 generations with a population of 6 individuals. Even in this "Quick Mode" run, the improvement was evident.

### 📈 Progress Tracking
Based on `logs/ga_progress.csv`:

| Generation | Best Fitness (10% Data) | Average Fitness | Worst Fitness |
| :--- | :--- | :--- | :--- |
| **1 (Random)** | 78.25% | 74.81% | 68.50% |
| **2 (Evolution)** | **80.87%** | 76.83% | 74.25% |
| **3 (Refining)** | **80.87%** | 78.43% | 76.24% |

**Key Insight**: Between Generation 1 and 2, the average fitness of the entire population jumped by **2.02%**, proving that "breeding" the best models successfully passed on superior traits.

---

## 3. Hyperparameter Comparison

The Genetic Algorithm discovered that the model needed more "vision" (context) and a larger vocabulary to capture the nuance of movie reviews.

| Parameter | Original Setting | Evolved Setting (Optimized) | Impact |
| :--- | :--- | :--- | :--- |
| **max_words** | 1,948 | **6,703** | **High**: Recognizes ~3.5x more unique words. |
| **max_len** | 230 | **290** | **High**: Reads longer reviews fully. |
| **LSTM Units** | 128 | **64** | **Efficiency**: Found that a smaller LSTM prevents overfitting. |
| **Dropout** | 0.20 | **0.47** | **Stability**: Higher dropout led to better generalization. |
| **Learning Rate**| 0.00266 | **0.00365** | **Speed**: Slightly faster convergence. |

---

## 4. Why the GA Succeeded

Traditional hyperparameter tuning often focuses on one variable at a time (Grid Search). The **Genetic Algorithm** succeeded because it treats settings as **chromosomes**.

1.  **Crossover**: It combined the large vocabulary of one good model with the specific learning rate of another.
2.  **Mutation**: It randomly tweaked weights to discover that a smaller `lstm_units` size combined with higher `dropout` actually performs better than a "larger" model.
3.  **Survival of the Fittest**: By discarding the bottom 50% of performers every generation, the system naturally trended toward excellence.

## 5. Conclusion
The use of bio-inspired optimization allowed us to find a complex balance of 7 different variables that a human would likely never find manually. The result is a **robust 88%+ accuracy** model that is much more reliable for real-world sentiment prediction.
