#  Insurance Charges Predictor

A machine learning web app that **compares 6 regression models** for predicting individual medical insurance charges — built with scikit-learn, XGBoost, and Gradio.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-orange?logo=gradio)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

##  Overview

This project trains and compares **6 machine learning models** on the [Kaggle Insurance dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) to predict individual medical costs billed by health insurance. The Gradio frontend lets you interactively adjust client attributes and compare all model predictions in real time.

| Model | Type |
|---|---|
| Linear Regression | Baseline parametric model |
| Ridge Regression | Regularized linear model (handles correlated features) |
| Random Forest | Ensemble of decision trees |
| XGBoost | Gradient boosted trees |
| Gradient Boosting | sklearn's native boosting implementation |
| Neural Network | Multi-layer perceptron (MLP) |

---

##  Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/insurance-charges-predictor.git
cd insurance-charges-predictor
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
python insurance_prediction_app.py
```

The app will open automatically at `http://127.0.0.1:7860`

---

##  Project Structure

```
insurance-charges-predictor/
│
├── insurance_prediction_app.py  # Main app — data loading, training, Gradio UI
├── requirements.txt             # Python dependencies
├── .gitignore                   # Files excluded from version control
├── README.md                    # This file
└── LICENSE                      # MIT License
```

---

##  Dataset

| Property | Detail |
|---|---|
| Source | [Kaggle / ML-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets) |
| Downloaded | Automatically at runtime |
| Rows | 1,338 records |
| Target variable | `charges` — individual medical costs (USD) |

### Features

| Feature | Type | Description |
|---|---|---|
| `age` | Numeric | Age of the primary beneficiary |
| `bmi` | Numeric | Body mass index |
| `children` | Numeric | Number of dependents covered |
| `sex` | Categorical | male / female |
| `smoker` | Categorical | yes / no |
| `region` | Categorical | northwest / northeast / southwest / southeast |

---

##  Models & Methodology

- **Train/test split:** 80% / 20% (random seed = 42)
- **Preprocessing:** `LabelEncoder` for categoricals, `StandardScaler` for all features
- **Evaluation metrics:** RMSE, MAE, R²

### Model configurations

```python
Linear Regression   — default sklearn params
Ridge Regression    — alpha=10.0
Random Forest       — n_estimators=200, random_state=42
XGBoost             — n_estimators=200, learning_rate=0.05, max_depth=5
Gradient Boosting   — n_estimators=200, learning_rate=0.05, max_depth=4
Neural Network      — MLPRegressor, hidden_layers=(256, 128, 64), early_stopping=True
```

---

##  App Features

- **Predict & Compare** — Input client attributes and compare all 6 model predictions with a bar chart and a vs-average indicator
- **Model Metrics** — RMSE, MAE, and R² for every model on the hold-out test set, with best-in-class 🏆 badges
- **Feature Importance** — Side-by-side importance charts from Random Forest, XGBoost, and Gradient Boosting
- **Dataset Info** — Feature descriptions, preprocessing details, and data source

---

##  Requirements

```
gradio>=4.0.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
matplotlib>=3.7.0
requests>=2.28.0
```

> **Note:** TensorFlow is NOT required. The Neural Network uses `sklearn.neural_network.MLPRegressor`.

---

##  Extending the Project

- [ ] Add SHAP values for model explainability
- [ ] Save trained models with `joblib` to skip retraining on every launch
- [ ] Add a residuals / error distribution plot
- [ ] Hyperparameter tuning with `GridSearchCV` or `Optuna`
- [ ] Deploy to [Hugging Face Spaces](https://huggingface.co/spaces) for free public hosting
- [ ] Swap in the [Hotel Booking Demand](https://www.datacamp.com/workspace/datasets/dataset-r-hotel-booking-demand) dataset for a classification variant

---

##  License

This project is licensed under the [MIT License](LICENSE).

---

##  Acknowledgements

- Dataset: [Kaggle — Insurance Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- Inspired by the [DataCamp Predicting Insurance Charges](https://www.datacamp.com/projects/2264) guided project
