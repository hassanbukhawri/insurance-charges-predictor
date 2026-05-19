"""
Insurance Charges Predictor — Model Comparison App
====================================================
Trains 6 ML models on the Kaggle Insurance dataset and lets you
compare their predictions side-by-side via a Gradio interface.

Requirements (install once):
    pip install gradio pandas scikit-learn xgboost matplotlib requests

Run:
    python insurance_prediction_app.py
"""

# ─────────────────────────────────────────────
# 0. Imports
# ─────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import io
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

import gradio as gr

# ─────────────────────────────────────────────
# 1. Download & Prepare Dataset
# ─────────────────────────────────────────────
DATASET_URL = (
    "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/"
    "master/insurance.csv"
)

CATEGORICAL_COLS = ["sex", "smoker", "region"]
NUMERIC_COLS     = ["age", "bmi", "children"]
TARGET           = "charges"


def download_dataset():
    """Download insurance CSV and return cleaned DataFrame + encoders."""
    print("  Downloading insurance dataset …")
    resp = requests.get(DATASET_URL, timeout=30)
    resp.raise_for_status()

    df = pd.read_csv(io.StringIO(resp.text))
    print(f"   Raw shape: {df.shape}")
    df.dropna(inplace=True)

    # ── Label-encode categoricals ────────────────────────────────────────
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    features = NUMERIC_COLS + CATEGORICAL_COLS
    print(f"   Processed shape: {df.shape}")
    return df, TARGET, features, encoders


# ─────────────────────────────────────────────
# 2. Model Definitions
# ─────────────────────────────────────────────
MODELS_CONFIG = {
    "Linear Regression":   LinearRegression(),
    "Ridge Regression":    Ridge(alpha=10.0),
    "Random Forest":       RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "XGBoost":             XGBRegressor(n_estimators=200, learning_rate=0.05,
                                        max_depth=5, random_state=42, verbosity=0),
    "Gradient Boosting":   GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                      max_depth=4, random_state=42),
    "Neural Network":      MLPRegressor(hidden_layer_sizes=(256, 128, 64), max_iter=500,
                                        random_state=42, early_stopping=True,
                                        learning_rate_init=0.001),
}

MODEL_COLORS = {
    "Linear Regression":  "#4C72B0",
    "Ridge Regression":   "#8172B3",
    "Random Forest":      "#55A868",
    "XGBoost":            "#C44E52",
    "Gradient Boosting":  "#E07B3F",
    "Neural Network":     "#DD8452",
}


# ─────────────────────────────────────────────
# 3. Train All Models
# ─────────────────────────────────────────────
def train_models(df, target, features):
    X = df[features].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler      = StandardScaler()
    X_train_s   = scaler.fit_transform(X_train)
    X_test_s    = scaler.transform(X_test)

    fitted_models = {}
    metrics       = {}

    for name, model in MODELS_CONFIG.items():
        print(f"     Training {name} …")
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)

        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae  = float(mean_absolute_error(y_test, preds))
        r2   = float(r2_score(y_test, preds))

        fitted_models[name] = model
        metrics[name] = {"RMSE": rmse, "MAE": mae, "R²": r2}
        print(f"      RMSE={rmse:.2f}  MAE={mae:.2f}  R²={r2:.4f}")

    return fitted_models, scaler, metrics


# ─────────────────────────────────────────────
# 4. Feature Importance
# ─────────────────────────────────────────────
def make_feature_importance_chart(fitted_models, features):
    tree_models = {
        k: v for k, v in fitted_models.items()
        if k in ("Random Forest", "XGBoost", "Gradient Boosting")
    }

    fig, axes = plt.subplots(1, len(tree_models), figsize=(14, 4))
    fig.suptitle("Feature Importance (Tree-based Models)", fontsize=13, fontweight="bold")

    if len(tree_models) == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, tree_models.items()):
        importances = model.feature_importances_
        idx         = np.argsort(importances)[::-1]
        sorted_feat = [features[i] for i in idx]
        sorted_imp  = importances[idx]

        bars = ax.barh(sorted_feat[::-1], sorted_imp[::-1],
                       color=MODEL_COLORS[name], zorder=3)
        ax.set_title(name, fontsize=11)
        ax.xaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("Importance", fontsize=9)

        for bar, val in zip(bars, sorted_imp[::-1]):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 5. Prediction & Chart helpers
# ─────────────────────────────────────────────
def predict_all(fitted_models, scaler, input_vec):
    arr = scaler.transform([input_vec])
    return {name: float(m.predict(arr)[0]) for name, m in fitted_models.items()}


def make_prediction_chart(predictions):
    names  = list(predictions.keys())
    values = [predictions[n] for n in names]
    colors = [MODEL_COLORS[n] for n in names]

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(names, values, color=colors, width=0.5, zorder=3)
    ax.set_ylabel("Predicted Charges (USD)", fontsize=11)
    ax.set_title("Model Predictions Comparison", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.3)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f"${val:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.xticks(rotation=15, ha="right", fontsize=9)
    plt.tight_layout()
    return fig


def make_metrics_chart(metrics):
    metric_names = ["RMSE", "MAE", "R²"]
    model_names  = list(metrics.keys())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Model Evaluation Metrics (Test Set)", fontsize=13, fontweight="bold")

    for ax, metric in zip(axes, metric_names):
        vals   = [metrics[m][metric] for m in model_names]
        colors = [MODEL_COLORS[m] for m in model_names]
        bars   = ax.bar(model_names, vals, color=colors, width=0.5, zorder=3)
        ax.set_title(metric, fontsize=12)
        ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=8)

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 6. Build Gradio App
# ─────────────────────────────────────────────
def build_app(fitted_models, scaler, metrics, features, encoders, df):

    metrics_fig    = make_metrics_chart(metrics)
    importance_fig = make_feature_importance_chart(fitted_models, features)

    # ── Metrics HTML table ─────────────────────────────────────────────
    def metrics_html():
        rows = ""
        best_r2   = max(metrics, key=lambda k: metrics[k]["R²"])
        best_rmse = min(metrics, key=lambda k: metrics[k]["RMSE"])
        for model, m in metrics.items():
            color  = MODEL_COLORS[model]
            r2_badge   = " " if model == best_r2   else ""
            rmse_badge = " " if model == best_rmse else ""
            rows += (
                f"<tr>"
                f"<td style='padding:6px 14px;font-weight:600;color:{color}'>{model}</td>"
                f"<td style='padding:6px 14px;text-align:center'>{m['RMSE']:,.2f}{rmse_badge}</td>"
                f"<td style='padding:6px 14px;text-align:center'>{m['MAE']:,.2f}</td>"
                f"<td style='padding:6px 14px;text-align:center'>{m['R²']:.4f}{r2_badge}</td>"
                f"</tr>"
            )
        return (
            "<table style='border-collapse:collapse;width:100%;font-size:14px'>"
            "<thead><tr style='background:#f0f0f0'>"
            "<th style='padding:8px 14px;text-align:left'>Model</th>"
            "<th style='padding:8px 14px'>RMSE ↓ (USD)</th>"
            "<th style='padding:8px 14px'>MAE ↓ (USD)</th>"
            "<th style='padding:8px 14px'>R² ↑</th>"
            "</tr></thead><tbody>" + rows + "</tbody></table>"
            "<p style='font-size:12px;color:#888;margin-top:6px'> = best in category</p>"
        )

    # ── Encoder helpers ────────────────────────────────────────────────
    sex_options    = list(encoders["sex"].classes_)
    smoker_options = list(encoders["smoker"].classes_)
    region_options = list(encoders["region"].classes_)

    # ── Prediction callback ────────────────────────────────────────────
    def run_prediction(age, bmi, children, sex, smoker, region):
        sex_enc    = int(encoders["sex"].transform([sex])[0])
        smoker_enc = int(encoders["smoker"].transform([smoker])[0])
        region_enc = int(encoders["region"].transform([region])[0])

        input_vec = [age, bmi, children, sex_enc, smoker_enc, region_enc]
        preds     = predict_all(fitted_models, scaler, input_vec)
        fig       = make_prediction_chart(preds)

        avg = np.mean(list(preds.values()))
        rows = ""
        for model, val in preds.items():
            color = MODEL_COLORS[model]
            diff  = val - avg
            arrow = f"<span style='color:{'#c0392b' if diff>0 else '#27ae60'}'>{'▲' if diff>0 else '▼'} ${abs(diff):,.0f}</span>"
            rows += (
                f"<tr>"
                f"<td style='padding:6px 14px;font-weight:600;color:{color}'>{model}</td>"
                f"<td style='padding:6px 14px;text-align:center'><b>${val:,.2f}</b></td>"
                f"<td style='padding:6px 14px;text-align:center'>{arrow}</td>"
                f"</tr>"
            )
        table = (
            "<table style='border-collapse:collapse;width:100%;font-size:14px'>"
            "<thead><tr style='background:#f0f0f0'>"
            "<th style='padding:8px 14px;text-align:left'>Model</th>"
            "<th style='padding:8px 14px'>Predicted Charges</th>"
            "<th style='padding:8px 14px'>vs. Model Average</th>"
            "</tr></thead><tbody>" + rows + "</tbody></table>"
            f"<p style='font-size:12px;color:#555;margin-top:6px'>"
            f"Model average: <b>${avg:,.2f}</b></p>"
        )
        return fig, table

    # ── Layout ─────────────────────────────────────────────────────────
    with gr.Blocks(title=" Insurance Charges Predictor", theme=gr.themes.Soft()) as app:

        gr.Markdown(
            """
            #  Insurance Charges Predictor
            **Compare 6 machine learning models** for predicting individual medical insurance charges.
            Adjust the client attributes and see how each model estimates the cost.
            """
        )

        # Tab 1 — Predict
        with gr.Tab(" Predict & Compare"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Client Attributes")

                    age      = gr.Slider(18, 64, value=35, step=1,   label="Age")
                    bmi      = gr.Slider(15.0, 55.0, value=30.0,
                                         step=0.1, label="BMI (Body Mass Index)")
                    children = gr.Slider(0, 5, value=1, step=1,      label="Number of Children")
                    sex      = gr.Radio(sex_options,    value=sex_options[0],    label="Sex")
                    smoker   = gr.Radio(smoker_options, value=smoker_options[0], label="Smoker?")
                    region   = gr.Dropdown(region_options, value=region_options[0], label="Region")

                    predict_btn = gr.Button(" Compare Models", variant="primary")

                with gr.Column(scale=2):
                    gr.Markdown("### Prediction Results")
                    result_table = gr.HTML()
                    pred_chart   = gr.Plot()

            predict_btn.click(
                fn=run_prediction,
                inputs=[age, bmi, children, sex, smoker, region],
                outputs=[pred_chart, result_table],
            )

        # Tab 2 — Metrics
        with gr.Tab(" Model Metrics"):
            gr.Markdown(
                """
                ### Evaluation on 20% hold-out test set
                - **RMSE / MAE**: Average prediction error in USD — lower is better
                - **R²**: Proportion of variance explained — higher is better (max = 1.0)
                """
            )
            gr.HTML(metrics_html())
            gr.Plot(value=metrics_fig)

        # Tab 3 — Feature Importance
        with gr.Tab(" Feature Importance"):
            gr.Markdown(
                """
                ### Which features matter most?
                Importance scores from the 3 tree-based models.
                Higher = stronger influence on predicted charges.
                """
            )
            gr.Plot(value=importance_fig)

        # Tab 4 — Dataset Info
        with gr.Tab(" Dataset Info"):
            gr.Markdown(
                f"""
                ### Kaggle Insurance Dataset
                | Property | Value |
                |---|---|
                | Source | [GitHub / ML-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets) |
                | Rows | {len(df):,} records |
                | Target | `charges` — individual medical costs billed by insurance (USD) |
                | Train / Test split | 80% / 20% |
                | Scaling | StandardScaler on all features |

                ### Features
                | Feature | Type | Description |
                |---|---|---|
                | `age` | Numeric | Age of the primary beneficiary |
                | `bmi` | Numeric | Body mass index |
                | `children` | Numeric | Number of dependents |
                | `sex` | Categorical | male / female |
                | `smoker` | Categorical | yes / no |
                | `region` | Categorical | northwest / northeast / southwest / southeast |

                ### Preprocessing
                - Categorical columns label-encoded (`LabelEncoder`)
                - All features scaled with `StandardScaler`
                - No missing values in the dataset
                """
            )

    return app


# ─────────────────────────────────────────────
# 7. Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  Insurance Charges Predictor — starting up …\n")

    df, target, features, encoders = download_dataset()

    print("\n  Training models …")
    fitted_models, scaler, metrics = train_models(df, target, features)

    print("\n  Launching Gradio app …")
    app = build_app(fitted_models, scaler, metrics, features, encoders, df)
    app.launch(share=False, inbrowser=True)