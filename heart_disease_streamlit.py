
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(
    page_title="Heart Disease ML Dashboard",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Lightweight design system
# -----------------------------
st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        color: #e5e7eb;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    h1, h2, h3 {
        color: #f8fafc;
        letter-spacing: -0.02em;
    }
    .hero-card {
        padding: 1.4rem 1.5rem;
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(17,24,39,0.95));
        border: 1px solid rgba(148,163,184,0.16);
        box-shadow: 0 20px 60px rgba(0,0,0,0.28);
        margin-bottom: 1rem;
    }
    .soft-card {
        padding: 1rem 1.1rem;
        border-radius: 20px;
        background: rgba(17,24,39,0.78);
        border: 1px solid rgba(148,163,184,0.14);
        box-shadow: 0 10px 30px rgba(0,0,0,0.18);
    }
    .metric-card {
        padding: 1rem 1.1rem;
        border-radius: 18px;
        background: linear-gradient(145deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
        border: 1px solid rgba(148,163,184,0.16);
        text-align: center;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .caption-pill {
        display: inline-block;
        padding: 0.35rem 0.7rem;
        border-radius: 999px;
        background: rgba(59,130,246,0.15);
        border: 1px solid rgba(96,165,250,0.22);
        color: #bfdbfe;
        font-size: 0.84rem;
        margin-right: 0.5rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(17,24,39,0.72);
        border: 1px solid rgba(148,163,184,0.12);
        padding: 0.75rem;
        border-radius: 16px;
    }
    div[data-testid="stDataFrame"] {
        border-radius: 16px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# File locations
# -----------------------------
DATA_CANDIDATES = [
    "/mnt/data/heart_disease_uci.csv",
    "heart_disease_uci.csv",
    "/content/heart_disease_uci.csv",
]

AI_FILES = {
    "accuracy": ["/mnt/data/1st result.csv", "1st result.csv", "/content/1st result.csv"],
    "auc": ["/mnt/data/AUC_cleaned.csv", "AUC_cleaned.csv", "/content/AUC_cleaned.csv"],
    "f1": ["/mnt/data/F1_cleaned_data.csv", "F1_cleaned_data.csv", "/content/F1_cleaned_data.csv"],
    "recall": ["/mnt/data/Recall_cleaned.csv", "Recall_cleaned.csv", "/content/Recall_cleaned.csv"],
}

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "svm": "Support Vector Machine",
    "knn": "K-Nearest Neighbors",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "naive_bayes": "Naive Bayes",
    "neural_network": "Neural Network",
}

DISPLAY_TO_KEY = {v: k for k, v in MODEL_LABELS.items()}


def find_existing(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


@st.cache_data
def load_data():
    path = find_existing(DATA_CANDIDATES)
    if path is None:
        raise FileNotFoundError("Could not find 'heart_disease_uci.csv'.")
    df = pd.read_csv(path)
    return df, path


@st.cache_data
def prepare_data(df: pd.DataFrame):
    data = df.copy()

    if "num" not in data.columns:
        raise ValueError("The dataset must contain a 'num' column.")

    data["target"] = (data["num"] > 0).astype(int)

    drop_cols = [c for c in ["id", "num"] if c in data.columns]
    X = data.drop(columns=drop_cols + ["target"])
    y = data["target"]

    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    return X, y, numeric_cols, categorical_cols


def make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )


def make_model_pipeline(model_key, numeric_cols, categorical_cols):
    if model_key == "logistic_regression":
        model = LogisticRegression(max_iter=2000, random_state=42)
        pre = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)
        return Pipeline([("preprocessor", pre), ("model", model)])

    if model_key == "svm":
        model = SVC(probability=True, kernel="rbf", random_state=42)
        pre = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)
        return Pipeline([("preprocessor", pre), ("model", model)])

    if model_key == "knn":
        model = KNeighborsClassifier(n_neighbors=11)
        pre = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)
        return Pipeline([("preprocessor", pre), ("model", model)])

    if model_key == "decision_tree":
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        pre = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)
        return Pipeline([("preprocessor", pre), ("model", model)])

    if model_key == "random_forest":
        model = RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_split=4,
            random_state=42,
        )
        pre = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)
        return Pipeline([("preprocessor", pre), ("model", model)])

    if model_key == "naive_bayes":
        model = GaussianNB()
        pre = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)
        return Pipeline([("preprocessor", pre), ("to_dense", DenseTransformer()), ("model", model)])

    if model_key == "neural_network":
        model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1200, random_state=42)
        pre = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)
        return Pipeline([("preprocessor", pre), ("model", model)])

    raise ValueError(f"Unknown model key: {model_key}")


class DenseTransformer:
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.toarray() if hasattr(X, "toarray") else X


@st.cache_data
def evaluate_models(X, y, numeric_cols, categorical_cols, selected_keys, test_size):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    fitted_models = {}
    predictions = {}

    for key in selected_keys:
        pipe = make_model_pipeline(key, numeric_cols, categorical_cols)

        scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        }

        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=None)
        model = clone(pipe)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        row = {
            "Model": MODEL_LABELS[key],
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1 Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan,
            "CV Accuracy Mean": np.mean(cv_scores["test_accuracy"]),
            "CV F1 Mean": np.mean(cv_scores["test_f1"]),
        }
        rows.append(row)
        fitted_models[key] = model
        predictions[key] = (X_test, y_test, y_pred, y_proba)

    results_df = pd.DataFrame(rows).sort_values(by="ROC-AUC", ascending=False, na_position="last").reset_index(drop=True)
    return results_df, fitted_models, predictions, X_train, X_test, y_train, y_test


def normalize_model_text(text):
    text = str(text).strip().lower()
    replacements = {
        "logistic regression": "Logistic Regression",
        "svm": "Support Vector Machine",
        "support vector machine": "Support Vector Machine",
        "knn": "K-Nearest Neighbors",
        "k-nearest neighbors": "K-Nearest Neighbors",
        "decision tree": "Decision Tree",
        "random forest": "Random Forest",
        "naive bayes": "Naive Bayes",
        "neural network": "Neural Network",
        "mlp": "Neural Network",
    }
    return replacements.get(text, text.title())


@st.cache_data
def load_ai_studio_data():
    loaded = {}
    for name, candidates in AI_FILES.items():
        path = find_existing(candidates)
        if path is None:
            loaded[name] = None
            continue
        loaded[name] = pd.read_csv(path)

    if loaded["accuracy"] is None:
        return None

    base = loaded["accuracy"].copy()
    model_col = next((c for c in base.columns if c.lower() == "model"), None)
    if model_col is None:
        return None

    base["Model"] = base[model_col].apply(normalize_model_text)

    def merge_metric(df, possible_cols, new_name):
        if df is None:
            return None
        tmp = df.copy()
        model_col_local = next((c for c in tmp.columns if c.lower() == "model"), None)
        if model_col_local is None:
            return None
        metric_col = next((c for c in tmp.columns if c in possible_cols), None)
        if metric_col is None:
            return None
        out = tmp[[model_col_local, metric_col]].copy()
        out.columns = ["Model", new_name]
        out["Model"] = out["Model"].apply(normalize_model_text)
        return out

    ai_df = None
    acc_metric_col = next((c for c in base.columns if "acc" in c.lower()), None)
    if acc_metric_col:
        ai_df = base[["Model", acc_metric_col]].copy()
        ai_df.columns = ["Model", "AI Accuracy"]
    else:
        ai_df = base[["Model"]].copy()

    for extra in [
        merge_metric(loaded["f1"], ["F1 Score", "F1", "f1"], "AI F1"),
        merge_metric(loaded["auc"], ["AUC", "ROC-AUC", "roc_auc"], "AI ROC-AUC"),
        merge_metric(loaded["recall"], ["Recall", "recall"], "AI Recall"),
    ]:
        if extra is not None:
            ai_df = ai_df.merge(extra, on="Model", how="left")

    return ai_df.drop_duplicates(subset=["Model"])


def render_hero(data_path, df):
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="caption-pill">Comparative Study</div>
            <div class="caption-pill">7 ML Models</div>
            <div class="caption-pill">English UI</div>
            <h1 style="margin-top:0.7rem;">Heart Disease Prediction Dashboard</h1>
            <p style="font-size:1.02rem; color:#cbd5e1; margin-bottom:0.3rem;">
                Explore data quality, benchmark multiple machine learning models, validate results against AI Studio,
                and generate patient-level predictions from a streamlined clinical interface.
            </p>
            <p style="font-size:0.9rem; color:#94a3b8;">
                Dataset source: <code>{data_path}</code> &nbsp;|&nbsp; Rows: <strong>{df.shape[0]}</strong>
                &nbsp;|&nbsp; Columns: <strong>{df.shape[1]}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_cards(best_model, best_auc, positive_rate, missing_values):
    cols = st.columns(4)
    items = [
        ("Best Model", best_model),
        ("Best ROC-AUC", f"{best_auc:.3f}" if pd.notna(best_auc) else "N/A"),
        ("Positive Rate", f"{positive_rate:.1%}"),
        ("Missing Values", f"{missing_values}"),
    ]
    for col, (label, value) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def section_title(title, text=""):
    st.markdown(f"## {title}")
    if text:
        st.caption(text)


def plot_metric_bar(df, columns, title):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    plot_df = df.set_index("Model")[columns]
    plot_df.plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    st.pyplot(fig)


def safe_feature_importance(model_pipeline, feature_names):
    model = model_pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
        return pd.DataFrame({"Feature": feature_names, "Importance": vals}).sort_values("Importance", ascending=False)
    if hasattr(model, "coef_"):
        vals = np.abs(model.coef_[0])
        return pd.DataFrame({"Feature": feature_names, "Importance": vals}).sort_values("Importance", ascending=False)
    return None


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("Configuration")
st.sidebar.write("Tune the benchmark settings and choose which models to compare.")

test_size = st.sidebar.slider("Test set size", 0.15, 0.40, 0.20, 0.05)

selected_models = st.sidebar.multiselect(
    "Models to include",
    options=list(MODEL_LABELS.values()),
    default=list(MODEL_LABELS.values()),
)

if not selected_models:
    st.sidebar.error("Select at least one model.")
    st.stop()

selected_keys = [DISPLAY_TO_KEY[m] for m in selected_models]

# -----------------------------
# Main app
# -----------------------------
try:
    df, data_path = load_data()
    X, y, numeric_cols, categorical_cols = prepare_data(df)
except Exception as e:
    st.error(f"Error while loading data: {e}")
    st.stop()

render_hero(data_path, df)

results_df, fitted_models, predictions, X_train, X_test, y_train, y_test = evaluate_models(
    X, y, numeric_cols, categorical_cols, selected_keys, test_size
)

best_row = results_df.iloc[0]
metric_cards(
    best_model=best_row["Model"],
    best_auc=best_row["ROC-AUC"],
    positive_rate=y.mean(),
    missing_values=int(df.isna().sum().sum()),
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Overview",
        "Data Exploration",
        "Model Benchmark",
        "AI Studio Validation",
        "Patient Prediction",
    ]
)

with tab1:
    section_title("Project Overview", "A clean English interface for your dissertation demo or supervisor meeting.")
    col_a, col_b = st.columns([1.3, 1])

    with col_a:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.write(
            """
            This dashboard compares multiple machine learning models for heart disease prediction using the
            UCI heart disease dataset. The workflow includes:
            - binary target construction
            - missing-value handling
            - preprocessing with scaling and one-hot encoding
            - 5-fold cross-validation
            - hold-out testing with Accuracy, Precision, Recall, F1, and ROC-AUC
            - external comparison with AI Studio outputs
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.write("**Dataset Snapshot**")
        st.dataframe(df.head(), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    section_title("Data Exploration", "Inspect structure, missingness, and target balance before modelling.")
    col1, col2 = st.columns([1.1, 0.9])

    with col1:
        st.markdown("### Dataset Info")
        info_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Non-Null Count": df.notna().sum().values,
                "Dtype": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values,
            }
        )
        st.dataframe(info_df, use_container_width=True, height=420)

    with col2:
        st.markdown("### Target Distribution")
        target_counts = y.value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["No Disease", "Disease"], target_counts.values)
        ax.set_ylabel("Count")
        ax.set_title("Binary Target Distribution")
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("### Numeric Summary")
        st.dataframe(df.describe(include=[np.number]).T, use_container_width=True, height=260)

with tab3:
    section_title("Model Benchmark", "Compare predictive performance across the selected models.")
    st.dataframe(results_df.style.format({
        "Accuracy": "{:.3f}",
        "Precision": "{:.3f}",
        "Recall": "{:.3f}",
        "F1 Score": "{:.3f}",
        "ROC-AUC": "{:.3f}",
        "CV Accuracy Mean": "{:.3f}",
        "CV F1 Mean": "{:.3f}",
    }), use_container_width=True)

    plot_metric_bar(results_df, ["Accuracy", "F1 Score", "ROC-AUC"], "Model Performance Comparison")

    selected_model_name = st.selectbox("Choose a model for diagnostic plots", results_df["Model"].tolist())
    selected_key = DISPLAY_TO_KEY[selected_model_name]
    model = fitted_models[selected_key]
    X_test_sel, y_test_sel, y_pred_sel, y_proba_sel = predictions[selected_key]

    col_cm, col_roc = st.columns(2)

    with col_cm:
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
        ConfusionMatrixDisplay.from_predictions(y_test_sel, y_pred_sel, ax=ax_cm)
        ax_cm.set_title(f"Confusion Matrix — {selected_model_name}")
        plt.tight_layout()
        st.pyplot(fig_cm)

    with col_roc:
        if y_proba_sel is not None:
            fig_roc, ax_roc = plt.subplots(figsize=(5.5, 4.5))
            RocCurveDisplay.from_predictions(y_test_sel, y_proba_sel, ax=ax_roc)
            ax_roc.set_title(f"ROC Curve — {selected_model_name}")
            plt.tight_layout()
            st.pyplot(fig_roc)
        else:
            st.info("ROC curve is not available for this model.")

    st.markdown("### Feature Importance / Coefficient Strength")
    try:
        pre = model.named_steps["preprocessor"]
        feature_names = pre.get_feature_names_out()
        importance_df = safe_feature_importance(model, feature_names)
        if importance_df is not None:
            top_imp = importance_df.head(15).iloc[::-1]
            fig_imp, ax_imp = plt.subplots(figsize=(8, 5.5))
            ax_imp.barh(top_imp["Feature"], top_imp["Importance"])
            ax_imp.set_title(f"Top Features — {selected_model_name}")
            plt.tight_layout()
            st.pyplot(fig_imp)
        else:
            st.info("Feature importance is not directly available for this model.")
    except Exception:
        st.info("Feature importance could not be generated.")

with tab4:
    section_title("AI Studio Validation", "Benchmark your implementation against external AI Studio results.")
    ai_df = load_ai_studio_data()

    if ai_df is None:
        st.warning("AI Studio CSV files were not found. Place the exported CSV files alongside the app to enable this section.")
    else:
        merged = results_df.merge(ai_df, on="Model", how="left")

        if "AI Accuracy" in merged.columns:
            merged["Accuracy Gap"] = merged["Accuracy"] - merged["AI Accuracy"]
        if "AI F1" in merged.columns:
            merged["F1 Gap"] = merged["F1 Score"] - merged["AI F1"]
        if "AI ROC-AUC" in merged.columns:
            merged["ROC-AUC Gap"] = merged["ROC-AUC"] - merged["AI ROC-AUC"]

        st.dataframe(merged, use_container_width=True)

        available_plot_pairs = []
        if "AI Accuracy" in merged.columns:
            available_plot_pairs.append((["Accuracy", "AI Accuracy"], "Accuracy: Local vs AI Studio"))
        if "AI F1" in merged.columns:
            available_plot_pairs.append((["F1 Score", "AI F1"], "F1 Score: Local vs AI Studio"))
        if "AI ROC-AUC" in merged.columns:
            available_plot_pairs.append((["ROC-AUC", "AI ROC-AUC"], "ROC-AUC: Local vs AI Studio"))

        for cols, title in available_plot_pairs:
            plot_metric_bar(merged, cols, title)

        st.markdown("### Ranking Consistency")
        rank_df = merged[["Model", "Accuracy"]].copy()
        rank_df["Local Rank"] = rank_df["Accuracy"].rank(ascending=False, method="min")
        if "AI Accuracy" in merged.columns:
            rank_df["AI Rank"] = merged["AI Accuracy"].rank(ascending=False, method="min")
        st.dataframe(rank_df.sort_values("Local Rank"), use_container_width=True)

        if "AI Accuracy" in merged.columns:
            corr = merged[["Accuracy", "AI Accuracy"]].dropna().corr().iloc[0, 1]
            st.metric("Correlation: Local Accuracy vs AI Studio Accuracy", f"{corr:.3f}")

with tab5:
    section_title("Patient Prediction", "Enter patient attributes to generate a single-case prediction.")
    best_key = DISPLAY_TO_KEY[results_df.iloc[0]["Model"]]
    best_model = fitted_models[best_key]

    st.caption(f"Predictions below use the current best-performing model: **{results_df.iloc[0]['Model']}**")

    input_cols = st.columns(3)
    user_input = {}

    for idx, col in enumerate(X.columns):
        col_box = input_cols[idx % 3]
        series = X[col]

        with col_box:
            if pd.api.types.is_numeric_dtype(series):
                min_v = float(np.nanmin(series))
                max_v = float(np.nanmax(series))
                mean_v = float(np.nanmean(series))
                user_input[col] = st.number_input(
                    col,
                    value=mean_v,
                    min_value=min_v,
                    max_value=max_v,
                )
            else:
                options = sorted(series.dropna().astype(str).unique().tolist())
                default_value = options[0] if options else ""
                user_input[col] = st.selectbox(col, options=options, index=0 if options else None)

    if st.button("Predict Heart Disease Risk", use_container_width=True):
        input_df = pd.DataFrame([user_input])
        pred = best_model.predict(input_df)[0]
        proba = best_model.predict_proba(input_df)[0, 1] if hasattr(best_model, "predict_proba") else None

        if pred == 1:
            st.error("Prediction: High risk of heart disease")
        else:
            st.success("Prediction: Low risk of heart disease")

        if proba is not None:
            st.metric("Predicted probability of heart disease", f"{proba:.2%}")

st.caption("Built for dissertation demonstration: English interface, cleaner visuals, and AI Studio comparison support.")
