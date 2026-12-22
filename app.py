"""
ML-Based Student Performance Prediction System
==============================================
A complete, end-to-end Machine Learning web application built with Streamlit
and Scikit-learn using the authentic UCI Student Performance Dataset
(Mathematics course: student-mat.csv, saved as student_performance.csv).

Run command:
    streamlit run main.py

Author: Academic Project Submission (B.Tech Information Technology)
Dataset Source: https://archive.ics.uci.edu/dataset/320/student+performance
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------------------------------
# Project Configuration & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "student_performance.csv"
MODEL_ARTIFACT_PATH = PROJECT_ROOT / "model_artifacts.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.2

NUMERIC_FEATURES: List[str] = [
    "age",
    "Medu",
    "Fedu",
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
]

CATEGORICAL_FEATURES: List[str] = [
    "sex",
    "school",
    "address",
    "schoolsup",
    "famsup",
    "internet",
    "higher",
]

FEATURE_COLUMNS: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "G3"
REQUIRED_COLUMNS: List[str] = FEATURE_COLUMNS + [TARGET_COLUMN]

# Friendly display labels for charts and forms
FEATURE_LABELS: Dict[str, str] = {
    "age": "Age (years)",
    "sex": "Gender",
    "school": "School",
    "address": "Address Type",
    "Medu": "Mother's Education",
    "Fedu": "Father's Education",
    "studytime": "Weekly Study Time",
    "failures": "Previous Class Failures",
    "absences": "School Absences",
    "schoolsup": "School Educational Support",
    "famsup": "Family Educational Support",
    "internet": "Home Internet Access",
    "higher": "Higher Education Interest",
    "G1": "First-Period Grade (G1)",
    "G2": "Second-Period Grade (G2)",
    "G3": "Final Grade (G3)",
}

EDUCATION_OPTIONS: Dict[int, str] = {
    0: "0 - None",
    1: "1 - Primary (4th grade)",
    2: "2 - 5th to 9th grade",
    3: "3 - Secondary education",
    4: "4 - Higher education",
}

STUDYTIME_OPTIONS: Dict[int, str] = {
    1: "1 - Less than 2 hours/week",
    2: "2 - 2 to 5 hours/week",
    3: "3 - 5 to 10 hours/week",
    4: "4 - More than 10 hours/week",
}

SCHOOL_OPTIONS: Dict[str, str] = {
    "GP": "GP - Gabriel Pereira",
    "MS": "MS - Mousinho da Silveira",
}

SEX_OPTIONS: Dict[str, str] = {
    "F": "Female (F)",
    "M": "Male (M)",
}

ADDRESS_OPTIONS: Dict[str, str] = {
    "U": "Urban (U)",
    "R": "Rural (R)",
}

YES_NO_OPTIONS: Dict[str, str] = {
    "yes": "Yes",
    "no": "No",
}

CATEGORY_ORDER: List[str] = [
    "Excellent",
    "Good",
    "Average",
    "Needs Improvement",
]

CATEGORY_COLORS: Dict[str, str] = {
    "Excellent": "#0D9488",
    "Good": "#2563EB",
    "Average": "#D97706",
    "Needs Improvement": "#DC2626",
}

# Academic Color Palette
NAVY = "#1B365D"
SLATE_BLUE = "#2B6CB0"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
TEXT_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"

ALLOWED_CATEGORICAL_VALUES: Dict[str, List[str]] = {
    "sex": ["F", "M"],
    "school": ["GP", "MS"],
    "address": ["U", "R"],
    "schoolsup": ["yes", "no"],
    "famsup": ["yes", "no"],
    "internet": ["yes", "no"],
    "higher": ["yes", "no"],
}

NUMERIC_BOUNDS: Dict[str, Tuple[int, int]] = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "studytime": (1, 4),
    "failures": (0, 4),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20),
}


# ---------------------------------------------------------------------------
# Data Loading, Verification & Hashing
# ---------------------------------------------------------------------------
def compute_file_sha256(path: Path) -> str:
    """Return SHA-256 hex digest of a file for dataset-artifact consistency."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """
    Load and validate the student_performance.csv dataset.

    Handles both comma-separated and semicolon-separated UCI formats gracefully,
    verifies required columns exist, and enforces numeric types for model features.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{dataset_path}'. "
            "Please place the authentic UCI 'student_performance.csv' file "
            "in the project root directory."
        )

    try:
        df = pd.read_csv(dataset_path)
        # Fallback if raw semicolon-delimited UCI CSV is accidentally supplied
        if len(df.columns) == 1 and ";" in str(df.columns[0]):
            df = pd.read_csv(dataset_path, sep=";")
    except Exception as exc:
        raise ValueError(
            f"Failed to read dataset '{dataset_path.name}': {exc}"
        ) from exc

    if df.empty:
        raise ValueError(f"Dataset '{dataset_path.name}' is empty.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_cols)
        )

    # Coerce numerical columns safely (keeps NaN for imputation if any exist)
    for col in NUMERIC_FEATURES + [TARGET_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Standardize categorical strings
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("string").str.strip()

    # Drop rows with missing target variable G3 only
    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    if df.empty:
        raise ValueError(
            "No valid records remain after removing missing final grade (G3) values."
        )

    return df


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute data-quality and summary statistics for the authentic dataset."""
    missing_total = int(df[REQUIRED_COLUMNS].isna().sum().sum())
    duplicates_total = int(df.duplicated().sum())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "required_columns": len(REQUIRED_COLUMNS),
        "missing_values": missing_total,
        "missing_by_column": df[REQUIRED_COLUMNS].isna().sum().to_dict(),
        "duplicate_rows": duplicates_total,
        "avg_grade": float(df[TARGET_COLUMN].mean()),
        "median_grade": float(df[TARGET_COLUMN].median()),
        "std_grade": float(df[TARGET_COLUMN].std()),
        "max_grade": float(df[TARGET_COLUMN].max()),
        "min_grade": float(df[TARGET_COLUMN].min()),
        "pass_count": int((df[TARGET_COLUMN] >= 10).sum()),
        "pass_rate": float((df[TARGET_COLUMN] >= 10).mean() * 100.0),
        "zero_grade_count": int((df[TARGET_COLUMN] == 0).sum()),
    }


# ---------------------------------------------------------------------------
# Performance Categorization, Validation & Recommendations
# ---------------------------------------------------------------------------
def categorize_performance(grade: float) -> Dict[str, str]:
    """
    Map a numerical grade (0-20) to project-defined academic performance tiers.

    Note: These thresholds are project-defined categories, not official UCI
    grading standards.
    """
    g = float(np.clip(grade, 0.0, 20.0))
    if g >= 16.0:
        return {
            "category": "Excellent",
            "color": CATEGORY_COLORS["Excellent"],
            "badge_bg": "#CCFBF1",
            "badge_text": "#115E59",
            "support_needed": "No — Maintain Momentum",
            "summary": (
                "Strong mastery of coursework. The student is projected to "
                "finish in the top performance tier."
            ),
        }
    if g >= 14.0:
        return {
            "category": "Good",
            "color": CATEGORY_COLORS["Good"],
            "badge_bg": "#DBEAFE",
            "badge_text": "#1E40AF",
            "support_needed": "No — Optional Enrichment",
            "summary": (
                "Above-average academic standing. Consistent habits can help "
                "push performance into the Excellent tier (16+)."
            ),
        }
    if g >= 10.0:
        return {
            "category": "Average",
            "color": CATEGORY_COLORS["Average"],
            "badge_bg": "#FEF3C7",
            "badge_text": "#92400E",
            "support_needed": "Monitor Closely",
            "summary": (
                "Satisfactory passing range, though targeted revision and "
                "stronger consistency are advised to build a safety buffer."
            ),
        }
    return {
        "category": "Needs Improvement",
        "color": CATEGORY_COLORS["Needs Improvement"],
        "badge_bg": "#FEE2E2",
        "badge_text": "#991B1B",
        "support_needed": "Yes — Additional Academic Support Recommended",
        "summary": (
            "Predicted final grade falls below the passing threshold (10/20). "
            "Early academic intervention and mentoring are strongly advised."
        ),
    }


def validate_student_input(raw_input: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """
    Validate all 15 student input fields strictly before model inference.

    Returns (cleaned_dict, error_list). If error_list is non-empty, cleaned_dict is None.
    """
    errors: List[str] = []
    cleaned: Dict[str, Any] = {}

    # Check missing keys
    for field in FEATURE_COLUMNS:
        if field not in raw_input or raw_input[field] is None or raw_input[field] == "":
            errors.append(f"Missing required field: {FEATURE_LABELS.get(field, field)}.")

    if errors:
        return None, errors

    # Validate numerical fields
    for field, (low, high) in NUMERIC_BOUNDS.items():
        val = raw_input[field]
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(
                f"{FEATURE_LABELS.get(field, field)} must be a valid number."
            )
            continue
        if np.isnan(num) or np.isinf(num):
            errors.append(
                f"{FEATURE_LABELS.get(field, field)} must be a finite number."
            )
            continue
        if num < low or num > high:
            errors.append(
                f"{FEATURE_LABELS.get(field, field)} must be between {low} and {high}."
            )
            continue
        cleaned[field] = int(round(num)) if float(num).is_integer() else num

    # Validate categorical fields
    for field, allowed in ALLOWED_CATEGORICAL_VALUES.items():
        val = str(raw_input[field]).strip()
        if val not in allowed:
            errors.append(
                f"{FEATURE_LABELS.get(field, field)} has invalid value '{val}'. "
                f"Expected one of: {', '.join(allowed)}."
            )
            continue
        cleaned[field] = val

    if errors:
        return None, errors
    return cleaned, []


def generate_recommendations(student: Dict[str, Any], predicted_grade: float) -> List[str]:
    """Generate tailored, actionable academic recommendations from input profile."""
    recs: List[str] = []
    g1 = float(student["G1"])
    g2 = float(student["G2"])
    studytime = int(student["studytime"])
    failures = int(student["failures"])
    absences = int(student["absences"])

    # Trajectory feedback
    if g2 < g1 - 1:
        recs.append(
            f"Second-period grade (G2 = {g2:g}) dropped compared to G1 ({g1:g}). "
            "Review recent syllabus topics immediately to recover lost momentum."
        )
    elif g2 > g1 + 1:
        recs.append(
            f"Positive grade trajectory detected (G1 = {g1:g} → G2 = {g2:g}). "
            "Keep applying the study strategies that drove this recent improvement."
        )

    # Risk-based recommendations
    if predicted_grade < 10:
        recs.append(
            "Schedule structured weekly tutoring or teacher office hours to strengthen "
            "core concepts before the final examination."
        )
    elif predicted_grade < 14:
        recs.append(
            "Focus on timed practice problems and past exam papers to move reliably "
            "from the Average range into the Good (14+) tier."
        )

    if studytime <= 2:
        recs.append(
            "Weekly study time is currently below 5 hours. Gradually increasing focused "
            "revision to 5–10 hours/week typically supports stronger retention."
        )

    if failures > 0:
        recs.append(
            f"With {failures} previous class failure(s), break weak topics into small "
            "weekly milestones and track concept mastery through short self-quizzes."
        )

    if absences >= 10:
        recs.append(
            f"High absence count ({absences} sessions) increases the risk of missed "
            "fundamentals. Prioritize regular attendance and collect notes for missed classes."
        )
    elif absences >= 5:
        recs.append(
            f"Moderate absences ({absences} sessions) noted. Ensure any missed lecture "
            "material is reviewed promptly."
        )

    if student["schoolsup"] == "no" and predicted_grade < 12:
        recs.append(
            "Consider enrolling in extra school educational support or remedial classes "
            "if available."
        )

    if student["famsup"] == "no" and predicted_grade < 12:
        recs.append(
            "Building a consistent home study routine with family check-ins or peer "
            "study groups can improve accountability."
        )

    if student["internet"] == "no":
        recs.append(
            "Without home internet access, download offline reference notes, textbooks, "
            "or leverage school library computer facilities for practice resources."
        )

    if student["higher"] == "no":
        recs.append(
            "Exploring career goals and practical applications of the subject can help "
            "increase motivation and long-term academic engagement."
        )

    if predicted_grade >= 16 and not recs:
        recs.append(
            "Maintain your current study discipline, attendance, and balanced schedule. "
            "Consider mentoring peers or tackling advanced challenge problems."
        )
    elif len(recs) < 2:
        recs.append(
            "Use active recall, spaced repetition, and concise summary sheets in the "
            "weeks leading up to the final assessment."
        )

    return recs


# ---------------------------------------------------------------------------
# Machine Learning Pipeline Training, Evaluation & Persistence
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """
    Create a leak-free Scikit-learn ColumnTransformer for numerical and
    categorical preprocessing.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_model_definitions() -> Dict[str, Any]:
    """Return the three regression algorithms required for comparison."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            random_state=RANDOM_STATE,
            max_depth=6,
            min_samples_leaf=5,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            max_depth=10,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
    }


def extract_feature_importance(pipeline: Pipeline, model_name: str) -> pd.DataFrame:
    """
    Extract human-readable feature importances (or standardized absolute
    coefficients for Linear Regression) from a fitted pipeline.
    """
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    raw_names = list(preprocessor.get_feature_names_out())
    pretty_names: List[str] = []
    for name in raw_names:
        if name.startswith("num__"):
            base = name.replace("num__", "")
            pretty_names.append(FEATURE_LABELS.get(base, base))
        elif name.startswith("cat__"):
            rest = name.replace("cat__", "")
            # Split last underscore for feature_category
            matched = False
            for cat_col in CATEGORICAL_FEATURES:
                prefix = f"{cat_col}_"
                if rest.startswith(prefix):
                    cat_val = rest[len(prefix) :]
                    pretty_names.append(
                        f"{FEATURE_LABELS.get(cat_col, cat_col)} = {cat_val}"
                    )
                    matched = True
                    break
            if not matched:
                pretty_names.append(rest)
        else:
            pretty_names.append(name)

    if hasattr(regressor, "feature_importances_"):
        values = np.asarray(regressor.feature_importances_, dtype=float)
        metric_type = "Gini / Variance Importance"
    elif hasattr(regressor, "coef_"):
        values = np.abs(np.asarray(regressor.coef_, dtype=float))
        metric_type = "Absolute Standardized Coefficient"
    else:
        return pd.DataFrame(columns=["Feature", "Importance", "Metric"])

    imp_df = (
        pd.DataFrame(
            {
                "Feature": pretty_names,
                "Importance": values,
                "Metric": metric_type,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    return imp_df


def train_and_evaluate(
    df: pd.DataFrame,
    dataset_hash: str,
    save_path: Optional[Path] = MODEL_ARTIFACT_PATH,
) -> Dict[str, Any]:
    """
    Train, cross-validate, evaluate, select the best model, and save artifacts
    using Joblib. All preprocessing is fit strictly on the training split to
    prevent data leakage.
    """
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = get_model_definitions()

    metrics_rows: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_predictions: Dict[str, np.ndarray] = {}
    feature_importances: Dict[str, pd.DataFrame] = {}

    for name, estimator in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )

        # 5-fold CV strictly on training fold to prevent test leakage
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="r2"
        )

        # Fit on full training split and evaluate on unseen holdout test split
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae = float(mean_absolute_error(y_test, y_pred))
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, y_pred))

        # Also evaluate clipped [0, 20] predictions for reference
        y_pred_clipped = np.clip(y_pred, 0.0, 20.0)
        mae_clipped = float(mean_absolute_error(y_test, y_pred_clipped))
        rmse_clipped = float(np.sqrt(mean_squared_error(y_test, y_pred_clipped)))
        r2_clipped = float(r2_score(y_test, y_pred_clipped))

        metrics_rows.append(
            {
                "Model": name,
                "MAE": mae,
                "MSE": mse,
                "RMSE": rmse,
                "R2": r2,
                "CV_R2_Mean": float(cv_scores.mean()),
                "CV_R2_Std": float(cv_scores.std()),
                "MAE_Clipped": mae_clipped,
                "RMSE_Clipped": rmse_clipped,
                "R2_Clipped": r2_clipped,
            }
        )
        fitted_pipelines[name] = pipe
        test_predictions[name] = y_pred
        feature_importances[name] = extract_feature_importance(pipe, name)

    comparison_df = (
        pd.DataFrame(metrics_rows)
        .sort_values(by=["R2", "RMSE"], ascending=[False, True])
        .reset_index(drop=True)
    )

    best_model_name = str(comparison_df.iloc[0]["Model"])
    best_pipeline = fitted_pipelines[best_model_name]

    artifacts: Dict[str, Any] = {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "all_pipelines": fitted_pipelines,
        "comparison_df": comparison_df,
        "y_test": y_test.to_numpy(dtype=float),
        "test_predictions": test_predictions,
        "feature_importances": feature_importances,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "total_size": int(len(X)),
        "random_state": RANDOM_STATE,
        "test_fraction": TEST_SIZE,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "dataset_hash": dataset_hash,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if save_path is not None:
        joblib.dump(artifacts, save_path)

    return artifacts


def load_or_train_artifacts(
    df: pd.DataFrame,
    dataset_path: Path = DATASET_PATH,
    artifact_path: Path = MODEL_ARTIFACT_PATH,
    force_retrain: bool = False,
) -> Tuple[Dict[str, Any], bool]:
    """
    Load saved Joblib model bundle if valid and matching the dataset hash.
    Otherwise train fresh models and save the artifact.

    Returns (artifacts, was_retrained).
    """
    dataset_hash = compute_file_sha256(dataset_path)

    if not force_retrain and artifact_path.exists():
        try:
            loaded = joblib.load(artifact_path)
            if (
                isinstance(loaded, dict)
                and loaded.get("dataset_hash") == dataset_hash
                and "best_pipeline" in loaded
                and "comparison_df" in loaded
                and loaded.get("feature_columns") == FEATURE_COLUMNS
            ):
                return loaded, False
        except Exception:
            # Corrupted or incompatible artifact — retrain cleanly
            pass

    artifacts = train_and_evaluate(df, dataset_hash=dataset_hash, save_path=artifact_path)
    return artifacts, True


def predict_grade(
    pipeline: Pipeline,
    student_input: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Validate input, run the saved Scikit-learn pipeline, and return the clamped
    prediction (0-20), raw prediction, category info, and recommendations.
    """
    cleaned, errors = validate_student_input(student_input)
    if errors or cleaned is None:
        raise ValueError(" | ".join(errors))

    input_df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    raw_pred = float(pipeline.predict(input_df)[0])
    clamped_pred = float(np.clip(raw_pred, 0.0, 20.0))
    was_clamped = abs(raw_pred - clamped_pred) > 1e-6

    category_info = categorize_performance(clamped_pred)
    recommendations = generate_recommendations(cleaned, clamped_pred)

    return {
        "cleaned_input": cleaned,
        "raw_prediction": raw_pred,
        "predicted_grade": clamped_pred,
        "was_clamped": was_clamped,
        "category_info": category_info,
        "recommendations": recommendations,
    }


# ---------------------------------------------------------------------------
# Plotly Chart Builders (Consistent Academic Theme)
# ---------------------------------------------------------------------------
def _apply_chart_style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=38, r=20, t=48, b=84),
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", color="#1E293B", size=11.5),
        title=dict(font=dict(size=13.5, color=NAVY), x=0.02, xanchor="left"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5),
            title_text="",
        ),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False)
    return fig


def make_category_bar_chart(df: pd.DataFrame) -> go.Figure:
    cats = df[TARGET_COLUMN].apply(lambda g: categorize_performance(g)["category"])
    counts = cats.value_counts().reindex(CATEGORY_ORDER, fill_value=0)
    pct = (counts / counts.sum() * 100.0).round(1) if counts.sum() > 0 else counts * 0

    fig = go.Figure(
        data=[
            go.Bar(
                x=counts.index.tolist(),
                y=counts.values.tolist(),
                marker_color=[CATEGORY_COLORS[c] for c in counts.index],
                text=[f"{int(v)} ({p:.1f}%)" for v, p in zip(counts.values, pct.values)],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Students: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Final Grade Distribution by Project-Defined Category",
        xaxis_title="Performance Category",
        yaxis_title="Number of Students",
        showlegend=False,
    )
    fig.update_yaxes(range=[0, max(counts.max() * 1.22, 10)])
    return _apply_chart_style(fig, height=340)


def make_grade_gauge(predicted_grade: float) -> go.Figure:
    cat = categorize_performance(predicted_grade)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(predicted_grade, 2),
            number={"suffix": " / 20", "font": {"size": 30, "color": NAVY}},
            title={
                "text": f"Predicted Grade — {cat['category']}",
                "font": {"size": 15, "color": cat["color"]},
            },
            gauge={
                "axis": {"range": [0, 20], "tickwidth": 1, "tickcolor": TEXT_MUTED},
                "bar": {"color": cat["color"], "thickness": 0.28},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": GRID_COLOR,
                "steps": [
                    {"range": [0, 10], "color": "#FEE2E2"},
                    {"range": [10, 14], "color": "#FEF3C7"},
                    {"range": [14, 16], "color": "#DBEAFE"},
                    {"range": [16, 20], "color": "#CCFBF1"},
                ],
                "threshold": {
                    "line": {"color": NAVY, "width": 3},
                    "thickness": 0.78,
                    "value": predicted_grade,
                },
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=24, r=24, t=48, b=16),
        paper_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, Arial, sans-serif"),
    )
    return fig


def make_final_grade_histogram(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df,
        x=TARGET_COLUMN,
        nbins=21,
        color_discrete_sequence=[SLATE_BLUE],
        title="Final Grade (G3) Distribution",
        labels={TARGET_COLUMN: "Final Grade (G3, out of 20)"},
    )
    fig.add_vline(
        x=float(df[TARGET_COLUMN].mean()),
        line_dash="dash",
        line_color=CRIMSON,
        annotation_text=f"Mean: {df[TARGET_COLUMN].mean():.2f}",
        annotation_position="top right",
        annotation_yshift=10,
    )
    fig.add_vline(
        x=10,
        line_dash="dot",
        line_color=TEAL,
        annotation_text="Pass (10)",
        annotation_position="top left",
        annotation_yshift=-4,
    )
    fig.update_layout(yaxis_title="Number of Students", bargap=0.08)
    return _apply_chart_style(fig, height=370)


def make_studytime_vs_grade_chart(df: pd.DataFrame) -> go.Figure:
    plot_df = df.copy()
    plot_df["StudyTimeLabel"] = plot_df["studytime"].map(
        {1: "<2 hrs", 2: "2–5 hrs", 3: "5–10 hrs", 4: ">10 hrs"}
    )
    order = ["<2 hrs", "2–5 hrs", "5–10 hrs", ">10 hrs"]
    fig = px.box(
        plot_df,
        x="StudyTimeLabel",
        y=TARGET_COLUMN,
        category_orders={"StudyTimeLabel": order},
        color="StudyTimeLabel",
        color_discrete_sequence=["#64748B", "#2B6CB0", "#0D9488", "#1B365D"],
        points="outliers",
        title="Study Time vs Final Grade (G3)",
        labels={"StudyTimeLabel": "Weekly Study Time", TARGET_COLUMN: "Final Grade (G3)"},
    )
    fig.update_traces(boxmean=True)
    fig.update_layout(showlegend=False)
    return _apply_chart_style(fig, height=370)


def make_scatter_with_trend(
    df: pd.DataFrame, x_col: str, title: str, x_label: str, show_identity: bool = False
) -> go.Figure:
    fig = px.scatter(
        df,
        x=x_col,
        y=TARGET_COLUMN,
        color="sex",
        color_discrete_map={"F": TEAL, "M": SLATE_BLUE},
        opacity=0.72,
        title=title,
        labels={x_col: x_label, TARGET_COLUMN: "Final Grade (G3)", "sex": "Gender"},
        hover_data=["school", "studytime", "failures", "absences"],
    )
    valid = df[[x_col, TARGET_COLUMN]].dropna()
    if len(valid) >= 2 and valid[x_col].nunique() > 1:
        x_vals = valid[x_col].to_numpy(dtype=float)
        y_vals = valid[TARGET_COLUMN].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        corr = float(np.corrcoef(x_vals, y_vals)[0, 1])
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                name=f"Linear Trend (r = {corr:.2f})",
                line=dict(color=CRIMSON, width=2.2, dash="dash"),
            )
        )
    if show_identity:
        fig.add_trace(
            go.Scatter(
                x=[0, 20],
                y=[0, 20],
                mode="lines",
                name="Ideal y = x",
                line=dict(color="#94A3B8", width=1.4, dash="dot"),
            )
        )
    return _apply_chart_style(fig, height=370)


def make_group_performance_chart(df: pd.DataFrame, group_col: str, label_map: Dict[str, str], title: str) -> go.Figure:
    plot_df = df.copy()
    plot_df["Group"] = plot_df[group_col].map(label_map).fillna(plot_df[group_col])
    plot_df["Category"] = plot_df[TARGET_COLUMN].apply(
        lambda g: categorize_performance(g)["category"]
    )
    summary = (
        plot_df.groupby(["Group", "Category"]).size().reset_index(name="Count")
    )
    fig = px.bar(
        summary,
        x="Group",
        y="Count",
        color="Category",
        barmode="group",
        category_orders={"Category": CATEGORY_ORDER},
        color_discrete_map=CATEGORY_COLORS,
        text_auto=True,
        title=title,
        labels={"Group": FEATURE_LABELS.get(group_col, group_col), "Count": "Students"},
    )
    return _apply_chart_style(fig, height=370)


def make_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    cols = NUMERIC_FEATURES + [TARGET_COLUMN]
    corr = df[cols].corr()
    labels = [c if c in ("G1", "G2", "G3") else FEATURE_LABELS[c].split(" (")[0] for c in cols]
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont={"size": 11},
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
            colorbar=dict(title="Pearson r"),
        )
    )
    fig.update_layout(title="Correlation Heatmap of Numerical Features and Final Grade (G3)")
    return _apply_chart_style(fig, height=460)


def make_model_comparison_charts(comparison_df: pd.DataFrame) -> Tuple[go.Figure, go.Figure]:
    melted_err = comparison_df.melt(
        id_vars="Model",
        value_vars=["MAE", "MSE", "RMSE"],
        var_name="Metric",
        value_name="Value",
    )
    err_fig = px.bar(
        melted_err,
        x="Model",
        y="Value",
        color="Metric",
        barmode="group",
        text=melted_err["Value"].map(lambda v: f"{v:.3f}"),
        color_discrete_map={"MAE": TEAL, "MSE": AMBER, "RMSE": NAVY},
        title="Error Metrics (Lower is Better)",
        labels={"Value": "Error Value"},
    )
    err_fig.update_traces(textposition="outside")
    err_fig.update_yaxes(range=[0, max(melted_err["Value"].max() * 1.22, 1.0)])
    _apply_chart_style(err_fig, height=370)

    r2_fig = go.Figure(
        data=[
            go.Bar(
                name="Test R² Score",
                x=comparison_df["Model"],
                y=comparison_df["R2"],
                marker_color=SLATE_BLUE,
                text=[f"{v:.4f}" for v in comparison_df["R2"]],
                textposition="outside",
            ),
            go.Bar(
                name="5-Fold CV R² (Train)",
                x=comparison_df["Model"],
                y=comparison_df["CV_R2_Mean"],
                marker_color=TEAL,
                text=[f"{v:.4f}" for v in comparison_df["CV_R2_Mean"]],
                textposition="outside",
            ),
        ]
    )
    r2_fig.update_layout(
        barmode="group",
        title="R² Score (Higher is Better)",
        yaxis_title="R² Score",
        yaxis_range=[0, 1.08],
    )
    _apply_chart_style(r2_fig, height=370)
    return err_fig, r2_fig


def make_actual_vs_predicted_chart(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str
) -> go.Figure:
    residuals = y_true - y_pred
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Test Samples",
            marker=dict(
                size=8,
                color=np.abs(residuals),
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title="|Error|"),
                line=dict(width=0.6, color=NAVY),
            ),
            hovertemplate="Actual: %{x:.1f}<br>Predicted: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 20],
            y=[0, 20],
            mode="lines",
            name="Perfect Prediction (y = x)",
            line=dict(color=CRIMSON, width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"Actual vs Predicted Final Grades — {model_name}",
        xaxis_title="Actual Final Grade (G3)",
        yaxis_title="Predicted Final Grade (G3)",
        xaxis_range=[-0.8, 20.8],
        yaxis_range=[-1.5, 21.5],
    )
    return _apply_chart_style(fig, height=390)


def make_feature_importance_chart(imp_df: pd.DataFrame, model_name: str, top_n: int = 12) -> go.Figure:
    top_df = imp_df.head(top_n).sort_values("Importance", ascending=True)
    metric_label = str(top_df["Metric"].iloc[0]) if not top_df.empty else "Importance"
    fig = go.Figure(
        go.Bar(
            x=top_df["Importance"],
            y=top_df["Feature"],
            orientation="h",
            marker_color=NAVY,
            text=[f"{v:.4f}" for v in top_df["Importance"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Value: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Top {len(top_df)} Feature Drivers — {model_name}",
        xaxis_title=metric_label,
        yaxis_title="",
        xaxis_range=[0, max(top_df["Importance"].max() * 1.24, 0.1)],
    )
    return _apply_chart_style(fig, height=400)


def make_residuals_histogram(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> go.Figure:
    residuals = y_true - y_pred
    fig = px.histogram(
        x=residuals,
        nbins=20,
        color_discrete_sequence=[TEAL],
        title=f"Prediction Residuals (Actual − Predicted) — {model_name}",
        labels={"x": "Residual Error (Grade Points)"},
    )
    fig.add_vline(x=0, line_dash="dash", line_color=CRIMSON)
    fig.update_layout(yaxis_title="Test Samples", bargap=0.08)
    return _apply_chart_style(fig, height=360)


# ---------------------------------------------------------------------------
# Streamlit Styling & UI Helper Functions
# ---------------------------------------------------------------------------
def inject_custom_css(st: Any) -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .hero-banner {
            background: linear-gradient(135deg, #1B365D 0%, #2B6CB0 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(27, 54, 93, 0.16);
        }
        .hero-banner h1 {
            color: #FFFFFF !important;
            font-size: 1.85rem;
            margin: 0 0 0.4rem 0;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .hero-banner p {
            color: #E2E8F0;
            font-size: 0.98rem;
            margin: 0;
            line-height: 1.55;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1B365D;
            border-radius: 12px;
            padding: 0.9rem 0.95rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
            min-height: 118px;
            height: 100%;
        }
        .kpi-card.teal { border-top-color: #0D9488; }
        .kpi-card.blue { border-top-color: #2563EB; }
        .kpi-card.amber { border-top-color: #D97706; }
        .kpi-card.crimson { border-top-color: #DC2626; }
        .kpi-label {
            color: #64748B;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            color: #0F172A;
            font-size: 1.32rem;
            font-weight: 700;
            line-height: 1.2;
            overflow-wrap: normal;
            word-break: normal;
        }
        .kpi-sub {
            color: #64748B;
            font-size: 0.8rem;
            margin-top: 0.25rem;
        }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        .section-card h3 {
            color: #1B365D;
            margin-top: 0;
            margin-bottom: 0.6rem;
            font-size: 1.12rem;
            font-weight: 700;
        }
        .section-title {
            color: #1B365D;
            font-size: 1.45rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .section-subtitle {
            color: #475569;
            font-size: 0.94rem;
            margin-bottom: 1.1rem;
        }
        .disclaimer-box {
            background: #EFF6FF;
            border-left: 4px solid #2563EB;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            color: #1E3A8A;
            font-size: 0.86rem;
            margin-bottom: 1rem;
            line-height: 1.45;
        }
        .result-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
            margin-top: 1rem;
        }
        .cat-badge {
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.88rem;
            letter-spacing: 0.02em;
        }
        div.stButton > button, div.stFormSubmitButton > button {
            background-color: #1B365D;
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1.25rem;
            transition: background-color 0.15s ease;
        }
        div.stButton > button:hover, div.stFormSubmitButton > button:hover {
            background-color: #2B6CB0;
            color: #FFFFFF;
        }
        .footer-note {
            text-align: center;
            color: #64748B;
            font-size: 0.8rem;
            padding-top: 1.5rem;
            border-top: 1px solid #E2E8F0;
            margin-top: 2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(st: Any, label: str, value: str, subtitle: str = "", accent: str = "") -> None:
    cls = f"kpi-card {accent}".strip()
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Application Pages
# ---------------------------------------------------------------------------
def render_home_page(st: Any, df: pd.DataFrame, stats: Dict[str, Any], artifacts: Dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>ML-Based Student Performance Prediction System</h1>
            <p>
                An interactive academic analytics and Machine Learning application built on the
                authentic <b>UCI Student Performance Dataset (Mathematics)</b> to predict final
                grades (G3), categorize student performance, identify learners who may need
                additional support, and compare regression algorithms rigorously.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer-box">
            <b>Academic Notice:</b> Predictions generated by this application are data-driven
            Machine Learning <b>estimates</b> based on historical student records and are not
            guaranteed examination results. Performance categories (Excellent, Good, Average,
            Needs Improvement) are project-defined thresholds, not official UCI grading standards.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI row (required metrics)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(st, "Total Students", f"{stats['rows']}", "Authentic UCI math records", "blue")
    with c2:
        render_kpi_card(st, "Average Final Grade", f"{stats['avg_grade']:.2f} / 20", f"Median: {stats['median_grade']:.1f} | SD: {stats['std_grade']:.2f}", "teal")
    with c3:
        render_kpi_card(st, "Highest Final Grade", f"{stats['max_grade']:.0f} / 20", "Maximum recorded G3", "teal")
    with c4:
        render_kpi_card(st, "Lowest Final Grade", f"{stats['min_grade']:.0f} / 20", f"{stats['zero_grade_count']} zero-score record(s)", "crimson")

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    # Secondary quick highlights
    best_row = artifacts["comparison_df"].iloc[0]
    s1, s2, s3 = st.columns(3)
    with s1:
        render_kpi_card(
            st,
            "Pass Rate (G3 ≥ 10)",
            f"{stats['pass_rate']:.1f}%",
            f"{stats['pass_count']} of {stats['rows']} students passed",
            "blue",
        )
    with s2:
        render_kpi_card(
            st,
            "Selected Best Model",
            str(artifacts["best_model_name"]).replace(" Regressor", ""),
            f"Test R² = {best_row['R2']:.4f} | MAE = {best_row['MAE']:.3f}",
            "teal",
        )
    with s3:
        render_kpi_card(
            st,
            "Dataset Quality",
            f"{stats['missing_values']} Missing",
            f"{stats['duplicate_rows']} duplicates | {stats['columns']} total attributes",
            "amber",
        )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    left, right = st.columns([1.05, 1.15])
    with left:
        st.markdown(
            """
            <div class="section-card">
                <h3>Project Introduction</h3>
                <p style="color:#334155; font-size:0.93rem; line-height:1.6;">
                    Educational institutions often identify academically at-risk students only
                    after final examination results are released. This system applies supervised
                    Machine Learning regression to demographic, socioeconomic, study-habit, and
                    mid-term grade records (G1 and G2) to estimate final outcomes (G3) early in
                    the term and support timely academic intervention.
                </p>
                <h3>Core Objectives</h3>
                <ul style="color:#334155; font-size:0.92rem; line-height:1.65; margin-bottom:0;">
                    <li>Predict expected final academic grade (0–20) from student inputs.</li>
                    <li>Categorize predicted performance and flag learners needing support.</li>
                    <li>Explore patterns through interactive Plotly visualizations.</li>
                    <li>Train and compare Linear Regression, Decision Tree, and Random Forest models.</li>
                    <li>Provide transparent evaluation metrics using a leak-free Scikit-learn pipeline.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.plotly_chart(make_category_bar_chart(df), width="stretch")

    with st.expander("Preview Authentic Dataset Snapshot (First 10 Records)"):
        st.dataframe(df[REQUIRED_COLUMNS].head(10), width="stretch", hide_index=True)
        st.caption(
            f"Source file: `{DATASET_PATH.name}` ({stats['rows']} rows × {stats['columns']} original columns; "
            f"displaying the 15 model features and target G3)."
        )


def render_prediction_page(st: Any, artifacts: Dict[str, Any]) -> None:
    st.markdown('<div class="section-title">Student Performance Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Enter student academic and background details to estimate the final mathematics grade (G3 out of 20).</div>',
        unsafe_allow_html=True,
    )

    best_name = artifacts["best_model_name"]
    best_row = artifacts["comparison_df"].iloc[0]

    st.markdown(
        f"""
        <div class="disclaimer-box">
            <b>Estimate Disclaimer:</b> Predictions are generated live by the trained
            <b>{best_name}</b> pipeline (Test R² = <b>{best_row['R2']:.4f}</b>, Test MAE =
            <b>{best_row['MAE']:.3f}</b> grade points). Results are statistical estimates,
            <b>not guaranteed examination scores</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("student_prediction_form", clear_on_submit=False):
        st.markdown("#### 1. Student Profile")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            age = st.number_input("Age (years)", min_value=15, max_value=22, value=17, step=1)
        with p2:
            sex = st.selectbox("Gender", options=list(SEX_OPTIONS.keys()), format_func=lambda k: SEX_OPTIONS[k])
        with p3:
            school = st.selectbox("School", options=list(SCHOOL_OPTIONS.keys()), format_func=lambda k: SCHOOL_OPTIONS[k])
        with p4:
            address = st.selectbox("Address Type", options=list(ADDRESS_OPTIONS.keys()), format_func=lambda k: ADDRESS_OPTIONS[k])

        st.markdown("#### 2. Family & Learning Environment")
        e1, e2, e3 = st.columns(3)
        with e1:
            medu = st.selectbox(
                "Mother's Education",
                options=list(EDUCATION_OPTIONS.keys()),
                index=3,
                format_func=lambda k: EDUCATION_OPTIONS[k],
            )
            schoolsup = st.selectbox(
                "School Support",
                options=["no", "yes"],
                format_func=lambda k: YES_NO_OPTIONS[k],
            )
        with e2:
            fedu = st.selectbox(
                "Father's Education",
                options=list(EDUCATION_OPTIONS.keys()),
                index=2,
                format_func=lambda k: EDUCATION_OPTIONS[k],
            )
            famsup = st.selectbox(
                "Family Support",
                options=["yes", "no"],
                format_func=lambda k: YES_NO_OPTIONS[k],
            )
        with e3:
            internet = st.selectbox(
                "Internet Access at Home",
                options=["yes", "no"],
                format_func=lambda k: YES_NO_OPTIONS[k],
            )
            higher = st.selectbox(
                "Higher Education Interest",
                options=["yes", "no"],
                format_func=lambda k: YES_NO_OPTIONS[k],
            )

        st.markdown("#### 3. Academic Record & Study Habits")
        a1, a2, a3, a4, a5 = st.columns(5)
        with a1:
            studytime = st.selectbox(
                "Weekly Study Time",
                options=list(STUDYTIME_OPTIONS.keys()),
                index=1,
                format_func=lambda k: STUDYTIME_OPTIONS[k],
            )
        with a2:
            failures = st.number_input("Previous Class Failures", min_value=0, max_value=4, value=0, step=1)
        with a3:
            absences = st.number_input("Number of Absences", min_value=0, max_value=93, value=4, step=1)
        with a4:
            g1 = st.number_input("First-Period Grade (G1)", min_value=0, max_value=20, value=12, step=1)
        with a5:
            g2 = st.number_input("Second-Period Grade (G2)", min_value=0, max_value=20, value=13, step=1)

        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("PREDICT STUDENT PERFORMANCE", width="stretch")

    if submitted:
        student_payload = {
            "age": age,
            "sex": sex,
            "school": school,
            "address": address,
            "Medu": medu,
            "Fedu": fedu,
            "studytime": studytime,
            "failures": failures,
            "absences": absences,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "internet": internet,
            "higher": higher,
            "G1": g1,
            "G2": g2,
        }
        try:
            result = predict_grade(artifacts["best_pipeline"], student_payload)
            st.session_state["last_prediction"] = result
        except ValueError as val_err:
            st.error(f"Input Validation Error: {val_err}")
            return
        except Exception as exc:
            st.error(f"Prediction Error: Unable to generate prediction ({exc}).")
            return

    if "last_prediction" in st.session_state:
        res = st.session_state["last_prediction"]
        pred = res["predicted_grade"]
        cat = res["category_info"]
        cleaned = res["cleaned_input"]

        st.markdown("---")
        st.markdown("### Prediction Results")

        r_left, r_right = st.columns([1.05, 1.15])
        with r_left:
            st.plotly_chart(make_grade_gauge(pred), width="stretch")
            if res["was_clamped"]:
                st.caption(
                    f"Note: Raw regression output ({res['raw_prediction']:.2f}) was bounded "
                    "to the valid 0–20 grading scale."
                )

        with r_right:
            st.markdown(
                f"""
                <div class="result-card">
                    <div style="color:#64748B; font-size:0.8rem; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;">
                        Estimated Final Grade (G3)
                    </div>
                    <div style="font-size:2.35rem; font-weight:800; color:#1B365D; margin:0.2rem 0 0.5rem 0;">
                        {pred:.2f} <span style="font-size:1.15rem; font-weight:500; color:#64748B;">/ 20</span>
                    </div>
                    <span class="cat-badge" style="background:{cat['badge_bg']}; color:{cat['badge_text']};">
                        {cat['category']}
                    </span>
                    <div style="margin-top:0.85rem; color:#334155; font-size:0.93rem; line-height:1.55;">
                        <b>Academic Support Status:</b> {cat['support_needed']}<br>
                        <b>Interpretation:</b> {cat['summary']}
                    </div>
                    <div style="margin-top:0.75rem; font-size:0.82rem; color:#64748B;">
                        Model used: <b>{best_name}</b> &nbsp;|&nbsp;
                        Input G1 → G2: <b>{cleaned['G1']} → {cleaned['G2']}</b> &nbsp;|&nbsp;
                        Estimated change from G2: <b>{pred - cleaned['G2']:+.2f}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Recommendations for Academic Improvement")
        for idx, rec in enumerate(res["recommendations"], start=1):
            st.markdown(f"- **{idx}.** {rec}")

        with st.expander("View Submitted Student Profile"):
            profile_rows = [
                {"Feature": FEATURE_LABELS[k], "Value": str(cleaned[k])}
                for k in FEATURE_COLUMNS
            ]
            st.dataframe(pd.DataFrame(profile_rows), width="stretch", hide_index=True)

        st.caption(
            "Performance Category Scale (project-defined, not official UCI standard): "
            "16–20 Excellent | 14–15.99 Good | 10–13.99 Average | Below 10 Needs Improvement."
        )


def render_analysis_page(st: Any, df: pd.DataFrame, stats: Dict[str, Any]) -> None:
    st.markdown('<div class="section-title">Exploratory Data Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Interactive Plotly visualizations derived from the authentic UCI Student Performance Dataset (student_performance.csv).</div>',
        unsafe_allow_html=True,
    )

    # Interactive filters
    f1, f2, f3 = st.columns(3)
    with f1:
        school_filter = st.multiselect(
            "Filter by School",
            options=["GP", "MS"],
            default=["GP", "MS"],
            format_func=lambda k: SCHOOL_OPTIONS[k],
        )
    with f2:
        sex_filter = st.multiselect(
            "Filter by Gender",
            options=["F", "M"],
            default=["F", "M"],
            format_func=lambda k: SEX_OPTIONS[k],
        )
    with f3:
        addr_filter = st.multiselect(
            "Filter by Address Type",
            options=["U", "R"],
            default=["U", "R"],
            format_func=lambda k: ADDRESS_OPTIONS[k],
        )

    filtered = df[
        df["school"].isin(school_filter)
        & df["sex"].isin(sex_filter)
        & df["address"].isin(addr_filter)
    ].copy()

    if filtered.empty:
        st.warning("No student records match the selected filters. Please select at least one option in each filter.")
        return

    st.caption(
        f"Displaying **{len(filtered)}** of **{len(df)}** authentic student records "
        f"(Average G3: **{filtered[TARGET_COLUMN].mean():.2f}** / 20)."
    )

    # Row 1: Distribution & Study time
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(make_final_grade_histogram(filtered), width="stretch")
    with col2:
        st.plotly_chart(make_studytime_vs_grade_chart(filtered), width="stretch")

    # Row 2: Absences & G1 vs G3
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(
            make_scatter_with_trend(
                filtered, "absences", "Absences vs Final Grade (G3)", "School Absences"
            ),
            width="stretch",
        )
    with col4:
        st.plotly_chart(
            make_scatter_with_trend(
                filtered, "G1", "First-Period Grade (G1) vs Final Grade (G3)", "First-Period Grade (G1)", show_identity=True
            ),
            width="stretch",
        )

    # Row 3: G2 vs G3 & Performance by Gender
    col5, col6 = st.columns(2)
    with col5:
        st.plotly_chart(
            make_scatter_with_trend(
                filtered, "G2", "Second-Period Grade (G2) vs Final Grade (G3)", "Second-Period Grade (G2)", show_identity=True
            ),
            width="stretch",
        )
    with col6:
        st.plotly_chart(
            make_group_performance_chart(
                filtered, "sex", {"F": "Female", "M": "Male"}, "Performance Distribution by Gender"
            ),
            width="stretch",
        )

    # Row 4: Performance by School & Insights
    col7, col8 = st.columns([1.15, 0.85])
    with col7:
        st.plotly_chart(
            make_group_performance_chart(
                filtered,
                "school",
                {"GP": "GP (Gabriel Pereira)", "MS": "MS (Mousinho da Silveira)"},
                "Performance Distribution by School",
            ),
            width="stretch",
        )
    with col8:
        corr_g2 = filtered["G2"].corr(filtered["G3"]) if len(filtered) > 1 else 0.0
        corr_g1 = filtered["G1"].corr(filtered["G3"]) if len(filtered) > 1 else 0.0
        corr_fail = filtered["failures"].corr(filtered["G3"]) if len(filtered) > 1 else 0.0
        corr_study = filtered["studytime"].corr(filtered["G3"]) if len(filtered) > 1 else 0.0
        st.markdown(
            f"""
            <div class="section-card" style="height:370px;">
                <h3>Key Statistical Observations</h3>
                <ul style="color:#334155; font-size:0.91rem; line-height:1.7;">
                    <li><b>G2 ↔ G3 Correlation:</b> r = <b>{corr_g2:.3f}</b> — strongest linear predictor of final grade.</li>
                    <li><b>G1 ↔ G3 Correlation:</b> r = <b>{corr_g1:.3f}</b> — strong early-term indicator.</li>
                    <li><b>Failures ↔ G3 Correlation:</b> r = <b>{corr_fail:.3f}</b> — prior failures negatively impact outcomes.</li>
                    <li><b>Study Time ↔ G3 Correlation:</b> r = <b>{corr_study:.3f}</b> — modest positive relationship.</li>
                    <li><b>Zero Scores:</b> {(filtered['G3'] == 0).sum()} student(s) recorded G3 = 0, contributing to skewed residuals in regression models.</li>
                </ul>
                <p style="font-size:0.83rem; color:#64748B; margin-bottom:0;">
                    All correlations are computed live from the currently filtered authentic dataset.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 5: Full Correlation Heatmap
    st.plotly_chart(make_correlation_heatmap(filtered), width="stretch")

    with st.expander("Data Quality & Descriptive Statistics Summary"):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Rows", stats["rows"])
        q2.metric("Original Columns", stats["columns"])
        q3.metric("Missing Values", stats["missing_values"])
        q4.metric("Duplicate Rows", stats["duplicate_rows"])
        st.dataframe(
            filtered[NUMERIC_FEATURES + [TARGET_COLUMN]].describe().T.round(2),
            width="stretch",
        )


def render_evaluation_page(st: Any, df: pd.DataFrame, artifacts: Dict[str, Any]) -> None:
    st.markdown('<div class="section-title">Model Evaluation & Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Side-by-side holdout test evaluation of Linear Regression, Decision Tree Regressor, and Random Forest Regressor.</div>',
        unsafe_allow_html=True,
    )

    comp_df: pd.DataFrame = artifacts["comparison_df"]
    best_name: str = artifacts["best_model_name"]
    best_row = comp_df.iloc[0]

    # Top banner highlighting best model
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(st, "Best Model (Test R²)", best_name.replace(" Regressor", ""), f"Trained: {artifacts['trained_at']}", "teal")
    with c2:
        render_kpi_card(st, "Test R² Score", f"{best_row['R2']:.4f}", f"5-Fold CV R²: {best_row['CV_R2_Mean']:.4f} ± {best_row['CV_R2_Std']:.3f}", "blue")
    with c3:
        render_kpi_card(st, "Test RMSE", f"{best_row['RMSE']:.4f}", f"Test MSE: {best_row['MSE']:.4f}", "amber")
    with c4:
        render_kpi_card(st, "Test MAE", f"{best_row['MAE']:.4f}", f"Split: {artifacts['train_size']} train / {artifacts['test_size']} test", "blue")

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    # Comparison table
    st.markdown("#### Model Comparison Table (Holdout Test Set)")
    display_df = comp_df[
        ["Model", "MAE", "MSE", "RMSE", "R2", "CV_R2_Mean", "CV_R2_Std"]
    ].copy()
    display_df.columns = [
        "Algorithm",
        "MAE",
        "MSE",
        "RMSE",
        "R² Score",
        "5-Fold CV R² (Mean)",
        "CV R² Std",
    ]
    display_df["Selected"] = [
        "★ Best Model" if m == best_name else "" for m in display_df["Algorithm"]
    ]
    st.dataframe(
        display_df.style.format(
            {
                "MAE": "{:.4f}",
                "MSE": "{:.4f}",
                "RMSE": "{:.4f}",
                "R² Score": "{:.4f}",
                "5-Fold CV R² (Mean)": "{:.4f}",
                "CV R² Std": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    err_fig, r2_fig = make_model_comparison_charts(comp_df)
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(err_fig, width="stretch")
    with g2:
        st.plotly_chart(r2_fig, width="stretch")

    st.markdown("#### Detailed Diagnostic Plots")
    model_names = comp_df["Model"].tolist()
    selected_model = st.selectbox(
        "Inspect diagnostics for algorithm:",
        options=model_names,
        index=0,
    )
    y_test = artifacts["y_test"]
    y_pred = artifacts["test_predictions"][selected_model]

    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(make_actual_vs_predicted_chart(y_test, y_pred, selected_model), width="stretch")
    with d2:
        st.plotly_chart(make_residuals_histogram(y_test, y_pred, selected_model), width="stretch")

    imp_df = artifacts["feature_importances"].get(selected_model, pd.DataFrame())
    if not imp_df.empty:
        st.plotly_chart(make_feature_importance_chart(imp_df, selected_model, top_n=12), width="stretch")

    # Explanation of performance
    worst_row = comp_df.iloc[-1]
    st.markdown(
        f"""
        <div class="section-card">
            <h3>Interpretation of Model Performance</h3>
            <p style="color:#334155; font-size:0.93rem; line-height:1.6;">
                All three algorithms were trained inside identical Scikit-learn <code>Pipeline</code>
                and <code>ColumnTransformer</code> workflows (median imputation + standard scaling for
                numerical features; most-frequent imputation + one-hot encoding for categorical features),
                using an <b>80/20 train-test split</b> (<b>{artifacts['train_size']}</b> training and
                <b>{artifacts['test_size']}</b> unseen test records, <code>random_state={artifacts['random_state']}</code>)
                to prevent data leakage.
            </p>
            <ul style="color:#334155; font-size:0.92rem; line-height:1.65;">
                <li><b>Best Model Selection:</b> <b>{best_name}</b> achieved the highest holdout test
                R² (<b>{best_row['R2']:.4f}</b>) and lowest RMSE (<b>{best_row['RMSE']:.4f}</b>) and
                was therefore selected and persisted via Joblib (<code>{MODEL_ARTIFACT_PATH.name}</code>).</li>
                <li><b>Explained Variance:</b> An R² of {best_row['R2']:.4f} indicates the model explains
                approximately <b>{best_row['R2'] * 100:.1f}%</b> of the variance in unseen students' final
                grades (G3), with an average absolute error of <b>{best_row['MAE']:.2f}</b> grade points
                on a 0–20 scale.</li>
                <li><b>Comparison vs Baseline:</b> {best_name} outperformed
                {worst_row['Model']} (R² = {worst_row['R2']:.4f}, RMSE = {worst_row['RMSE']:.4f}) on the
                test set.</li>
                <li><b>Real-World Zero-Score Effect:</b> In the authentic UCI Mathematics dataset, several
                students have G3 = 0 (often representing absence from the final exam rather than low
                midterm ability), which naturally introduces large residuals for any regression model.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Retrain All Models & Refresh Saved Artifact"):
        with st.spinner("Training Linear Regression, Decision Tree, and Random Forest..."):
            new_artifacts, _ = load_or_train_artifacts(df, force_retrain=True)
            st.session_state["artifacts"] = new_artifacts
            st.success(
                f"Models retrained successfully. Selected best model: "
                f"{new_artifacts['best_model_name']}."
            )
            st.rerun()


def render_about_page(st: Any) -> None:
    st.markdown('<div class="section-title">About This Project</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Academic documentation overview for B.Tech Information Technology submission.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-card">
            <h3>Introduction</h3>
            <p style="color:#334155; font-size:0.93rem; line-height:1.6;">
                The <b>ML-Based Student Performance Prediction System</b> is a full-stack Python
                Machine Learning web application developed to estimate student final examination
                grades (G3) from historical academic, demographic, and behavioral attributes.
                By combining predictive modeling with interactive visual analytics, the system
                helps educators and students identify potential academic risks early enough to
                provide meaningful support.
            </p>
            <h3>Problem Statement</h3>
            <p style="color:#334155; font-size:0.93rem; line-height:1.6;">
                Conventional academic monitoring relies heavily on manual review of attendance
                and midterm marks after performance issues have already escalated. Without a
                data-driven, repeatable forecasting tool, schools lack an objective way to
                estimate final outcomes and prioritize timely mentoring for at-risk learners.
            </p>
            <h3>Objectives</h3>
            <ul style="color:#334155; font-size:0.92rem; line-height:1.65;">
                <li>Acquire and verify the authentic UCI Student Performance Dataset (Mathematics).</li>
                <li>Design a leak-free Scikit-learn preprocessing and regression pipeline.</li>
                <li>Train, evaluate, and compare Linear Regression, Decision Tree, and Random Forest regressors.</li>
                <li>Deploy the best model in a multi-page interactive Streamlit dashboard.</li>
                <li>Deliver actionable grade interpretations, risk categorization, and visual analytics.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="section-card">
                <h3>Existing System</h3>
                <ul style="color:#334155; font-size:0.91rem; line-height:1.65; margin-bottom:0;">
                    <li>Manual tracking using spreadsheets and static report cards.</li>
                    <li>Reactive intervention after final exams are completed.</li>
                    <li>No systematic comparison of academic and socioeconomic factors.</li>
                    <li>Subjective judgment of which students require extra support.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="section-card">
                <h3>Proposed System</h3>
                <ul style="color:#334155; font-size:0.91rem; line-height:1.65; margin-bottom:0;">
                    <li>Automated Machine Learning pipeline trained on authentic UCI data.</li>
                    <li>Proactive grade estimation (0–20) before final examinations.</li>
                    <li>Interactive Plotly analysis dashboard with multi-factor filters.</li>
                    <li>Transparent evaluation metrics (MAE, MSE, RMSE, R²) and tailored advice.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Technologies Used")
    tech_df = pd.DataFrame(
        [
            {"Component": "Programming Language", "Technology": "Python 3.12"},
            {"Component": "Frontend / Web Framework", "Technology": "Streamlit"},
            {"Component": "Data Processing", "Technology": "Pandas, NumPy"},
            {"Component": "Machine Learning", "Technology": "Scikit-learn (Pipeline, ColumnTransformer)"},
            {"Component": "Visualization", "Technology": "Plotly, Matplotlib"},
            {"Component": "Model Persistence", "Technology": "Joblib"},
            {"Component": "Report Generation", "Technology": "ReportLab"},
            {"Component": "Dataset", "Technology": "UCI Student Performance Dataset (student-mat.csv)"},
            {"Component": "Version Control", "Technology": "Git and GitHub"},
        ]
    )
    st.dataframe(tech_df, width="stretch", hide_index=True)

    st.markdown("#### Dataset Information & Feature Dictionary")
    st.markdown(
        """
        - **Dataset Name:** Student Performance Data Set (Mathematics course, `student-mat.csv`)
        - **Source:** [UCI Machine Learning Repository — Dataset #320](https://archive.ics.uci.edu/dataset/320/student+performance)
        - **Original Authors:** Paulo Cortez & Alice Silva (2008), University of Minho, Portugal
        - **Citation:** Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* EUROSIS.
        - **Local File:** `student_performance.csv` (395 authentic student records, 33 original attributes; 15 input features + `G3` target used by the model).
        """
    )

    dict_rows = [
        {"Column": "age", "Type": "Numeric", "Description": "Student's age (15 to 22 years)"},
        {"Column": "sex", "Type": "Binary", "Description": "Student's gender ('F' = female, 'M' = male)"},
        {"Column": "school", "Type": "Binary", "Description": "'GP' (Gabriel Pereira) or 'MS' (Mousinho da Silveira)"},
        {"Column": "address", "Type": "Binary", "Description": "Home address type ('U' = urban, 'R' = rural)"},
        {"Column": "Medu / Fedu", "Type": "Ordinal (0–4)", "Description": "Mother's / Father's education (0: none to 4: higher education)"},
        {"Column": "studytime", "Type": "Ordinal (1–4)", "Description": "Weekly study time (1: <2h, 2: 2–5h, 3: 5–10h, 4: >10h)"},
        {"Column": "failures", "Type": "Numeric (0–4)", "Description": "Number of past class failures"},
        {"Column": "absences", "Type": "Numeric (0–93)", "Description": "Number of school absences"},
        {"Column": "schoolsup", "Type": "Binary", "Description": "Extra school educational support (yes/no)"},
        {"Column": "famsup", "Type": "Binary", "Description": "Family educational support (yes/no)"},
        {"Column": "internet", "Type": "Binary", "Description": "Internet access at home (yes/no)"},
        {"Column": "higher", "Type": "Binary", "Description": "Wants to take higher education (yes/no)"},
        {"Column": "G1", "Type": "Numeric (0–20)", "Description": "First-period Mathematics grade"},
        {"Column": "G2", "Type": "Numeric (0–20)", "Description": "Second-period Mathematics grade"},
        {"Column": "G3", "Type": "Numeric (0–20)", "Description": "Final Mathematics grade (prediction target)"},
    ]
    st.dataframe(pd.DataFrame(dict_rows), width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="section-card">
            <h3>Machine Learning Methodology</h3>
            <ol style="color:#334155; font-size:0.92rem; line-height:1.68;">
                <li><b>Data Acquisition & Verification:</b> Load authentic UCI Mathematics data, check dimensions, data types, missing values, and duplicates.</li>
                <li><b>Train-Test Split:</b> Partition data into 80% training and 20% unseen testing sets with fixed <code>random_state=42</code>.</li>
                <li><b>Preprocessing Pipeline:</b> Fit <code>ColumnTransformer</code> strictly on training data (median imputation + <code>StandardScaler</code> for numeric; most-frequent imputation + <code>OneHotEncoder</code> for categorical).</li>
                <li><b>Model Training & Validation:</b> Train Linear Regression, Decision Tree Regressor, and Random Forest Regressor with 5-fold cross-validation on training data.</li>
                <li><b>Evaluation & Selection:</b> Measure MAE, MSE, RMSE, and R² on the holdout test set and select the top-performing model.</li>
                <li><b>Persistence & Deployment:</b> Serialize the full pipeline with Joblib and serve real-time validated predictions in Streamlit.</li>
            </ol>
            <h3>System Limitations</h3>
            <ul style="color:#334155; font-size:0.91rem; line-height:1.65;">
                <li>Trained on 395 students from two Portuguese secondary schools; patterns may not generalize directly to other curricula or countries.</li>
                <li>G1 and G2 strongly influence predictions; accuracy drops if prior period grades are unavailable.</li>
                <li>Does not capture psychological, health, or sudden external exam-day factors.</li>
                <li>Predictions are statistical estimates and must not replace educator judgment.</li>
            </ul>
            <h3>Future Scope</h3>
            <ul style="color:#334155; font-size:0.91rem; line-height:1.65; margin-bottom:0;">
                <li>Integrate multi-subject datasets (e.g., Portuguese `student-por.csv`) and larger institutional cohorts.</li>
                <li>Add hyperparameter tuning (GridSearchCV) and gradient boosting models (XGBoost / LightGBM).</li>
                <li>Incorporate explainability frameworks such as SHAP for per-student prediction attributions.</li>
                <li>Support batch CSV uploads for educators to screen entire classrooms at once.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Streamlit Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        import streamlit as st
    except ImportError as exc:
        raise SystemExit(
            f"Streamlit dependency is missing ({exc}). Run: pip install -r requirements.txt"
        ) from exc

    st.set_page_config(
        page_title="ML-Based Student Performance Prediction System",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css(st)

    # Sidebar Navigation Header
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.9rem 0; border-bottom:1px solid #E2E8F0; margin-bottom:0.85rem;">
                <div style="font-size:1.15rem; font-weight:800; color:#1B365D; line-height:1.25;">
                    Student Performance Predictor
                </div>
                <div style="font-size:0.78rem; color:#64748B; margin-top:0.2rem;">
                    UCI ML Academic Project
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "Home / Dashboard",
                "Student Performance Prediction",
                "Data Analysis",
                "Model Evaluation",
                "About Project",
            ],
            label_visibility="collapsed",
        )

    # Load dataset safely
    try:
        df = load_dataset(DATASET_PATH)
        stats = inspect_dataset(df)
    except Exception as exc:
        st.error(f"Dataset Loading Error: {exc}")
        st.info(
            "Ensure `student_performance.csv` (from UCI Dataset #320 `student-mat.csv`) "
            "is present in the same directory as `main.py`."
        )
        return

    # Load or train model bundle safely
    try:
        if "artifacts" not in st.session_state:
            with st.spinner("Loading Machine Learning pipeline..."):
                artifacts, _ = load_or_train_artifacts(df)
                st.session_state["artifacts"] = artifacts
        artifacts = st.session_state["artifacts"]
    except Exception as exc:
        st.error(f"Model Pipeline Error: {exc}")
        return

    # Sidebar status footer
    with st.sidebar:
        best_row = artifacts["comparison_df"].iloc[0]
        st.markdown(
            f"""
            <div style="margin-top:1.4rem; padding:0.85rem; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; font-size:0.8rem; color:#334155;">
                <div style="font-weight:700; color:#1B365D; margin-bottom:0.35rem;">Active ML Model</div>
                <div><b>{artifacts['best_model_name']}</b></div>
                <div style="margin-top:0.25rem; color:#475569;">
                    Test R²: <b>{best_row['R2']:.4f}</b><br>
                    Test RMSE: <b>{best_row['RMSE']:.3f}</b><br>
                    Test MAE: <b>{best_row['MAE']:.3f}</b>
                </div>
                <div style="margin-top:0.45rem; font-size:0.75rem; color:#64748B;">
                    Dataset: {stats['rows']} authentic UCI rows<br>
                    Split: {artifacts['train_size']} train / {artifacts['test_size']} test
                </div>
            </div>
            <div style="margin-top:0.75rem; font-size:0.73rem; color:#64748B; line-height:1.4;">
                Predictions are statistical estimates and not guaranteed examination results.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Page routing
    if page == "Home / Dashboard":
        render_home_page(st, df, stats, artifacts)
    elif page == "Student Performance Prediction":
        render_prediction_page(st, artifacts)
    elif page == "Data Analysis":
        render_analysis_page(st, df, stats)
    elif page == "Model Evaluation":
        render_evaluation_page(st, df, artifacts)
    elif page == "About Project":
        render_about_page(st)

    st.markdown(
        """
        <div class="footer-note">
            ML-Based Student Performance Prediction System &bull;
            Authentic Dataset: UCI Student Performance (Mathematics, Cortez &amp; Silva 2008) &bull;
            Predictions are estimates, not guaranteed examination results.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
