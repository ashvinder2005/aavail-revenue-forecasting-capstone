import os
import re
import glob
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

from data_ingestion import fetch_data, convert_to_ts, engineer_features
from logger import update_train_log, update_predict_log

MODEL_VERSION = 0.1
MODEL_VERSION_NOTE = "Supervised learning baseline vs. ensemble (Ridge, RandomForest, GradientBoosting)"


def _train_single_country(
    df_ts: pd.DataFrame,
    tag: str,
    model_dir: str,
    log_dir: str,
    test: bool = False,
):
    """
    Compares multiple models (Baseline Ridge Regression, Random Forest, Gradient Boosting),
    selects the lowest RMSE model, saves the serialized artifact, and logs metrics.
    """
    start_time = time.time()
    X, y, dates = engineer_features(df_ts, training=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, shuffle=False
    )

    candidates = {
        "baseline_ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=10.0))
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42))
        ]),
        "gradient_boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42))
        ]),
    }

    comparison_results = {}
    best_name = None
    best_rmse = float("inf")
    best_model = None

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        comparison_results[name] = {"rmse": round(rmse, 2), "mae": round(mae, 2)}
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = pipe

    best_model.fit(X, y)

    os.makedirs(model_dir, exist_ok=True)
    prefix = "test" if test else "sl"
    safe_tag = re.sub(r"[^a-zA-Z0-9_-]", "_", tag.lower())
    model_path = os.path.join(
        model_dir, f"{prefix}-{safe_tag}-{str(MODEL_VERSION).replace('.', '_')}.joblib"
    )
    joblib.dump(
        {
            "model": best_model,
            "best_model_name": best_name,
            "comparison": comparison_results,
            "feature_columns": list(X.columns),
            "version": MODEL_VERSION,
        },
        model_path,
    )

    runtime = f"{time.time() - start_time:.2f}s"
    eval_metrics = {
        "selected_model": best_name,
        "best_rmse": round(best_rmse, 2),
        "all_models": comparison_results,
    }
    update_train_log(
        tag=safe_tag,
        date_range=(str(dates[0]), str(dates[-1])),
        eval_metrics=eval_metrics,
        runtime=runtime,
        model_version=MODEL_VERSION,
        model_version_note=MODEL_VERSION_NOTE,
        log_dir=log_dir,
        test=test,
    )
    return model_path, eval_metrics


def model_train(
    data_dir: str = "data/cs-train",
    model_dir: str = "models",
    log_dir: str = "logs",
    test: bool = False,
):
    """
    Trains and saves models for all countries combined ('all') as well as top individual countries.
    """
    df = fetch_data(data_dir)

    top_countries = (
        df.groupby("country")["price"].sum().nlargest(5).index.tolist()
    )
    targets = ["all"] + top_countries
    if test:
        targets = ["all", "United Kingdom"]

    results = {}
    for country in targets:
        df_ts = convert_to_ts(df, country=None if country == "all" else country)
        if len(df_ts) < 95:
            continue
        path, metrics = _train_single_country(
            df_ts, tag=country, model_dir=model_dir, log_dir=log_dir, test=test
        )
        results[country] = {"model_path": path, "metrics": metrics}
    return results


def model_load(
    prefix: str = "sl",
    data_dir: str = "data/cs-train",
    model_dir: str = "models",
    training: bool = False,
):
    """
    Loads all serialized models and pre-computed time-series feature tables into memory.
    """
    pattern = os.path.join(model_dir, f"{prefix}-*.joblib")
    model_files = sorted(glob.glob(pattern))
    if not model_files:
        raise FileNotFoundError(f"No trained models found matching {pattern}. Run model_train first.")

    models = {}
    for mf in model_files:
        base = os.path.basename(mf)
        parts = base[:-7].split("-")
        tag = parts[1]
        models[tag] = joblib.load(mf)

    df = fetch_data(data_dir)
    data_store = {}
    for tag in models.keys():
        country_arg = None if tag == "all" else tag.replace("_", " ")
        df_ts = convert_to_ts(df, country=country_arg)
        X, y, dates = engineer_features(df_ts, training=training)
        data_store[tag] = {"X": X, "y": y, "dates": dates, "ts": df_ts}

    return data_store, models


def model_predict(
    country: str,
    year: str,
    month: str,
    day: str,
    all_models: dict = None,
    all_data: dict = None,
    data_dir: str = "data/cs-train",
    model_dir: str = "models",
    log_dir: str = "logs",
    test: bool = False,
):
    """
    Predicts 30-day projected revenue starting from (year, month, day) for a specific
    country or 'all' countries combined, and logs the prediction.
    """
    start_time = time.time()
    prefix = "test" if test else "sl"

    if all_models is None or all_data is None:
        all_data, all_models = model_load(
            prefix=prefix, data_dir=data_dir, model_dir=model_dir, training=False
        )

    safe_tag = re.sub(r"[^a-zA-Z0-9_-]", "_", (country or "all").lower())
    if safe_tag not in all_models:
        raise ValueError(
            f"Country '{country}' is not available. Available models: {list(all_models.keys())}"
        )

    target_date = f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    dates = all_data[safe_tag]["dates"]
    X = all_data[safe_tag]["X"]

    if target_date not in dates:
        raise ValueError(
            f"Target date {target_date} out of available range ({dates[0]} to {dates[-1]})."
        )

    idx = int(np.where(dates == target_date)[0][0])
    query_X = X.iloc[[idx]]

    artifact = all_models[safe_tag]
    y_pred = float(artifact["model"].predict(query_X)[0])
    runtime = f"{time.time() - start_time:.4f}s"

    update_predict_log(
        country=safe_tag,
        y_pred=y_pred,
        y_proba=None,
        target_date=target_date,
        runtime=runtime,
        model_version=artifact["version"],
        log_dir=log_dir,
        test=test,
    )

    return {
        "country": country,
        "target_date": target_date,
        "y_pred": round(y_pred, 2),
        "model_selected": artifact["best_model_name"],
        "model_version": artifact["version"],
    }
