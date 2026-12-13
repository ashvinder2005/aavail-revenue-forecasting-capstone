import os
import glob
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def evaluate_performance_drift(
    baseline_X: pd.DataFrame,
    baseline_y: np.ndarray,
    log_dir: str = "logs",
    country: str = "all",
):
    """
    Monitors production model health using Wasserstein distance (Earth Mover's Distance)
    between training target distribution and logged production predictions.
    """
    predict_logs = sorted(glob.glob(os.path.join(log_dir, "predict-*.log")))
    predict_logs = [p for p in predict_logs if not p.endswith("predict-test.log")]

    if not predict_logs:
        return {
            "status": "NO_PRODUCTION_LOGS",
            "message": "No production prediction logs found yet.",
            "wasserstein_distance": None,
        }

    dfs = [pd.read_csv(f) for f in predict_logs]
    prod_df = pd.concat(dfs, ignore_index=True)

    if country and country.lower() != "all":
        prod_df = prod_df[prod_df["country"] == country.lower()]

    if prod_df.empty:
        return {
            "status": "NO_RECORDS_FOR_COUNTRY",
            "country": country,
            "wasserstein_distance": None,
        }

    prod_preds = prod_df["y_pred"].astype(float).values
    w_dist = float(wasserstein_distance(baseline_y, prod_preds))
    baseline_std = float(np.std(baseline_y)) if np.std(baseline_y) > 0 else 1.0
    normalized_drift = round(w_dist / baseline_std, 4)

    drift_alert = bool(normalized_drift > 1.5)

    return {
        "status": "ALERT_RETRAIN_RECOMMENDED" if drift_alert else "HEALTHY",
        "country": country,
        "n_logged_predictions": int(len(prod_preds)),
        "wasserstein_distance": round(w_dist, 2),
        "normalized_drift_score": normalized_drift,
        "drift_alert": drift_alert,
        "mean_predicted_revenue": round(float(np.mean(prod_preds)), 2),
        "baseline_mean_revenue": round(float(np.mean(baseline_y)), 2),
    }
