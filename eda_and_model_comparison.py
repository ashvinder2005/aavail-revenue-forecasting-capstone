import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

from data_ingestion import generate_sample_data, fetch_data, convert_to_ts
from model import model_train, model_load


def run_eda_and_comparison(output_dir: str = "reports"):
    os.makedirs(output_dir, exist_ok=True)
    data_dir = "data/cs-train"
    if not glob.glob(os.path.join(data_dir, "*.json")):
        generate_sample_data(data_dir)

    df = fetch_data(data_dir)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    country_rev = df.groupby("country")["price"].sum().sort_values(ascending=True)
    country_rev.plot(kind="barh", ax=axes[0], color="#2b5c8f")
    axes[0].set_title("EDA: Total Revenue by Country", fontweight="bold")
    axes[0].set_xlabel("Total Revenue ($)")
    axes[0].set_ylabel("Country")
    axes[0].grid(axis="x", linestyle="--", alpha=0.5)

    ts_all = convert_to_ts(df, country=None)
    ts_all["rolling_30d"] = ts_all["revenue"].rolling(30).mean()
    axes[1].plot(ts_all["date"], ts_all["revenue"], alpha=0.35, label="Daily Revenue", color="#7f8c8d")
    axes[1].plot(ts_all["date"], ts_all["rolling_30d"], linewidth=2.2, label="30-Day Moving Avg", color="#d95f02")
    axes[1].set_title("EDA: Global Daily Revenue & 30-Day Trend", fontweight="bold")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Revenue ($)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    eda_path = os.path.join(output_dir, "eda_visualizations.png")
    plt.savefig(eda_path)
    plt.close()

    results = model_train(data_dir=data_dir, model_dir="models", log_dir="logs", test=False)
    all_metrics = results["all"]["metrics"]["all_models"]

    all_data, all_models = model_load(prefix="sl", data_dir=data_dir, model_dir="models", training=True)
    X_all, y_all, dates_all = all_data["all"]["X"], all_data["all"]["y"], all_data["all"]["dates"]

    split_idx = int(len(X_all) * 0.75)
    X_test, y_test, dates_test = X_all.iloc[split_idx:], y_all[split_idx:], pd.to_datetime(dates_all[split_idx:])

    naive_baseline_pred = X_test["revenue_30d"].values
    naive_rmse = float(np.sqrt(mean_squared_error(y_test, naive_baseline_pred)))

    best_model = all_models["all"]["model"]
    best_model_name = all_models["all"]["best_model_name"]
    model_pred = best_model.predict(X_test)
    model_rmse = float(np.sqrt(mean_squared_error(y_test, model_pred)))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=150)

    model_names = ["Naive Persistence\n(Baseline)"] + [m.replace("_", " ").title() for m in all_metrics.keys()]
    rmse_vals = [naive_rmse] + [v["rmse"] for v in all_metrics.values()]
    colors = ["#95a5a6", "#5dade2", "#2e86c1", "#1b4f72"]

    bars = axes[0].bar(model_names, rmse_vals, color=colors[:len(model_names)])
    axes[0].set_title("Model Comparison: Out-of-Sample RMSE (Lower is Better)", fontweight="bold")
    axes[0].set_ylabel("RMSE ($)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"${h:,.0f}", ha="center", va="bottom", fontsize=9)

    axes[1].plot(dates_test, y_test, label="Actual 30-Day Revenue", color="#111111", linewidth=2)
    axes[1].plot(dates_test, naive_baseline_pred, label=f"Baseline Forecast (RMSE=${naive_rmse:,.0f})", linestyle="--", color="#e74c3c")
    axes[1].plot(dates_test, model_pred, label=f"{best_model_name.title()} (RMSE=${model_rmse:,.0f})", linewidth=2, color="#27ae60")
    axes[1].set_title("Forecast Trajectory: Selected Model vs. Baseline", fontweight="bold")
    axes[1].set_xlabel("Forecast Origin Date")
    axes[1].set_ylabel("30-Day Projected Revenue ($)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    comp_path = os.path.join(output_dir, "model_vs_baseline_comparison.png")
    plt.savefig(comp_path)
    plt.close()

    print(f"Saved EDA plot -> {eda_path}")
    print(f"Saved Model Comparison plot -> {comp_path}")


if __name__ == "__main__":
    run_eda_and_comparison()
