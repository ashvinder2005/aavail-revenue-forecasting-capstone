import os
import csv
import time
from datetime import date, datetime, timezone


def update_train_log(
    tag: str,
    date_range: tuple,
    eval_metrics: dict,
    runtime: str,
    model_version: float,
    model_version_note: str,
    log_dir: str = "logs",
    test: bool = False,
):
    """
    Writes model training metadata and evaluation metrics to a CSV log file.
    Isolates test logs (train-test.log) from production logs (train-YYYY-MM.log).
    """
    os.makedirs(log_dir, exist_ok=True)
    today = date.today()
    if test:
        logfile = os.path.join(log_dir, "train-test.log")
    else:
        logfile = os.path.join(log_dir, f"train-{today.year}-{today.month:02d}.log")

    header = [
        "unique_id",
        "timestamp",
        "tag",
        "date_range",
        "eval_metrics",
        "model_version",
        "model_version_note",
        "runtime",
    ]
    write_header = not os.path.exists(logfile)

    with open(logfile, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(header)
        unique_id = f"{tag}-{int(time.time() * 1000)}"
        writer.writerow([
            unique_id,
            datetime.now(timezone.utc).isoformat(),
            tag,
            f"{date_range[0]}:{date_range[1]}",
            str(eval_metrics),
            model_version,
            model_version_note,
            runtime,
        ])
    return logfile


def update_predict_log(
    country: str,
    y_pred: float,
    y_proba,
    target_date: str,
    runtime: str,
    model_version: float,
    log_dir: str = "logs",
    test: bool = False,
):
    """
    Writes API inference requests and predictions to a CSV log file.
    Isolates test logs (predict-test.log) from production logs (predict-YYYY-MM.log).
    """
    os.makedirs(log_dir, exist_ok=True)
    today = date.today()
    if test:
        logfile = os.path.join(log_dir, "predict-test.log")
    else:
        logfile = os.path.join(log_dir, f"predict-{today.year}-{today.month:02d}.log")

    header = [
        "unique_id",
        "timestamp",
        "country",
        "y_pred",
        "y_proba",
        "target_date",
        "model_version",
        "runtime",
    ]
    write_header = not os.path.exists(logfile)

    with open(logfile, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(header)
        unique_id = f"{country}-{int(time.time() * 1000)}"
        writer.writerow([
            unique_id,
            datetime.now(timezone.utc).isoformat(),
            country,
            round(float(y_pred), 4),
            y_proba,
            target_date,
            model_version,
            runtime,
        ])
    return logfile
