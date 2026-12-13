import os
import json
import glob
import re
import numpy as np
import pandas as pd


def fetch_data(data_dir: str) -> pd.DataFrame:
    """
    Automated data ingestion script/function that loads all JSON invoice files
    from the specified directory, standardizes inconsistent schema keys,
    cleans IDs, and returns a unified transaction DataFrame.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    file_list = sorted(glob.glob(os.path.join(data_dir, "*.json")))
    if not file_list:
        raise ValueError(f"No JSON files found in {data_dir}")

    correct_columns = [
        "country",
        "customer_id",
        "day",
        "invoice",
        "month",
        "price",
        "stream_id",
        "times_viewed",
        "year",
    ]

    all_dfs = []
    for file_path in file_list:
        with open(file_path, "r", encoding="utf-8") as f:
            records = json.load(f)
        df_temp = pd.DataFrame(records)

        rename_map = {
            "StreamID": "stream_id",
            "TimesViewed": "times_viewed",
            "total_price": "price",
        }
        df_temp = df_temp.rename(columns=rename_map)

        missing_cols = set(correct_columns) - set(df_temp.columns)
        if missing_cols:
            raise ValueError(f"File {file_path} missing required columns: {missing_cols}")

        df_temp = df_temp[correct_columns]
        all_dfs.append(df_temp)

    df = pd.concat(all_dfs, ignore_index=True)

    df["invoice"] = df["invoice"].astype(str).apply(lambda x: re.sub(r"\D+", "", x))
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["times_viewed"] = pd.to_numeric(df["times_viewed"], errors="coerce").fillna(0).astype(int)
    df = df.dropna(subset=["price"])

    df["invoice_date"] = pd.to_datetime(
        dict(year=df["year"], month=df["month"], day=df["day"]),
        errors="coerce"
    )
    df = df.dropna(subset=["invoice_date"]).sort_values("invoice_date").reset_index(drop=True)
    return df


def convert_to_ts(df_orig: pd.DataFrame, country: str = None) -> pd.DataFrame:
    """
    Aggregates cleaned transaction records into a continuous daily time series
    for a specific country or for all countries combined (country=None or 'all').
    """
    df = df_orig.copy()
    if country and country.lower() != "all":
        df = df[df["country"].str.lower() == country.lower()]
        if df.empty:
            raise ValueError(f"No records found for country: {country}")

    start_date = df["invoice_date"].min()
    end_date = df["invoice_date"].max()
    date_range = pd.date_range(start=start_date, end=end_date, freq="D")

    daily = (
        df.groupby("invoice_date")
        .agg(
            purchases=("invoice", "count"),
            unique_invoices=("invoice", "nunique"),
            unique_streams=("stream_id", "nunique"),
            total_views=("times_viewed", "sum"),
            revenue=("price", "sum"),
        )
        .reindex(date_range, fill_value=0)
    )
    daily.index.name = "date"
    daily = daily.reset_index()
    daily["year_month"] = daily["date"].dt.to_period("M").astype(str)
    return daily


def engineer_features(df_ts: pd.DataFrame, training: bool = True):
    """
    Engineers rolling 30-day target revenue and lagged features (previous 7, 14, 30, 60 days)
    for supervised time-series forecasting.
    """
    df = df_ts.copy().sort_values("date").reset_index(drop=True)

    X_rows = []
    y_vals = []
    valid_dates = []

    lookbacks = [7, 14, 30, 60]
    horizon = 30

    for idx in range(60, len(df)):
        current_date = df.loc[idx, "date"]

        if idx + horizon >= len(df):
            if training:
                continue
            target_rev = np.nan
        else:
            target_rev = df.loc[idx + 1 : idx + horizon, "revenue"].sum()

        feat = {}
        for lb in lookbacks:
            window = df.loc[idx - lb : idx - 1]
            feat[f"revenue_{lb}d"] = window["revenue"].sum()
            feat[f"views_{lb}d"] = window["total_views"].sum()
            feat[f"purchases_{lb}d"] = window["purchases"].sum()

        feat["recent_7d_avg_rev"] = df.loc[idx - 7 : idx - 1, "revenue"].mean()
        feat["recent_30d_avg_rev"] = df.loc[idx - 30 : idx - 1, "revenue"].mean()
        feat["day_of_week"] = current_date.dayofweek
        feat["month"] = current_date.month

        X_rows.append(feat)
        y_vals.append(target_rev)
        valid_dates.append(str(current_date.date()))

    X = pd.DataFrame(X_rows)
    y = np.array(y_vals, dtype=float)
    return X, y, np.array(valid_dates)


def generate_sample_data(data_dir: str = "data/cs-train", n_days: int = 420, seed: int = 42):
    """
    Generates realistic synthetic AAVAIL invoice JSON files across multiple countries
    if real training JSONs are not present, enabling self-contained execution & CI testing.
    """
    os.makedirs(data_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    countries = ["United Kingdom", "United States", "Singapore", "Germany", "EIRE"]
    weights = [0.65, 0.12, 0.08, 0.08, 0.07]

    base_date = pd.Timestamp("2018-01-01")
    records_by_month = {}

    for day_offset in range(n_days):
        dt = base_date + pd.Timedelta(days=day_offset)
        seasonality = 1.0 + 0.25 * np.sin(2 * np.pi * dt.dayofyear / 365.0)
        n_tx = int(rng.poisson(18 * seasonality))
        for i in range(n_tx):
            country = rng.choice(countries, p=weights)
            price = round(float(rng.gamma(shape=2.5, scale=8.0)), 2)
            views = int(rng.poisson(5) + 1)
            ym = dt.strftime("%Y-%m")
            rec = {
                "country": str(country),
                "customer_id": int(rng.integers(10000, 19999)),
                "day": int(dt.day),
                "invoice": f"INV{100000 + day_offset * 100 + i}",
                "month": int(dt.month),
                "price": price,
                "stream_id": f"STR{rng.integers(100, 999)}",
                "times_viewed": views,
                "year": int(dt.year),
            }
            records_by_month.setdefault(ym, []).append(rec)

    for ym, recs in records_by_month.items():
        out_path = os.path.join(data_dir, f"invoices-{ym}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(recs, f)
    return data_dir


if __name__ == "__main__":
    if not glob.glob("data/cs-train/*.json"):
        generate_sample_data("data/cs-train")
    df_ingested = fetch_data("data/cs-train")
    print(f"Ingested {len(df_ingested)} records across {df_ingested['country'].nunique()} countries.")
