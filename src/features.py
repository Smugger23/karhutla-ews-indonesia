"""Preprocessing, feature engineering, splitting, and evaluation utilities for Karhutla EWS (Option 2B)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SNPP_CUTOFF_DATE = "2026-11-02"
DRY_SPELL_RAIN_MM = 1.0

FEATURE_GROUPS: Dict[str, List[str]] = {
    "Riwayat Hotspot (Lag)": [
        "hotspot_today",
        "hotspot_sum_3d",
        "hotspot_sum_7d",
        "hotspot_sum_14d",
        "hotspot_sum_30d",
        "hotspot_ewm_7d",
        "hotspot_trend_7d",
        "hotspot_max_7d",
        "days_since_last_hotspot",
    ],
    "Cuaca dan Kekeringan": [
        "precipitation_sum",
        "temperature_2m_max",
        "relative_humidity_2m_mean",
        "wind_speed_10m_max",
        "rain_sum_7d",
        "rain_sum_14d",
        "rain_sum_30d",
        "temp_max_7d",
        "rh_mean_7d",
        "dry_spell",
    ],
    "Musim dan Iklim Global": [
        "month_sin",
        "month_cos",
        "is_dry_season",
        "oni",
    ],
    "Karakteristik Wilayah": [
        "province_code",
        "peat_share_pct",
        "is_peat_province",
        "lat",
        "lon",
    ],
}

ALL_FEATURES: List[str] = [
    feat for cols in FEATURE_GROUPS.values() for feat in cols
]

BINARY_LABELS: Dict[int, str] = {
    0: "Non-Siaga",
    1: "Siaga",
}


def compute_dry_spell(precip_series: pd.Series, threshold: float = DRY_SPELL_RAIN_MM) -> pd.Series:
    """Count consecutive days up to day t with precipitation < threshold mm."""
    is_dry = (precip_series.fillna(0.0) < threshold).astype(int)
    counts = np.zeros(len(is_dry), dtype=np.int32)
    streak = 0
    for i, val in enumerate(is_dry.to_numpy()):
        if val == 1:
            streak += 1
        else:
            streak = 0
        counts[i] = streak
    return pd.Series(counts, index=precip_series.index)


def compute_days_since_hotspot(hotspot_series: pd.Series) -> pd.Series:
    """Count consecutive days up to day t with zero detected hotspots."""
    arr = (hotspot_series.fillna(0.0) <= 0).astype(int).to_numpy()
    counts = np.zeros(len(arr), dtype=np.int32)
    streak = 0
    for i, val in enumerate(arr):
        if val == 1:
            streak += 1
        else:
            streak = 0
        counts[i] = streak
    return pd.Series(counts, index=hotspot_series.index)


def ensure_complete_weather(
    weather_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    start_date: str = "2012-01-01",
    end_date: str = "2026-11-05",
    cache_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Fetch Open-Meteo historical daily weather for any missing provinces."""
    existing_provs = set(weather_df["province"].dropna().unique())
    missing_rows = meta_df[~meta_df["province"].isin(existing_provs)]
    if missing_rows.empty:
        return weather_df

    fetched_frames = [weather_df]
    for _, row in missing_rows.iterrows():
        prov = row["province"]
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": row["lat"],
            "longitude": row["lon"],
            "start_date": start_date,
            "end_date": end_date,
            "daily": "precipitation_sum,temperature_2m_max,relative_humidity_2m_mean,wind_speed_10m_max",
            "timezone": "Asia/Jakarta",
        }
        print(f"Auto-fetching missing Open-Meteo weather for {prov}...")
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        daily = resp.json()["daily"]
        sub = pd.DataFrame(
            {
                "date": daily["time"],
                "province": prov,
                "precipitation_sum": daily["precipitation_sum"],
                "temperature_2m_max": daily["temperature_2m_max"],
                "relative_humidity_2m_mean": daily["relative_humidity_2m_mean"],
                "wind_speed_10m_max": daily["wind_speed_10m_max"],
            }
        )
        fetched_frames.append(sub)
        print(f"Fetched {len(sub)} daily rows for {prov}.")

    combined = pd.concat(fetched_frames, ignore_index=True)
    if cache_path is not None:
        combined.to_csv(cache_path, index=False)
    return combined


def load_and_merge_data(
    data_dir: str | Path,
    cutoff_date: str = SNPP_CUTOFF_DATE,
    auto_fetch_missing_weather: bool = True,
) -> pd.DataFrame:
    """Load Kaggle FIRMS, Open-Meteo weather, NOAA ONI, and province metadata onto a complete daily grid."""
    data_path = Path(data_dir)
    raw_dir = data_path / "raw"
    ref_dir = data_path / "reference"

    hotspots = pd.read_csv(raw_dir / "daily_province.csv")
    meta = pd.read_csv(ref_dir / "provinces_metadata.csv")
    oni = pd.read_csv(ref_dir / "oni_monthly.csv")
    weather_path = raw_dir / "weather_daily_provinces.csv"
    weather = pd.read_csv(weather_path) if weather_path.exists() else pd.DataFrame(
        columns=[
            "date",
            "province",
            "precipitation_sum",
            "temperature_2m_max",
            "relative_humidity_2m_mean",
            "wind_speed_10m_max",
        ]
    )

    if auto_fetch_missing_weather:
        weather = ensure_complete_weather(
            weather, meta, start_date="2012-01-01", end_date="2026-11-05", cache_path=weather_path
        )

    hotspots["date"] = pd.to_datetime(hotspots["date"])
    hotspots = hotspots[hotspots["date"] <= pd.to_datetime(cutoff_date)].copy()
    hotspots["hotspots_snpp"] = pd.to_numeric(hotspots["hotspots_snpp"], errors="coerce").fillna(0.0)

    min_date = hotspots["date"].min()
    max_date = pd.to_datetime(cutoff_date)
    all_dates = pd.date_range(min_date, max_date, freq="D")
    all_provinces = sorted(meta["province"].unique())

    grid = pd.MultiIndex.from_product(
        [all_provinces, all_dates], names=["province", "date"]
    ).to_frame(index=False)

    df = grid.merge(
        hotspots[["province", "date", "hotspots_snpp"]],
        on=["province", "date"],
        how="left",
    )
    df["hotspots_snpp"] = df["hotspots_snpp"].fillna(0.0)

    weather["date"] = pd.to_datetime(weather["date"])
    weather_cols = [
        "precipitation_sum",
        "temperature_2m_max",
        "relative_humidity_2m_mean",
        "wind_speed_10m_max",
    ]
    for col in weather_cols:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")

    df = df.merge(weather[["province", "date"] + weather_cols], on=["province", "date"], how="left")
    df = df.sort_values(["province", "date"]).reset_index(drop=True)
    df[weather_cols] = df.groupby("province")[weather_cols].ffill().bfill()

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    oni["year"] = oni["year"].astype(int)
    oni["month"] = oni["month"].astype(int)
    oni["oni"] = pd.to_numeric(oni["oni"], errors="coerce")

    df = df.merge(oni[["year", "month", "oni"]], on=["year", "month"], how="left")
    df["oni"] = df.groupby("province")["oni"].ffill().bfill()

    df = df.merge(meta, on="province", how="left")
    return df


def engineer_features_and_target(
    df: pd.DataFrame,
    warmup_days: int = 30,
    horizon_days: int = 7,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Build strictly causal features (<= t) and 7-day-ahead hotspot sum target (t+1..t+7)."""
    work = df.sort_values(["province", "date"]).copy()

    provinces_sorted = sorted(work["province"].unique())
    province_to_code = {p: idx for idx, p in enumerate(provinces_sorted)}
    work["province_code"] = work["province"].map(province_to_code).astype(int)

    work["month_sin"] = np.sin(2.0 * np.pi * work["month"] / 12.0)
    work["month_cos"] = np.cos(2.0 * np.pi * work["month"] / 12.0)
    work["is_dry_season"] = work["month"].isin([5, 6, 7, 8, 9, 10]).astype(int)

    g = work.groupby("province", group_keys=False)

    work["hotspot_today"] = work["hotspots_snpp"]
    work["hotspot_sum_3d"] = g["hotspots_snpp"].transform(lambda s: s.rolling(3, min_periods=3).sum())
    work["hotspot_sum_7d"] = g["hotspots_snpp"].transform(lambda s: s.rolling(7, min_periods=7).sum())
    work["hotspot_sum_14d"] = g["hotspots_snpp"].transform(lambda s: s.rolling(14, min_periods=14).sum())
    work["hotspot_sum_30d"] = g["hotspots_snpp"].transform(lambda s: s.rolling(30, min_periods=30).sum())
    work["hotspot_ewm_7d"] = g["hotspots_snpp"].transform(lambda s: s.ewm(span=7, adjust=False).mean())
    work["hotspot_trend_7d"] = work["hotspot_sum_7d"] - (work["hotspot_sum_14d"] - work["hotspot_sum_7d"])
    work["hotspot_max_7d"] = g["hotspots_snpp"].transform(lambda s: s.rolling(7, min_periods=7).max())
    work["days_since_last_hotspot"] = g["hotspots_snpp"].transform(compute_days_since_hotspot)

    work["rain_sum_7d"] = g["precipitation_sum"].transform(lambda s: s.rolling(7, min_periods=7).sum())
    work["rain_sum_14d"] = g["precipitation_sum"].transform(lambda s: s.rolling(14, min_periods=14).sum())
    work["rain_sum_30d"] = g["precipitation_sum"].transform(lambda s: s.rolling(30, min_periods=30).sum())
    work["temp_max_7d"] = g["temperature_2m_max"].transform(lambda s: s.rolling(7, min_periods=7).mean())
    work["rh_mean_7d"] = g["relative_humidity_2m_mean"].transform(lambda s: s.rolling(7, min_periods=7).mean())
    work["dry_spell"] = g["precipitation_sum"].transform(compute_dry_spell)

    # Future 7-day hotspot accumulation: sum over t+1 .. t+horizon_days
    work["target_hotspot_7d"] = g["hotspots_snpp"].transform(
        lambda s: sum(s.shift(-d) for d in range(1, horizon_days + 1))
    )

    work["_row_in_prov"] = g.cumcount()
    latest_date = work["date"].max()
    latest_state = work[work["date"] == latest_date].copy().reset_index(drop=True)

    df_model = work[
        (work["_row_in_prov"] >= warmup_days) & work["target_hotspot_7d"].notna()
    ].drop(columns=["_row_in_prov"]).reset_index(drop=True)

    return df_model, latest_state, province_to_code


def chronological_split(
    df_model: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically by unique dates into train/val/test."""
    unique_dates = np.sort(df_model["date"].unique())
    n_dates = len(unique_dates)
    train_end_idx = int(n_dates * train_frac)
    val_end_idx = int(n_dates * (train_frac + val_frac))

    train_cutoff = unique_dates[train_end_idx - 1]
    val_cutoff = unique_dates[val_end_idx - 1]

    train_df = df_model[df_model["date"] <= train_cutoff].copy()
    val_df = df_model[(df_model["date"] > train_cutoff) & (df_model["date"] <= val_cutoff)].copy()
    test_df = df_model[df_model["date"] > val_cutoff].copy()
    return train_df, val_df, test_df


def fit_siaga_threshold(y_train_counts: pd.Series | np.ndarray, q_high: float = 0.85) -> float:
    """Fit binary Siaga Karhutla threshold strictly on training 7-day hotspot counts."""
    arr = np.asarray(y_train_counts, dtype=float)
    t_siaga = float(np.quantile(arr, q_high))
    if t_siaga <= 0.0:
        pos = arr[arr > 0.0]
        t_siaga = float(np.quantile(pos, 0.50)) if len(pos) > 0 else 1.0
    return t_siaga


def map_counts_to_siaga(counts: pd.Series | np.ndarray, t_siaga: float) -> np.ndarray:
    """Map 7-day hotspot counts into binary 0=Non-Siaga, 1=Siaga."""
    arr = np.asarray(counts, dtype=float)
    return (arr > t_siaga).astype(int)


def map_proba_to_alert_level(
    proba: pd.Series | np.ndarray,
    low_cut: float = 0.30,
    high_cut: float = 0.55,
) -> np.ndarray:
    """Map continuous P(Siaga) into 3 operational alert tiers: Rendah / Sedang / Tinggi."""
    arr = np.asarray(proba, dtype=float)
    return np.where(arr < low_cut, "Rendah", np.where(arr < high_cut, "Sedang", "Tinggi"))


def find_best_prob_threshold(
    y_val: np.ndarray,
    y_val_proba: np.ndarray,
    min_accuracy: float = 0.88,
) -> float:
    """Select probability threshold on validation set maximizing F1_Siaga subject to Accuracy >= min_accuracy."""
    best_thr = 0.50
    best_f1 = -1.0
    fallback_thr = 0.50
    fallback_f1 = -1.0

    for thr in np.arange(0.30, 0.71, 0.02):
        preds = (y_val_proba >= thr).astype(int)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, pos_label=1, zero_division=0)
        if f1 > fallback_f1:
            fallback_f1 = f1
            fallback_thr = float(round(thr, 2))
        if acc >= min_accuracy and f1 > best_f1:
            best_f1 = f1
            best_thr = float(round(thr, 2))

    return best_thr if best_f1 >= 0.0 else fallback_thr


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Accuracy, Precision_Siaga, Recall_Siaga, F1_Siaga, ROC_AUC, and PR_AUC."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    roc_auc = np.nan
    pr_auc = np.nan
    if y_proba is not None and len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_proba))
        pr_auc = float(average_precision_score(y_true, y_proba))

    return {
        "Accuracy": acc,
        "Precision_Siaga": prec,
        "Recall_Siaga": rec,
        "F1_Siaga": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
    }


def format_classification_summary(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[str, np.ndarray]:
    """Return binary classification report string and 2x2 confusion matrix."""
    names = [BINARY_LABELS[0], BINARY_LABELS[1]]
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return report, cm
