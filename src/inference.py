"""Inference, live Open-Meteo weather integration, and scenario simulation utilities for Karhutla EWS."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import requests

ALERT_COLORS: Dict[str, str] = {
    "Rendah": "#22c55e",
    "Sedang": "#f59e0b",
    "Tinggi": "#ef4444",
}

ALERT_BG: Dict[str, str] = {
    "Rendah": "#dcfce7",
    "Sedang": "#fef3c7",
    "Tinggi": "#fee2e2",
}

ALERT_TEXT: Dict[str, str] = {
    "Rendah": "#166534",
    "Sedang": "#92400e",
    "Tinggi": "#991b1b",
}

ALERT_ORDER: Dict[str, int] = {
    "Tinggi": 0,
    "Sedang": 1,
    "Rendah": 2,
}

MONTH_NAMES_ID: Dict[int, str] = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

DRY_SEASON_MONTHS = (5, 6, 7, 8, 9, 10)
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def load_artifacts(project_root: Path) -> Dict[str, Any]:
    """Load trained XGBoost model, metadata JSON, reference CSVs, and province GeoJSON."""
    root = Path(project_root)
    model_path = root / "models" / "best_model.joblib"
    meta_path = root / "models" / "model_metadata.json"
    ref_dir = root / "data" / "reference"

    model = joblib.load(model_path)
    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.loads(f.read())

    state_df = pd.read_csv(ref_dir / "latest_province_state.csv")
    trends_df = pd.read_csv(ref_dir / "monthly_trends_summary.csv")
    oni_df = pd.read_csv(ref_dir / "oni_monthly.csv")
    with (ref_dir / "indonesia_provinces.geojson").open("r", encoding="utf-8") as f:
        geojson = json.load(f)

    return {
        "model": model,
        "metadata": metadata,
        "state_df": state_df,
        "trends_df": trends_df,
        "oni_df": oni_df,
        "geojson": geojson,
    }


def _compute_trailing_dry_spell(precip_values: List[float], threshold: float = 1.0) -> int:
    """Count consecutive trailing dry days (< threshold mm) up to the last observation."""
    streak = 0
    for val in reversed(precip_values):
        v = 0.0 if val is None or pd.isna(val) else float(val)
        if v < threshold:
            streak += 1
        else:
            break
    return streak


def fetch_live_open_meteo(
    state_df: pd.DataFrame,
    timeout: int = 15,
) -> Tuple[Optional[pd.DataFrame], str]:
    """Fetch 14-day past + 7-day forecast weather for all 34 provinces in a single batch call."""
    if state_df.empty:
        return None, "Data provinsi kosong."

    latitudes = ",".join(["{:.4f}".format(float(v)) for v in state_df["lat"].tolist()])
    longitudes = ",".join(["{:.4f}".format(float(v)) for v in state_df["lon"].tolist()])

    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "daily": "precipitation_sum,temperature_2m_max,relative_humidity_2m_mean,wind_speed_10m_max",
        "past_days": 14,
        "forecast_days": 7,
        "timezone": "Asia/Jakarta",
    }

    try:
        resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list) or len(payload) != len(state_df):
            return None, "Respons Open-Meteo tidak sesuai jumlah provinsi."

        wib_today = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")
        rows: List[Dict[str, Any]] = []

        for idx, item in enumerate(payload):
            daily = item.get("daily", {})
            times: List[str] = daily.get("time", [])
            if not times:
                return None, "Data harian Open-Meteo kosong."

            if wib_today in times:
                today_idx = times.index(wib_today)
            else:
                today_idx = min(14, len(times) - 1)

            precip = [0.0 if v is None else float(v) for v in daily.get("precipitation_sum", [])]
            tmax = [30.0 if v is None else float(v) for v in daily.get("temperature_2m_max", [])]
            rh = [80.0 if v is None else float(v) for v in daily.get("relative_humidity_2m_mean", [])]
            wind = [10.0 if v is None else float(v) for v in daily.get("wind_speed_10m_max", [])]

            past_slice_end = today_idx + 1
            past_7_start = max(0, past_slice_end - 7)
            past_14_start = max(0, past_slice_end - 14)

            fc_start = min(today_idx + 1, len(times))
            fc_end = min(fc_start + 7, len(times))

            fc_dates = times[fc_start:fc_end]
            fc_precip = precip[fc_start:fc_end]
            fc_tmax = tmax[fc_start:fc_end]
            fc_rh = rh[fc_start:fc_end]

            if not fc_dates:
                fc_dates = [times[today_idx]]
                fc_precip = [precip[today_idx]]
                fc_tmax = [tmax[today_idx]]
                fc_rh = [rh[today_idx]]

            rows.append(
                {
                    "province": state_df.iloc[idx]["province"],
                    "live_date": times[today_idx],
                    "precipitation_sum_live": float(precip[today_idx]),
                    "temperature_2m_max_live": float(tmax[today_idx]),
                    "relative_humidity_2m_mean_live": float(rh[today_idx]),
                    "wind_speed_10m_max_live": float(wind[today_idx]),
                    "rain_sum_7d_live": float(np.sum(precip[past_7_start:past_slice_end])),
                    "rain_sum_14d_live": float(np.sum(precip[past_14_start:past_slice_end])),
                    "temp_max_7d_live": float(np.mean(tmax[past_7_start:past_slice_end])),
                    "rh_mean_7d_live": float(np.mean(rh[past_7_start:past_slice_end])),
                    "dry_spell_live": int(_compute_trailing_dry_spell(precip[:past_slice_end])),
                    "forecast_rain_7d": float(np.sum(fc_precip)),
                    "forecast_temp_max_7d": float(np.mean(fc_tmax)),
                    "forecast_rh_mean_7d": float(np.mean(fc_rh)),
                    "forecast_dates": fc_dates,
                    "forecast_precip_list": fc_precip,
                    "forecast_temp_list": fc_tmax,
                }
            )

        live_df = pd.DataFrame(rows)
        active_date = str(live_df["live_date"].iloc[0])
        return live_df, "Live Open-Meteo berhasil dimuat ({})".format(active_date)
    except Exception as exc:
        return None, "Fallback snapshot ({})".format(exc)


def classify_alert(prob: float, low_cut: float = 0.30, high_cut: float = 0.44) -> str:
    """Map continuous P(Siaga) into 3 operational alert tiers."""
    if prob < low_cut:
        return "Rendah"
    if prob < high_cut:
        return "Sedang"
    return "Tinggi"


def get_mitigation_recommendation(
    alert_level: str,
    is_peat: int,
    dry_spell: float,
    hotspot_7d: float,
) -> str:
    """Return concise operational guidance in Indonesian based on alert tier and peatland status."""
    peat_flag = int(is_peat) == 1
    if alert_level == "Tinggi":
        if peat_flag:
            return (
                "SIAGA DARURAT GAMBUT: Aktifkan patroli terpadu Manggala Agni/BPBD di kubah gambut, "
                "lakukan pembasahan & pengecekan sekat kanal, serta siapkan operasi TMC/water bombing."
            )
        return (
            "SIAGA TINGGI: Tingkatkan patroli darat di area rawan, posko siaga 24 jam, "
            "larangan tegas pembukaan lahan dengan bakar, dan verifikasi lapangan hotspot VIIRS."
        )
    if alert_level == "Sedang":
        if peat_flag or float(dry_spell) >= 5:
            return (
                "WASPADA AKTIF: Pantau anomali hotspot VIIRS harian, periksa ketinggian muka air tanah gambut, "
                "dan intensifkan sosialisasi pencegahan kepada masyarakat sekitar."
            )
        return (
            "WASPADA: Lakukan pemantauan rutin cuaca kering dan titik panas harian serta kesiagaan logistik "
            "regu pemadam di tingkat kabupaten/kecamatan."
        )
    if float(hotspot_7d) > 20:
        return (
            "PEMANTAUAN TERKENDALI: Risiko 7 hari rendah, tetapi tetap verifikasi sisa hotspot lokal "
            "dan edukasi pencegahan pembakaran lahan."
        )
    return (
        "AMAN / PEMANTAUAN RUTIN: Kondisi meteorologis relatif aman; lanjutkan pemantauan harian "
        "hotspot satelit dan curah hujan."
    )


def identify_risk_drivers(row: pd.Series) -> str:
    """Summarize top 2-3 human-readable risk drivers for a province row."""
    drivers: List[str] = []
    hs7 = float(row.get("hotspot_sum_7d", 0.0))
    peat = float(row.get("peat_share_pct", 0.0))
    dry = float(row.get("dry_spell", 0.0))
    rain7 = float(row.get("rain_sum_7d", 0.0))
    oni = float(row.get("oni", 0.0))
    is_dry = int(row.get("is_dry_season", 0))
    tmax = float(row.get("temp_max_7d", 0.0))

    if hs7 >= 100:
        drivers.append("Lonjakan hotspot 7h ({:.0f} titik)".format(hs7))
    elif hs7 >= 20:
        drivers.append("Aktivitas hotspot terdeteksi ({:.0f} titik/7h)".format(hs7))

    if peat >= 10.0:
        drivers.append("Dominasi lahan gambut ({:.1f}%)".format(peat))
    elif peat >= 2.0:
        drivers.append("Provinsi bergambut ({:.1f}%)".format(peat))

    if dry >= 5:
        drivers.append("Hari kering beruntun ({:.0f} hari)".format(dry))
    elif rain7 < 20.0:
        drivers.append("Curah hujan 7h rendah ({:.1f} mm)".format(rain7))

    if oni >= 0.5:
        drivers.append("Fase El Niño (ONI +{:.2f})".format(oni))
    elif oni <= -0.5:
        drivers.append("Fase La Niña (ONI {:.2f})".format(oni))

    if is_dry == 1 and len(drivers) < 3:
        drivers.append("Periode musim kemarau")

    if tmax >= 33.5 and len(drivers) < 3:
        drivers.append("Suhu maksimum tinggi ({:.1f}°C)".format(tmax))

    if not drivers:
        drivers.append("Curah hujan cukup & aktivitas hotspot rendah")

    return " • ".join(drivers[:3])


def _apply_calendar_features(df: pd.DataFrame, month_num: int) -> pd.DataFrame:
    """Assign cyclical month encoding and dry season indicator."""
    df["month"] = int(month_num)
    df["month_sin"] = float(np.sin(2.0 * np.pi * int(month_num) / 12.0))
    df["month_cos"] = float(np.cos(2.0 * np.pi * int(month_num) / 12.0))
    df["is_dry_season"] = 1 if int(month_num) in DRY_SEASON_MONTHS else 0
    return df


def build_inference_table(
    state_df: pd.DataFrame,
    model: Any,
    metadata: Dict[str, Any],
    live_weather_df: Optional[pd.DataFrame] = None,
    use_live_weather: bool = True,
) -> Tuple[pd.DataFrame, str, bool]:
    """Assemble all 28 causal features for all 34 provinces and run binary XGBoost probabilities."""
    work = state_df.copy().reset_index(drop=True)
    features_order: List[str] = list(metadata["features"])
    cuts = metadata.get("alert_cuts", {"low_max": 0.30, "high_min": 0.44})
    low_cut = float(cuts.get("low_max", 0.30))
    high_cut = float(cuts.get("high_min", metadata.get("prob_threshold", 0.44)))

    is_live_active = bool(use_live_weather and live_weather_df is not None and not live_weather_df.empty)

    if is_live_active:
        work = work.merge(live_weather_df, on="province", how="left")
        active_date = str(work["live_date"].iloc[0])
        active_month = int(active_date.split("-")[1])

        state_rain_14 = pd.to_numeric(work["rain_sum_14d"], errors="coerce").fillna(0.0)
        state_rain_30 = pd.to_numeric(work["rain_sum_30d"], errors="coerce").fillna(0.0)

        work["precipitation_sum"] = work["precipitation_sum_live"]
        work["temperature_2m_max"] = work["temperature_2m_max_live"]
        work["relative_humidity_2m_mean"] = work["relative_humidity_2m_mean_live"]
        work["wind_speed_10m_max"] = work["wind_speed_10m_max_live"]
        work["rain_sum_7d"] = work["rain_sum_7d_live"]
        work["rain_sum_14d"] = work["rain_sum_14d_live"]
        work["temp_max_7d"] = work["temp_max_7d_live"]
        work["rh_mean_7d"] = work["rh_mean_7d_live"]
        work["dry_spell"] = work["dry_spell_live"]
        work["rain_sum_30d"] = np.maximum(
            work["rain_sum_14d"],
            np.maximum(0.0, state_rain_30 - state_rain_14) + work["rain_sum_14d"],
        )
    else:
        active_date = str(metadata.get("snpp_cutoff_date", work["date"].iloc[0]))
        active_month = int(active_date.split("-")[1])
        work["precipitation_sum"] = pd.to_numeric(work["rain_sum_7d"], errors="coerce").fillna(0.0) / 7.0
        work["temperature_2m_max"] = pd.to_numeric(work["temp_max_7d"], errors="coerce").fillna(31.0)
        work["relative_humidity_2m_mean"] = pd.to_numeric(work["rh_mean_7d"], errors="coerce").fillna(82.0)
        work["wind_speed_10m_max"] = 12.0
        work["forecast_rain_7d"] = np.nan
        work["forecast_temp_max_7d"] = np.nan
        work["forecast_rh_mean_7d"] = np.nan
        work["forecast_dates"] = None
        work["forecast_precip_list"] = None
        work["forecast_temp_list"] = None

    work = _apply_calendar_features(work, active_month)
    work["active_date"] = active_date

    X = work[features_order].astype(float)
    probs = model.predict_proba(X)[:, 1]

    work["prob_siaga"] = probs.astype(float)
    work["prob_pct"] = (work["prob_siaga"] * 100.0).round(2)
    work["alert_level"] = [classify_alert(float(p), low_cut, high_cut) for p in probs]
    work["risk_drivers"] = [identify_risk_drivers(row) for _, row in work.iterrows()]
    work["mitigation_action"] = [
        get_mitigation_recommendation(
            str(row["alert_level"]),
            int(row["is_peat_province"]),
            float(row["dry_spell"]),
            float(row["hotspot_sum_7d"]),
        )
        for _, row in work.iterrows()
    ]

    work = work.sort_values(["prob_siaga", "hotspot_sum_7d"], ascending=[False, False]).reset_index(drop=True)
    return work, active_date, is_live_active


def simulate_scenario(
    base_row: pd.Series,
    model: Any,
    metadata: Dict[str, Any],
    params: Dict[str, float],
) -> Dict[str, Any]:
    """Compute what-if Siaga probability while keeping lag and drought features coherent."""
    features_order: List[str] = list(metadata["features"])
    cuts = metadata.get("alert_cuts", {"low_max": 0.30, "high_min": 0.44})
    low_cut = float(cuts.get("low_max", 0.30))
    high_cut = float(cuts.get("high_min", metadata.get("prob_threshold", 0.44)))

    sim = base_row.copy()

    month_num = int(params.get("month", sim.get("month", 9)))
    sim["month"] = month_num
    sim["month_sin"] = float(np.sin(2.0 * np.pi * month_num / 12.0))
    sim["month_cos"] = float(np.cos(2.0 * np.pi * month_num / 12.0))
    sim["is_dry_season"] = 1 if month_num in DRY_SEASON_MONTHS else 0

    sim["oni"] = float(params.get("oni", sim["oni"]))
    rain_today = float(params.get("precipitation_sum", sim["precipitation_sum"]))
    rain_7d = float(params.get("rain_sum_7d", sim["rain_sum_7d"]))
    rain_30d = max(rain_7d, float(params.get("rain_sum_30d", sim["rain_sum_30d"])))

    sim["precipitation_sum"] = rain_today
    sim["rain_sum_7d"] = rain_7d
    sim["rain_sum_14d"] = float(round(min(rain_30d, rain_7d + (rain_30d - rain_7d) * 0.33), 2))
    sim["rain_sum_30d"] = rain_30d
    sim["dry_spell"] = float(params.get("dry_spell", sim["dry_spell"]))

    tmax_7d = float(params.get("temp_max_7d", sim["temp_max_7d"]))
    rh_7d = float(params.get("rh_mean_7d", sim["rh_mean_7d"]))
    sim["temp_max_7d"] = tmax_7d
    sim["temperature_2m_max"] = tmax_7d
    sim["rh_mean_7d"] = rh_7d
    sim["relative_humidity_2m_mean"] = rh_7d
    sim["wind_speed_10m_max"] = float(params.get("wind_speed_10m_max", sim["wind_speed_10m_max"]))

    hs7 = float(params.get("hotspot_sum_7d", sim["hotspot_sum_7d"]))
    base_14 = float(base_row.get("hotspot_sum_14d", 0.0))
    base_30 = float(base_row.get("hotspot_sum_30d", 0.0))
    base_days_since = int(base_row.get("days_since_last_hotspot", 0))

    if hs7 <= 0.0:
        sim["hotspot_today"] = 0.0
        sim["hotspot_sum_3d"] = 0.0
        sim["hotspot_sum_7d"] = 0.0
        sim["hotspot_max_7d"] = 0.0
        sim["hotspot_ewm_7d"] = 0.0
        sim["hotspot_sum_14d"] = 0.0
        sim["hotspot_sum_30d"] = float(max(0.0, base_30 - base_14))
        sim["hotspot_trend_7d"] = 0.0
        sim["days_since_last_hotspot"] = max(7, base_days_since)
    else:
        sim["hotspot_sum_7d"] = hs7
        sim["hotspot_today"] = float(round(hs7 / 7.0, 2))
        sim["hotspot_sum_3d"] = float(round(hs7 * 3.0 / 7.0, 2))
        sim["hotspot_ewm_7d"] = float(round(hs7 / 7.0, 2))
        sim["hotspot_max_7d"] = float(round(hs7 / 3.5, 2))
        sim["hotspot_sum_14d"] = float(round(hs7 * 1.9, 2))
        sim["hotspot_sum_30d"] = float(round(hs7 * 3.8, 2))
        sim["hotspot_trend_7d"] = float(round(hs7 - (hs7 * 0.9), 2))
        sim["days_since_last_hotspot"] = 0

    X_sim = pd.DataFrame([sim[features_order].to_dict()])[features_order].astype(float)
    prob_sim = float(model.predict_proba(X_sim)[0, 1])
    prob_base = float(base_row.get("prob_siaga", prob_sim))

    alert_base = classify_alert(prob_base, low_cut, high_cut)
    alert_sim = classify_alert(prob_sim, low_cut, high_cut)
    mitigation_sim = get_mitigation_recommendation(
        alert_sim,
        int(sim["is_peat_province"]),
        float(sim["dry_spell"]),
        float(sim["hotspot_sum_7d"]),
    )

    return {
        "prob_base": prob_base,
        "prob_sim": prob_sim,
        "delta_prob": prob_sim - prob_base,
        "alert_base": alert_base,
        "alert_sim": alert_sim,
        "mitigation_sim": mitigation_sim,
        "sim_features": sim,
    }
