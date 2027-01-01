"""Inference, live Open-Meteo weather integration, and scenario simulation utilities for Karhutla EWS."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from io import StringIO
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import requests

ALERT_COLORS: Dict[str, str] = {
    "Rendah": "#22c55e",
    "Sedang": "#eab308",
    "Tinggi": "#f97316",
    "Sangat Tinggi": "#dc2626",
}

ALERT_BG: Dict[str, str] = {
    "Rendah": "#dcfce7",
    "Sedang": "#fef9c3",
    "Tinggi": "#ffedd5",
    "Sangat Tinggi": "#dc2626",
}

ALERT_TEXT: Dict[str, str] = {
    "Rendah": "#166534",
    "Sedang": "#a16207",
    "Tinggi": "#c2410c",
    "Sangat Tinggi": "#ffffff",
}

ALERT_ORDER: Dict[str, int] = {
    "Sangat Tinggi": 0,
    "Tinggi": 1,
    "Sedang": 2,
    "Rendah": 3,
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
FIRMS_AREA_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
FIRMS_SOURCE = "VIIRS_NOAA21_NRT"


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


def _point_in_ring(lon: float, lat: float, ring: List[List[float]]) -> bool:
    """Return whether a longitude/latitude point is inside a polygon ring."""
    inside = False
    if len(ring) < 3:
        return False

    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        intersects = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _point_in_geometry(lon: float, lat: float, geometry: Dict[str, Any]) -> bool:
    geom_type = geometry.get("type")
    coordinates = geometry.get("coordinates", [])
    if geom_type == "Polygon":
        return _point_in_ring(lon, lat, coordinates[0])
    if geom_type == "MultiPolygon":
        return any(_point_in_ring(lon, lat, polygon[0]) for polygon in coordinates)
    return False


def fetch_live_firms(
    state_df: pd.DataFrame,
    geojson: Dict[str, Any],
    map_key: Optional[str] = None,
    timeout: int = 30,
) -> Tuple[Optional[pd.DataFrame], str]:
    """Fetch recent VIIRS NOAA-21 NRT detections and aggregate them per province."""
    if state_df.empty:
        return None, "Data provinsi kosong."

    firms_map_key = map_key or os.environ.get("FIRMS_MAP_KEY")
    if not firms_map_key:
        return None, "Map key FIRMS belum dikonfigurasi."

    # Bounding box covering Indonesia. It is intentionally broader than the
    # province layer so island detections are not lost by GeoJSON boundaries.
    url = "{}/{}/{}/95,-11,141,6/1".format(
        FIRMS_AREA_URL,
        firms_map_key,
        FIRMS_SOURCE,
    )

    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        hotspots = pd.read_csv(StringIO(resp.text))
        required = {"latitude", "longitude", "acq_date"}
        if not required.issubset(hotspots.columns):
            return None, "Respons FIRMS tidak memiliki kolom titik panas yang diharapkan."

        province_features = {
            str(feature.get("properties", {}).get("province", "")): feature.get("geometry", {})
            for feature in geojson.get("features", [])
        }

        assignments: List[Dict[str, Any]] = []
        for row in hotspots.itertuples(index=False):
            lon = float(getattr(row, "longitude"))
            lat = float(getattr(row, "latitude"))
            province = None
            for province_name, geometry in province_features.items():
                if _point_in_geometry(lon, lat, geometry):
                    province = province_name
                    break
            if province is not None:
                assignments.append(
                    {
                        "province": province,
                        "acq_date": str(getattr(row, "acq_date")),
                    }
                )

        if not assignments:
            return None, "FIRMS NOAA-21: tidak ada titik panas terpetakan pada hari data terbaru."

        detections = pd.DataFrame(assignments)
        detections["acq_date"] = pd.to_datetime(detections["acq_date"])
        latest_date = detections["acq_date"].max()

        live_rows: List[Dict[str, Any]] = []
        for province in state_df["province"].tolist():
            province_dates = detections.loc[detections["province"] == province, "acq_date"]
            hotspot_today = int((province_dates == latest_date).sum())
            positive_dates = province_dates.drop_duplicates().sort_values()
            days_since_last_hotspot = (
                int((latest_date - positive_dates.max()).days)
                if not positive_dates.empty
                else 999
            )

            live_rows.append(
                {
                    "province": province,
                    "hotspot_date": latest_date.strftime("%Y-%m-%d"),
                    "hotspot_today": float(hotspot_today),
                    "hotspot_sum_3d": float(hotspot_today),
                    "hotspot_sum_7d": float(hotspot_today),
                    "hotspot_max_7d": float(hotspot_today),
                    "days_since_last_hotspot": days_since_last_hotspot,
                }
            )

        live_df = pd.DataFrame(live_rows)
        active_date = str(live_df["hotspot_date"].iloc[0])
        return live_df, "VIIRS NOAA-21 NRT berhasil dimuat ({})".format(active_date)
    except Exception as exc:
        return None, "Hotspot live tidak tersedia; menggunakan data snapshot ({})".format(exc)


def classify_alert(
    prob: float,
    low_cut: float = 0.30,
    high_cut: float = 0.44,
    critical_cut: float = 0.75,
) -> str:
    """Map continuous P(Siaga) into 4 operational alert tiers."""
    if prob < low_cut:
        return "Rendah"
    if prob < high_cut:
        return "Sedang"
    if prob < critical_cut:
        return "Tinggi"
    return "Sangat Tinggi"


def get_mitigation_recommendation(
    alert_level: str,
    is_peat: int,
    dry_spell: float,
    hotspot_7d: float,
) -> str:
    """Return concise, everyday prevention advice in Indonesian."""
    peat_flag = int(is_peat) == 1
    if alert_level == "Sangat Tinggi":
        if peat_flag:
            return (
                "Prioritas utama: Segera lakukan pengecekan lapangan di area lahan gambut, "
                "aktifkan posko siaga kebakaran, pastikan lahan tetap basah, dan hentikan total segala pembakaran."
            )
        return (
            "Prioritas utama: Segera lakukan pengecekan lapangan di area rawan, "
            "aktifkan posko siaga dan regu pemadam lokal, serta hentikan total aktivitas pembakaran lahan."
        )
    if alert_level == "Tinggi":
        if peat_flag:
            return (
                "Perbanyak patroli rutin di area lahan gambut, jaga agar tanah tetap basah, "
                "dan hindari aktivitas membakar lahan atau sampah di sekitar hutan."
            )
        return (
            "Tingkatkan kewaspadaan dan patroli di wilayah rawan. "
            "Segera laporkan asap atau titik panas kepada petugas setempat dan jangan membakar lahan."
        )
    if alert_level == "Sedang":
        if peat_flag or float(dry_spell) >= 5:
            return (
                "Pantau kondisi cuaca kering dan kemunculan titik panas setiap hari. "
                "Ingatkan warga sekitar agar tidak membuka lahan dengan cara dibakar."
            )
        return (
            "Lakukan pemantauan rutin pada area rawan kebakaran dan pastikan peralatan "
            "pemadam dasar siap digunakan jika diperlukan."
        )
    if float(hotspot_7d) > 20:
        return (
            "Risiko kebakaran 7 hari ke depan tergolong rendah, namun tetap periksa sisa "
            "titik panas di lapangan dan hindari pembakaran lahan."
        )
    return (
        "Kondisi saat ini relatif aman. Tetap lakukan pemantauan harian pada cuaca dan "
        "area rawan kebakaran."
    )


def identify_risk_drivers(row: pd.Series) -> str:
    """Summarize top 2-3 simple, easy-to-read reasons behind the risk level."""
    drivers: List[str] = []
    hs7 = float(row.get("hotspot_sum_7d", 0.0))
    peat = float(row.get("peat_share_pct", 0.0))
    dry = float(row.get("dry_spell", 0.0))
    rain7 = float(row.get("rain_sum_7d", 0.0))
    is_dry = int(row.get("is_dry_season", 0))
    tmax = float(row.get("temp_max_7d", 0.0))

    if hs7 >= 100:
        drivers.append("Banyak titik panas dalam 7 hari terakhir ({:,.0f} titik)".format(hs7))
    elif hs7 >= 20:
        drivers.append("Ada aktivitas titik panas ({:,.0f} titik dalam 7 hari)".format(hs7))

    if peat >= 10.0:
        drivers.append("Memiliki area lahan gambut luas")
    elif peat >= 2.0:
        drivers.append("Termasuk wilayah dengan lahan gambut")

    if dry >= 5:
        drivers.append("Sudah {:.0f} hari tidak turun hujan".format(dry))
    elif rain7 < 20.0:
        drivers.append("Curah hujan 7 hari terakhir sangat rendah")

    if is_dry == 1 and len(drivers) < 3:
        drivers.append("Sedang memasuki musim kemarau")

    if tmax >= 33.5 and len(drivers) < 3:
        drivers.append("Suhu udara cukup panas ({:.1f}°C)".format(tmax))

    if not drivers:
        drivers.append("Curah hujan cukup dan titik panas rendah")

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
    live_hotspots_df: Optional[pd.DataFrame] = None,
    use_live_hotspots: bool = True,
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

    if use_live_hotspots and live_hotspots_df is not None and not live_hotspots_df.empty:
        hotspot_columns = [
            "province",
            "hotspot_today",
            "hotspot_sum_3d",
            "hotspot_sum_7d",
            "hotspot_max_7d",
            "days_since_last_hotspot",
        ]
        work = work.merge(
            live_hotspots_df[hotspot_columns],
            on="province",
            how="left",
            suffixes=("", "_live"),
        )
        live_hotspot_columns = [
            "hotspot_today",
            "hotspot_sum_3d",
            "hotspot_sum_7d",
            "hotspot_max_7d",
            "days_since_last_hotspot",
        ]
        for column in live_hotspot_columns:
            live_column = "{}_live".format(column)
            if live_column in work.columns:
                work[column] = pd.to_numeric(work[live_column], errors="coerce").fillna(
                    pd.to_numeric(work[column], errors="coerce").fillna(0.0)
                )
                work = work.drop(columns=[live_column])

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
