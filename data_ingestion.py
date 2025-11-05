import os
import json
from datetime import datetime, timedelta
from typing import Optional, Tuple

import pandas as pd
import requests


CACHE_DIR = os.path.join("data", "cache")


def ensure_cache_dir() -> None:
    if not os.path.isdir(CACHE_DIR):
        os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_key(lat: float, lon: float, start_date: str, end_date: str) -> str:
    safe = f"{lat:.4f}_{lon:.4f}_{start_date}_{end_date}".replace(" ", "_")
    return os.path.join(CACHE_DIR, f"open_meteo_aqi_{safe}.parquet")


def fetch_open_meteo_aqi(
    lat: float,
    lon: float,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch hourly AQI and pollutants from Open-Meteo Air Quality API.

    Returns a DataFrame with datetime index and columns including 'us_aqi', 'pm2_5', 'pm10', 'no2', 'o3'.
    """
    ensure_cache_dir()

    if end_date is None:
        end_date = datetime.utcnow().date().isoformat()
    if start_date is None:
        start_date = (datetime.utcnow().date() - timedelta(days=7)).isoformat()

    cache_path = _cache_key(lat, lon, start_date, end_date)
    if use_cache and os.path.isfile(cache_path):
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            pass

    base_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join([
            "us_aqi",
            "pm2_5",
            "pm10",
            "nitrogen_dioxide",
            "ozone",
        ]),
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC",
    }

    resp = requests.get(base_url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    hourly = data.get("hourly", {})
    time = hourly.get("time", [])

    if not time:
        raise ValueError("No hourly data returned by Open-Meteo")

    df = pd.DataFrame({
        "time": pd.to_datetime(time),
        "us_aqi": hourly.get("us_aqi"),
        "pm2_5": hourly.get("pm2_5"),
        "pm10": hourly.get("pm10"),
        "no2": hourly.get("nitrogen_dioxide"),
        "o3": hourly.get("ozone"),
    })
    df = df.set_index("time").sort_index()

    # Drop rows where everything is NaN
    value_cols = [c for c in df.columns if c in ["us_aqi", "pm2_5", "pm10", "no2", "o3"]]
    df = df.dropna(how="all", subset=value_cols)

    # Cache
    try:
        df.to_parquet(cache_path, index=True)
    except Exception:
        # Fallback: CSV cache if parquet engine not available
        df.to_csv(cache_path.replace(".parquet", ".csv"))

    return df


def load_cached_or_fetch(
    lat: float,
    lon: float,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Try to load cached data; if missing or empty, fetch from API."""
    ensure_cache_dir()

    if end_date is None:
        end_date = datetime.utcnow().date().isoformat()
    if start_date is None:
        start_date = (datetime.utcnow().date() - timedelta(days=7)).isoformat()

    cache_path = _cache_key(lat, lon, start_date, end_date)
    # Parquet first
    if os.path.isfile(cache_path):
        try:
            df = pd.read_parquet(cache_path)
            if not df.empty:
                return df
        except Exception:
            pass
    # CSV fallback
    csv_path = cache_path.replace(".parquet", ".csv")
    if os.path.isfile(csv_path):
        try:
            df = pd.read_csv(csv_path, parse_dates=["time"], index_col="time")
            if not df.empty:
                return df
        except Exception:
            pass

    return fetch_open_meteo_aqi(lat, lon, start_date, end_date, use_cache=True)


def get_demo_locations() -> pd.DataFrame:
    """Provide a few demo cities with lat/lon for quick selection."""
    return pd.DataFrame([
        {"city": "Delhi", "lat": 28.6139, "lon": 77.2090},
        {"city": "Mumbai", "lat": 19.0760, "lon": 72.8777},
        {"city": "Bengaluru", "lat": 12.9716, "lon": 77.5946},
        {"city": "Kolkata", "lat": 22.5726, "lon": 88.3639},
        {"city": "Chennai", "lat": 13.0827, "lon": 80.2707},
        {"city": "Satara", "lat": 17.6805, "lon": 73.9935},
        {"city": "Satara - Koregaon", "lat": 17.6966, "lon": 74.1100},
        {"city": "Satara - Wai", "lat": 17.9526, "lon": 73.8910},
        {"city": "Satara - Karad", "lat": 17.2859, "lon": 74.1810},
        {"city": "Satara - Phaltan", "lat": 17.9911, "lon": 74.4319},
        {"city": "Satara - Mahabaleshwar", "lat": 17.9230, "lon": 73.6580},
        {"city": "Satara - Panchgani", "lat": 17.9245, "lon": 73.8007},
        {"city": "Satara - Khandala", "lat": 17.8792, "lon": 73.6548},
        {"city": "Satara - Patan", "lat": 17.3567, "lon": 73.9010},
    ])


def summarize_for_eda(df: pd.DataFrame) -> dict:
    """Return light EDA metrics for UI display."""
    out = {
        "rows": int(df.shape[0]),
        "start": df.index.min().isoformat() if len(df.index) else None,
        "end": df.index.max().isoformat() if len(df.index) else None,
        "columns": list(df.columns),
    }
    try:
        out["corr"] = df.corr(numeric_only=True).to_dict()
    except Exception:
        out["corr"] = {}
    return out


