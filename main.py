"""FastAPI backend for the Crude Oil Forecast & India Impact mobile app.

Serves the existing project CSVs (`forecast.csv`, `news_scored.csv`,
`brent_clean.csv`, `usd_inr.csv`), persists price/shock alerts, and supports
one-tap forecast & news refresh.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
ALERTS_FILE = BACKEND_DIR / "alerts.json"
LITRES_PER_BARREL = 158.987

app = FastAPI(
    title="Crude Oil & India Impact API",
    version="1.0.0",
    description="Backend API powering the Expo mobile app for Brent forecasts, geopolitical sentiment, and India macro impact.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Static reference data (mirrors dashboard.py)
# ---------------------------------------------------------------------------
SCENARIOS = [
    {"id": "base", "label": "Base Case", "full_label": "Base Case (Model Forecast)", "shock": 0.0, "is_custom": False},
    {"id": "hormuz", "label": "Hormuz Shock", "full_label": "Strait of Hormuz / War Shock (+$15)", "shock": 15.0, "is_custom": False},
    {"id": "opec", "label": "OPEC+ Cut", "full_label": "OPEC+ Supply Cut (+$8)", "shock": 8.0, "is_custom": False},
    {"id": "talks", "label": "US-Iran Talks", "full_label": "US–Iran Talks / Supply Rebuild (-$10)", "shock": -10.0, "is_custom": False},
    {"id": "custom", "label": "Custom", "full_label": "Custom Shock", "shock": None, "is_custom": True},
]

PPAC_MONTHLY = [
    {"month": "Apr", "price": 114.48},
    {"month": "May", "price": 106.23},
    {"month": "Jun", "price": 83.22},
    {"month": "Jul", "price": 82.04},
    {"month": "Aug", "price": 90.19},
    {"month": "Sep", "price": 116.09},
    {"month": "Oct", "price": 119.91},
    {"month": "Nov", "price": 93.28},
    {"month": "Dec*", "price": 91.73},
]

NSE_SECTORS = [
    {
        "sector": "Aviation",
        "key_stocks": "IndiGo",
        "sensitivity": "Negative (ATF fuel cost)",
        "direction": "consumer",
    },
    {
        "sector": "Paints & Coatings",
        "key_stocks": "Asian Paints, Berger, Kansai Nerolac",
        "sensitivity": "Negative (solvents/resins)",
        "direction": "consumer",
    },
    {
        "sector": "OMCs (Fuel Marketing)",
        "key_stocks": "HPCL, BPCL, IOC",
        "sensitivity": "Negative (marketing margin)",
        "direction": "consumer",
    },
    {
        "sector": "Tyres",
        "key_stocks": "Crude-linked rubber/inputs",
        "sensitivity": "Negative (raw material cost)",
        "direction": "consumer",
    },
    {
        "sector": "Upstream Oil & Gas",
        "key_stocks": "ONGC, Oil India",
        "sensitivity": "Positive (per-barrel revenue)",
        "direction": "producer",
    },
]

DEFAULT_ALERTS = [
    {
        "id": "default-brent-high",
        "name": "Brent 4-Wk Breakout",
        "metric": "brent_4w",
        "operator": "gte",
        "threshold": 105.0,
        "enabled": True,
        "created_at": "2026-12-29T00:00:00+00:00",
    },
    {
        "id": "default-brent-low",
        "name": "India Relief Level",
        "metric": "brent_4w",
        "operator": "lte",
        "threshold": 85.0,
        "enabled": True,
        "created_at": "2026-12-29T00:00:00+00:00",
    },
    {
        "id": "default-shock",
        "name": "Geopolitical Shock Spike",
        "metric": "shock",
        "operator": "gte",
        "threshold": 10.0,
        "enabled": True,
        "created_at": "2026-12-29T00:00:00+00:00",
    },
]

_STATE = {
    "last_refreshed": datetime.now(timezone.utc).isoformat(),
    "refresh_count": 0,
}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
AlertMetric = Literal["brent_1w", "brent_4w", "spot", "shock", "sentiment", "basket_inr"]
AlertOperator = Literal["gte", "lte"]


class AlertCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    metric: AlertMetric
    operator: AlertOperator
    threshold: float
    enabled: bool = True


class AlertPatch(BaseModel):
    enabled: bool | None = None
    threshold: float | None = None
    name: str | None = Field(default=None, min_length=1, max_length=60)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_forecast() -> list[dict]:
    path = ROOT_DIR / "forecast.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="forecast.csv not found")
    df = pd.read_csv(path)
    # Handle either the dashboard schema (weeks_ahead) or forcast.py schema (Trading days ahead)
    if "weeks_ahead" in df.columns:
        rows = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "weeks_ahead": int(r["weeks_ahead"]),
                    "forecast": round(float(r["forecast"]), 2),
                    "low": round(float(r["low"]), 2),
                    "high": round(float(r["high"]), 2),
                    "model_error": round(float(r["model_error"]), 2),
                    "naive_error": round(float(r["naive_error"]), 2),
                }
            )
        return rows
    if "Trading days ahead" in df.columns:
        rows = []
        for _, r in df.iterrows():
            days = int(r["Trading days ahead"])
            weeks = max(1, round(days / 5))
            rows.append(
                {
                    "weeks_ahead": weeks,
                    "forecast": round(float(r["Forecast"]), 2),
                    "low": round(float(r["Low"]), 2),
                    "high": round(float(r["High"]), 2),
                    "model_error": 0.0,
                    "naive_error": 0.0,
                }
            )
        return rows
    raise HTTPException(status_code=500, detail="Unsupported forecast.csv schema")


def _load_news(tones: list[str] | None = None) -> tuple[list[dict], float, str]:
    path = ROOT_DIR / "news_scored.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="news_scored.csv not found")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date", ascending=False).reset_index(drop=True)
    avg_score = float(df["score"].mean()) if len(df) else 0.0
    tone_label = "Bullish" if avg_score > 0.1 else ("Bearish" if avg_score < -0.1 else "Neutral")

    if tones:
        allowed = {t.strip().capitalize() for t in tones if t.strip()}
        df = df[df["tone"].isin(allowed)]

    rows = []
    for idx, r in df.iterrows():
        rows.append(
            {
                "id": f"news-{idx}",
                "date": r["date"].strftime("%Y-%m-%d"),
                "headline": str(r["headline"]),
                "source": str(r["source"]),
                "score": round(float(r["score"]), 2),
                "tone": str(r["tone"]),
                "reason": str(r["reason"]).rstrip("z") if str(r["reason"]).endswith("oil.z") else str(r["reason"]),
            }
        )
    return rows, round(avg_score, 3), tone_label


def _load_history(range_key: str = "2y") -> tuple[list[dict], dict]:
    path = ROOT_DIR / "brent_clean.csv"
    if not path.exists():
        return [], {"spot_price": 0.0, "spot_date": "", "prev_price": 0.0, "change_pct": 0.0, "vol_20d_pct": 0.0}

    df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date").dropna(subset=["Price"]).reset_index(drop=True)
    latest_price = float(df["Price"].iloc[-1])
    prev_price = float(df["Price"].iloc[-2]) if len(df) > 1 else latest_price
    change_pct = ((latest_price - prev_price) / prev_price * 100.0) if prev_price else 0.0
    log_ret = np.log(df["Price"]).diff()
    vol_20d_pct = float(log_ret.rolling(20).std().iloc[-1] * np.sqrt(252) * 100.0) if len(df) > 21 else 0.0

    days_map = {"1m": 22, "3m": 65, "6m": 130, "1y": 260, "2y": 520, "all": len(df)}
    tail_n = days_map.get(range_key.lower(), 520)
    subset = df.tail(tail_n).reset_index(drop=True)

    # Downsample gracefully for crisp mobile SVG charts (~120 points max)
    max_pts = 120
    if len(subset) > max_pts:
        idx = np.linspace(0, len(subset) - 1, max_pts, dtype=int)
        subset = subset.iloc[idx]

    series = [
        {"date": r["Date"].strftime("%Y-%m-%d"), "price": round(float(r["Price"]), 2)}
        for _, r in subset.iterrows()
    ]
    meta = {
        "spot_price": round(latest_price, 2),
        "spot_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "prev_price": round(prev_price, 2),
        "change_pct": round(change_pct, 2),
        "vol_20d_pct": round(vol_20d_pct, 1),
    }
    return series, meta


def _compute_volatility_cone() -> list[dict]:
    """Recompute fresh 1–4 week 80% historical volatility bands from brent_clean.csv."""
    path = ROOT_DIR / "brent_clean.csv"
    if not path.exists():
        return []
    data = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    data = data[data["Date"] >= "2007-01-01"].dropna(subset=["Price"]).reset_index(drop=True)
    if len(data) < 600:
        return []

    log_price = np.log(data["Price"])
    volatility = log_price.diff().rolling(20).std()
    price = float(data["Price"].iloc[-1])

    out = []
    for week, days in [(1, 5), (2, 10), (3, 15), (4, 20)]:
        scale = volatility * np.sqrt(days)
        z = (log_price.shift(-days) - log_price) / scale
        known = z.shift(days)
        low_z = known.expanding(500).quantile(0.10)
        high_z = known.expanding(500).quantile(0.90)
        low = float((data["Price"] * np.exp(low_z * scale)).iloc[-1])
        high = float((data["Price"] * np.exp(high_z * scale)).iloc[-1])

        actual = data["Price"].shift(-days)
        low_series = data["Price"] * np.exp(low_z * scale)
        high_series = data["Price"] * np.exp(high_z * scale)
        test = (data["Date"] >= "2019-01-01") & actual.notna() & low_series.notna()
        hit_rate = float(((actual >= low_series) & (actual <= high_series))[test].mean() * 100) if test.any() else 80.0

        out.append(
            {
                "weeks_ahead": week,
                "trading_days": days,
                "spot": round(price, 2),
                "low": round(low, 2),
                "high": round(high, 2),
                "hit_rate_pct": round(hit_rate, 1),
            }
        )
    return out


def _latest_usdinr() -> float:
    """Return dashboard default (93.41) or latest usd_inr.csv if newer/present."""
    path = ROOT_DIR / "usd_inr.csv"
    if path.exists():
        try:
            df = pd.read_csv(path)
            # Last numeric column
            val = float(df.iloc[-1, -1])
            if 70.0 <= val <= 120.0:
                return round(val, 2)
        except Exception:
            pass
    return 93.41


def _load_alerts() -> list[dict]:
    if not ALERTS_FILE.exists():
        _save_alerts(DEFAULT_ALERTS)
        return list(DEFAULT_ALERTS)
    try:
        data = json.loads(ALERTS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return list(DEFAULT_ALERTS)


def _save_alerts(alerts: list[dict]) -> None:
    ALERTS_FILE.write_text(json.dumps(alerts, indent=2), encoding="utf-8")


def _try_rescore_news() -> tuple[str, str]:
    """Attempt Gemini re-scoring only when GEMINI_API_KEY and google-genai are available."""
    if not os.getenv("GEMINI_API_KEY"):
        return "reloaded_cached", "Reloaded news_scored.csv (set GEMINI_API_KEY to enable live AI re-scoring)."
    news_csv = ROOT_DIR / "news.csv"
    if not news_csv.exists():
        return "reloaded_cached", "news.csv not found; reloaded existing news_scored.csv."
    try:
        from google import genai  # type: ignore

        class HeadlineScore(BaseModel):
            row_id: int
            score: float
            tone: Literal["Bullish", "Bearish", "Neutral"]
            reason: str

        class ScoreBatch(BaseModel):
            items: list[HeadlineScore]

        df = pd.read_csv(news_csv)
        lines = [f"{i}. [{row['date']}] {row['headline']} ({row['source']})" for i, row in df.iterrows()]
        prompt = (
            "Score each headline for its expected short-term impact on global Brent crude oil prices.\n"
            "- Scale: -1.0 (strongly bearish) to +1.0 (strongly bullish); 0.0 = neutral.\n"
            "- Return one item per row_id below.\n\n" + "\n".join(lines)
        )
        client = genai.Client()
        interaction = client.interactions.create(
            model="gemini-3.1-flash-lite",
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ScoreBatch.model_json_schema(),
            },
        )
        parsed = ScoreBatch.model_validate_json(interaction.output_text)
        scores_df = pd.DataFrame([item.model_dump() for item in parsed.items])
        out = df.merge(scores_df, left_index=True, right_on="row_id").drop(columns=["row_id"])
        out["score"] = out["score"].clip(-1.0, 1.0).round(2)
        out.to_csv(ROOT_DIR / "news_scored.csv", index=False)
        return "rescored_live", f"Re-scored {len(out)} headlines via Gemini."
    except Exception as exc:
        return "reloaded_cached", f"Reloaded cached news_scored.csv (live scoring skipped: {exc})."


def _build_dashboard_payload(history_range: str = "2y") -> dict:
    forecast = _load_forecast()
    news, avg_score, tone_label = _load_news()
    history, market_meta = _load_history(history_range)
    vol_cone = _compute_volatility_cone()
    usdinr_csv = _latest_usdinr()
    alerts = _load_alerts()

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "last_refreshed": _STATE["last_refreshed"],
        "refresh_count": _STATE["refresh_count"],
        "defaults": {
            "usdinr": 93.41,
            "usdinr_csv_latest": usdinr_csv,
            "basket_discount": 1.0,
            "litres_per_barrel": LITRES_PER_BARREL,
            "delhi_petrol_inr_l": 102.12,
            "delhi_diesel_inr_l": 95.20,
        },
        "market": market_meta,
        "forecast": forecast,
        "volatility_cone": vol_cone,
        "scenarios": SCENARIOS,
        "news": news,
        "sentiment": {
            "avg_score": avg_score,
            "tone": tone_label,
            "bullish_count": sum(1 for n in news if n["tone"] == "Bullish"),
            "bearish_count": sum(1 for n in news if n["tone"] == "Bearish"),
            "neutral_count": sum(1 for n in news if n["tone"] == "Neutral"),
        },
        "history": history,
        "history_range": history_range,
        "ppac_monthly": PPAC_MONTHLY,
        "nse_sectors": NSE_SECTORS,
        "alerts": alerts,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "crudeoil-india-api",
        "last_refreshed": _STATE["last_refreshed"],
        "refresh_count": _STATE["refresh_count"],
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
    }


@app.get("/api/dashboard")
def get_dashboard(history_range: str = Query(default="2y")):
    return _build_dashboard_payload(history_range=history_range)


@app.get("/api/forecast")
def get_forecast(shock: float = Query(default=0.0, ge=-50.0, le=50.0)):
    rows = _load_forecast()
    adjusted = []
    for r in rows:
        adjusted.append(
            {
                **r,
                "scenario_forecast": round(max(0.0, r["forecast"] + shock), 2),
                "scenario_low": round(max(0.0, r["low"] + shock), 2),
                "scenario_high": round(max(0.0, r["high"] + shock), 2),
            }
        )
    return {"shock": shock, "rows": adjusted, "volatility_cone": _compute_volatility_cone()}


@app.get("/api/news")
def get_news(tone: str | None = Query(default=None, description="Comma-separated tones")):
    tones = tone.split(",") if tone else None
    rows, avg_score, tone_label = _load_news(tones=tones)
    return {"avg_score": avg_score, "tone": tone_label, "items": rows}


@app.get("/api/history")
def get_history(range: str = Query(default="2y")):
    series, meta = _load_history(range_key=range)
    return {"range": range, "market": meta, "series": series}


@app.post("/api/refresh")
def refresh_data(rescore_news: bool = Query(default=True)):
    vol_cone = _compute_volatility_cone()
    if rescore_news:
        news_status, news_message = _try_rescore_news()
    else:
        news_status, news_message = "skipped", "News re-scoring skipped."

    _STATE["last_refreshed"] = datetime.now(timezone.utc).isoformat()
    _STATE["refresh_count"] += 1

    payload = _build_dashboard_payload()
    return {
        "status": "ok",
        "forecast_status": "recomputed_volatility_band" if vol_cone else "reloaded_csv",
        "forecast_message": (
            f"Recomputed fresh 1–4 week volatility cones from brent_clean.csv ({len(vol_cone)} horizons) "
            "and reloaded forecast.csv."
            if vol_cone
            else "Reloaded forecast.csv."
        ),
        "news_status": news_status,
        "news_message": news_message,
        "dashboard": payload,
    }


@app.get("/api/alerts")
def list_alerts():
    return {"alerts": _load_alerts()}


@app.post("/api/alerts", status_code=201)
def create_alert(alert: AlertCreate):
    alerts = _load_alerts()
    item = {
        "id": f"alert-{uuid.uuid4().hex[:8]}",
        "name": alert.name.strip(),
        "metric": alert.metric,
        "operator": alert.operator,
        "threshold": float(alert.threshold),
        "enabled": alert.enabled,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    alerts.insert(0, item)
    _save_alerts(alerts)
    return item


@app.patch("/api/alerts/{alert_id}")
def update_alert(alert_id: str, patch: AlertPatch):
    alerts = _load_alerts()
    for item in alerts:
        if item["id"] == alert_id:
            if patch.enabled is not None:
                item["enabled"] = patch.enabled
            if patch.threshold is not None:
                item["threshold"] = float(patch.threshold)
            if patch.name is not None:
                item["name"] = patch.name.strip()
            _save_alerts(alerts)
            return item
    raise HTTPException(status_code=404, detail="Alert not found")


@app.delete("/api/alerts/{alert_id}")
def delete_alert(alert_id: str):
    alerts = _load_alerts()
    next_alerts = [a for a in alerts if a["id"] != alert_id]
    if len(next_alerts) == len(alerts):
        raise HTTPException(status_code=404, detail="Alert not found")
    _save_alerts(next_alerts)
    return {"deleted": alert_id}
