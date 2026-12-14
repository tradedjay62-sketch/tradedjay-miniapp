from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import pandas as pd
from pydantic import BaseModel
import yfinance as yf

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class SignalRequest(BaseModel):
  pair: str
  category: str
  timeframe: str


def map_symbol(pair: str, category: str) -> str:
  clean = pair.replace("/", "")
  if category == "Crypto":
    return pair.replace("/", "-")
  return f"{clean}=X"


def map_interval(tf: str) -> str:
  return "5m" if tf == "5m" else "1m"


def analyze_price_action(df: pd.DataFrame):
  df["ema20"] = df["Close"].ewm(span=20, adjust=False).mean()
  df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()

  delta = df["Close"].diff()
  gain = delta.clip(lower=0).rolling(14).mean()
  loss = (-delta.clip(upper=0)).rolling(14).mean()
  rs = gain / loss.replace(0, 1e-9)
  df["rsi"] = 100 - (100 / (1 + rs))

  c2 = df.iloc[-2]
  c1 = df.iloc[-1]

  body1 = abs(c1["Close"] - c1["Open"])
  body2 = abs(c2["Close"] - c2["Open"])
  upper_wick1 = c1["High"] - max(c1["Close"], c1["Open"])
  lower_wick1 = min(c1["Close"], c1["Open"]) - c1["Low"]

  recent_low = df["Low"].iloc[-12:-1].min()
  recent_high = df["High"].iloc[-12:-1].max()

  bullish_engulfing = (
      (c2["Close"] < c2["Open"])
      and (c1["Close"] > c1["Open"])
      and (c1["Close"] > c2["Open"])
      and (body1 > body2)
  )
  bullish_sweep = (
      (c1["Low"] <= recent_low)
      and (c1["Close"] > recent_low)
      and (lower_wick1 > body1 * 1.2)
  )

  bearish_engulfing = (
      (c2["Close"] > c2["Open"])
      and (c1["Close"] < c1["Open"])
      and (c1["Close"] < c2["Open"])
      and (body1 > body2)
  )
  bearish_sweep = (
      (c1["High"] >= recent_high)
      and (c1["Close"] < recent_high)
      and (upper_wick1 > body1 * 1.2)
  )

  trend_up = c1["ema20"] > c1["ema50"]
  trend_down = c1["ema20"] < c1["ema50"]
  rsi = float(c1["rsi"])

  if (bullish_engulfing or bullish_sweep) and (trend_up or rsi < 38):
    setup = (
        "Liquidity Sweep + Rejection"
        if bullish_sweep
        else "Bullish Engulfing + EMA Trend"
    )
    conf = 86 if (bullish_sweep and trend_up) else 79
    return "CALL", conf, setup

  if (bearish_engulfing or bearish_sweep) and (trend_down or rsi > 62):
    setup = (
        "Liquidity Sweep High + Rejection"
        if bearish_sweep
        else "Bearish Engulfing + EMA Trend"
    )
    conf = 86 if (bearish_sweep and trend_down) else 79
    return "PUT", conf, setup

  return (
      "WAIT",
      50,
      f"Pas de setup clair (RSI {rsi:.1f} — Consolidation)",
  )


@app.get("/")
def serve_app():
  return FileResponse("index.html")


@app.post("/api/signal")
def get_signal(req: SignalRequest):
  symbol = map_symbol(req.pair, req.category)
  interval = map_interval(req.timeframe)

  df = yf.download(
      tickers=symbol, period="1d", interval=interval, progress=False
  )
  if df.empty or len(df) < 55:
    return {
        "direction": "WAIT",
        "confidence": 0,
        "setup": "Marché fermé ou données indisponibles",
        "price": "-",
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }

  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

  direction, confidence, setup = analyze_price_action(df)
  last_price = round(float(df["Close"].iloc[-1]), 5)

  return {
      "direction": direction,
      "confidence": confidence,
      "setup": setup,
      "price": last_price,
      "timestamp": datetime.now().strftime("%H:%M:%S"),
  }
