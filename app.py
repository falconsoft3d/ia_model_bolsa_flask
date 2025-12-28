import math
import numpy as np
import pandas as pd
import yfinance as yf

from flask import Flask, render_template, request
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

app = Flask(__name__)

START_DEFAULT = "2015-01-01"

# ---------- Utils ----------
def sigmoid(x: float) -> float:
    # evita overflow
    x = max(min(x, 50), -50)
    return 1.0 / (1.0 + math.exp(-x))

def zscore(series: pd.Series, window: int = 20) -> pd.Series:
    m = series.rolling(window).mean()
    s = series.rolling(window).std()
    return (series - m) / (s.replace(0, np.nan))

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def macd(close: pd.Series, fast=12, slow=26, signal=9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def download_ohlcv(ticker: str, start: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, progress=False, auto_adjust=False)

    if df.empty:
        raise ValueError(f"No pude descargar datos para {ticker}. Revisa el ticker.")

    # yfinance a veces devuelve MultiIndex
    if isinstance(df.columns, pd.MultiIndex):
        ohlcv = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        new_cols = []
        for c in df.columns:
            if c[0] in ohlcv:
                new_cols.append(c[0])
            elif c[-1] in ohlcv:
                new_cols.append(c[-1])
            else:
                new_cols.append(str(c[0]))
        df.columns = new_cols
        df = df.loc[:, ~pd.Index(df.columns).duplicated()].copy()

    required = ["Open", "High", "Low", "Close", "Volume"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"{ticker}: faltan columnas {miss}. Columnas: {list(df.columns)}")

    if isinstance(df["Close"], pd.DataFrame):
        df["Close"] = df["Close"].iloc[:, 0]

    return df.dropna().copy()

# ---------- Métodos de probabilidad (heurísticos) ----------
def prob_bollinger(df: pd.DataFrame, window=20, k=2.0) -> float:
    c = df["Close"]
    mid = c.rolling(window).mean()
    sd = c.rolling(window).std()
    upper = mid + k * sd
    lower = mid - k * sd

    # cuánto se pasó de banda (mean reversion)
    last = c.iloc[-1]
    up = upper.iloc[-1]
    lo = lower.iloc[-1]
    s = sd.iloc[-1]

    if pd.isna(s) or s == 0 or pd.isna(up) or pd.isna(lo):
        return 0.5

    # Si está muy bajo -> prob subir mayor; muy alto -> menor
    # z = (precio - media)/sd
    z = (last - mid.iloc[-1]) / s
    # mean reversion: prob_up alta si z es muy negativo
    return float(sigmoid(-1.2 * z))

def prob_rsi(df: pd.DataFrame, period=14) -> float:
    c = df["Close"]
    r = rsi(c, period).iloc[-1]
    if pd.isna(r):
        return 0.5
    # Oversold -> subir, Overbought -> bajar
    # centramos en 50
    score = (50 - r) / 10.0  # r=30 -> +2.0, r=70 -> -2.0
    return float(sigmoid(score))

def prob_macd(df: pd.DataFrame) -> float:
    c = df["Close"]
    macd_line, signal_line, hist = macd(c)
    h = hist.iloc[-1]
    if pd.isna(h):
        return 0.5
    # hist positivo sugiere momentum alcista
    return float(sigmoid(6.0 * h / (c.iloc[-1] * 0.01)))  # normaliza un poco

def prob_momentum(df: pd.DataFrame, lookback=20) -> float:
    c = df["Close"]
    if len(c) < lookback + 1:
        return 0.5
    mom = c.iloc[-1] / c.iloc[-lookback] - 1.0
    # momentum: positivo -> subir
    return float(sigmoid(8.0 * mom))

def prob_breakout_atr(df: pd.DataFrame, lookback=20, atr_period=14) -> float:
    c = df["Close"]
    a = atr(df, atr_period).iloc[-1]
    if pd.isna(a) or a == 0 or len(c) < lookback + 1:
        return 0.5
    hh = df["High"].rolling(lookback).max().iloc[-2]  # máximo previo (sin el día actual)
    ll = df["Low"].rolling(lookback).min().iloc[-2]
    last = c.iloc[-1]
    # Si rompe máximo -> subir más probable; si rompe mínimo -> bajar
    score = 0.0
    if last > hh:
        score = (last - hh) / a
    elif last < ll:
        score = - (ll - last) / a
    return float(sigmoid(1.2 * score))

# ---------- ML (clasificador simple) ----------
FEATURES = [
    "ret_1","ret_2","ret_5","ret_10",
    "vol_10","vol_20",
    "sma_ratio_10_20","rsi_14","hl_range","volu_ratio_20"
]

def build_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret_1"] = out["Close"].pct_change(1)
    out["ret_2"] = out["Close"].pct_change(2)
    out["ret_5"] = out["Close"].pct_change(5)
    out["ret_10"] = out["Close"].pct_change(10)
    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["vol_20"] = out["ret_1"].rolling(20).std()
    out["sma_10"] = out["Close"].rolling(10).mean()
    out["sma_20"] = out["Close"].rolling(20).mean()
    out["sma_ratio_10_20"] = out["sma_10"] / out["sma_20"] - 1
    out["rsi_14"] = rsi(out["Close"], 14)
    out["hl_range"] = (out["High"] - out["Low"]) / out["Close"]
    out["volu_ratio_20"] = out["Volume"] / out["Volume"].rolling(20).mean()
    return out

def prob_ml(df: pd.DataFrame, horizon_days: int = 1) -> float:
    # etiqueta: sube si retorno futuro > 0 (para 1 día)
    df2 = build_ml_features(df).dropna().copy()
    if len(df2) < 700:
        return 0.5

    future_ret = df2["Close"].shift(-horizon_days) / df2["Close"] - 1
    y = (future_ret > 0.0).astype(int)
    df2["y"] = y
    df2 = df2.iloc[:-horizon_days].copy()
    if len(df2) < 600:
        return 0.5

    X = df2[FEATURES]
    y = df2["y"]

    # split temporal: último 20% test (pero para prob hoy entrenamos con todo)
    n = len(df2)
    test_size = int(n * 0.2)
    train_size = n - test_size
    X_train, y_train = X.iloc[:train_size], y.iloc[:train_size]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(
            random_state=42,
            max_depth=3,
            learning_rate=0.06,
            max_iter=350
        ))
    ])
    model.fit(X_train, y_train)
    # re-entrena con todo para señal
    model.fit(X, y)

    last_row = build_ml_features(df).dropna().iloc[[-1]][FEATURES]
    p_up = float(model.predict_proba(last_row)[:, 1][0])
    return p_up

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def compute_all(ticker: str, start: str, horizon: int):
    df = download_ohlcv(ticker, start=start)

    # “hoy”: último cierre disponible
    asof = df.index.max().date()

    methods = []
    methods.append(("ML (HistGB)", prob_ml(df, horizon), "Modelo entrenado en historial"))
    methods.append(("Bollinger", prob_bollinger(df), "Reversión a la media (bandas)"))
    methods.append(("RSI", prob_rsi(df), "Sobrecompra/sobreventa"))
    methods.append(("MACD", prob_macd(df), "Momentum por cruce/ histograma"))
    methods.append(("Momentum 20d", prob_momentum(df, 20), "Impulso a 20 días"))
    methods.append(("Breakout+ATR", prob_breakout_atr(df), "Ruptura con volatilidad"))

    # normaliza y ensemble simple (promedio)
    probs = [clamp01(p) for _, p, _ in methods]
    ensemble = float(np.mean(probs))

    return {
        "ticker": ticker,
        "asof": asof,
        "horizon": horizon,
        "methods": [(n, clamp01(p), d) for (n, p, d) in methods],
        "ensemble": ensemble,
        "ensemble_down": 1.0 - ensemble,
        "price": float(df["Close"].iloc[-1]),
    }

# ---------- Routes ----------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    ticker = "TSLA"
    start = START_DEFAULT
    horizon = 1

    if request.method == "POST":
        ticker = (request.form.get("ticker") or "").strip().upper()
        start = (request.form.get("start") or START_DEFAULT).strip()
        horizon = int(request.form.get("horizon") or "1")

        try:
            result = compute_all(ticker, start, horizon)
        except Exception as e:
            error = str(e)

    return render_template("index.html", result=result, error=error, ticker=ticker, start=start, horizon=horizon)

if __name__ == "__main__":
    app.run(debug=True)
