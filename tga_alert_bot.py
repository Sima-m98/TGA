"""
1H alignment alert bot (simple version)
---------------------------------------
Sends a Telegram message when, on the 1H chart, ALL THREE agree:
  1. EMA cross:  EMA 8 vs EMA 21  (ATR 14 optional gap filter, off by default)
  2. MACD 12/26/9 histogram is green (above zero) / red (below zero)
  3. RTI (Zeiierman, 100/95/20): above 50 and above its signal line / below both
Bullish needs all three bullish. Bearish is the mirror image. Nothing else is checked.

Run:
    python tga_alert_bot.py --once    # one check (used by GitHub Actions)
    python tga_alert_bot.py --status  # show each rule per symbol and send it to Telegram
    python tga_alert_bot.py --test    # send a test Telegram message
    python tga_alert_bot.py           # loop forever, checks every hour
"""
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

# ───────────── EDIT THIS ─────────────
SYMBOLS = {
    # name shown in alert : Yahoo Finance ticker (a list = try in order)
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "WTI":    "CL=F",
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
    "US100":  "NQ=F",
    "US500":  "ES=F",
    "US30":   "YM=F",
}
EMA_FAST, EMA_SLOW, ATR_LEN = 8, 21, 14
MIN_GAP_ATR = 0.0        # EMA8-EMA21 gap must be at least this many ATRs (0 = plain cross, filter off)
MACD_FAST, MACD_SLOW, MACD_SIG = 12, 26, 9
RTI_LEN, RTI_SENS, RTI_SIG = 100, 95, 20
NOTIFY_LOST = True       # also message when the alignment is lost
STATE_FILE = "tga_state.json"
MIN_BARS = 200
# ──────────────────────────────────────

TG_TOKEN = os.getenv("TG_TOKEN", "")
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "")


# ───────────── Indicators ─────────────
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def atr(df, n):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rti_series(close, length=RTI_LEN, sens=RTI_SENS, sig_len=RTI_SIG):
    """Exact port of Zeiierman's Relative Trend Index (0-100, midline 50) plus its EMA signal line."""
    sd = close.rolling(2).std(ddof=0)
    up, lo = (close + sd).values, (close - sd).values
    n = len(close)
    out = np.full(n, np.nan)
    if n > length:
        wu = np.lib.stride_tricks.sliding_window_view(up, length)
        wl = np.lib.stride_tricks.sliding_window_view(lo, length)
        valid = ~(np.isnan(wu).any(axis=1) | np.isnan(wl).any(axis=1))
        su, sl = np.sort(wu, axis=1), np.sort(wl, axis=1)
        ui = int(math.floor(sens / 100 * length + 0.5)) - 1
        li = int(math.floor((100 - sens) / 100 * length + 0.5)) - 1
        r = (close.values[length - 1:] - sl[:, li]) / (su[:, ui] - sl[:, li]) * 100
        r[~valid] = np.nan
        out[length - 1:] = r
    rti = pd.Series(out, index=close.index)
    return rti, ema(rti, sig_len)


def compute(df):
    """Per-candle direction series (+1 bullish / -1 bearish / 0 none) for each rule and the combined state."""
    close = df["close"]
    e_fast, e_slow = ema(close, EMA_FAST), ema(close, EMA_SLOW)
    gap = (e_fast - e_slow) / atr(df, ATR_LEN)
    cross = pd.Series(0, index=df.index)
    cross[(e_fast > e_slow) & (gap >= MIN_GAP_ATR)] = 1
    cross[(e_fast < e_slow) & (gap <= -MIN_GAP_ATR)] = -1

    macd_line = ema(close, MACD_FAST) - ema(close, MACD_SLOW)
    hist = macd_line - ema(macd_line, MACD_SIG)
    macd = pd.Series(0, index=df.index)
    macd[hist > 0] = 1
    macd[hist < 0] = -1

    rti, rti_sig = rti_series(close)
    rti_d = pd.Series(0, index=df.index)
    rti_d[(rti > 50) & (rti > rti_sig)] = 1
    rti_d[(rti < 50) & (rti < rti_sig)] = -1

    state = pd.Series(0, index=df.index)
    state[(cross == 1) & (macd == 1) & (rti_d == 1)] = 1
    state[(cross == -1) & (macd == -1) & (rti_d == -1)] = -1
    return {"cross": cross, "macd": macd, "rti": rti_d, "state": state,
            "e_fast": e_fast, "e_slow": e_slow, "hist": hist, "rti_val": rti, "rti_sig": rti_sig}


def run_length(state):
    """How many consecutive closed candles (ending at the last) share the last state."""
    last, n = state.iloc[-1], 0
    for v in state.values[::-1]:
        if v != last:
            break
        n += 1
    return n


def label(v):
    return "bull" if v == 1 else "bear" if v == -1 else "none"


# ───────────── Data + Telegram ─────────────
def fetch_1h(ticker):
    import yfinance as yf

    df = yf.download(ticker, period="60d", interval="1h", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    if len(df) and df.index[-1] + timedelta(hours=1) > pd.Timestamp.now(tz=timezone.utc):
        df = df.iloc[:-1]  # drop the candle that is still forming
    return df


def get_data(ticker):
    for tk in (ticker if isinstance(ticker, list) else [ticker]):
        try:
            df = fetch_1h(tk)
        except Exception as e:
            print(f"  {tk} failed ({e})")
            continue
        if len(df) >= MIN_BARS:
            return df
        print(f"  {tk} has only {len(df)} bars, trying next")
    return None


def send(msg):
    """Returns True only if Telegram accepted the message."""
    if not TG_TOKEN or not TG_CHAT_ID:
        print("[no Telegram configured]", msg)
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                          data={"chat_id": TG_CHAT_ID, "text": msg}, timeout=15)
        if not r.ok:
            print("Telegram error:", r.text)
        return r.ok
    except requests.RequestException as e:
        print("Telegram request failed:", e)
        return False


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(s):
    with open(STATE_FILE, "w") as f:
        json.dump(s, f)


def ago(delta):
    mins = int(delta.total_seconds() // 60)
    return f"{mins // 60}h {mins % 60:02d}m" if mins >= 60 else f"{mins}m"


# ───────────── Main logic ─────────────
def check_all():
    state = load_state()
    for name, ticker in SYMBOLS.items():
        try:
            df = get_data(ticker)
            if df is None:
                print(f"{name}: no usable data, skipped")
                continue
            c = compute(df)
            new = label(c["state"].iloc[-1])
            old = state.get(name, "none")
            print(f"{datetime.now():%H:%M} {name}: {new} | EMA {label(c['cross'].iloc[-1])} MACD {label(c['macd'].iloc[-1])} RTI {label(c['rti'].iloc[-1])}")
            if new == old:
                continue
            if new in ("bull", "bear"):
                n = run_length(c["state"])
                first_close = df.index[-n] + timedelta(hours=1)
                age = pd.Timestamp.now(tz=timezone.utc) - first_close
                arrow = "▲ BULLISH" if new == "bull" else "▼ BEARISH"
                txt = (f"🟡 {name}: 1H {arrow} alignment\n"
                       f"EMA {EMA_FAST}/{EMA_SLOW} cross, MACD histogram {'green' if new == 'bull' else 'red'}, RTI {new}.\n"
                       f"Aligned since {first_close:%a %d %b %H:%M} UTC ({ago(age)} ago, {n} candle{'s' if n > 1 else ''}).")
                if send(txt):
                    state[name] = new
                else:
                    print(f"{name}: alert NOT delivered, will retry next run")
            else:
                if NOTIFY_LOST and old in ("bull", "bear"):
                    send(f"⚪ {name}: 1H alignment lost (was {old}).")
                state[name] = new
        except Exception as e:
            print(f"{name}: error {e}")
    save_state(state)


def status_report():
    lines = []
    for name, ticker in SYMBOLS.items():
        try:
            df = get_data(ticker)
            if df is None:
                lines.append(f"{name}: no data")
                continue
            c = compute(df)
            a = lambda v: "▲" if v == 1 else "▼" if v == -1 else "–"
            lines.append(f"{name}: {label(c['state'].iloc[-1]).upper()} | EMA{a(c['cross'].iloc[-1])} "
                         f"MACD{a(c['macd'].iloc[-1])} RTI{a(c['rti'].iloc[-1])} | "
                         f"hist {c['hist'].iloc[-1]:.5f} | RTI {c['rti_val'].iloc[-1]:.1f}/{c['rti_sig'].iloc[-1]:.1f}")
        except Exception as e:
            lines.append(f"{name}: error {e}")
    text = "1H status (last closed candle)\n" + "\n".join(lines)
    print(text)
    send(text)


def sleep_until_next_hour():
    now = datetime.now(timezone.utc)
    nxt = (now + timedelta(hours=1)).replace(minute=1, second=30, microsecond=0)
    time.sleep(max(30, (nxt - now).total_seconds()))


if __name__ == "__main__":
    if "--test" in sys.argv:
        send("✅ Bot test message. Telegram is working.")
    elif "--status" in sys.argv:
        status_report()
    elif "--once" in sys.argv:
        check_all()
    else:
        while True:
            check_all()
            sleep_until_next_hour()
