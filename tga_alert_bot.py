"""
Alignment alert bot: Alert 1 = 1H chart, Alert 2 = 15m chart
-------------------------------------------------------------
Sends a Telegram message when, on the chosen chart, ALL THREE agree:
  1. EMA cross:  EMA 8 vs EMA 21  (ATR 14 optional gap filter, off by default)
  2. MACD 12/26/9 histogram is green (above zero) / red (below zero)
  3. RTI (Zeiierman, 100/95/20): above 50 and above its signal line / below both
Bullish needs all three bullish. Bearish is the mirror image. Nothing else is checked.

Run:
    python tga_alert_bot.py --once    # one check of both alerts (used by GitHub Actions)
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

from zoneinfo import ZoneInfo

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
MACD_1H = (12, 26, 9)     # Alert 1 (1H)
MACD_15M = (8, 17, 9)     # Alert 2 (15m)
RTI_LEN, RTI_SENS, RTI_SIG = 100, 95, 20
NOTIFY_LOST = True       # also message when the alignment is lost
ALERT_1H = True          # Alert 1: the three conditions on the 1H chart
ALERT_15M = True         # Alert 2: the same three conditions on the 15m chart
REQUIRE_1H_FOR_15M = False   # True = Alert 2 only fires while the 1H alignment points the same way
# Quiet hours (Palestine time): no messages inside this window.
# A new alignment that begins overnight is NOT lost: if it is still active when quiet hours end,
# you get the alert in the first run after that. Alignments that appear and vanish overnight stay silent.
QUIET_ENABLED = True
QUIET_START, QUIET_END = 21, 6      # 21:00 to 06:00
LOCAL_TZ = ZoneInfo("Asia/Hebron")  # Palestine time (handles winter/summer clock changes)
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


def compute(df, macd_cfg):
    """Per-candle direction series (+1 bullish / -1 bearish / 0 none) for each rule and the combined state."""
    close = df["close"]
    e_fast, e_slow = ema(close, EMA_FAST), ema(close, EMA_SLOW)
    gap = (e_fast - e_slow) / atr(df, ATR_LEN)
    cross = pd.Series(0, index=df.index)
    cross[(e_fast > e_slow) & (gap >= MIN_GAP_ATR)] = 1
    cross[(e_fast < e_slow) & (gap <= -MIN_GAP_ATR)] = -1

    m_fast, m_slow, m_sig = macd_cfg
    macd_line = ema(close, m_fast) - ema(close, m_slow)
    hist = macd_line - ema(macd_line, m_sig)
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
TFS = [
    {"id": "1H",  "interval": "1h",  "step": timedelta(hours=1),    "no": 1, "prefix": "",     "macd": MACD_1H},
    {"id": "15m", "interval": "15m", "step": timedelta(minutes=15), "no": 2, "prefix": "15m|", "macd": MACD_15M},
]


def fetch(ticker, tf):
    import yfinance as yf

    df = yf.download(ticker, period="60d", interval=tf["interval"], auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    if len(df) and df.index[-1] + tf["step"] > pd.Timestamp.now(tz=timezone.utc):
        df = df.iloc[:-1]  # drop the candle that is still forming
    return df


def get_data(ticker, tf):
    for tk in (ticker if isinstance(ticker, list) else [ticker]):
        try:
            df = fetch(tk, tf)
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


def now_utc():
    return datetime.now(timezone.utc)


def in_quiet_hours(now=None):
    if not QUIET_ENABLED:
        return False
    local = (now or now_utc()).astimezone(LOCAL_TZ)
    h = local.hour + local.minute / 60
    if QUIET_START > QUIET_END:
        return h >= QUIET_START or h < QUIET_END
    return QUIET_START <= h < QUIET_END


def ago(delta):
    mins = int(delta.total_seconds() // 60)
    return f"{mins // 60}h {mins % 60:02d}m" if mins >= 60 else f"{mins}m"


# ───────────── Main logic ─────────────
def check_all():
    state = load_state()
    quiet = in_quiet_hours()
    if quiet:
        print("Quiet hours: new alerts are held until they end.")
    for name, ticker in SYMBOLS.items():
        h_state = None  # 1H result, used if Alert 2 is set to require it
        for tf in TFS:
            alerting = ALERT_1H if tf["id"] == "1H" else ALERT_15M
            if not alerting and not (tf["id"] == "1H" and ALERT_15M and REQUIRE_1H_FOR_15M):
                continue
            try:
                df = get_data(ticker, tf)
                if df is None:
                    print(f"{name} {tf['id']}: no usable data, skipped")
                    continue
                c = compute(df, tf["macd"])
                raw = label(c["state"].iloc[-1])
                if tf["id"] == "1H":
                    h_state = raw
                if not alerting:
                    continue
                new = "none" if (tf["id"] == "15m" and REQUIRE_1H_FOR_15M and raw != h_state) else raw
                key = tf["prefix"] + name
                old = state.get(key, "none")
                print(f"{datetime.now():%H:%M} {name} {tf['id']}: {new} | EMA {label(c['cross'].iloc[-1])} MACD {label(c['macd'].iloc[-1])} RTI {label(c['rti'].iloc[-1])}")
                if new == old:
                    continue
                if new in ("bull", "bear"):
                    if quiet:
                        print(f"{name} {tf['id']}: {new} held (quiet hours), state not updated")
                        continue
                    n = run_length(c["state"])
                    first_close = df.index[-n] + tf["step"]
                    age = pd.Timestamp.now(tz=timezone.utc) - first_close
                    since = first_close.to_pydatetime().astimezone(LOCAL_TZ)
                    arrow = "▲ BULLISH" if new == "bull" else "▼ BEARISH"
                    txt = (f"🟡 [Alert {tf['no']} · {tf['id']}] {name} {arrow} alignment\n"
                           f"EMA {EMA_FAST}/{EMA_SLOW} cross, MACD {'/'.join(map(str, tf['macd']))} histogram {'green' if new == 'bull' else 'red'}, RTI {new}.\n"
                           f"Aligned since {since:%a %d %b %H:%M} Palestine time ({ago(age)} ago, {n} candle{'s' if n > 1 else ''}).")
                    if send(txt):
                        state[key] = new
                    else:
                        print(f"{name} {tf['id']}: alert NOT delivered, will retry next run")
                else:
                    if NOTIFY_LOST and old in ("bull", "bear") and not quiet:
                        send(f"⚪ [Alert {tf['no']} · {tf['id']}] {name}: alignment lost (was {old}).")
                    state[key] = new
            except Exception as e:
                print(f"{name} {tf['id']}: error {e}")
    save_state(state)


def status_report():
    lines = []
    a = lambda v: "▲" if v == 1 else "▼" if v == -1 else "–"
    for name, ticker in SYMBOLS.items():
        for tf in TFS:
            try:
                df = get_data(ticker, tf)
                if df is None:
                    lines.append(f"{name} {tf['id']}: no data")
                    continue
                c = compute(df, tf["macd"])
                lines.append(f"{name} {tf['id']}: {label(c['state'].iloc[-1]).upper()} | EMA{a(c['cross'].iloc[-1])} "
                             f"MACD{a(c['macd'].iloc[-1])} RTI{a(c['rti'].iloc[-1])} | "
                             f"hist {c['hist'].iloc[-1]:.5f} | RTI {c['rti_val'].iloc[-1]:.1f}/{c['rti_sig'].iloc[-1]:.1f}")
            except Exception as e:
                lines.append(f"{name} {tf['id']}: error {e}")
    text = "Status (last closed candle)\n" + "\n".join(lines)
    print(text)
    send(text)


def sleep_until_next_hour():
    now = datetime.now(timezone.utc)
    nxt = (now.replace(minute=(now.minute // 15) * 15, second=30, microsecond=0) + timedelta(minutes=15, seconds=60))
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
