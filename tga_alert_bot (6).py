"""
TGA Golden Alignment alert bot
------------------------------
Checks the 1H "sign" for each symbol and sends a Telegram message
when the market turns Golden (all 7 conditions aligned, pushes < 3).

Setup:
    pip install yfinance pandas numpy requests
    set environment variables TG_TOKEN and TG_CHAT_ID  (see README steps in chat)
Run:
    python tga_alert_bot.py          # loops forever, checks every hour
    python tga_alert_bot.py --once   # single check (for cron / task scheduler)
    python tga_alert_bot.py --test   # send a test Telegram message and exit
    python tga_alert_bot.py --status # show which rules pass for each symbol (and send it to Telegram)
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
    # name shown in alert : Yahoo Finance ticker
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "WTI":    "CL=F",
    "XAUUSD": "GC=F",    # Yahoo has no spot gold/silver, so futures are used
    "XAGUSD": "SI=F",
    "US100":  "NQ=F",
    "US500":  "ES=F",   # assumed "us50" means US500 (S&P). Change if not.
    "US30":   "YM=F",
}
MAX_PUSH = 3            # no entry once pushes reach this number
PIV_LEN = 5             # swing pivot length (same as Pine input)
NOTIFY_LOST = True      # also message when Golden is lost
USE_DIV_FILTER = True   # skip Golden while a 1H divergence (RTI / MACD / oscillator) is active
DIV_LOOK = 20           # a divergence stays active this many candles
# Indicator settings, keep identical to the Pine inputs so both agree
ST_LEN, ST_MULT = 10, 3.0
UT_KEY, UT_ATR = 1.0, 10
LR_LEN = 11
RTI_LEN, RTI_SENS, RTI_SIG = 100, 95, 20   # your Zeiierman RTI settings
# LuxAlgo Trendlines with Breaks Oscillator settings (Atr slope, EMA smoothing)
LUX_LEN, LUX_SLOPE, LUX_SHORT, LUX_LONG, LUX_SMOOTH, LUX_DIV_LEN = 14, 1.0, 9, 20, 10, 4
STATE_FILE = "tga_state.json"
# ──────────────────────────────────────

TG_TOKEN = os.getenv("TG_TOKEN", "")
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "")


# ───────────── Indicator helpers ─────────────
def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def atr(df, n):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def rsi(close, n=14):
    d = close.diff()
    up = rma(d.clip(lower=0), n)
    dn = rma((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def linreg(close, n):
    x = np.arange(n)
    xm = x.mean()
    den = ((x - xm) ** 2).sum()

    def f(y):
        slope = ((x - xm) * (y - y.mean())).sum() / den
        return y.mean() + slope * (n - 1 - xm)

    return close.rolling(n).apply(f, raw=True)


def supertrend_dir(df, length, mult):
    a = atr(df, length).values
    hl2 = ((df["high"] + df["low"]) / 2).values
    c = df["close"].values
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fub, flb = ub.copy(), lb.copy()
    d = np.ones(len(df), dtype=int)
    for i in range(1, len(df)):
        if np.isnan(a[i]) or np.isnan(a[i - 1]):
            continue
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if d[i - 1] == 1:
            d[i] = -1 if c[i] < flb[i] else 1
        else:
            d[i] = 1 if c[i] > fub[i] else -1
    return d  # +1 uptrend, -1 downtrend


def ut_bot_dir(df, key, period):
    c = df["close"].values
    loss = (key * atr(df, period)).values
    x = np.zeros(len(c))
    for i in range(1, len(c)):
        p = x[i - 1]
        if np.isnan(loss[i]):
            x[i] = 0.0
            continue
        if c[i] > p and c[i - 1] > p:
            x[i] = max(p, c[i] - loss[i])
        elif c[i] < p and c[i - 1] < p:
            x[i] = min(p, c[i] + loss[i])
        elif c[i] > p:
            x[i] = c[i] - loss[i]
        else:
            x[i] = c[i] + loss[i]
    return int(np.sign(c[-1] - x[-1]))


def structure_and_pushes(df, pv):
    h, l = df["high"].values, df["low"].values
    ph1 = ph2 = pl1 = pl2 = np.nan
    push_up = push_dn = 0
    for t in range(2 * pv, len(df)):
        i = t - pv  # pivot candidate, confirmed at bar t
        win_h = h[i - pv:t + 1]
        win_l = l[i - pv:t + 1]
        if h[i] == win_h.max() and (win_h == h[i]).sum() == 1:
            ph2, ph1 = ph1, h[i]
            if ph1 > ph2:
                push_up += 1
            else:
                push_up = push_dn = 0
        if l[i] == win_l.min() and (win_l == l[i]).sum() == 1:
            pl2, pl1 = pl1, l[i]
            if pl1 < pl2:
                push_dn += 1
            else:
                push_dn = push_up = 0
    if ph1 > ph2 and pl1 > pl2:
        d = 1
    elif ph1 < ph2 and pl1 < pl2:
        d = -1
    else:
        d = 0
    return d, push_up, push_dn


def sgn(x):
    return int(np.sign(x)) if not pd.isna(x) else 0


def divergence_active(df, series_list, pv, look):
    """Returns (bearish_active, bullish_active) from price pivots vs each oscillator series."""
    h, l = df["high"].values, df["low"].values
    n = len(df)
    bear_t, bull_t = -10**9, -10**9
    for src in series_list:
        s = src.values
        pp = ps = lp = ls = np.nan
        for t in range(2 * pv, n):
            i = t - pv
            win_h, win_l = h[i - pv:t + 1], l[i - pv:t + 1]
            if h[i] == win_h.max() and (win_h == h[i]).sum() == 1:
                if not np.isnan(pp) and h[i] > pp and s[i] < ps:
                    bear_t = max(bear_t, t)
                pp, ps = h[i], s[i]
            if l[i] == win_l.min() and (win_l == l[i]).sum() == 1:
                if not np.isnan(lp) and l[i] < lp and s[i] > ls:
                    bull_t = max(bull_t, t)
                lp, ls = l[i], s[i]
    return (n - 1 - bear_t) <= look, (n - 1 - bull_t) <= look


def rti_series(close, length=None, sens=None, sig_len=None):
    """Exact port of Zeiierman's Relative Trend Index (0-100, midline 50) plus its EMA signal line."""
    length = length or RTI_LEN
    sens = sens or RTI_SENS
    sig_len = sig_len or RTI_SIG
    sd = close.rolling(2).std(ddof=0)  # Pine ta.stdev is the population stdev
    up = (close + sd).values
    lo = (close - sd).values
    n = len(close)
    out = np.full(n, np.nan)
    if n > length:
        wu = np.lib.stride_tricks.sliding_window_view(up, length)
        wl = np.lib.stride_tricks.sliding_window_view(lo, length)
        valid = ~(np.isnan(wu).any(axis=1) | np.isnan(wl).any(axis=1))
        su, sl = np.sort(wu, axis=1), np.sort(wl, axis=1)
        ui = int(math.floor(sens / 100 * length + 0.5)) - 1
        li = int(math.floor((100 - sens) / 100 * length + 0.5)) - 1
        U, L = su[:, ui], sl[:, li]
        r = (close.values[length - 1:] - L) / (U - L) * 100
        r[~valid] = np.nan
        out[length - 1:] = r
    rti = pd.Series(out, index=close.index)
    return rti, ema(rti, sig_len)


def lux_oscillator(df):
    """Port of LuxAlgo 'Trendlines with Breaks Oscillator' (Atr slope). Returns (histogram, signal EMA)."""
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    n, L = len(df), LUX_LEN
    slope_arr = (atr(df, L) / L * LUX_SLOPE).values
    sa, la = 2 / (LUX_SHORT + 1), 2 / (LUX_LONG + 1)
    upper = lower = slope_ph = slope_pl = 0.0
    upos = dnos = 0
    bullish = bearish = 0.0
    delta = np.zeros(n)
    for t in range(n):
        new_ph = new_pl = False
        ph = pl = 0.0
        i = t - L
        if i >= L:
            if h[i] > h[i - L:i].max() and h[i] >= h[i + 1:t + 1].max():
                new_ph, ph = True, h[i]
            if l[i] < l[i - L:i].min() and l[i] <= l[i + 1:t + 1].min():
                new_pl, pl = True, l[i]
        slope = slope_arr[t]
        slope_ph = slope if new_ph else slope_ph
        slope_pl = slope if new_pl else slope_pl
        upper = ph - slope_ph * L if new_ph else upper - slope_ph
        lower = pl + slope_pl * L if new_pl else lower + slope_pl
        prev_u, prev_d = upos, dnos
        upos = 0 if new_ph else (1 if c[t] > upper else upos)
        dnos = 0 if new_pl else (1 if c[t] < lower else dnos)
        if upos > prev_u:
            bullish += (c[t] - upper - bullish) * sa
        elif upos == 1:
            bullish += (max(c[t] - upper, 0) - bullish) * la
        else:
            bullish -= bullish * la
        if dnos > prev_d:
            bearish += (lower - c[t] - bearish) * sa
        elif dnos == 1:
            bearish += (max(lower - c[t], 0) - bearish) * la
        else:
            bearish -= bearish * la
        delta[t] = bullish - bearish
    d = pd.Series(delta, index=df.index)
    return d, ema(d, LUX_SMOOTH)


def lux_divergence_active(df, data, length, look):
    """LuxAlgo's own divergence rule on the oscillator. Returns (bearish_active, bullish_active)."""
    d, c = data.values, df["close"].values
    n = len(df)
    last_h = last_hc = last_l = last_lc = np.nan
    bear_t = bull_t = -10**9
    for t in range(2 * length, n):
        i = t - length
        win = d[i - length:t + 1]
        if d[i] == win.max() and (win == d[i]).sum() == 1 and d[t] > 0:
            if not np.isnan(last_h) and d[i] < last_h and c[i] >= last_hc:
                bear_t = t
            last_h, last_hc = d[i], c[i]
        if d[i] == win.min() and (win == d[i]).sum() == 1 and d[t] < 0:
            if not np.isnan(last_l) and d[i] > last_l and c[i] <= last_lc:
                bull_t = t
            last_l, last_lc = d[i], c[i]
    return (n - 1 - bear_t) <= look, (n - 1 - bull_t) <= look


def evaluate(df):
    """Returns dict of direction ints (+1 / -1 / 0) for the 7 rules plus pushes."""
    close = df["close"]
    macd_line = ema(close, 12) - ema(close, 26)
    rti, rti_sig = rti_series(close)
    r_now, s_now = rti.iloc[-1], rti_sig.iloc[-1]
    rti_dir = 1 if (r_now > 50 and r_now > s_now) else -1 if (r_now < 50 and r_now < s_now) else 0
    osc, osc_sig = lux_oscillator(df)
    o_now, os_now = osc.iloc[-1], osc_sig.iloc[-1]
    # oscillator on the trend side of zero AND on the trend side of its signal line
    align = 1 if (o_now > 0 and o_now > os_now) else -1 if (o_now < 0 and o_now < os_now) else 0
    lr = linreg(close, LR_LEN)
    lr_sig = lr.rolling(LR_LEN).mean()
    if close.iloc[-1] > lr_sig.iloc[-1] and lr.iloc[-1] > lr_sig.iloc[-1]:
        lrd = 1
    elif close.iloc[-1] < lr_sig.iloc[-1] and lr.iloc[-1] < lr_sig.iloc[-1]:
        lrd = -1
    else:
        lrd = 0
    struct, pu, pd_ = structure_and_pushes(df, PIV_LEN)
    macd_hist = macd_line - ema(macd_line, 9)
    div_bear, div_bull = divergence_active(df, [rti, macd_hist], PIV_LEN, DIV_LOOK)
    lux_bear, lux_bull = lux_divergence_active(df, osc, LUX_DIV_LEN, DIV_LOOK)
    div_bear, div_bull = (div_bear or lux_bear), (div_bull or lux_bull)
    # exhaustion: price stalls at one level with 3+ rejection wicks (last 12 candles)
    w = df.iloc[-12:]
    a14 = atr(df, 14).iloc[-1]
    rng = w["high"] - w["low"]
    body_hi = w[["open", "close"]].max(axis=1)
    body_lo = w[["open", "close"]].min(axis=1)
    up_rej = int(((rng > 0) & ((w["high"] - body_hi) > 0.5 * rng) & ((w["high"] - w["high"].max()).abs() < 0.25 * a14)).sum())
    dn_rej = int(((rng > 0) & ((body_lo - w["low"]) > 0.5 * rng) & ((w["low"] - w["low"].min()).abs() < 0.25 * a14)).sum())
    stall = 1 if up_rej >= 3 else -1 if dn_rej >= 3 else 0
    return {
        "Structure": struct,
        "MACD": sgn(macd_line.iloc[-1]),
        "RTI": rti_dir,
        "OscAlign": align,
        "Supertrend": int(supertrend_dir(df, ST_LEN, ST_MULT)[-1]),
        "UTBot": ut_bot_dir(df, UT_KEY, UT_ATR),
        "LinReg": lrd,
        "push_up": pu,
        "push_dn": pd_,
        "stall": stall,
        "div_bear": bool(div_bear),
        "div_bull": bool(div_bull),
        # raw numbers, so you can compare with the values shown on your TradingView chart
        "osc": round(float(o_now), 4),
        "osc_signal": round(float(os_now), 4),
        "rti": round(float(r_now), 2),
        "rti_signal": round(float(s_now), 2),
        "macd_hist": round(float(macd_hist.iloc[-1]), 6),
    }


# Rules that must ALL agree for a 1H "Golden" market.
# Structure and UT Bot were removed (they lagged too much). Add "Structure" / "UTBot" back here to restore them.
GOLDEN_KEYS = ["MACD", "RTI", "OscAlign", "Supertrend", "LinReg"]


def golden_state(r):
    keys = GOLDEN_KEYS
    if all(r[k] == 1 for k in keys) and r["push_up"] < MAX_PUSH and r["stall"] != 1 and not (USE_DIV_FILTER and r["div_bear"]):
        return "bull"
    if all(r[k] == -1 for k in keys) and r["push_dn"] < MAX_PUSH and r["stall"] != -1 and not (USE_DIV_FILTER and r["div_bull"]):
        return "bear"
    return "none"


def golden_since(df, target, max_back=72):
    """How many consecutive closed 1H candles (including the last) already satisfied `target`.
    Returns (close time of the first Golden candle, count, hit_limit)."""
    m = 1
    while m < max_back and len(df) - m > 220:
        if golden_state(evaluate(df.iloc[:len(df) - m])) != target:
            break
        m += 1
    first_close = df.index[-m] + timedelta(hours=1)
    return first_close, m, m >= max_back


def ago(delta):
    mins = int(delta.total_seconds() // 60)
    return f"{mins // 60}h {mins % 60:02d}m" if mins >= 60 else f"{mins}m"


# ───────────── Data + Telegram ─────────────
def fetch_1h(ticker):
    import yfinance as yf

    df = yf.download(ticker, period="60d", interval="1h", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    # drop the candle that is still forming
    if len(df) and df.index[-1] + timedelta(hours=1) > pd.Timestamp.now(tz=timezone.utc):
        df = df.iloc[:-1]
    return df


def send(msg):
    """Returns True only if Telegram accepted the message."""
    if not TG_TOKEN or not TG_CHAT_ID:
        print("[no Telegram configured]", msg)
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
            data={"chat_id": TG_CHAT_ID, "text": msg},
            timeout=15,
        )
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


def check_all():
    state = load_state()
    for name, ticker in SYMBOLS.items():
        try:
            df = None
            for tk in (ticker if isinstance(ticker, list) else [ticker]):
                try:
                    cand = fetch_1h(tk)
                except Exception as e:
                    print(f"{name}: {tk} failed ({e})")
                    continue
                if len(cand) >= 200:
                    df = cand
                    break
                print(f"{name}: {tk} has only {len(cand)} bars, trying next")
            if df is None:
                print(f"{name}: no usable data, skipped")
                continue
            r = evaluate(df)
            new = golden_state(r)
            old = state.get(name, "none")
            print(f"{datetime.now():%H:%M} {name}: {new}  {r}")
            if new != old:
                if new in ("bull", "bear"):
                    arrow = "▲ BULLISH" if new == "bull" else "▼ BEARISH"
                    pushes = r["push_up"] if new == "bull" else r["push_dn"]
                    try:
                        first_close, m, capped = golden_since(df, new)
                        age = pd.Timestamp.now(tz=timezone.utc) - first_close
                        since_txt = f"{'at least ' if capped else ''}since {first_close:%a %d %b %H:%M} UTC ({ago(age)} ago, {m} candle{'s' if m > 1 else ''})"
                    except Exception:
                        since_txt = "(start time unavailable)"
                    delivered = send(f"🟡 {name} is GOLDEN {arrow} on 1H\nAll {len(GOLDEN_KEYS)} conditions aligned {since_txt}.\nPushes: {pushes}/{MAX_PUSH}\n"
                                     f"Next: check the 15m structure and wait for a fib pullback, reversal, then continuation.")
                    if delivered:
                        state[name] = new
                    else:
                        print(f"{name}: alert NOT delivered, will retry next run")
                else:
                    if NOTIFY_LOST and old in ("bull", "bear"):
                        send(f"⚪ {name} is no longer Golden on 1H (was {old}).")
                    state[name] = new
        except Exception as e:  # keep going if one symbol fails
            print(f"{name}: error {e}")
    save_state(state)


def status_report():
    """Shows, per symbol, which of the 7 rules pass and what blocks Golden. Also sent to Telegram."""
    def arrow(d):
        return "▲" if d == 1 else "▼" if d == -1 else "–"

    lines = []
    for name, ticker in SYMBOLS.items():
        try:
            df = None
            for tk in (ticker if isinstance(ticker, list) else [ticker]):
                try:
                    cand = fetch_1h(tk)
                except Exception:
                    continue
                if len(cand) >= 200:
                    df = cand
                    break
            if df is None:
                lines.append(f"{name}: no data")
                continue
            r = evaluate(df)
            blockers = []
            if r["push_up"] >= MAX_PUSH or r["push_dn"] >= MAX_PUSH:
                blockers.append(f"pushes {r['push_up']}/{r['push_dn']}")
            if r["stall"] != 0:
                blockers.append("stall")
            if USE_DIV_FILTER and (r["div_bear"] or r["div_bull"]):
                blockers.append("divergence")
            lines.append(
                f"{name}: {golden_state(r).upper()} | Str{arrow(r['Structure'])} MACD{arrow(r['MACD'])} "
                f"RTI{arrow(r['RTI'])} Osc{arrow(r['OscAlign'])} ST{arrow(r['Supertrend'])} "
                f"UT{arrow(r['UTBot'])} LR{arrow(r['LinReg'])}"
                + (f" | blocked by: {', '.join(blockers)}" if blockers else "")
            )
        except Exception as e:
            lines.append(f"{name}: error {e}")
    text = "TGA status (1H, last closed candle)\n" + "\n".join(lines)
    print(text)
    send(text)


def sleep_until_next_hour():
    now = datetime.now(timezone.utc)
    nxt = (now + timedelta(hours=1)).replace(minute=1, second=30, microsecond=0)
    time.sleep(max(30, (nxt - now).total_seconds()))


if __name__ == "__main__":
    if "--test" in sys.argv:
        send("✅ TGA bot test message. Telegram is working.")
    elif "--status" in sys.argv:
        status_report()
    elif "--once" in sys.argv:
        check_all()
    else:
        while True:
            check_all()
            sleep_until_next_hour()
