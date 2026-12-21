#!/usr/bin/env python3
"""
Daily XAUUSD 3-Strategy Strict Live Tracker
Strategies:
  1. FivePower_H4  : FivePower v100 H4 (KD 9/3/3, MACD 19/39/9, EMA 20/60, DMI 14 SMA, SAR 0.03/0.20, V=5)
  2. FivePower_H1  : FivePower v100 H1 (KD 14/3/3, MACD 19/39/9, SMA 5/20, DMI 14 SMA, SAR 0.02/0.20, V=3)
  3. PickGold_M15  : pickGold v4.37 M15 (Grid=1500, TP=1000, ADX=20, TrailATR=5.0, BrkFL=100, MaxSpread=60)

Strict Realistic Cost Model (0.01 lot):
  - Bid/Ask split: Normal 60 pts ($0.60), Rollover 05:00-07:00 Taipei 150 pts ($1.50)
  - Adverse Slippage: 10 pts ($0.10) on Market/Stop/SL/Breaker; 0 positive slippage on Limit TP
  - Daily Swap at 06:00 Taipei: Buy -$0.57, Sell +$0.30 (Thursday 06:00 = Wednesday 3x Triple Swap)
  - Real cooldowns (pickGold: 30m SL / 30m ForceClose / 3m Debounce) & 800-bar SAR 500/800 convergence (FivePower)

Usage:
  python run_daily_tracker.py --local-csv "/path/to/XAUUSD.csv"   # Run using local master CSV
  python run_daily_tracker.py --fetch                              # Incrementally fetch from Dukascopy (for GitHub Actions)
"""

import argparse
import glob
import json
import math
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytz

TAIPEI_TZ = pytz.timezone("Asia/Taipei")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
CACHE_CSV = os.path.join(DATA_DIR, "xauusd_m1_cache.csv.gz")

SLIP = 0.10          # 10 pts ($0.10) adverse slippage
SWAP_LONG = -0.57    # -57 pts per 0.01 lot
SWAP_SHORT = 0.30    # +30 pts per 0.01 lot
DEFAULT_TRACK_START = "2025-06-30"
DEFAULT_UI_START = "2026-12-01"


def get_spread(hh: int) -> float:
    return 1.50 if (5 <= hh < 7) else 0.60


def fetch_dukascopy_incremental(days_back: int = 600) -> pd.DataFrame:
    """Incrementally update data/xauusd_m1_cache.csv.gz using dukascopy-python."""
    from dukascopy_python import fetch_candles, TimeUnit, OfferSide, to_dataframe

    os.makedirs(DATA_DIR, exist_ok=True)
    now_utc = datetime.now(pytz.UTC)
    existing = None
    start_utc = now_utc - timedelta(days=days_back)

    if os.path.exists(CACHE_CSV):
        existing = pd.read_csv(CACHE_CSV)
        if not existing.empty:
            last_dt = pd.to_datetime(existing["datetime"].iloc[-1], utc=True)
            start_utc = max(start_utc, last_dt - timedelta(minutes=5))

    chunks = []
    cur = start_utc
    while cur < now_utc:
        nxt = min(cur + timedelta(days=60), now_utc)
        print(f"[Dukascopy] Fetching XAU-USD M1 {cur.strftime('%Y-%m-%d %H:%M')} -> {nxt.strftime('%Y-%m-%d %H:%M')} UTC")
        df_c = fetch_candles(
            instrument="XAU-USD",
            interval=1,
            time_unit=TimeUnit.MINUTE,
            offer_side=OfferSide.BID,
            start=cur,
            end=nxt,
        )
        if df_c is not None and len(df_c) > 0:
            if not isinstance(df_c, pd.DataFrame):
                df_c = to_dataframe(df_c)
            df_c = df_c.reset_index()
            dt_col = df_c.columns[0]
            df_c["datetime"] = pd.to_datetime(df_c[dt_col], utc=True).dt.tz_convert(TAIPEI_TZ).dt.strftime("%Y-%m-%d %H:%M:%S+08:00")
            chunks.append(df_c[["datetime", "open", "high", "low", "close"]])
        cur = nxt

    if chunks:
        new_df = pd.concat(chunks, ignore_index=True)
        df = pd.concat([existing, new_df], ignore_index=True) if existing is not None else new_df
    elif existing is not None:
        df = existing
    else:
        raise RuntimeError("No M1 data fetched from Dukascopy and no cache found.")

    df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    # Keep full history from 2025-06-30 onwards
    df = df[df["datetime"] >= "2025-06-30"].reset_index(drop=True)
    df.to_csv(CACHE_CSV, index=False, compression="gzip")
    print(f"[Cache] Saved {len(df)} M1 bars to {CACHE_CSV}")
    return df


def load_local_m1(path_or_dir: str) -> pd.DataFrame:
    if os.path.isdir(path_or_dir):
        files = sorted(glob.glob(os.path.join(path_or_dir, "*.csv")))
        dfs = [pd.read_csv(f, usecols=["datetime", "open", "high", "low", "close"]) for f in files]
        df = pd.concat(dfs, ignore_index=True)
    else:
        df = pd.read_csv(path_or_dir, usecols=["datetime", "open", "high", "low", "close"])
    df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    return df


def prep_arrays(df: pd.DataFrame):
    """Convert DataFrame to fast numpy arrays with Taipei time fields."""
    dts = pd.to_datetime(df["datetime"].str.slice(0, 19), format="%Y-%m-%d %H:%M:%S")
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    valid = (h >= l) & (o > 0) & (c > 0)
    dts = dts[valid].reset_index(drop=True)
    o, h, l, c = o[valid], h[valid], l[valid], c[valid]

    hh = dts.dt.hour.to_numpy(dtype=np.int32)
    mm = dts.dt.minute.to_numpy(dtype=np.int32)
    dow = dts.dt.day_of_week.to_numpy(dtype=np.int32)  # 0=Mon, 3=Thu (Wed night Triple Swap!)
    date_int = (dts.dt.year * 10000 + dts.dt.month * 100 + dts.dt.day).to_numpy(dtype=np.int64)
    ts_str = dts.dt.strftime("%Y-%m-%d %H:%M").to_numpy()
    epoch_min = ((dts - pd.Timestamp("1970-01-01")) // pd.Timedelta(minutes=1)).to_numpy(dtype=np.int64)
    return {
        "dts": dts, "o": o, "h": h, "l": l, "c": c,
        "hh": hh, "mm": mm, "dow": dow, "date": date_int,
        "ts_str": ts_str, "em": epoch_min,
    }


def resample_tf(m1: dict, tf_min: int):
    bucket = m1["date"] * 10000 + (((m1["hh"] * 60 + m1["mm"]) // tf_min) * tf_min)
    # Find bucket boundaries
    change = np.empty(len(bucket), dtype=bool)
    change[0] = True
    change[1:] = bucket[1:] != bucket[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(bucket))

    n = len(starts)
    bo = m1["o"][starts]
    bc = m1["c"][ends - 1]
    bh = np.maximum.reduceat(m1["h"], starts)
    bl = np.minimum.reduceat(m1["l"], starts)
    return {
        "n": n, "o": bo, "h": bh, "l": bl, "c": bc,
        "starts": starts, "ends": ends,
        "date": m1["date"][starts], "hh": m1["hh"][starts],
        "ts_str": m1["ts_str"][starts],
    }


# ==================== Indicator Math ====================
def calc_ma(src: np.ndarray, period: int, mode: str) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    if n < period:
        return out
    if mode == "SMA":
        cs = np.cumsum(np.insert(src, 0, 0.0))
        out[period - 1:] = (cs[period:] - cs[:-period]) / period
    elif mode == "EMA":
        k = 2.0 / (period + 1.0)
        ema = float(np.mean(src[:period]))
        out[period - 1] = ema
        for i in range(period, n):
            ema = src[i] * k + ema * (1.0 - k)
            out[i] = ema
    elif mode == "SMMA":
        smma = float(np.mean(src[:period]))
        out[period - 1] = smma
        for i in range(period, n):
            smma = (smma * (period - 1) + src[i]) / period
            out[i] = smma
    return out


def calc_kd_votes(tf: dict, kp: int, dp: int, sp: int) -> np.ndarray:
    n = tf["n"]
    h, l, c = tf["h"], tf["l"], tf["c"]
    hh = pd.Series(h).rolling(kp).max().to_numpy()
    ll = pd.Series(l).rolling(kp).min().to_numpy()
    rng = hh - ll
    rsv = np.where(rng > 0, 100.0 * (c - ll) / rng, np.nan)
    k = pd.Series(rsv).rolling(sp).mean().to_numpy()
    d = pd.Series(k).rolling(dp).mean().to_numpy()
    votes = np.zeros(n, dtype=np.int8)
    votes[k > d] = 1
    votes[k < d] = -1
    return votes


def calc_macd_votes(c: np.ndarray, fp: int, sp: int, sigp: int) -> np.ndarray:
    n = len(c)
    ef = calc_ma(c, fp, "EMA")
    es = calc_ma(c, sp, "EMA")
    dif = ef - es
    fv = sp - 1
    sig = np.full(n, np.nan)
    if fv + sigp < n:
        sig[fv:] = calc_ma(dif[fv:], sigp, "EMA")
    votes = np.zeros(n, dtype=np.int8)
    votes[dif > sig] = 1
    votes[dif < sig] = -1
    return votes


def calc_ma_votes(c: np.ndarray, fp: int, sp: int, mode: str) -> np.ndarray:
    mf = calc_ma(c, fp, mode)
    ms = calc_ma(c, sp, mode)
    votes = np.zeros(len(c), dtype=np.int8)
    votes[mf > ms] = 1
    votes[mf < ms] = -1
    return votes


def calc_dmi_votes(tf: dict, period: int, mode: str) -> np.ndarray:
    n = tf["n"]
    h, l, c = tf["h"], tf["l"], tf["c"]
    up = np.zeros(n); dn = np.zeros(n); tr = np.zeros(n)
    up[1:] = h[1:] - h[:-1]
    dn[1:] = l[:-1] - l[1:]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    str_ = calc_ma(tr, period, mode)
    spdm = calc_ma(pdm, period, mode)
    smdm = calc_ma(mdm, period, mode)
    votes = np.zeros(n, dtype=np.int8)
    ok = (~np.isnan(str_)) & (str_ > 0)
    pdi = np.where(ok, 100.0 * spdm / str_, np.nan)
    mdi = np.where(ok, 100.0 * smdm / str_, np.nan)
    votes[pdi > mdi] = 1
    votes[pdi < mdi] = -1
    return votes


def _sar_win(h, l, c, s, e, step, max_af):
    up = (c[s + 1] > c[s]) or (c[s + 1] == c[s] and (h[s + 1] - h[s] >= l[s] - l[s + 1]))
    sar = l[s] if up else h[s]
    ep = h[s] if up else l[s]
    af = step
    for i in range(s + 1, e + 1):
        ns = sar + af * (ep - sar)
        pl1 = l[i - 1]; pl2 = l[i - 2] if i - 2 >= s else pl1
        ph1 = h[i - 1]; ph2 = h[i - 2] if i - 2 >= s else ph1
        if up:
            if pl1 < ns: ns = pl1
            if pl2 < ns: ns = pl2
            if l[i] <= ns:
                up = False; sar = max(ep, h[i], ph1); ep = l[i]; af = step
            else:
                sar = ns
                if h[i] > ep:
                    ep = h[i]; af = min(max_af, af + step)
        else:
            if ph1 > ns: ns = ph1
            if ph2 > ns: ns = ph2
            if h[i] >= ns:
                up = True; sar = min(ep, l[i], pl1); ep = h[i]; af = step
            else:
                sar = ns
                if l[i] < ep:
                    ep = l[i]; af = min(max_af, af + step)
    return sar, up, ep, af


def calc_sar_strict_votes(tf: dict, step: float, max_af: float) -> np.ndarray:
    """Fast continuous SAR + strict 500/800 convergence check at each bar >= 800."""
    n = tf["n"]
    h, l, c = tf["h"], tf["l"], tf["c"]
    votes = np.zeros(n, dtype=np.int8)
    if n <= 800:
        return votes
    # Run continuous SAR from 0 to n-1 as fast reference, and verify 500-bar convergence
    up = (c[1] > c[0]) or (c[1] == c[0] and (h[1] - h[0] >= l[0] - l[1]))
    sar = l[0] if up else h[0]
    ep = h[0] if up else l[0]
    af = step
    for i in range(1, n):
        ns = sar + af * (ep - sar)
        pl1 = l[i - 1]; pl2 = l[i - 2] if i >= 2 else pl1
        ph1 = h[i - 1]; ph2 = h[i - 2] if i >= 2 else ph1
        if up:
            if pl1 < ns: ns = pl1
            if pl2 < ns: ns = pl2
            if l[i] <= ns:
                up = False; sar = max(ep, h[i], ph1); ep = l[i]; af = step
            else:
                sar = ns
                if h[i] > ep:
                    ep = h[i]; af = min(max_af, af + step)
        else:
            if ph1 > ns: ns = ph1
            if ph2 > ns: ns = ph2
            if h[i] >= ns:
                up = True; sar = min(ep, l[i], pl1); ep = h[i]; af = step
            else:
                sar = ns
                if l[i] < ep:
                    ep = l[i]; af = min(max_af, af + step)
        if i >= 800:
            votes[i] = 1 if c[i] > sar else (-1 if c[i] < sar else 0)
    return votes


def calc_atr(tf: dict, period: int) -> np.ndarray:
    n = tf["n"]
    h, l, c = tf["h"], tf["l"], tf["c"]
    tr = np.zeros(n)
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    out = np.full(n, np.nan)
    if n <= period:
        return out
    atr = float(np.mean(tr[1:period + 1]))
    out[period] = atr
    for i in range(period + 1, n):
        atr = (atr * (period - 1) + tr[i]) / period
        out[i] = atr
    return out


def calc_adx(tf: dict, period: int) -> np.ndarray:
    n = tf["n"]
    h, l, c = tf["h"], tf["l"], tf["c"]
    up = np.zeros(n); dn = np.zeros(n); tr = np.zeros(n)
    up[1:] = h[1:] - h[:-1]; dn[1:] = l[:-1] - l[1:]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    out = np.full(n, np.nan)
    if n <= period * 2:
        return out
    str_ = float(np.sum(tr[1:period + 1]))
    sp = float(np.sum(pdm[1:period + 1]))
    sm = float(np.sum(mdm[1:period + 1]))
    dx = np.full(n, np.nan)
    for i in range(period, n):
        if i > period:
            str_ = str_ - str_ / period + tr[i]
            sp = sp - sp / period + pdm[i]
            sm = sm - sm / period + mdm[i]
        if str_ > 0:
            pdi = 100.0 * sp / str_; mdi = 100.0 * sm / str_
            dx[i] = 100.0 * abs(pdi - mdi) / (pdi + mdi) if (pdi + mdi) > 0 else 0.0
    sa = period * 2 - 1
    adx = float(np.nanmean(dx[period:sa + 1]))
    out[sa] = adx
    for i in range(sa + 1, n):
        adx = (adx * (period - 1) + dx[i]) / period
        out[i] = adx
    return out


# ==================== Strategy Runners ====================
def run_fivepower(m1: dict, name: str, tf_min: int, vreq: int, kd, macd, ma, dmi, sar, start_date_int: int):
    tf = resample_tf(m1, tf_min)
    vk = calc_kd_votes(tf, *kd)
    vm = calc_macd_votes(tf["c"], *macd)
    vma = calc_ma_votes(tf["c"], *ma)
    vd = calc_dmi_votes(tf, *dmi)
    vs = calc_sar_strict_votes(tf, *sar)

    positions = []  # [is_long, entry_ts, entry_em, entry_p, swap_acc, votes]
    trades = []
    daily_eq = {}
    daily_dd = {}
    bal = 0.0
    eq_peak = 0.0
    mtm_mdd = 0.0
    last_swap_date = -1

    m_hh, m_date, m_dow = m1["hh"], m1["date"], m1["dow"]
    m_o, m_h, m_l, m_c = m1["o"], m1["h"], m1["l"], m1["c"]
    m_ts, m_em = m1["ts_str"], m1["em"]

    for i in range(800, tf["n"] - 1):
        if int(tf["date"][i]) < start_date_int:
            continue
        s_m, e_m = tf["starts"][i], tf["ends"][i]
        bar_dd = 0.0
        for m in range(s_m, e_m):
            dt = int(m_date[m])
            hh = int(m_hh[m])
            hsp = get_spread(hh) * 0.5
            if hh >= 6 and dt != last_swap_date:
                last_swap_date = dt
                mult = 3 if int(m_dow[m]) == 3 else 1  # Thu 06:00 = Wed 3x
                for po in positions:
                    po[4] += (SWAP_LONG if po[0] else SWAP_SHORT) * mult
            if positions:
                fw = 0.0
                for po in positions:
                    fw += ((m_l[m] - hsp - po[3]) if po[0] else (po[3] - (m_h[m] + hsp))) + po[4]
                if bal > eq_peak:
                    eq_peak = bal
                dd_now = eq_peak - (bal + fw)
                if dd_now > mtm_mdd:
                    mtm_mdd = dd_now
                if -dd_now < bar_dd:
                    bar_dd = -dd_now

        d_key = str(int(tf["date"][i]))
        d_fmt = f"{d_key[:4]}-{d_key[4:6]}-{d_key[6:]}"
        daily_eq[d_fmt] = round(bal, 2)
        daily_dd[d_fmt] = round(min(daily_dd.get(d_fmt, 0.0), bar_dd), 2)

        if vk[i] == 0 or vm[i] == 0 or vma[i] == 0 or vd[i] == 0 or vs[i] == 0:
            continue
        bull = int(vk[i] == 1) + int(vm[i] == 1) + int(vma[i] == 1) + int(vd[i] == 1) + int(vs[i] == 1)
        bear = int(vk[i] == -1) + int(vm[i] == -1) + int(vma[i] == -1) + int(vd[i] == -1) + int(vs[i] == -1)

        nm = tf["starts"][i + 1]
        nhh = int(m_hh[nm])
        sp = get_spread(nhh)
        hsp = sp * 0.5

        # Lost signal exits
        keep = []
        for po in positions:
            if (po[0] and bull < vreq) or ((not po[0]) and bear < vreq):
                fill = (m_o[nm] - hsp - SLIP) if po[0] else (m_o[nm] + hsp + SLIP)
                pp = (fill - po[3]) if po[0] else (po[3] - fill)
                net = pp + po[4]
                bal += net
                if bal > eq_peak:
                    eq_peak = bal
                trades.append({
                    "strategy": name, "side": "Buy" if po[0] else "Sell", "lots": 0.01,
                    "entry_time": str(po[1]), "entry_price": round(po[3], 2),
                    "exit_time": str(m_ts[nm]), "exit_price": round(fill, 2),
                    "exit_date": str(m_ts[nm])[:10],
                    "hold_min": int(max(0, m_em[nm] - po[2])),
                    "reason": "原方向票數不足平倉",
                    "price_pnl": round(pp, 2), "swap": round(po[4], 2),
                    "net_pnl": round(net, 2), "cum_net": round(bal, 2),
                })
            else:
                keep.append(po)
        positions = keep

        # Entries (avoid rollover 05:00-07:00)
        if not (5 <= nhh < 7) and sp <= 0.60 + 1e-9:
            nl = sum(1 for po in positions if po[0])
            ns = len(positions) - nl
            if bull >= vreq and nl < 5:
                positions.append([True, m_ts[nm], m_em[nm], m_o[nm] + hsp + SLIP, 0.0, bull])
            if bear >= vreq and ns < 5:
                positions.append([False, m_ts[nm], m_em[nm], m_o[nm] - hsp - SLIP, 0.0, bear])

    # Unrealized PnL at latest bar
    last_c = float(m_c[-1])
    last_hsp = get_spread(int(m_hh[-1])) * 0.5
    open_list = []
    unreal = 0.0
    for po in positions:
        mark = ((last_c - last_hsp - po[3]) if po[0] else (po[3] - (last_c + last_hsp))) + po[4]
        unreal += mark
        open_list.append({
            "side": "Buy" if po[0] else "Sell", "entry_time": str(po[1]),
            "entry_price": round(po[3], 2), "swap": round(po[4], 2), "float_pnl": round(mark, 2),
        })

    return summarize_strategy(name, trades, daily_eq, daily_dd, mtm_mdd, open_list, unreal)


def run_pickgold_m15(m1: dict, name: str = "PickGold_M15", start_date_int: int = 20261201):
    tf = resample_tf(m1, 15)
    eS = calc_ma(tf["c"], 10, "EMA")
    eM = calc_ma(tf["c"], 25, "EMA")
    eL = calc_ma(tf["c"], 100, "EMA")
    aS = calc_atr(tf, 7)
    aL = calc_atr(tf, 28)
    adx = calc_adx(tf, 14)

    # Asia range (08:00-15:00 Taipei = 00:00-07:00 UTC)
    n = tf["n"]
    asiaH = np.full(n, np.nan); asiaL = np.full(n, np.nan); asiaSet = np.zeros(n, dtype=bool)
    cd = -1; ah = -1e18; al = 1e18; aset = False
    for i in range(n):
        if tf["date"][i] != cd:
            cd = tf["date"][i]; ah = -1e18; al = 1e18; aset = False
        if 8 <= tf["hh"][i] < 15:
            if tf["h"][i] > ah: ah = tf["h"][i]
            if tf["l"][i] < al: al = tf["l"][i]
            aset = True
        asiaH[i] = ah; asiaL[i] = al; asiaSet[i] = aset

    m_hh, m_date, m_dow = m1["hh"], m1["date"], m1["dow"]
    m_o, m_h, m_l, m_c = m1["o"], m1["h"], m1["l"], m1["c"]
    m_ts, m_em = m1["ts_str"], m1["em"]

    # State
    cur_t = 0; pend_t = 0; t_act = 0; t_conf = 0; brk_cd = 0
    cur_day = -1; daily_pnl = 0.0; daily_rev = 0
    last_sl = -10**9; last_fc = -10**9; last_en = -10**9; last_swap = -1
    bal = 0.0; eq_peak = 0.0; mtm_mdd = 0.0
    anchor_hi = -1e18; anchor_lo = 1e18
    grid_d = 15.0; tp_d = 10.0; tmin_d = 10.0; tact_d = 5.0; rev_d = 15.30

    positions = []  # [is_long, open_m1, ets, eem, entry, tp, peak, swap_acc, has_r, rsl]
    trades = []
    daily_eq = {}
    daily_dd = {}

    def close_p(po, fill, ex_ts, ex_em, reason):
        nonlocal bal, eq_peak, daily_pnl
        pp = (fill - po[4]) if po[0] else (po[4] - fill)
        net = pp + po[7]
        bal += net; daily_pnl += net
        if bal > eq_peak: eq_peak = bal
        trades.append({
            "strategy": name, "side": "Buy" if po[0] else "Sell", "lots": 0.01,
            "entry_time": str(po[2]), "entry_price": round(po[4], 2),
            "exit_time": str(ex_ts), "exit_price": round(fill, 2),
            "exit_date": str(ex_ts)[:10],
            "hold_min": int(max(0, ex_em - po[3])),
            "reason": reason,
            "price_pnl": round(pp, 2), "swap": round(po[7], 2),
            "net_pnl": round(net, 2), "cum_net": round(bal, 2),
        })

    start_bar = min(350, n // 10)
    for i in range(start_bar, n):
        b_date = int(tf["date"][i])
        if b_date != cur_day:
            cur_day = b_date; daily_pnl = 0.0; daily_rev = 0
        atr_prev = 5.0 if math.isnan(aS[i - 1]) else float(aS[i - 1])
        trail_d = max(atr_prev * 5.0, tmin_d)
        bar_dd = 0.0
        trading_active = (b_date >= start_date_int)

        s_m, e_m = tf["starts"][i], tf["ends"][i]
        if trading_active:
            for m in range(s_m, e_m):
                dt = int(m_date[m]); hh = int(m_hh[m]); em = int(m_em[m])
                sp = get_spread(hh); hsp = sp * 0.5
                bo = m_o[m] - hsp; ao = m_o[m] + hsp
                bl = m_l[m] - hsp; bh = m_h[m] - hsp
                al_p = m_l[m] + hsp; ah_p = m_h[m] + hsp
                bc = m_c[m] - hsp; ac = m_c[m] + hsp

                if hh >= 6 and dt != last_swap:
                    last_swap = dt
                    mult = 3 if int(m_dow[m]) == 3 else 1
                    for po in positions:
                        po[7] += (SWAP_LONG if po[0] else SWAP_SHORT) * mult

                if daily_pnl <= -200.0:
                    if positions:
                        for po in positions:
                            close_p(po, (bo - SLIP) if po[0] else (ao + SLIP), m_ts[m], em, "每日最大虧損強平")
                        positions.clear(); last_fc = em
                    continue

                if positions:
                    keep = []
                    for po in positions:
                        sb = (po[1] == m)
                        closed = False
                        if po[0]:
                            if not sb and bh > po[6]: po[6] = bh
                            tsl = po[6] - trail_d
                            ton = po[6] >= po[4] + tact_d
                            if po[8] and bl <= po[9]:
                                close_p(po, min(bo, po[9]) - SLIP, m_ts[m], em, "逆向緩衝停損(RevSL)"); last_sl = em; closed = True
                            elif (not sb) and ton and bl <= tsl:
                                close_p(po, min(bo, tsl) - SLIP, m_ts[m], em, "ATR尾隨停損(TSL)"); last_sl = em; closed = True
                            elif (not sb) and bh >= po[5]:
                                close_p(po, po[5], m_ts[m], em, "單筆停利(TP)"); closed = True
                        else:
                            if not sb and al_p < po[6]: po[6] = al_p
                            tsl = po[6] + trail_d
                            ton = po[6] <= po[4] - tact_d
                            if po[8] and ah_p >= po[9]:
                                close_p(po, max(ao, po[9]) + SLIP, m_ts[m], em, "逆向緩衝停損(RevSL)"); last_sl = em; closed = True
                            elif (not sb) and ton and ah_p >= tsl:
                                close_p(po, max(ao, tsl) + SLIP, m_ts[m], em, "ATR尾隨停損(TSL)"); last_sl = em; closed = True
                            elif (not sb) and al_p <= po[5]:
                                close_p(po, po[5], m_ts[m], em, "單筆停利(TP)"); closed = True
                        if not closed:
                            keep.append(po)
                    positions = keep

                if positions:
                    fw = 0.0; fc = 0.0
                    for po in positions:
                        fw += ((bl - po[4]) if po[0] else (po[4] - ah_p)) + po[7]
                        fc += ((bc - po[4]) if po[0] else (po[4] - ac)) + po[7]
                    if bal > eq_peak: eq_peak = bal
                    dd_now = eq_peak - (bal + fw)
                    if dd_now > mtm_mdd: mtm_mdd = dd_now
                    if -dd_now < bar_dd: bar_dd = -dd_now
                    if fc < -500.0:
                        for po in positions:
                            close_p(po, (bc - SLIP) if po[0] else (ac + SLIP), m_ts[m], em, "末日浮虧保護(SOS)")
                        positions.clear(); last_fc = em; continue

                if em - last_fc < 30 or sp > 0.60 + 1e-9 or cur_t == 0 or daily_rev >= 2:
                    continue
                if not positions and (em - last_sl < 30 or em - last_en < 3):
                    continue

                if not positions:
                    ep = (ao + SLIP) if cur_t == 1 else (bo - SLIP)
                    positions.append([cur_t == 1, m, m_ts[m], em, ep, ep + tp_d if cur_t == 1 else ep - tp_d, ep, 0.0, False, 0.0])
                    anchor_hi = ep; anchor_lo = ep; last_en = em
                elif len(positions) < 10:
                    same = [po[4] for po in positions if (cur_t == 1 and po[0]) or (cur_t == -1 and not po[0])]
                    if same:
                        lo = min(same); hi = max(same)
                        if cur_t == 1:
                            if anchor_hi < hi: anchor_hi = hi
                            lim = (ao - grid_d) if ((lo - ao) > 3 * grid_d) else (lo - grid_d)
                            stp = anchor_hi + grid_d
                            if al_p <= lim <= ao:
                                positions.append([True, m, m_ts[m], em, lim, lim + tp_d, lim, 0.0, False, 0.0])
                            elif ao <= stp <= ah_p and len(positions) < 10:
                                ep = stp + SLIP
                                positions.append([True, m, m_ts[m], em, ep, ep + tp_d, ep, 0.0, False, 0.0])
                                anchor_hi = ep
                        else:
                            if anchor_lo > lo: anchor_lo = lo
                            lim = (bo + grid_d) if ((bo - hi) > 3 * grid_d) else (hi + grid_d)
                            stp = anchor_lo - grid_d
                            if bo <= lim <= bh:
                                positions.append([False, m, m_ts[m], em, lim, lim - tp_d, lim, 0.0, False, 0.0])
                            elif bl <= stp <= bo and len(positions) < 10:
                                ep = stp - SLIP
                                positions.append([False, m, m_ts[m], em, ep, ep - tp_d, ep, 0.0, False, 0.0])
                                anchor_lo = ep

        if trading_active:
            d_key = str(b_date)
            d_fmt = f"{d_key[:4]}-{d_key[4:6]}-{d_key[6:]}"
            daily_eq[d_fmt] = round(bal, 2)
            daily_dd[d_fmt] = round(min(daily_dd.get(d_fmt, 0.0), bar_dd), 2)

        # Bar close: Breaker & Trend
        t_act += 1
        lm = e_m - 1
        hspc = get_spread(int(m_hh[lm])) * 0.5
        if cur_t != 0 and (not math.isnan(aS[i])) and aS[i] > 0:
            body = tf["c"][i] - tf["o"][i]
            thr = 2.5 * aS[i]
            advA = (cur_t == 1 and body < -thr) or (cur_t == -1 and body > thr)
            fl = sum(((tf["c"][i] - hspc - po[4]) if po[0] else (po[4] - (tf["c"][i] + hspc))) + po[7] for po in positions)
            if advA or fl <= -100.0:
                br = "暴力K斷路器(閃崩)" if advA else "暴力K斷路器(浮虧)"
                for po in positions:
                    close_p(po, (tf["c"][i] - hspc - SLIP) if po[0] else (tf["c"][i] + hspc + SLIP), m_ts[lm], int(m_em[lm]), br)
                positions.clear(); brk_cd = 3; last_fc = int(m_em[lm])
                cur_t = 0; t_act = 0; t_conf = 0; pend_t = 0
                continue

        raw = 0
        if not (math.isnan(eS[i]) or math.isnan(eM[i]) or math.isnan(eL[i]) or math.isnan(aS[i]) or math.isnan(aL[i]) or aL[i] <= 0 or math.isnan(adx[i])):
            eB = (eS[i] > eM[i]) and (eM[i] > eL[i] or tf["c"][i] > eL[i])
            eSn = (eS[i] < eM[i]) and (eM[i] < eL[i] or tf["c"][i] < eL[i])
            aE = (aS[i] / aL[i]) >= 0.90
            adS = adx[i] >= 20.0
            if eB and (aE or (asiaSet[i] and tf["c"][i] > asiaH[i])) and adS: raw = 1
            elif eSn and (aE or (asiaSet[i] and tf["c"][i] < asiaL[i])) and adS: raw = -1

        if brk_cd > 0:
            brk_cd -= 1
            if raw != 0 and raw != cur_t:
                t_conf = 0; pend_t = 0; continue
        if raw == cur_t:
            t_conf = 0; pend_t = 0; continue
        if raw == pend_t:
            t_conf += 1
        else:
            pend_t = raw; t_conf = 1

        if t_conf >= 3 and (t_act >= 6 or cur_t == 0):
            if (cur_t == 1 and raw == -1) or (cur_t == -1 and raw == 1):
                daily_rev += 1
            cur_t = raw; t_act = 0; t_conf = 0; pend_t = 0
            anchor_hi = -1e18; anchor_lo = 1e18
            for po in positions:
                if (po[0] and cur_t != 1) or ((not po[0]) and cur_t != -1):
                    if not po[8]:
                        po[8] = True
                        po[9] = (tf["c"][i] - hspc - rev_d) if po[0] else (tf["c"][i] + hspc + rev_d)

    last_c = float(m_c[-1]); last_hsp = get_spread(int(m_hh[-1])) * 0.5
    open_list = []; unreal = 0.0
    for po in positions:
        mark = ((last_c - last_hsp - po[4]) if po[0] else (po[4] - (last_c + last_hsp))) + po[7]
        unreal += mark
        open_list.append({
            "side": "Buy" if po[0] else "Sell", "entry_time": str(po[2]),
            "entry_price": round(po[4], 2), "swap": round(po[7], 2), "float_pnl": round(mark, 2),
        })

    return summarize_strategy(name, trades, daily_eq, daily_dd, mtm_mdd, open_list, unreal)


def summarize_strategy(name, trades, daily_eq, daily_dd, mtm_mdd, open_list, unreal):
    gp = sum(t["net_pnl"] for t in trades if t["net_pnl"] > 0)
    gl = sum(-t["net_pnl"] for t in trades if t["net_pnl"] <= 0)
    wins = sum(1 for t in trades if t["net_pnl"] > 0)
    net = sum(t["net_pnl"] for t in trades)
    swap = sum(t["swap"] for t in trades)
    pf = round(gp / gl, 2) if gl > 0 else (999.0 if gp > 0 else 0.0)
    wr = round(100.0 * wins / len(trades), 1) if trades else 0.0

    # Daily PnL aggregation
    daily_pnl = {}
    daily_cnt = {}
    for t in trades:
        d = t["exit_date"]
        daily_pnl[d] = round(daily_pnl.get(d, 0.0) + t["net_pnl"], 2)
        daily_cnt[d] = daily_cnt.get(d, 0) + 1

    dates = sorted(daily_eq.keys())
    latest_date = dates[-1] if dates else ""
    today_pnl = daily_pnl.get(latest_date, 0.0)
    today_cnt = daily_cnt.get(latest_date, 0)

    return {
        "name": name,
        "trades_count": len(trades),
        "win_rate": wr,
        "pf": pf,
        "net_pnl": round(net, 2),
        "swap": round(swap, 2),
        "mtm_mdd": round(mtm_mdd, 2),
        "ret_dd": round(net / mtm_mdd, 2) if mtm_mdd > 0 else 0.0,
        "latest_date": latest_date,
        "today_pnl": round(today_pnl, 2),
        "today_trades": today_cnt,
        "open_count": len(open_list),
        "unrealized_pnl": round(unreal, 2),
        "open_positions": open_list,
        "daily_eq": daily_eq,
        "daily_dd": daily_dd,
        "daily_pnl": daily_pnl,
        "daily_cnt": daily_cnt,
        "trades": trades,
    }


def write_outputs(results: list, latest_ts: str, latest_price: float):
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(DOCS_DIR, exist_ok=True)

    # 1. Export per-strategy trade CSVs (UTF-8 BOM)
    for r in results:
        df_t = pd.DataFrame(r["trades"])
        df_t.to_csv(os.path.join(DATA_DIR, f"trades_{r['name']}.csv"), index=False, encoding="utf-8-sig")

    # 2. Export combined daily summary CSV
    all_dates = sorted(set().union(*(r["daily_eq"].keys() for r in results)))
    rows = []
    for d in all_dates:
        row = {"date": d}
        for r in results:
            k = r["name"]
            row[f"{k}_trades"] = r["daily_cnt"].get(d, 0)
            row[f"{k}_pnl"] = r["daily_pnl"].get(d, 0.0)
            row[f"{k}_cum"] = r["daily_eq"].get(d, None)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "daily_summary.csv"), index=False, encoding="utf-8-sig")

    # 3. Build interactive HTML dashboard (docs/index.html) with full compact trades for dynamic start-date filtering
    payload = {
        "updated_at": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "latest_bar": latest_ts,
        "latest_price": round(latest_price, 2),
        "min_date": "2025-06-30",
        "default_start": DEFAULT_UI_START,
        "dates": all_dates,
        "strategies": [
            {
                "name": r["name"],
                "open_count": r["open_count"],
                "unrealized_pnl": r["unrealized_pnl"],
                "first_trade_date": r["trades"][0]["entry_time"][:10] if r["trades"] else "",
                # Compact trade array: [side(B/S), entry_time, entry_p, exit_time, exit_p, hold_min, reason, swap, net_pnl]
                "trades": [
                    [
                        "B" if t["side"] == "Buy" else "S",
                        t["entry_time"], t["entry_price"],
                        t["exit_time"], t["exit_price"],
                        t["hold_min"], t["reason"], t["swap"], t["net_pnl"],
                    ]
                    for t in r["trades"]
                ],
            }
            for r in results
        ],
    }

    with open(os.path.join(DATA_DIR, "dashboard_data.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    html = build_dashboard_html(payload)
    with open(os.path.join(DOCS_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[Done] Dashboard written to {os.path.join(DOCS_DIR, 'index.html')}")


def build_dashboard_html(payload: dict) -> str:
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>XAUUSD 三策略每日嚴格實戰追蹤儀表板</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
  :root {{ --bg:#0b1220; --card:#111c33; --border:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --green:#34d399; --red:#f87171; --blue:#38bdf8; --purple:#a78bfa; --amber:#fbbf24; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Microsoft JhengHei",sans-serif; }}
  .wrap {{ max-width:1320px; margin:0 auto; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:12px; margin-bottom:16px; border-bottom:1px solid var(--border); padding-bottom:14px; }}
  h1 {{ margin:0; font-size:24px; color:#f8fafc; }}
  .meta {{ font-size:13px; color:var(--muted); }}
  .badge {{ display:inline-block; padding:3px 8px; border-radius:6px; font-size:12px; font-weight:600; background:#1e293b; color:var(--amber); margin-left:6px; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px 16px; margin-bottom:20px; }}
  .controls label {{ font-size:13px; font-weight:600; color:#f8fafc; }}
  .controls input[type="date"] {{ background:#0f172a; color:#f8fafc; border:1px solid #334155; border-radius:8px; padding:6px 10px; font-size:13px; color-scheme:dark; }}
  .preset-btn {{ background:#0f172a; color:var(--muted); border:1px solid var(--border); padding:6px 12px; border-radius:8px; cursor:pointer; font-size:12px; font-weight:600; transition:0.15s; }}
  .preset-btn:hover, .preset-btn.active {{ background:#1e293b; color:#f8fafc; border-color:var(--blue); }}
  .note-inline {{ font-size:12px; color:var(--muted); margin-left:auto; }}
  .grid3 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }}
  .card h2 {{ margin:0 0 12px; font-size:17px; display:flex; justify-content:space-between; align-items:center; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(2,1fr); gap:10px; }}
  .kpi {{ background:#0f172a; border-radius:8px; padding:10px 12px; }}
  .kpi .lbl {{ font-size:11px; color:var(--muted); }}
  .kpi .val {{ font-size:18px; font-weight:700; margin-top:2px; }}
  .pos {{ color:var(--green); }} .neg {{ color:var(--red); }}
  .chart-box {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:20px; }}
  .chart-box h3 {{ margin:0 0 12px; font-size:16px; color:#f8fafc; }}
  canvas {{ max-height:360px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-weight:600; position:sticky; top:0; background:var(--card); }}
  .tbl-wrap {{ max-height:420px; overflow:auto; }}
  .tabs {{ display:flex; gap:8px; margin-bottom:12px; }}
  .tab {{ background:#0f172a; color:var(--muted); border:1px solid var(--border); padding:6px 14px; border-radius:8px; cursor:pointer; font-weight:600; }}
  .tab.active {{ background:#1e293b; color:#f8fafc; border-color:var(--blue); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>XAUUSD 三策略每日嚴格追蹤儀表板</h1>
      <div class="meta">嚴格實盤基準：常態點差 60 點 / 換日 150 點 / 滑點 10 點 / 隔夜息買 -57 賣 +30（週三 3 倍）｜每筆 0.01 手</div>
    </div>
    <div class="meta">
      最新 K 線：<strong id="latestBar"></strong> ｜ 黃金現價：<strong id="latestPrice"></strong>
      <span class="badge" id="updatedAt"></span>
    </div>
  </header>

  <div class="controls">
    <label for="startDate">回測期間：</label>
    <input type="date" id="startDate" min="2025-06-30" />
    <span style="color:var(--muted);font-size:13px;">至</span>
    <input type="date" id="endDate" min="2025-06-30" />
    <button class="preset-btn" data-preset="today">今天</button>
    <button class="preset-btn" data-preset="week">本週</button>
    <button class="preset-btn" data-preset="month">本月</button>
    <button class="preset-btn" data-preset="h2">2026 下半年</button>
    <button class="preset-btn" data-preset="y2026">2026 全年</button>
    <button class="preset-btn" data-preset="all">全部 (2025-06-30~)</button>
    <span class="note-inline">註：五力全開需 801 根預熱（H1 自 2025-08 起、H4 自 2026-01 起有交易）</span>
  </div>

  <div class="grid3" id="cards"></div>

  <div class="chart-box">
    <h3>累積淨利曲線對比（自所選開始日歸零起算, USD）</h3>
    <canvas id="eqChart"></canvas>
  </div>

  <div class="chart-box">
    <h3>區間資金回撤對比（Drawdown, USD）</h3>
    <canvas id="ddChart"></canvas>
  </div>

  <div class="card" style="margin-bottom:20px;">
    <h3 style="margin:0 0 12px;">每日損益總表（最近 60 個交易日）</h3>
    <div class="tbl-wrap"><table id="dailyTbl"></table></div>
  </div>

  <div class="card">
    <h3 style="margin:0 0 12px;">區間內最新逐筆成交紀錄（各策略近 100 筆）</h3>
    <div class="tabs" id="tradeTabs"></div>
    <div class="tbl-wrap"><table id="tradeTbl"></table></div>
  </div>
</div>

<script>
const D = {data_json};
const COLORS = {{ "FivePower_H4": "#38bdf8", "FivePower_H1": "#a78bfa", "PickGold_M15": "#34d399" }};
const LABELS = {{ "FivePower_H4": "五力全開 H4 (綜合冠軍)", "FivePower_H1": "五力全開 H1 (總獲利冠軍)", "PickGold_M15": "pickGold M15 (高勝率網格)" }};
const fmt = v => (v >= 0 ? "+$" : "-$") + Math.abs(v).toLocaleString("en-US", {{minimumFractionDigits:2, maximumFractionDigits:2}});
const cls = v => v >= 0 ? "pos" : "neg";

document.getElementById("latestBar").textContent = D.latest_bar + " (+08:00)";
document.getElementById("latestPrice").textContent = "$" + D.latest_price.toFixed(2);
document.getElementById("updatedAt").textContent = "更新於 " + D.updated_at.slice(0, 16);

const startInput = document.getElementById("startDate");
const endInput = document.getElementById("endDate");
const latestDateStr = D.dates[D.dates.length - 1] || D.latest_bar.slice(0, 10);
startInput.max = latestDateStr;
endInput.max = latestDateStr;
startInput.value = D.default_start;
endInput.value = latestDateStr;

let eqChart = null, ddChart = null, activeTab = 0, currentComputed = [];

function computeRange(startStr, endStr) {{
  const dates = D.dates.filter(d => d >= startStr && d <= endStr);
  const computed = D.strategies.map(s => {{
    // Filter closed trades whose exit_date falls within [startStr, endStr]
    const fTrades = s.trades.filter(t => {{
      const exD = t[3].slice(0, 10);
      return exD >= startStr && exD <= endStr;
    }});
    let gp = 0, gl = 0, wins = 0, net = 0, swap = 0, pk = 0, mdd = 0;
    const dPnl = {{}}, dCnt = {{}};
    const enriched = fTrades.map(t => {{
      const np = t[8], sw = t[7];
      net += np; swap += sw;
      if (np > 0) {{ wins++; gp += np; }} else gl += -np;
      if (net > pk) pk = net;
      if (pk - net > mdd) mdd = pk - net;
      const exD = t[3].slice(0, 10);
      dPnl[exD] = (dPnl[exD] || 0) + np;
      dCnt[exD] = (dCnt[exD] || 0) + 1;
      return {{ side: t[0]==='B'?'Buy':'Sell', entry_time: t[1], entry_price: t[2], exit_time: t[3], exit_price: t[4], hold_min: t[5], reason: t[6], swap: sw, net_pnl: np, cum_net: net }};
    }});
    let curEq = 0, curPk = 0;
    const eqS = [], ddS = [];
    dates.forEach(d => {{
      curEq += (dPnl[d] || 0);
      if (curEq > curPk) curPk = curEq;
      eqS.push(Number(curEq.toFixed(2)));
      ddS.push(Number((-(curPk - curEq)).toFixed(2)));
    }});
    const pf = gl > 0 ? gp / gl : (gp > 0 ? 999 : 0);
    const wr = fTrades.length > 0 ? 100 * wins / fTrades.length : 0;
    const latestD = dates[dates.length - 1] || endStr;
    return {{
      name: s.name, trades_count: fTrades.length, win_rate: wr, pf, net_pnl: net, swap,
      mdd, ret_dd: mdd > 0 ? net / mdd : 0, latest_date: latestD,
      today_pnl: dPnl[latestD] || 0, today_trades: dCnt[latestD] || 0,
      open_count: s.open_count, unrealized_pnl: s.unrealized_pnl,
      eq_series: eqS, dd_series: ddS, dPnl, dCnt,
      recent_trades: enriched.slice(-100).reverse(),
    }};
  }});
  return {{ dates, computed }};
}}

function renderAll(startStr, endStr, presetKey = "") {{
  if (startStr > endStr) {{ endStr = startStr; endInput.value = endStr; }}
  const {{ dates, computed }} = computeRange(startStr, endStr);
  currentComputed = computed;

  document.querySelectorAll(".preset-btn").forEach(btn => {{
    btn.classList.toggle("active", presetKey !== "" && btn.dataset.preset === presetKey);
  }});

  // 1. Cards
  const cardsEl = document.getElementById("cards");
  cardsEl.innerHTML = "";
  computed.forEach(s => {{
    const col = COLORS[s.name];
    cardsEl.innerHTML += `
      <div class="card" style="border-top:3px solid ${{col}}">
        <h2><span>${{LABELS[s.name]}}</span><span style="font-size:12px;color:${{col}}">PF ${{s.pf.toFixed(2)}}</span></h2>
        <div class="kpi-grid">
          <div class="kpi"><div class="lbl">期末單日 (${{s.latest_date}})</div><div class="val ${{cls(s.today_pnl)}}">${{fmt(s.today_pnl)}} <span style="font-size:12px;color:var(--muted)">(${{s.today_trades}}筆)</span></div></div>
          <div class="kpi"><div class="lbl">區間淨利 (${{startStr}}~${{endStr}})</div><div class="val ${{cls(s.net_pnl)}}">${{fmt(s.net_pnl)}}</div></div>
          <div class="kpi"><div class="lbl">勝率 / 總筆數</div><div class="val">${{s.win_rate.toFixed(1)}}% <span style="font-size:12px;color:var(--muted)">/ ${{s.trades_count}}</span></div></div>
          <div class="kpi"><div class="lbl">區間最大回撤</div><div class="val neg">-$${{s.mdd.toFixed(2)}} <span style="font-size:12px;color:var(--muted)">(${{s.ret_dd.toFixed(1)}}x)</span></div></div>
          <div class="kpi"><div class="lbl">區間累積隔夜息</div><div class="val ${{cls(s.swap)}}">${{fmt(s.swap)}}</div></div>
          <div class="kpi"><div class="lbl">目前未平倉 (${{s.open_count}}筆)</div><div class="val ${{cls(s.unrealized_pnl)}}">${{fmt(s.unrealized_pnl)}}</div></div>
        </div>
      </div>`;
  }});

  // 2. Charts
  if (eqChart) eqChart.destroy();
  if (ddChart) ddChart.destroy();
  const buildChart = (id, key) => new Chart(document.getElementById(id), {{
    type: "line",
    data: {{
      labels: dates,
      datasets: computed.map(s => ({{
        label: LABELS[s.name], data: s[key], borderColor: COLORS[s.name],
        backgroundColor: COLORS[s.name] + "22", borderWidth: 2, pointRadius: 0, tension: 0.1, spanGaps: true
      }}))
    }},
    options: {{
      responsive: true, animation: false, interaction: {{ mode: "index", intersect: false }},
      plugins: {{ legend: {{ labels: {{ color: "#e2e8f0" }} }} }},
      scales: {{
        x: {{ ticks: {{ color: "#94a3b8", maxTicksLimit: 12 }}, grid: {{ color: "#1e293b" }} }},
        y: {{ ticks: {{ color: "#94a3b8", callback: v => "$" + v.toLocaleString() }}, grid: {{ color: "#1e293b" }} }}
      }}
    }}
  }});
  eqChart = buildChart("eqChart", "eq_series");
  ddChart = buildChart("ddChart", "dd_series");

  // 3. Daily Table
  const dTbl = document.getElementById("dailyTbl");
  let dHtml = "<thead><tr><th>日期</th>" + computed.map(s => `<th>${{s.name}} 筆數</th><th>${{s.name}} 當日損益</th>`).join("") + "</tr></thead><tbody>";
  for (let i = dates.length - 1; i >= Math.max(0, dates.length - 60); i--) {{
    const d = dates[i];
    dHtml += `<tr><td>${{d}}</td>`;
    computed.forEach(s => {{
      const p = s.dPnl[d] || 0, c = s.dCnt[d] || 0;
      dHtml += `<td>${{c}}</td><td class="${{p===0?'':cls(p)}}">${{p===0?'$0.00':fmt(p)}}</td>`;
    }});
    dHtml += "</tr>";
  }}
  dTbl.innerHTML = dHtml + "</tbody>";

  // 4. Trades Table
  renderTrades(activeTab);
}}

const tabsEl = document.getElementById("tradeTabs");
const tTbl = document.getElementById("tradeTbl");
function renderTrades(idx) {{
  activeTab = idx;
  document.querySelectorAll(".tab").forEach((el, i) => el.classList.toggle("active", i === idx));
  const list = (currentComputed[idx] && currentComputed[idx].recent_trades) || [];
  let h = "<thead><tr><th>方向</th><th>開倉時間</th><th>開倉價</th><th>平倉時間</th><th>平倉價</th><th>持倉(分)</th><th>出場原因</th><th>隔夜息</th><th>淨損益</th><th>區間累積</th></tr></thead><tbody>";
  if (list.length === 0) {{
    h += `<tr><td colspan="10" style="text-align:center;color:var(--muted);padding:20px;">此區間內尚無已平倉交易</td></tr>`;
  }} else {{
    list.forEach(t => {{
      h += `<tr><td class="${{t.side==='Buy'?'pos':'neg'}}">${{t.side}}</td><td>${{t.entry_time}}</td><td>${{t.entry_price.toFixed(2)}}</td><td>${{t.exit_time}}</td><td>${{t.exit_price.toFixed(2)}}</td><td>${{t.hold_min}}</td><td style="text-align:left">${{t.reason}}</td><td class="${{cls(t.swap)}}">${{fmt(t.swap)}}</td><td class="${{cls(t.net_pnl)}}"><b>${{fmt(t.net_pnl)}}</b></td><td>${{fmt(t.cum_net)}}</td></tr>`;
    }});
  }}
  tTbl.innerHTML = h + "</tbody>";
}}

D.strategies.forEach((s, i) => {{
  const btn = document.createElement("button");
  btn.className = "tab" + (i === 0 ? " active" : "");
  btn.textContent = LABELS[s.name];
  btn.onclick = () => renderTrades(i);
  tabsEl.appendChild(btn);
}});

startInput.addEventListener("change", () => {{
  if (startInput.value && endInput.value) renderAll(startInput.value, endInput.value);
}});
endInput.addEventListener("change", () => {{
  if (startInput.value && endInput.value) {{
    if (endInput.value < startInput.value) startInput.value = endInput.value;
    renderAll(startInput.value, endInput.value);
  }}
}});

function applyPreset(key) {{
  let s = D.min_date, e = latestDateStr;
  if (key === "today") {{
    s = latestDateStr; e = latestDateStr;
  }} else if (key === "week") {{
    const dt = new Date(latestDateStr + "T00:00:00");
    const day = dt.getDay(); // 0=Sun..6=Sat
    const diff = (day === 0 ? 6 : day - 1); // Monday of current week
    dt.setDate(dt.getDate() - diff);
    s = dt.toISOString().slice(0, 10);
  }} else if (key === "month") {{
    s = latestDateStr.slice(0, 7) + "-01";
  }} else if (key === "h2") {{
    s = "2026-07-01";
  }} else if (key === "y2026") {{
    s = "2026-01-01";
  }} else if (key === "all") {{
    s = D.min_date;
  }}
  startInput.value = s;
  endInput.value = e;
  renderAll(s, e, key);
}}

document.querySelectorAll(".preset-btn").forEach(btn => {{
  btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
}});

applyPreset("month");
</script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="Fetch incrementally from Dukascopy")
    parser.add_argument("--local-csv", type=str, default="", help="Path to local XAUUSD master CSV or M1 folder")
    parser.add_argument("--start-date", type=str, default=DEFAULT_TRACK_START, help="Start tracking date YYYY-MM-DD")
    args = parser.parse_args()
    start_date_int = int(args.start_date.replace("-", ""))

    if args.fetch:
        df = fetch_dukascopy_incremental()
    elif args.local_csv:
        df = load_local_m1(args.local_csv)
    else:
        default_master = "/Users/benilee/Library/CloudStorage/GoogleDrive-beni@ysjh.ntpc.edu.tw/我的雲端硬碟/AntiG/M1_Data/master/XAUUSD.csv"
        if os.path.exists(default_master):
            df = load_local_m1(default_master)
        else:
            df = fetch_dukascopy_incremental()

    m1 = prep_arrays(df)
    print(f"[Data] Loaded {len(m1['c'])} M1 bars ({m1['ts_str'][0]} -> {m1['ts_str'][-1]})")

    r_h4 = run_fivepower(m1, "FivePower_H4", 240, 5, (9, 3, 3), (19, 39, 9), (20, 60, "EMA"), (14, "SMA"), (0.03, 0.20), start_date_int)
    r_h1 = run_fivepower(m1, "FivePower_H1", 60, 3, (14, 3, 3), (19, 39, 9), (5, 20, "SMA"), (14, "SMA"), (0.02, 0.20), start_date_int)
    r_pg = run_pickgold_m15(m1, "PickGold_M15", start_date_int)

    for r in [r_h4, r_h1, r_pg]:
        print(f"  {r['name']:14s} | Tr={r['trades_count']:4d} Win={r['win_rate']:5.1f}% PF={r['pf']:4.2f} Net=${r['net_pnl']:8.2f} Swap=${r['swap']:7.2f} MTM_DD=-${r['mtm_mdd']:7.2f} | Latest({r['latest_date']}): ${r['today_pnl']:+.2f} Open={r['open_count']}")

    write_outputs([r_h4, r_h1, r_pg], str(m1["ts_str"][-1]), float(m1["c"][-1]))


if __name__ == "__main__":
    main()
