#!/usr/bin/env python3
"""Mechanical VCP (Volatility Contraction Pattern) backtest on HK stocks.

Rules from the Bilibili video BV1ipyUzoEHz (Law Wai-Sum / @LawStock):
  - uptrend: close > MA50 > MA200, both rising, price within 10% of 52w high
  - prior advance >= 30%, then a base with 2-4 contractions
  - contraction depths shrink, last one <= 10%, volume dries up
  - pivot = last contraction high; buy a close above it with volume expansion
  - stop below the last contraction low; target 2-3R or trail MA20
  - risk a fixed % of equity per trade

This is a mechanical approximation. The discretionary parts (fundamentals,
catalyst, "quality of the base", order flow) are NOT tested.
"""
import glob
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'out', 'hk_daily')
OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)


def load(code):
    p = os.path.join(DATA, f'{code}.csv')
    df = pd.read_csv(p)
    df['date'] = pd.to_datetime(df['time_key'])
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['open', 'high', 'low', 'close']).sort_values('date')
    df = df.drop_duplicates('date').reset_index(drop=True)
    return df


def add_indicators(df):
    df['ma50'] = df.close.rolling(50).mean()
    df['ma200'] = df.close.rolling(200).mean()
    df['ma10'] = df.close.rolling(10).mean()
    df['ma20'] = df.close.rolling(20).mean()
    df['ma50_20'] = df.ma50.shift(20)
    df['ma200_20'] = df.ma200.shift(20)
    df['high252'] = df.high.rolling(252).max()
    df['avgvol20'] = df.volume.rolling(20).mean()
    df['avgvol50'] = df.volume.rolling(50).mean()
    df['avgvol5'] = df.volume.rolling(5).mean()
    # dry-up is measured BEFORE the breakout day, otherwise the breakout's own
    # volume contradicts the "volume contraction" requirement.
    df['avgvol5_prev'] = df.volume.shift(1).rolling(5).mean()
    df['avgvol50_prev'] = df.volume.shift(1).rolling(50).mean()
    return df


@dataclass
class Cont:
    h_idx: int
    l_idx: int
    depth: float
    high: float
    low: float


def sequential_conts(seg, min_depth=0.03, max_len=60):
    """From the base high, walk lower highs / lower lows into contractions."""
    highs = seg.high.to_numpy()
    lows = seg.low.to_numpy()
    n = len(seg)
    if n < 12:
        return []
    cur_h = int(np.argmax(highs))
    out = []
    while cur_h < n - 5 and len(out) < 5:
        end = min(n, cur_h + max_len + 1)
        low_idx = cur_h + 1 + int(np.argmin(lows[cur_h + 1:end]))
        depth = (highs[cur_h] - lows[low_idx]) / highs[cur_h]
        if depth < min_depth:
            break
        out.append(Cont(cur_h, low_idx, depth, highs[cur_h], lows[low_idx]))
        nxt_start = low_idx + 1
        if nxt_start >= n - 2:
            break
        nxt_end = min(n, nxt_start + max_len)
        nxt = nxt_start + int(np.argmax(highs[nxt_start:nxt_end]))
        if highs[nxt] >= highs[cur_h] * 0.98:  # must be a lower high
            break
        cur_h = nxt
    return out


def find_vcp(df, i, p):
    """Return a signal dict at bar i (close), or None. No look-ahead."""
    if i < 260:
        return None
    r = df.iloc[i]
    if not (r.close > r.ma50 > r.ma200):
        return None
    if not (r.ma50 > r.ma50_20 and r.ma200 > r.ma200_20):
        return None
    if r.close < 0.90 * r.high252:
        return None
    w0 = i - 120
    w = df.iloc[w0:i + 1]
    bh_pos = int(np.argmax(w.high.to_numpy()))
    if not (10 <= i - (w0 + bh_pos) <= 110):
        return None
    bh = float(w.high.iloc[bh_pos])
    prior_low = float(df.low.iloc[max(0, i - 252):w0 + bh_pos + 1].min())
    if bh / prior_low - 1 < 0.30:
        return None
    seg = df.iloc[w0 + bh_pos:i + 1].reset_index(drop=True)
    conts = sequential_conts(seg)
    if not (2 <= len(conts) <= 4):
        return None
    depths = [c.depth for c in conts]
    for j in range(1, len(depths)):
        if depths[j] > depths[j - 1] * p['decay']:  # must shrink meaningfully
            return None
    if depths[-1] > p['last_depth']:
        return None
    if conts[-1].low < conts[0].low * p['higher_low']:  # higher lows (allow noise)
        return None
    # volume dry-up: last contraction vs first
    def seg_vol(c):
        return float(df.volume.iloc[w0 + bh_pos + c.h_idx:w0 + bh_pos + c.l_idx + 1].mean())
    if seg_vol(conts[-1]) > p['vol_dry'] * seg_vol(conts[0]):
        return None
    if r.avgvol5_prev > p['vol50'] * r.avgvol50_prev:
        return None
    pivot = conts[-1].high
    stop = conts[-1].low * 0.995
    if stop >= r.close:
        return None
    if (r.close - stop) / r.close > 0.12:
        return None
    return dict(
        sig_i=i, pivot=float(pivot), stop=float(stop),
        last_low=float(conts[-1].low), n_cont=len(conts),
        depths=[round(x, 3) for x in depths],
        base_high=bh, prior_adv=float(bh / prior_low - 1),
    )


def backtest_stock(code, params):
    df = add_indicators(load(code))
    trades = []
    i = 260
    while i < len(df) - 3:
        sig = find_vcp(df, i, params)
        if not sig:
            i += 1
            continue
        pivot, stop = sig['pivot'], sig['stop']
        # wait for the breakout, up to max_wait days; a close back below the
        # last contraction low invalidates the setup.
        j = i + 1
        entered = False
        while j < min(len(df) - 1, i + params['max_wait']):
            rj = df.iloc[j]
            if rj.close < stop * 0.98:
                break
            if rj.close > pivot and rj.volume > params['vol_mult'] * rj.avgvol20:
                entry = float(df.open.iloc[j + 1])
                risk = entry - stop
                if risk <= 0:
                    break
                target = entry + params['target_R'] * risk
                exit_px = exit_reason = exit_i = None
                for k in range(j + 1, min(len(df), j + 1 + params['max_hold'])):
                    o, h, l, c = (float(df.open.iloc[k]), float(df.high.iloc[k]),
                                  float(df.low.iloc[k]), float(df.close.iloc[k]))
                    if o <= stop:
                        exit_px, exit_reason, exit_i = o, 'gap_stop', k
                        break
                    if l <= stop:
                        exit_px, exit_reason, exit_i = stop, 'stop', k
                        break
                    if params['target_R'] > 0:
                        if o >= target:
                            exit_px, exit_reason, exit_i = o, 'gap_target', k
                            break
                        if h >= target:
                            exit_px, exit_reason, exit_i = target, 'target', k
                            break
                    if params['trail_ma'] and k > j + 1 and c < df.ma20.iloc[k]:
                        exit_px, exit_reason, exit_i = c, 'trail_ma20', k
                        break
                if exit_px is None:
                    exit_i = min(len(df) - 1, j + params['max_hold'])
                    exit_px, exit_reason = float(df.close.iloc[exit_i]), 'time'
                cost = params['cost_per_side']
                gross = exit_px / entry - 1
                net = gross - 2 * cost
                trades.append(dict(
                    code=code, entry_date=str(df.date.iloc[j + 1].date()),
                    exit_date=str(df.date.iloc[exit_i].date()), entry=entry,
                    stop=stop, target=target, exit=exit_px, reason=exit_reason,
                    risk_pct=risk / entry, gross_ret=gross, net_ret=net,
                    r=net * entry / risk, n_cont=sig['n_cont'],
                    depths=str(sig['depths']), prior_adv=sig['prior_adv'],
                ))
                i = exit_i + 1
                entered = True
                break
            j += 1
        if not entered:
            i += 1
    return pd.DataFrame(trades)


def main():
    files = sorted(glob.glob(os.path.join(DATA, '*.csv')))
    codes = [os.path.basename(f)[:-4] for f in files]
    print('stocks', len(codes), flush=True)
    params = dict(target_R=3.0, trail_ma=False, max_hold=120, max_wait=30,
                  vol_mult=1.3, cost_per_side=0.002, max_positions=5, risk_pct=0.01,
                  decay=0.90, last_depth=0.12, vol_dry=0.90, vol50=0.90,
                  higher_low=0.97)
    alltr = []
    for k, code in enumerate(codes):
        try:
            tr = backtest_stock(code, params)
            if len(tr):
                alltr.append(tr)
            if (k + 1) % 10 == 0:
                print(f'{k+1}/{len(codes)} signals so far {sum(len(x) for x in alltr)}', flush=True)
        except Exception as e:
            print('ERR', code, type(e).__name__, str(e)[:80], flush=True)
    tr = pd.concat(alltr, ignore_index=True) if alltr else pd.DataFrame()
    tr.to_csv(os.path.join(OUT, 'hkvcp_trades.csv'), index=False)
    if len(tr):
        print('=== VCP trades ===')
        print('n', len(tr), 'meanR', round(tr.r.mean(), 3), 'win', round((tr.r > 0).mean(), 3),
              'pf', round(tr.r[tr.r > 0].sum() / -tr.r[tr.r < 0].sum(), 2))
        print(tr.groupby('reason').r.agg(['count', 'mean']).round(3).to_string())
        print('by year')
        tr['year'] = tr.entry_date.str[:4]
        print(tr.groupby('year').r.agg(['count', 'mean']).round(3).to_string())
    else:
        print('no trades')


if __name__ == '__main__':
    main()
