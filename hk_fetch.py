#!/usr/bin/env python3
"""Fetch HK daily bars for a liquid large-cap universe via Futu OpenD.

Universe: union of HSI (HK.800000), HSCEI (HK.800100), HSTECH (HK.800700).
Output: out/hk_daily/<code>.csv (gitignored), out/hk_universe.csv.
Resumable and rate-limited (~60 requests / 30 s account-wide).
"""
import os
import time

import pandas as pd
from futu import OpenQuoteContext, RET_OK

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out', 'hk_daily')
os.makedirs(OUT, exist_ok=True)
PLATES = ['HK.800000', 'HK.800100', 'HK.800700']
START = '2015-01-01'
END = '2026-11-28'
COLS = ['code', 'name', 'time_key', 'open', 'close', 'high', 'low',
        'pe_ratio', 'turnover_rate', 'volume', 'turnover', 'change_rate', 'last_close']


def universe(ctx):
    rows = []
    for p in PLATES:
        r, d = ctx.get_plate_stock(p)
        if r != RET_OK:
            print(f'{p}: {d}', flush=True)
            continue
        d = d.copy(); d['plate'] = p
        rows.append(d[['code', 'stock_name', 'plate']])
        print(f'{p}: {len(d)} names', flush=True)
        time.sleep(3.4)  # plate endpoint: 10 / 30 s
    u = pd.concat(rows, ignore_index=True).drop_duplicates('code')
    u.to_csv(os.path.join(HERE, 'out', 'hk_universe.csv'), index=False)
    print(f'universe: {len(u)} unique names', flush=True)
    return u


def fetch(ctx, code, name):
    path = os.path.join(OUT, f'{code}.csv')
    if os.path.exists(path) and os.path.getsize(path) > 20_000:
        return 'cached'
    rows, key, pages = [], None, 0
    while True:
        r, d, key = ctx.request_history_kline(
            code, start=START, end=END, ktype='K_DAY', autype='qfq',
            max_count=1000, page_req_key=key)
        if r != RET_OK:
            return f'ERR {str(d)[:80]}'
        rows.append(d)
        pages += 1
        if key is None:
            break
        time.sleep(0.55)
    df = pd.concat(rows, ignore_index=True)[COLS]
    df = df.drop_duplicates('time_key').sort_values('time_key')
    df.to_csv(path, index=False)
    return f'{len(df)} bars'


def main():
    ctx = OpenQuoteContext(host='127.0.0.1', port=11111)
    try:
        u = universe(ctx)
        for i, r in u.iterrows():
            t0 = time.time()
            msg = fetch(ctx, r.code, r.stock_name)
            print(f'[{i+1}/{len(u)}] {r.code} {r.stock_name}: {msg} ({time.time()-t0:.0f}s)', flush=True)
            time.sleep(0.55)
    finally:
        ctx.close()


if __name__ == '__main__':
    main()
