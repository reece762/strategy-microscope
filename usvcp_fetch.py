#!/usr/bin/env python3
"""Fetch US daily bars for a growth-sector S&P 500 subset via Futu OpenD.

Universe: S&P 500 constituents in Information Technology, Communication
Services, Consumer Discretionary (145 names, current list -> survivorship bias).
Output: out/us_daily/<SYMBOL>.csv, out/us_universe.csv.
"""
import os
import time

import pandas as pd
from futu import OpenQuoteContext, RET_OK

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out', 'us_daily')
os.makedirs(OUT, exist_ok=True)
START = '2015-01-01'
END = '2026-11-28'
COLS = ['code', 'name', 'time_key', 'open', 'close', 'high', 'low',
        'pe_ratio', 'turnover_rate', 'volume', 'turnover', 'change_rate', 'last_close']
SECTORS = ['Information Technology', 'Communication Services', 'Consumer Discretionary']


def universe():
    src = '/tmp/sp500.csv'
    if not os.path.exists(src):
        src = os.path.join(HERE, 'out', 'sp500.csv')
    d = pd.read_csv(src)
    d = d[d['GICS Sector'].isin(SECTORS)].copy()
    d['code'] = 'US.' + d['Symbol']
    d = d.rename(columns={'Symbol': 'symbol', 'Security': 'name', 'GICS Sector': 'sector'})
    d[['code', 'symbol', 'name', 'sector']].to_csv(
        os.path.join(HERE, 'out', 'us_universe.csv'), index=False)
    print(f'universe: {len(d)} names', flush=True)
    return d


def fetch(ctx, code):
    path = os.path.join(OUT, f'{code}.csv')
    if os.path.exists(path) and os.path.getsize(path) > 20_000:
        return 'cached'
    rows, key = [], None
    while True:
        r, d, key = ctx.request_history_kline(
            code, start=START, end=END, ktype='K_DAY', autype='qfq',
            max_count=1000, page_req_key=key)
        if r != RET_OK:
            return f'ERR {str(d)[:80]}'
        rows.append(d)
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
        u = universe()
        for i, r in u.iterrows():
            t0 = time.time()
            msg = fetch(ctx, r.code)
            print(f'[{i+1}/{len(u)}] {r.code} {r["name"]}: {msg} ({time.time()-t0:.0f}s)', flush=True)
            time.sleep(0.55)
    finally:
        ctx.close()


if __name__ == '__main__':
    main()
