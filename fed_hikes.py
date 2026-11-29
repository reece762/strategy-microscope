#!/usr/bin/env python3
"""US equities after every Fed hike in the past 10 years.

Event study: close-to-close forward returns after each FOMC decision that
raised the target range. Baseline = all trading days in the same window.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)

SERIES = {
    'spx': ('SP500.csv', 'SP500', 'S&P 500'),
    'ndx': ('NASDAQCOM.csv', 'NASDAQCOM', '納斯達克綜合'),
    'dji': ('DJIA.csv', 'DJIA', '道瓊工業'),
}

# FOMC decision days on which the target range was raised, Nov-2016..Nov-2026.
EVENTS = [
    ('2016-12-14', '2016-18 漸進緊縮'),
    ('2017-03-15', '2016-18 漸進緊縮'),
    ('2017-06-14', '2016-18 漸進緊縮'),
    ('2017-12-13', '2016-18 漸進緊縮'),
    ('2018-03-21', '2016-18 漸進緊縮'),
    ('2018-06-13', '2016-18 漸進緊縮'),
    ('2018-09-26', '2016-18 漸進緊縮'),
    ('2018-12-19', '2016-18 漸進緊縮'),
    ('2022-03-16', '2022-23 急速緊縮'),
    ('2022-05-04', '2022-23 急速緊縮'),
    ('2022-06-15', '2022-23 急速緊縮'),
    ('2022-07-27', '2022-23 急速緊縮'),
    ('2022-09-21', '2022-23 急速緊縮'),
    ('2022-11-02', '2022-23 急速緊縮'),
    ('2022-12-14', '2022-23 急速緊縮'),
    ('2023-02-01', '2022-23 急速緊縮'),
    ('2023-03-22', '2022-23 急速緊縮'),
    ('2023-05-03', '2022-23 急速緊縮'),
    ('2023-07-26', '2022-23 急速緊縮'),
    ('2026-09-16', '2026 新一輪'),
]
HORIZONS = [('1d', 1), ('1w', 5), ('1m', 21), ('3m', 63), ('6m', 126), ('12m', 252)]


def load(fname, col):
    df = pd.read_csv(os.path.join(HERE, 'data', fname))
    df = df.rename(columns={'observation_date': 'date'})
    df['date'] = pd.to_datetime(df['date'])
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=[col]).sort_values('date').reset_index(drop=True)
    return df[['date', col]]


def fwd(df, col, i, h):
    if i + h >= len(df):
        return np.nan
    return df[col].iloc[i + h] / df[col].iloc[i] - 1


def main():
    rows = []
    base_rows = []
    for key, (fname, col, name) in SERIES.items():
        df = load(fname, col)
        idx = {d: i for i, d in enumerate(df.date)}
        for d, cycle in EVENTS:
            dt = pd.Timestamp(d)
            if dt not in idx:
                # decision day may be missing in the series; use next available day
                nxt = df[df.date >= dt]
                if nxt.empty:
                    continue
                i = nxt.index[0]
                dt_used = df.date.iloc[i]
            else:
                i = idx[dt]
                dt_used = dt
            r = dict(series=key, name=name, date=str(dt_used.date()), cycle=cycle,
                     hike_day=float(df[col].iloc[i] / df[col].iloc[i-1] - 1))
            for hname, h in HORIZONS:
                r[hname] = float(fwd(df, col, i, h)) if not np.isnan(fwd(df, col, i, h)) else np.nan
            rows.append(r)
        # unconditional baseline over the same window
        for hname, h in HORIZONS:
            vals = np.array([fwd(df, col, i, h) for i in range(len(df) - h)])
            vals = vals[~np.isnan(vals)]
            base_rows.append(dict(series=key, name=name, horizon=hname,
                                  mean=float(vals.mean()), median=float(np.median(vals)),
                                  win=float((vals > 0).mean()), n=int(len(vals))))
    ev = pd.DataFrame(rows)
    base = pd.DataFrame(base_rows)
    ev.to_csv(os.path.join(OUT, 'fed_hikes_events.csv'), index=False)
    base.to_csv(os.path.join(OUT, 'fed_hikes_baseline.csv'), index=False)

    # summary by series and horizon
    summ = []
    for (series, name), g in ev.groupby(['series', 'name']):
        for hname, _ in HORIZONS:
            v = g[hname].dropna()
            summ.append(dict(series=series, name=name, horizon=hname, n=int(len(v)),
                             mean=float(v.mean()), median=float(v.median()),
                             win=float((v > 0).mean()),
                             min=float(v.min()), max=float(v.max())))
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(OUT, 'fed_hikes_summary.csv'), index=False)
    print('=== events (SPX) ===')
    print(ev[ev.series == 'spx'][['date', 'cycle', 'hike_day', '1w', '1m', '3m', '6m', '12m']]
          .round(4).to_string(index=False))
    print('\n=== summary S&P ===')
    print(sm[sm.series == 'spx'].round(3).to_string(index=False))
    print('\n=== baseline S&P ===')
    print(base[base.series == 'spx'].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
