#!/usr/bin/env python3
"""US VCP backtest: same detector, US growth-sector universe.

Data: out/us_daily/US.<SYMBOL>.csv (S&P 500 IT / Communication Services /
Consumer Discretionary, 145 names, 2015-2026). The detector is imported from
hkvcp_test so the rule set is identical to the HK version.
"""
import glob
import json
import os

import pandas as pd

import hkvcp_test as h

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
h.DATA = os.path.join(OUT, 'us_daily')

DEFAULTS = dict(target_R=3.0, trail_ma=False, max_hold=120, max_wait=30,
                vol_mult=1.3, cost_per_side=0.0005, decay=0.90,
                last_depth=0.12, vol_dry=0.90, vol50=0.90, higher_low=0.97)


def main():
    codes = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(h.DATA, '*.csv')))
    print('US stocks', len(codes), flush=True)
    frames = []
    for k, code in enumerate(codes):
        try:
            tr = h.backtest_stock(code, DEFAULTS)
            if len(tr):
                frames.append(tr)
        except Exception as e:
            print('ERR', code, type(e).__name__, str(e)[:80], flush=True)
        if (k + 1) % 20 == 0:
            print(f'{k+1}/{len(codes)} signals {sum(len(x) for x in frames)}', flush=True)
    tr = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    tr.to_csv(os.path.join(OUT, 'usvcp_trades.csv'), index=False)
    if len(tr):
        print('n', len(tr), 'meanR', round(tr.r.mean(), 3),
              'win', round((tr.r > 0).mean(), 3),
              'pf', round(tr.r[tr.r > 0].sum() / -tr.r[tr.r < 0].sum(), 2), flush=True)
        tr['year'] = tr.entry_date.str[:4]
        print(tr.groupby('year').r.agg(['count', 'mean']).round(3).to_string(), flush=True)
    else:
        print('no trades', flush=True)


if __name__ == '__main__':
    main()
