#!/usr/bin/env python3
"""Run one VCP parameter variant across the HK universe."""
import glob
import json
import os
import sys

import pandas as pd

import hkvcp_test as v

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
DEFAULTS = dict(target_R=3.0, trail_ma=False, max_hold=120, max_wait=30,
                vol_mult=1.3, cost_per_side=0.002, decay=0.90,
                last_depth=0.12, vol_dry=0.90, vol50=0.90, higher_low=0.97)


def main():
    name = sys.argv[1]
    params = {**DEFAULTS, **json.loads(sys.argv[2] if len(sys.argv) > 2 else '{}')}
    codes = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(v.DATA, '*.csv')))
    frames = []
    for k, code in enumerate(codes):
        try:
            tr = v.backtest_stock(code, params)
            if len(tr):
                frames.append(tr)
        except Exception as e:
            print('ERR', code, type(e).__name__, str(e)[:80], flush=True)
        if (k + 1) % 40 == 0:
            print(f'{k+1}/{len(codes)}', flush=True)
    tr = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    tr.to_csv(os.path.join(OUT, f'hkvcp_trades_{name}.csv'), index=False)
    if len(tr):
        print(name, 'n', len(tr), 'meanR', round(tr.r.mean(), 3),
              'win', round((tr.r > 0).mean(), 3),
              'pf', round(tr.r[tr.r > 0].sum() / -tr.r[tr.r < 0].sum(), 2), flush=True)
    else:
        print(name, 'no trades', flush=True)


if __name__ == '__main__':
    main()
