#!/usr/bin/env python3
"""Portfolio simulation for the US VCP trades (1% risk, max 5 positions)."""
import json
import os

import pandas as pd

import hkvcp_portfolio as hp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
hp.DATA = os.path.join(OUT, 'us_daily')


def main():
    tr = pd.read_csv(os.path.join(OUT, 'usvcp_trades.csv')).sort_values('entry_date')
    panel = hp.close_panel()
    eq, taken, skipped = hp.simulate(tr, panel, cost=0.0005)
    eq.to_csv(os.path.join(OUT, 'usvcp_equity.csv'))
    taken.to_csv(os.path.join(OUT, 'usvcp_taken.csv'), index=False)
    skipped.to_csv(os.path.join(OUT, 'usvcp_skipped.csv'), index=False)
    s = hp.stats(eq)
    s['n_signals'] = int(len(tr))
    s['n_taken'] = int(len(taken))
    s['n_skipped'] = int(len(skipped))
    print(json.dumps(s, indent=1))
    if len(skipped):
        print('skipped', skipped.why.value_counts().to_dict())
    json.dump(s, open(os.path.join(OUT, 'usvcp_portfolio.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
