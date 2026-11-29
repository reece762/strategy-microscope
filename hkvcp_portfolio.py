#!/usr/bin/env python3
"""Portfolio simulation for the mechanical VCP trades (HK).

Risk 1% of equity per trade, max 5 concurrent positions, 20% position cap,
0.2% cost per side. Marks to market daily with the stock closes.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'out', 'hk_daily')
OUT = os.path.join(HERE, 'out')


def close_panel():
    frames = {}
    for f in glob.glob(os.path.join(DATA, '*.csv')):
        code = os.path.basename(f)[:-4]
        d = pd.read_csv(f, usecols=['time_key', 'close'])
        d['time_key'] = pd.to_datetime(d['time_key'])
        frames[code] = d.drop_duplicates('time_key').set_index('time_key')['close']
    p = pd.DataFrame(frames).sort_index()
    return p.ffill()


def simulate(trades, panel, start='2016-01-01', end='2026-11-28',
             risk=0.01, max_pos=5, cap=0.20, cost=0.002, init=1_000_000):
    dates = panel.index[(panel.index >= start) & (panel.index <= end)]
    panel = panel.loc[dates]
    cash = init
    pos = {}
    taken, skipped = [], []
    curve = []
    by_entry = trades.set_index('entry_date')
    by_exit = trades.set_index('exit_date')
    for dt in dates:
        ds = str(dt.date())
        # exits first
        for code in list(pos):
            p = pos[code]
            if p['exit_date'] == ds:
                px = float(panel.at[dt, code]) if code in panel.columns and not pd.isna(panel.at[dt, code]) else p['exit']
                cash += p['shares'] * px * (1 - cost)
                taken.append(dict(code=code, entry_date=p['entry_date'], exit_date=ds,
                                  ret=px / p['entry'] - 1, pnl=p['shares'] * (px - p['entry'])))
                del pos[code]
        # entries
        if ds in by_entry.index:
            for _, t in by_entry.loc[[ds]].iterrows():
                code = t.code
                if code in pos or len(pos) >= max_pos:
                    skipped.append(dict(code=code, entry_date=ds, why='slots'))
                    continue
                px = float(t.entry)
                stop = float(t.stop)
                per_share_risk = px - stop
                if per_share_risk <= 0:
                    continue
                equity = cash + sum(p['shares'] * float(panel.at[dt, c]) for c, p in pos.items()
                                    if c in panel.columns and not pd.isna(panel.at[dt, c]))
                budget = min(risk * equity / per_share_risk, cap * equity / px,
                             cash / (px * (1 + cost)))
                shares = int(budget)
                if shares <= 0:
                    skipped.append(dict(code=code, entry_date=ds, why='cash'))
                    continue
                cash -= shares * px * (1 + cost)
                pos[code] = dict(shares=shares, entry=px, exit=t.exit,
                                 exit_date=t.exit_date, entry_date=ds, stop=stop)
        eq = cash + sum(p['shares'] * float(panel.at[dt, c]) for c, p in pos.items()
                        if c in panel.columns and not pd.isna(panel.at[dt, c]))
        curve.append((dt, eq, len(pos), cash))
    eq = pd.DataFrame(curve, columns=['date', 'equity', 'npos', 'cash']).set_index('date')
    return eq, pd.DataFrame(taken), pd.DataFrame(skipped)


def stats(eq):
    r = eq.equity.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.equity.iloc[-1] / eq.equity.iloc[0]) ** (1 / yrs) - 1
    dd = (eq.equity / eq.equity.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    return dict(total=float(eq.equity.iloc[-1] / eq.equity.iloc[0] - 1),
                cagr=float(cagr), maxdd=float(dd), sharpe=float(sharpe),
                years=float(yrs), avg_pos=float(eq.npos.mean()))


def main():
    tr = pd.read_csv(os.path.join(OUT, 'hkvcp_trades.csv'))
    tr = tr.sort_values('entry_date')
    panel = close_panel()
    eq, taken, skipped = simulate(tr, panel)
    eq.to_csv(os.path.join(OUT, 'hkvcp_equity.csv'))
    taken.to_csv(os.path.join(OUT, 'hkvcp_taken.csv'), index=False)
    skipped.to_csv(os.path.join(OUT, 'hkvcp_skipped.csv'), index=False)
    s = stats(eq)
    s['n_signals'] = int(len(tr)); s['n_taken'] = int(len(taken)); s['n_skipped'] = int(len(skipped))
    print(json.dumps(s, indent=1))
    print('skipped reasons', skipped.why.value_counts().to_dict() if len(skipped) else {})
    print(eq.tail(3).to_string())
    json.dump(s, open(os.path.join(OUT, 'hkvcp_portfolio.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
