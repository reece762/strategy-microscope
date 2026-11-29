#!/usr/bin/env python3
"""Which past hiking cycle does 2026 look like? Paths from the first hike."""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 155

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
BG, TX, TX2, GRID = '#0a0e14', '#c9d1d9', '#8b949e', '#21262d'
GOLD, BLUE, RED, GREEN = '#f0b429', '#58a6ff', '#f85149', '#3fb950'


def daily_spx():
    d = pd.read_csv(os.path.join(HERE, 'data', 'SP500.csv'))
    d = d.rename(columns={'observation_date': 'date'})
    d['date'] = pd.to_datetime(d['date'])
    d = d.dropna(subset=['SP500']).sort_values('date').set_index('date')
    return d['SP500']


def monthly_spx():
    rows = json.load(open(os.path.join(HERE, '..', '..', 'us_equity', 'spx_rows.json')))
    d = pd.DataFrame(rows, columns=['date', 'close'])
    d['date'] = pd.to_datetime(d['date'])
    return d.sort_values('date').set_index('date')['close']


def path_from(series, start, months=40):
    s = series[series.index >= pd.Timestamp(start)]
    s = s[s.index <= pd.Timestamp(start) + pd.DateOffset(months=months)]
    if len(s) == 0:
        return None
    # daily series: weekly sampling keeps the intra-month trough visible;
    # the monthly 1999 series is already one point per month.
    if len(s) > 60:
        s = s.resample('W-FRI').last()
    s = s.dropna()
    x = [(d - s.index[0]).days / 30.44 for d in s.index]
    return np.array(x, dtype=float), s.to_numpy() / s.iloc[0] * 100


def main():
    daily = daily_spx()
    monthly = monthly_spx()
    cases = [
        ('1999-06-30', '1999：AI／網路泡沫', GOLD, monthly, 40),
        ('2018-09-26', '2018：暫停後重啟', BLUE, daily, 15),
        ('2022-03-16', '2022：通脹失控', RED, daily, 24),
        ('2026-09-16', '2026：這次', GREEN, daily, 24),
    ]
    fig, ax = plt.subplots(figsize=(10.4, 5.6), facecolor=BG)
    for start, label, color, series, months in cases:
        p = path_from(series, start, months)
        if p is None or len(p[0]) < 2:
            continue
        x, y = p
        ax.plot(x, y, color=color, lw=2.1 if '2026' in label else 1.7,
                label=f'{label}（{y[-1]-100:+.0f}%）' if len(y) else label,
                marker='o' if '2026' in label else None, ms=4)
    ax.axhline(100, color=TX2, lw=0.9, ls='--')
    ax.set_xlim(-1, 41)
    ax.set_ylim(50, 125)
    ax.set_xticks(range(0, 43, 6))
    ax.tick_params(colors=TX2, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
    ax.set_facecolor(BG)
    ax.set_title('同樣從「第一次加息」起算，三條歷史路徑長得完全不一樣',
                 color=TX, fontsize=12, loc='left', pad=16)
    ax.text(0, 1.02, 'S&P 500，起點＝100；1999 用月資料，其餘用日資料；橫軸為加息後月數',
            transform=ax.transAxes, color=TX2, fontsize=9, va='bottom')
    ax.set_xlabel('第一次加息後的月數', color=TX2, fontsize=9)
    ax.set_ylabel('指數（起點 = 100）', color=TX2, fontsize=9)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TX, fontsize=9,
              framealpha=0.9, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fed_analog_paths.png'), facecolor=BG)
    plt.close(fig)
    print('saved out/fed_analog_paths.png')


if __name__ == '__main__':
    main()
