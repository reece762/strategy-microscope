#!/usr/bin/env python3
"""Charts for the Fed-hike event study."""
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
UP, DN, BLUE, GOLD = '#3fb950', '#f85149', '#58a6ff', '#f0b429'


def style(ax, title, sub=''):
    ax.set_facecolor(BG)
    ax.set_title(title, color=TX, fontsize=12, pad=16 if sub else 8, loc='left')
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=TX2, fontsize=9, va='bottom')
    ax.tick_params(colors=TX2, labelsize=9, length=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7, axis='y')
    ax.set_axisbelow(True)


def chart_forward():
    sm = pd.read_csv(os.path.join(OUT, 'fed_hikes_summary.csv'))
    bs = pd.read_csv(os.path.join(OUT, 'fed_hikes_baseline.csv'))
    s = sm[(sm.series == 'spx')].set_index('horizon')
    b = bs[(bs.series == 'spx')].set_index('horizon')
    hs = ['1d', '1w', '1m', '3m', '6m', '12m']
    labels = ['當天', '1 週', '1 個月', '3 個月', '6 個月', '12 個月']
    x = np.arange(len(hs)); w = 0.36
    a = [s.loc[h, 'mean'] * 100 for h in hs]
    c = [b.loc[h, 'mean'] * 100 for h in hs]
    fig, ax = plt.subplots(figsize=(9.6, 5.0), facecolor=BG)
    ax.bar(x - w/2, a, w, color=GOLD, alpha=0.9, label='加息日之後')
    ax.bar(x + w/2, c, w, color=BLUE, alpha=0.6, label='同期任意一天')
    for i, h in enumerate(hs):
        ax.text(x[i]-w/2, a[i] + (0.25 if a[i] >= 0 else -0.6),
                f'{a[i]:+.1f}%', ha='center', color=TX, fontsize=8.6)
        ax.text(x[i]+w/2, c[i] + (0.25 if c[i] >= 0 else -0.6),
                f'{c[i]:+.1f}%', ha='center', color=TX2, fontsize=8.2)
        wr = s.loc[h, 'win'] * 100
        ax.text(x[i], -2.55, f'勝率 {wr:.0f}%',
                ha='center', color=TX2, fontsize=7.8)
    ax.axhline(0, color=TX2, lw=0.9)
    style(ax, '加息日之後，美股平均報酬略低於平常，但不是崩盤',
          'S&P 500，2016-10 至 2026-10，20 次加息；長條為平均報酬')
    ax.set_xticks(x); ax.set_xticklabels(labels, color=TX, fontsize=10)
    ax.set_ylabel('平均報酬（%）', color=TX2, fontsize=9)
    ax.set_ylim(-3.4, 16)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TX, fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fed_hikes_forward.png'), facecolor=BG)
    plt.close(fig)


def chart_12m():
    ev = pd.read_csv(os.path.join(OUT, 'fed_hikes_events.csv'))
    sp = ev[(ev.series == 'spx') & ev['12m'].notna()].copy()
    sp = sp.sort_values('date').reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.2, 5.2), facecolor=BG)
    colors = [GOLD if '2022' in c else BLUE for c in sp.cycle]
    ax.bar(range(len(sp)), sp['12m'] * 100, color=colors, alpha=0.9, width=0.72)
    ax.axhline(0, color=TX2, lw=1.0)
    for i, r in sp.iterrows():
        v = r['12m'] * 100
        ax.text(i, v + (1.2 if v >= 0 else -2.6), f'{v:+.0f}%',
                ha='center', color=TX, fontsize=7.8)
    ax.set_xticks(range(len(sp)))
    ax.set_xticklabels([d[2:7] for d in sp.date], rotation=60, color=TX2, fontsize=7.6)
    style(ax, '同樣是加息，12 個月後可以差 40 個百分點',
          '每次加息後 12 個月的 S&P 500 報酬；藍＝2016–18 漸進緊縮，金＝2022–23 急速緊縮')
    ax.set_ylabel('12 個月報酬（%）', color=TX2, fontsize=9)
    ax.set_ylim(-18, 38)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fed_hikes_12m.png'), facecolor=BG)
    plt.close(fig)


if __name__ == '__main__':
    chart_forward()
    chart_12m()
    print('charts done')
