#!/usr/bin/env python3
"""Charts for the VCP card."""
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
UP, DN, BLUE, GOLD, RED = '#3fb950', '#f85149', '#58a6ff', '#f0b429', '#f85149'


def style(ax, title, sub=''):
    ax.set_facecolor(BG)
    ax.set_title(title, color=TX, fontsize=11.5, pad=16 if sub else 8, loc='left')
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=TX2, fontsize=9, va='bottom')
    ax.tick_params(colors=TX2, labelsize=9, length=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def chart_equity():
    eq = pd.read_csv(os.path.join(OUT, 'hkvcp_equity.csv'), parse_dates=['date']).set_index('date')
    h = pd.read_csv(os.path.join(OUT, 'hsi.csv'), parse_dates=['time_key']).set_index('time_key')['close']
    h = h[(h.index >= eq.index[0]) & (h.index <= eq.index[-1])]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9.8, 6.4), facecolor=BG,
                                  gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    ax.plot(eq.index, eq.equity / eq.equity.iloc[0], color=GOLD, lw=2.0, label='VCP 組合（1% 風險）')
    ax.plot(h.index, h / h.iloc[0], color=BLUE, lw=1.3, alpha=0.9, label='恒生指數')
    ax.axhline(1.0, color=TX2, lw=0.8, ls='--')
    style(ax, '機械化 VCP：11 年 +57%，同期恒指 +6.4%',
          '112 檔港股大型股；1% 風險／筆、最多 5 檔、0.2%／邊成本；已扣成本')
    ax.set_ylabel('淨值（起點 = 1）', color=TX2, fontsize=9)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TX, fontsize=9, framealpha=0.9)
    dd = eq.equity / eq.equity.cummax() - 1
    ax2.fill_between(eq.index, dd * 100, 0, color=DN, alpha=0.55)
    ax2.plot(eq.index, dd * 100, color=DN, lw=0.8)
    style(ax2, '', '')
    ax2.set_ylabel('回撤（%）', color=TX2, fontsize=9)
    ax2.set_ylim(-55, 3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'hkvcp_equity.png'), facecolor=BG)
    plt.close(fig)


def chart_yearly():
    tr = pd.read_csv(os.path.join(OUT, 'hkvcp_trades.csv'))
    tr['year'] = tr.entry_date.str[:4]
    g = tr.groupby('year').r.agg(['count', 'mean', lambda x: (x > 0).mean()])
    g.columns = ['n', 'meanR', 'win']
    fig, ax = plt.subplots(figsize=(9.4, 4.6), facecolor=BG)
    colors = [UP if v > 0 else DN for v in g.meanR]
    ax.bar(range(len(g)), g.meanR, color=colors, alpha=0.9, width=0.66)
    ax.axhline(0, color=TX2, lw=0.9)
    for i, (y, r) in enumerate(g.iterrows()):
        ax.text(i, r.meanR + (0.05 if r.meanR >= 0 else -0.12), f'{r.meanR:+.2f}',
                ha='center', color=TX, fontsize=8.5)
        ax.text(i, -0.95, f'n={int(r.n)}', ha='center', color=TX2, fontsize=7.5)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, color=TX, fontsize=9)
    style(ax, 'VCP 每年每筆平均 R：7 年正、4 年負',
          '每筆風險 1R；命中 3R 目標約 +2.95R，停損約 −1.05R（含成本）')
    ax.set_ylabel('每筆平均 R', color=TX2, fontsize=9)
    ax.set_ylim(-1.1, 1.7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'hkvcp_yearly.png'), facecolor=BG)
    plt.close(fig)


def chart_dist():
    tr = pd.read_csv(os.path.join(OUT, 'hkvcp_trades.csv'))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.4), facecolor=BG,
                                  gridspec_kw={'width_ratios': [1.3, 1]})
    bins = np.arange(-1.6, 3.6, 0.2)
    ax.hist(tr.r, bins=bins, color=GOLD, alpha=0.8, edgecolor=BG)
    ax.axvline(0, color=TX2, lw=0.9, ls='--')
    style(ax, '143 筆的 R 分布', '贏一次 3R、輸一次 1R，靠 40% 勝率取勝')
    ax.set_xlabel('每筆 R', color=TX2, fontsize=9)
    ax.set_ylabel('筆數', color=TX2, fontsize=9)
    g = tr.groupby('reason').r.agg(['count', 'mean']).sort_values('mean')
    ax2.barh(range(len(g)), g['mean'], color=[DN if v < 0 else UP for v in g['mean']], alpha=0.9)
    ax2.set_yticks(range(len(g))); ax2.set_yticklabels(g.index, color=TX, fontsize=8.5)
    for i, (k, r) in enumerate(g.iterrows()):
        ax2.text(r['mean'] + (0.08 if r['mean'] >= 0 else -0.08), i,
                 f"{r['mean']:+.2f} ({int(r['count'])})", va='center',
                 ha='left' if r['mean'] >= 0 else 'right', color=TX2, fontsize=7.6)
    ax2.axvline(0, color=TX2, lw=0.8)
    style(ax2, '出場方式', '')
    ax2.set_xlim(-1.6, 3.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'hkvcp_dist.png'), facecolor=BG)
    plt.close(fig)


def write_curves():
    """Homepage thumbnail: strategy equity vs HSI, rebased to 1."""
    eq = pd.read_csv(os.path.join(OUT, 'hkvcp_equity.csv'), parse_dates=['date']).set_index('date')
    h = pd.read_csv(os.path.join(OUT, 'hsi.csv'), parse_dates=['time_key']).set_index('time_key')['close']
    df = pd.concat([eq.equity.rename('strat'), h.rename('hsi')], axis=1).dropna()
    df = df[df.index >= '2016-01-01']
    d = [(x - pd.Timestamp('1970-01-01')).days for x in df.index]
    card = {
        'id': 'hkvcp-law',
        'label': 'VCP 組合 vs 恒生指數',
        'ppy': 252,
        'd': d,
        'series': [
            {'id': 'strat', 'ppy': 252,
             'v': (df.strat / df.strat.iloc[0]).round(4).tolist(),
             'color': '#f0b429', 'label': 'VCP 組合（1% 風險）'},
            {'id': 'hsi', 'ppy': 252,
             'v': (df.hsi / df.hsi.iloc[0]).round(4).tolist(),
             'color': '#58a6ff', 'label': '恒生指數'},
        ],
        'start': str(df.index[0].date()),
        'end': str(df.index[-1].date()),
    }
    with open(os.path.join(OUT, 'hkvcp_curves.json'), 'w') as f:
        json.dump({'hkvcp-law': card}, f, ensure_ascii=False)


if __name__ == '__main__':
    chart_equity()
    chart_yearly()
    chart_dist()
    write_curves()
    print('charts done')
