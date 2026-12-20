#!/usr/bin/env python3
"""Generate chart/JSON inputs for the quality and QQQI strategy cards."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
SRC = os.path.join(HERE, '..', 'out')
BG = '#0d1117'

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors='#8b949e', labelsize=8)
    for s in ax.spines.values():
        s.set_color('#30363d')
    ax.grid(alpha=.18, color='#8b949e', lw=.5)


def quality():
    y = pd.read_csv(os.path.join(SRC, 'quality_backtest_yearly.csv'))
    y = y[y.date >= '2014-06-30'].copy()
    cols = {'ret_qual': '品質', 'ret_qval': '品質＋便宜（FCF 殖利率）',
            'ret_qcheap': '品質＋便宜（P/E）', 'ret_top20': '品質分數前 20 名',
            'ret_all': '全體等權', 'ret_spy': 'SPY'}
    stats = {}
    for c in cols:
        s = y[c].astype(float)
        growth = (1 + s).cumprod()
        cagr = growth.iloc[-1] ** (1 / len(s)) - 1
        dd = (growth / growth.cummax() - 1).min()
        stats[c] = dict(cagr=float(cagr), total=float(growth.iloc[-1] - 1),
                        maxdd=float(dd), win=int((s > 0).sum()), n=int(len(s)))
    ex = (y.ret_qual - y.ret_spy)
    stats['excess_qual_spy'] = float(ex.mean())
    stats['t_qual_spy'] = float(ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex))))
    stats['avg_n_qual'] = float(y.n_qual.mean())
    stats['min_n_qual'] = int(y.n_qual.min())
    stats['max_n_qual'] = int(y.n_qual.max())

    # cumulative curves
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=BG)
    style(ax)
    for c, label, color, lw in [
        ('ret_spy', 'SPY', '#8b949e', 1.6),
        ('ret_all', '全體等權', '#58a6ff', 1.2),
        ('ret_qual', '品質', '#f0883e', 2.2),
        ('ret_qval', '品質＋便宜（FCF）', '#3fb950', 1.3),
        ('ret_qcheap', '品質＋便宜（P/E）', '#d2a8ff', 1.3),
    ]:
        growth = (1 + y[c].astype(float)).cumprod()
        ax.plot(pd.to_datetime(y.date), growth, label=label, color=color, lw=lw)
    ax.set_yscale('log')
    ax.set_ylabel('淨值（倍，對數軸）', color='#8b949e', fontsize=8)
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=7, ncol=3)
    ax.set_title('品質＋合理價格：2014–2023 累積報酬（起始 = 1）', color='#c9d1d9', fontsize=10)
    fig.savefig(os.path.join(OUT, 'quality_curves.png'), facecolor=BG,
                bbox_inches='tight', pad_inches=0.15, dpi=150)
    plt.close(fig)

    # yearly bars quality vs SPY
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=BG)
    style(ax)
    x = np.arange(len(y))
    w = 0.38
    ax.bar(x - w / 2, y.ret_qual * 100, width=w, color='#f0883e', label='品質')
    ax.bar(x + w / 2, y.ret_spy * 100, width=w, color='#8b949e', label='SPY')
    ax.set_xticks(x)
    ax.set_xticklabels([d[2:4] for d in y.date], fontsize=7)
    ax.set_ylabel('年度報酬（%）', color='#8b949e', fontsize=8)
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=8)
    ax.set_title('品質組 vs SPY：逐年報酬（每年 6 月再平衡）', color='#c9d1d9', fontsize=10)
    fig.savefig(os.path.join(OUT, 'quality_yearly.png'), facecolor=BG,
                bbox_inches='tight', pad_inches=0.15, dpi=150)
    plt.close(fig)

    json.dump(stats, open(os.path.join(OUT, 'quality_card.json'), 'w'), indent=1)
    return stats


def qqqi():
    d = json.load(open(os.path.join(SRC, 'qqqi_backtest.json')))
    dates = pd.to_datetime(d['dates'])
    curves = d['curves']
    # equity curves
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=BG)
    style(ax)
    for label, color in [
        ('QQQI only, withdraw all', '#f85149'),
        ('QQQI only, no withdrawal below principal', '#f0883e'),
        ('QQQI/TQQQ/SGOV rotation + principal rule', '#58a6ff'),
        ('QQQI/TQQQ/SGOV rotation, no withdrawals', '#3fb950'),
    ]:
        ax.plot(dates, curves[label], label=label, color=color, lw=1.5)
    ax.set_yscale('log')
    ax.set_ylabel('帳戶價值（美元，對數軸）', color='#8b949e', fontsize=8)
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=7)
    ax.set_title('QQQI 提領與輪動策略：2000–2026 帳戶價值', color='#c9d1d9', fontsize=10)
    fig.savefig(os.path.join(OUT, 'qqqi_curves.png'), facecolor=BG,
                bbox_inches='tight', pad_inches=0.15, dpi=150)
    plt.close(fig)

    # end + withdrawn bars
    labels = list(d['results'].keys())
    ends = [d['results'][k]['end'] for k in labels]
    wds = [d['results'][k]['withdrawn'] for k in labels]
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=BG)
    style(ax)
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2, ends, width=w, color='#58a6ff', label='期末帳戶')
    ax.bar(x + w / 2, wds, width=w, color='#f0883e', label='累計領走')
    ax.set_xticks(x)
    ax.set_xticklabels(['全領', '低於本金不領', '輪動＋本金規則', '輪動不領'], fontsize=8)
    ax.set_ylabel('美元', color='#8b949e', fontsize=8)
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=8)
    ax.set_title('期末帳戶與累計提領（起始 $100,000）', color='#c9d1d9', fontsize=10)
    fig.savefig(os.path.join(OUT, 'qqqi_bars.png'), facecolor=BG,
                bbox_inches='tight', pad_inches=0.15, dpi=150)
    plt.close(fig)

    json.dump(d, open(os.path.join(OUT, 'qqqi_card.json'), 'w'), indent=1)
    return d


if __name__ == '__main__':
    quality()
    qqqi()
    print('wrote quality_card.json, qqqi_card.json and charts')
