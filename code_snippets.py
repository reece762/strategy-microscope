"""Pull the exact source of the strategy functions that produced the results.

Rendered into the detail pages behind a 顯示代碼 toggle. Using inspect.getsource
means the panel can never drift from the code that actually ran — if a parameter
changes in run.py/btc.py/extra.py, the page changes with it.

Each entry gets a short header naming the file, the function and the cost /
look-ahead convention, because a bare function body invites the reader to assume
defaults that were overridden at the call site.
"""
import inspect
import os
import re
import sys

# 品質與 QQQI 的回測程式放在上一層 backtest_videos/，這裡只做 import 顯示。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import quality_backtest
import qqqi_backtest

import extra
import run
import btc
import hkvcp_test
import orb_test

# card id -> (module, function name, note)
MAP = {
    'wd-us':      (extra, 'weekday_only', '只做週一：整個回測期間只有週一持倉，其餘平倉。'),
    'skip-nas':   (run, 'skip_thursday', '跳過週四，其餘每天持有。美股成本每趟 1 bp。'),
    'skip-etf':   (run, 'skip_thursday', '同上，改用在 SPY／QQQ 日線上。'),
    'regime':     (run, 'regime_strategy', '均線×星期：用前一日收盤與 MA20 判斷多空，再依星期決定持倉。'),
    'btc-skip':   (btc, 'skip_day', '跳過週四，其餘每天持有。加密成本每趟 5 bp。'),
    'btc-regime': (btc, 'regime', '均線×星期，日曆為 7 天（含週末），加密成本每趟 5 bp。'),
    'calendar':   (extra, 'avoid_windows', '每年 12/10 起連續 5 個交易日平倉，其餘時間持有。'),
    'orb-opening-range': (orb_test, 'backtest', '美股 1 分鐘開盤區間突破：區間＝前 15 分鐘，收盤突破後下一根進場；停損／目標以 R 計算，成本 1 bp／邊。'),
    'hkvcp-law':  (hkvcp_test, 'find_vcp', '港股 VCP：趨勢、2–4 次收窄回調、量縮、突破 pivot；進場用突破日下一根開盤，停損放最後回調低點，目標 3R。'),
    'usvcp-law':  (hkvcp_test, 'find_vcp', '美股版用同一個 VCP 偵測器；資料為 145 檔美股成長股，成本 0.05%／邊。'),
    'n13-quality': (quality_backtest, 'main', '品質＋合理價格：213 檔大型股、2014–2023 每年 6/30 再平衡；等權、10 bp；10-K 最早申報日；未扣稅。'),
    'n13-qqqi':   (qqqi_backtest, 'main', 'QQQI 月月分紅：2000–2026；QQQI 2024 年前用 QQQ −0.68%/年代理；TQQQ 2010 年前 3 倍 QQQ；SGOV 2020 年前 0% 現金；月配 1.18%，未扣稅。'),
}

PRELUDE = '''# 執行環境：Python 3 + pandas / numpy
# 資料：日線收盤價，欄位 close
# 重點：第 i 根的持倉只用第 i-1 根收盤前的資訊決定，無前視（no look-ahead）
# 成本：美股每趟 1 bp（萬分之一），加密每趟 5 bp
'''


HERE = os.path.dirname(os.path.abspath(__file__))

PREFIX_FILES = {
    'n8-': 'batch2_tests.py',
    'n9-': 'batch3_tests.py',
    'n10-': 'en_screen_tests.py',
    'n11-': 'value_screen_tests.py',
    'rta-': 'rta.py',
}


def _read_script(rel, why):
    rels = [rel]
    if rel.startswith('laolu/'):
        rels.append(rel[len('laolu/'):])
    for base in (HERE, os.path.join(HERE, 'laolu'),
                 os.path.join(HERE, '..', '..', 'laolu'),
                 os.path.join(HERE, 'code')):
        for r in rels:
            p = os.path.join(base, r)
            if not os.path.exists(p):
                continue
            src = open(p, encoding='utf-8', errors='replace').read()
            cut = len(src) > 30000
            if cut:
                src = src[:30000] + '\n\n# … 檔案過長，以下省略；完整內容見 ' + rel
            title = f'{rel} · 完整腳本（{why}）'
            return title, PRELUDE + '\n' + src.rstrip() + '\n'
    return None


def _script_from_evidence(card):
    """Fallback: use the actual .py file named in the card's evidence string.

    Some older cards predate the function-level registry. Their evidence
    already names the script that produced the numbers (e.g. "程式見 rta.py");
    showing that full file is honest and keeps the panel from being empty.
    """
    ev = (card or {}).get('evidence') or ''
    for m in re.finditer(r'([A-Za-z0-9_./-]+\.py)', ev):
        rel = m.group(1).lstrip('./')
        got = _read_script(rel, '由 evidence 指定')
        if got:
            return got
    cid = (card or {}).get('id', '')
    for prefix, rel in PREFIX_FILES.items():
        if cid.startswith(prefix):
            got = _read_script(rel, '主題對應')
            if got:
                return got
    return None


def snippet(card):
    """Return (title, code) for a card, or None when the strategy has no code.

    `card` may be a card dict (preferred, enables the evidence fallback) or a
    bare id string (backward compatible).
    """
    if isinstance(card, dict):
        cid = card.get('id')
    else:
        cid, card = card, None
    item = MAP.get(cid)
    if item:
        mod, fn, note = item
        src = inspect.getsource(getattr(mod, fn))
        title = f'{mod.__name__}.py · {fn}()\n{note}'
        return title, PRELUDE + '\n' + src.rstrip() + '\n'
    return _script_from_evidence(card)


if __name__ == '__main__':
    for cid in MAP:
        got = snippet(cid)
        title, code = got
        print('=' * 70)
        print(cid, '|', title.splitlines()[0])
        print(code[:300])
        print(f'... ({len(code)} chars)')
