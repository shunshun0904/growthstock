"""信用取引タブの表示用データ（表示専用。予測モデルの学習・推論には使わない）。

運用者の依頼（2026-12-17）「日次の信用取引に関するデータはもはや、ダッシュボードに表示させたほうがよいデータだと思ってます。
信用評価損益率の推移しかり」。選択（AskUserQuestion）: 候補ごとの評価損益率・日々の信用残・（新規買い・返済売りは、プレミアムを
続けると決めてから）／新しいタブ（ブレイク予測の右）／候補の値は公開サイトに出す／期間は 2026-09-25 からだけ（推定は出さない）／
図は評価損益率（買い方・売り方）・株数・金額・信用倍率。

J-Quants の信用取引残高（/markets/margin-interest）は 2026-09-25 申込分から日次になり、公表日（PubDate。翌営業日）と金額
（約定代金。建てたときの金額で、日々の値洗いはしない）が付いた。基準日ごとに、その日の終値（約定が無ければ直前の終値）で:

  買い方の評価損益率 = 終値 ÷ 買いの平均建値 − 1   （平均建値 = 買い残の金額 ÷ 買い残の株数）
  売り方の評価損益率 = 1 − 終値 ÷ 売りの平均建値
  信用倍率           = 買い残の株数 ÷ 売り残の株数（売り残が 0 株なら出さない）

株数・終値は株価の最新日の単位にそろえる（J-Quants の AdjFactor。株数は遡及して直さないため、分割の前の日は株数 ÷ G・
終値 × G。G = その日より後の AdjFactor の積）。損益率と信用倍率は単位によらない。金額は円のまま。

運用者の依頼（2026-12-17 の続き）「信用データのタブに日次の株価自体も載せて欲しいのと、そのタブのデータは直近2ヶ月のみで良いです」→
選択「ローソク足」「平均建値の線を重ねる」。日足（始値・高値・安値・終値。最新日の単位）を prices に足し、信用残の行も日足も、
株価の最新日の2か月前の同じ日より後だけを載せる（WINDOW_MONTHS）。

stdlib only（日次の scripts/jquants_data_fetcher.py から呼ぶ）。
"""
from __future__ import annotations

import bisect
import calendar
import math

from supply_demand import DAILY_MARGIN_START

SCHEMA_VERSION = 1
#: rows の並び（行ごとに配列で持つ。列名を行ごとに書かないぶん stocks.json が小さい）
COLUMNS = ("date", "publishedOn", "priceDate", "close", "longShares", "longValue", "shortShares", "shortValue",
           "longPnl", "shortPnl", "creditRatio")
#: prices の並び（日足。最新日の単位にそろえた値段）
PRICE_COLUMNS = ("date", "open", "high", "low", "close")
#: 載せる期間（株価の最新日の何か月前の同じ日より後か）
WINDOW_MONTHS = 2


def months_before(day, months):
    """'YYYY-MM-DD' の months か月前の同じ日（その月に無ければ月末）。"""
    y, m, d = (int(x) for x in str(day)[:10].split("-"))
    m -= months
    while m <= 0:
        m += 12
        y -= 1
    return f"{y:04d}-{m:02d}-{min(d, calendar.monthrange(y, m)[1]):02d}"


def _num(value):
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) else None


def _nonneg(value):
    n = _num(value)
    return n if n is not None and n >= 0 else None


def _positive(value):
    n = _num(value)
    return n if n is not None and n > 0 else None


def _round(value, digits):
    if value is None:
        return None
    return int(round(value)) if digits == 0 else round(value, digits)


def build_credit_view(quotes, margin_rows, start=DAILY_MARGIN_START, months=WINDOW_MONTHS):
    """
    quotes: 日足（Date・O・H・L・C・AdjFactor）、margin_rows: 信用残の応答の行（Date・PubDate・LongVol・ShrtVol・LongVal・ShrtVal）。
    start より前の行（週次。金額が無い）と、日足の最新日より後の行は使わない。同じ基準日の行が2つあれば公表日の新しい方。
    載せるのは、日足の最新日の months か月前の同じ日（windowAfter）より後の日だけ（信用残の行も日足も）。

    返す: status（ok / missing_price / missing_balance）・start・windowMonths・windowAfter・asOf（最後の基準日）・
    priceAsOf（最後の日足）・shareBasisDate（株数と値段の単位の日）・columns・rows（基準日の古い順）・priceColumns・prices
    （約定のあった日の日足。古い順）。損益率は割合（0.05 = +5%）。
    """
    bars = sorted((q for q in quotes or [] if q.get("Date")), key=lambda q: str(q["Date"])[:10])
    out = {"schemaVersion": SCHEMA_VERSION, "status": "missing_price", "start": start, "windowMonths": months,
           "windowAfter": None, "asOf": None, "priceAsOf": None, "shareBasisDate": None,
           "columns": list(COLUMNS), "rows": [], "priceColumns": list(PRICE_COLUMNS), "prices": []}
    dates = [str(q["Date"])[:10] for q in bars]
    closes = [(d, _positive(q.get("C"))) for d, q in zip(dates, bars)]
    closes = [(d, c) for d, c in closes if c is not None]
    if not closes:
        return out
    out["shareBasisDate"] = dates[-1]
    # suffix[i] = dates[i:] の AdjFactor の積。G(d) = d より後の日の積 = suffix[bisect_right(dates, d)]
    suffix = [1.0] * (len(bars) + 1)
    for i in range(len(bars) - 1, -1, -1):
        f = _positive(bars[i].get("AdjFactor"))
        suffix[i] = suffix[i + 1] * (f if f is not None else 1.0)

    def later_factor(day):
        return suffix[bisect.bisect_right(dates, day)]

    window_after = months_before(dates[-1], months)
    out["windowAfter"] = window_after
    prices = []
    for day, q in zip(dates, bars):
        c = _positive(q.get("C"))
        if day <= window_after or c is None:
            continue
        o = _positive(q.get("O")) or c
        h = max(_positive(q.get("H")) or c, o, c)
        lo = min(_positive(q.get("L")) or c, o, c)
        g = later_factor(day)
        prices.append([day, _round(o * g, 2), _round(h * g, 2), _round(lo * g, 2), _round(c * g, 2)])
    out["prices"] = prices
    out["priceAsOf"] = prices[-1][0] if prices else None

    close_dates = [d for d, _ in closes]
    by_date = {}
    for r in margin_rows or []:
        day = str(r.get("Date") or "")[:10]
        if not day or day < start or day <= window_after or day > dates[-1]:
            continue
        prev = by_date.get(day)
        if prev is None or str(r.get("PubDate") or "") >= str(prev.get("PubDate") or ""):
            by_date[day] = r
    if not by_date:
        out["status"] = "missing_balance"
        return out

    rows = []
    for day in sorted(by_date):
        r = by_date[day]
        g_day = later_factor(day)
        i = bisect.bisect_right(close_dates, day) - 1
        price_date, close = closes[i] if i >= 0 else (None, None)
        price = close * later_factor(price_date) if close is not None else None   # 最新日の単位の終値
        sides = {}
        for prefix in ("Long", "Shrt"):
            reported = _nonneg(r.get(prefix + "Vol"))
            amount = _nonneg(r.get(prefix + "Val"))
            shares = reported / g_day if reported is not None else None
            average = amount / shares if amount and shares else None
            sides[prefix] = (reported, shares, amount, average)
        lr, ls, lv, la = sides["Long"]
        sr, ss, sv, sa = sides["Shrt"]
        long_pnl = price / la - 1 if price is not None and la else None
        short_pnl = 1 - price / sa if price is not None and sa else None
        ratio = lr / sr if lr is not None and sr else None
        rows.append([
            day, str(r.get("PubDate") or "")[:10] or None, price_date if price_date != day else None,
            _round(price, 2), _round(ls, 0), _round(lv, 0), _round(ss, 0), _round(sv, 0),
            _round(long_pnl, 6), _round(short_pnl, 6), _round(ratio, 4),
        ])
    out["rows"] = rows
    out["asOf"] = rows[-1][0]
    out["status"] = "ok"
    return out
