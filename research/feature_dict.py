#!/usr/bin/env python3
"""
特徴量の辞書ページを作る。大区分・中区分・列名・意味・欠損率を並べる。

説明は features.py の構成から組み立てる。決算系は
「軸 × 接尾辞」で機械的に決まるので、軸と接尾辞の意味だけを書けば
全列の説明が揃う。ここを1列ずつ手書きにすると、列を足したときに
説明だけ古くなる。

  python3 research/feature_dict.py
  -> research/feature_dict.html
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import os
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import features as F  # noqa: E402
import build_dataset as B  # noqa: E402
import technicals as TX  # noqa: E402

CSS = os.path.join(HERE, "viewer", "eda_style.css")
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
         'family=Shippori+Mincho:wght@600;700&family=Noto+Sans+JP:wght@400;500;700'
         '&family=JetBrains+Mono:wght@400;600&display=swap">')

e = html.escape

#: 大区分。中区分（features.GROUPS のキー）をここに束ねる。
MACRO: List[tuple] = [
    ("決算（水準）", ["fund_level", "fund_lag"],
     "決算のその時点の値と、1〜3期前の値。業種や事業モデルで水準が決まる部分が大きい"),
    ("決算（変化）", ["fund_growth", "fund_trend", "fund_streak", "turnaround",
                      "progress", "guidance", "progress_seasonal", "progress_seasonal_pct"],
     "前期との差分・加速・連続性。「良くなっているか」を測る。今回の主役"),
    ("バリュエーション・配当", ["valuation", "dividend", "cashflow", "efficiency", "financial_inputs"],
     "株価と決算の比。割高・割安と、利益の質"),
    ("株価・ブレイク", ["price", "breakout", "breakout_shape", "drawdown", "recent_change"],
     "高値からの位置と、その日の抜け方・抜けた土台の形・下げの深さ・直近の増減"),
    ("テクニカル指標", ["tech_indicators"],
     "トレンド系・オシレーター・ボラティリティ・出来高系・ローソク足の一般的な指標111列（実験105）。"
     "日足の t の引けまでの値だけから数える"),
    ("需給・流動性・市場", ["volume", "liquidity", "supply", "margin_weekly", "market", "sector"],
     "出来高・売買代金・信用（信用倍率と、週次の信用残の8列）・相場環境・業種"),
    ("業種指数", ["sector_index"],
     "その銘柄の業種の指数と、そこからの相対。市場環境と違い日付内で銘柄ごとに変わる"),
    ("母集団のフラグ", ["scale"],
     "規模の帯と、決算がそろっているか。母集団の制約を外したぶん、"
     "どちらの群の行なのかを明示する"),
    ("予想（会社/市場の見通し）", ["fwd"],
     "/equities/valuation の FwdEPS・FwdPER・FwdROE と、実績との差。"
     "実績ではなく『これから』を指す唯一の塊"),
    ("株主構成", ["holders_lvs", "holders_major", "holders_cross"],
     "大量保有報告の提出と保有比率の増減、大株主10名の集中度と主体、"
     "政策保有の残高と売却。誰が持っていて、いま買い増しているか"),
    ("市場全体の需給", ["flow", "margin_alert", "flow_mkt"],
     "空売り比率、投資部門別（外国人・投信・個人・自己）の売買差引、信用規制。"
     "地合い11列は指数のリターンだけなので、主体別の需給は別の軸"),
    ("空売りの持ち高", ["short_pos"],
     "空売り残高報告（発行済みの0.5%以上の空売り）。報告者ごとの最新の持ち高の合計・"
     "人数・増減と、最後の報告からの日数。信用残（credit_ratio）より直接的な売り方の建玉"),
    ("予想の修正イベント", ["revision"],
     "業績予想・配当予想の修正がいつ何回あったか、上方か下方か。"
     "guidance_revision が修正の『幅』なのに対し、こちらは『発生』"),
    ("次の決算まで", ["earn_ahead"],
     "公表済みの予定から、次の決算発表まで何日か。開示のタイミングの裏返し"),
    ("開示のタイミング", ["timing"],
     "直近の決算開示から何日経ったか。四半期の周期のどこでブレイクしたか"),
    ("ボラの分解", ["vol_factors"],
     "vol_20d（値動きの荒さ）を『どんな種類の荒さか』に分けた比。自分の平常・市場・業種との比、"
     "上方÷下方、直前5日÷20日、寄り付きギャップ÷日中レンジ。水準は vol_20d が持つ（実験51）"),
    ("本の第2・3章の抜け", ["fund_book"],
     "取得済みの J-Quants から作れるのに特徴量にしていなかったもの（現金・投資CF・財務CF・CFの増減・持続可能成長率・株主資本回転率・増配・BPS と株数の変化・会計基準）"),
    ("有価証券報告書（EDINET の年次）", ["edinet_core_mcap"],
     "EDINET DB の有価証券報告書の年次の値から作る47列（売上高・営業利益・純利益・EPS の伸びと軌道40列、時価総額との"
     "組み合わせ7列）。年次の値は提出日の125日後から使う（本番の取り込みの遅れに合わせる。2026-12-19 の週次から。§124）"),
    ("上場からの年数", ["listing"],
     "一般市場に上場（TOKYO PRO MARKET から移行）してからの年数。J-Quants では "
     "2016-10 より前が見えないので5年で打ち止めにした"),
]

#: 決算の軸。名前だけでは何の比率か分からないので明示する。
AXIS_JA = {
    "eps_growth": "EPS成長率（前年同期比・%）",
    "sales_growth": "売上成長率（前年同期比・%）",
    "eps_growth_sym": "EPS成長率（対称版）",
    "sales_growth_sym": "売上成長率（対称版）",
    "ROE": "自己資本利益率（%）",
    "ROA": "総資産利益率（%）",
    "op_margin": "営業利益率（%）",
    "equity_ratio": "自己資本比率（%）",
}
AXIS_NOTE = {
    "eps_growth_sym": "前年が0以下だと通常の成長率は定義できず欠測になる。"
                      "赤字企業が丸ごと落ちるのを避けるための定義",
    "sales_growth_sym": "同上",
}

#: 接尾辞。決算の軸すべてに同じ意味で付く。
SUFFIX_JA = {
    "q0": "直近決算の値",
    "q1": "1期前の値",
    "q2": "2期前の値",
    "q3": "3期前の値",
    "chg1": "前期 → 今期 の差分",
    "chg2": "2期前 → 前期 の差分",
    "chg3": "3期前 → 2期前 の差分",
    "chg": "2期分の変化（今期 − 2期前）",
    "chg_3q": "3期分の変化（今期 − 3期前）",
    "accel": "変化の加速（chg1 − chg2）。伸びが加速しているか",
    "up_streak": "直近から何期連続で増えているか（0〜3）",
    "pos_ratio": "有効な4期のうち、値がプラスだった割合（0〜1）",
}

#: 決算以外の列。個別に書く。
COL_JA = {
    "r_high": "78週高値に対する終値の位置（%）。母集団が高値更新日なので全件ほぼ100",
    "r_high_3m": "3ヶ月前の同じ指標。どこから上がってきたか",
    "r_high_6m": "6ヶ月前の同じ指標",
    "base_length": "前回78週高値を更新した日（連続した更新の2日目以降も含む）から何営業日空いたか。上限は無い"
                   "（長く下げた後に戻って、それまでの78週の高値を超えた日は、前回の更新が何年も前になる）。"
                   "前回の更新がデータの中に無ければ欠測。長い保ち合いからの初回ほど強い、という仮説",
    "break_margin": "それまでの78週高値をどれだけ上回ったか（%）",
    "broken_high_age": "今回抜いた「それまでの78週高値」を付けた日から何営業日か（1〜368。同じ高値が複数なら一番新しい日）。"
                       "前回の更新から368営業日以内なら base_length とほぼ同じ。それより前なら、この78週の中で"
                       "戻りの天井を付けた日からの日数",
    "prev_nh_ratio": "1つ前に78週高値を更新した日（base_length の起点）の高値に対する今回の高値（%）。100未満なら、"
                     "昔の更新の高値にまだ届かないところで78週高値を更新した（長く下げた後の戻り）。"
                     "前回の更新がデータの中に無ければ欠測",
    "base_depth": "底の深さ（%）。1つ前に78週高値を更新した日の高値から、その翌日〜前日の安値の最小まで何%下げたか。"
                  "前回の更新がデータの中に無ければ欠測",
    "pullback_depth": "押しの深さ（%）。今回抜いた78週高値を付けた日の高値から、その翌日〜前日の安値の最小まで何%下げたか。"
                      "抜いた高値が前日なら 0",
    "max_dd_120": "直近120営業日の終値の最大ドローダウン（%）。その日までの終値の最大から何%下げたかの、120日の中での最大",
    "ret_1d": "前日比（%）。前の営業日の終値から当日の終値までの騰落率。前の日に値が無ければ欠測",
    "ret_2d": "前々日比（%）。2営業日前の終値から当日の終値までの騰落率",
    "gap_open": "寄り付きのギャップ（%）。前の営業日の終値から当日の始値までの騰落率。材料で飛んだ抜けか、場中に上がった抜けか",
    "ret_5d": "直近5営業日の騰落率（%）。5営業日前の終値から当日の終値まで",
    "vol_chg_1d": "出来高の前日比（%）。当日の出来高 ÷ 前の営業日の出来高。前の日の出来高が 0 なら欠測",
    "close_position": "その日の値幅の中で終値がどこにあるか（0=安値引け, 100=高値引け）",
    "ret_20d": "直近20営業日の上昇率（%）。すでに走った後か、静かなところからの初動か",
    "vol_20d": "直近20営業日の日次リターン標準偏差（%）。値動きの荒さ",
    "vol_rel_long": "vol_20d ÷ 直近120営業日のボラ。いま異常に荒いのか、もともと荒い銘柄なのか",
    "vol_rel_mkt": "vol_20d ÷ TOPIX の20日ボラ。相場全体が荒いのか、この銘柄だけが荒いのか",
    "vol_rel_sector": "vol_20d ÷ その銘柄の業種指数の20日ボラ",
    "vol_updown": "上昇日の半分散の平方根 ÷ 下落日の同じもの（20日）。上に跳ねて荒いのか、投げられて荒いのか",
    "vol_rel_short": "直近5日のボラ ÷ vol_20d。ブレイク直前に膨らんだのか、落ち着いてきたのか",
    "vol_gap_ratio": "寄り付きギャップ（始値÷前日終値−1）の σ ÷ 日中レンジ（log 高値÷安値）の σ（20日）。材料で飛んだのか、日中の売買で動いたのか",
    "cash_mcap": "直近に開示された現金同等物 ÷ 時価総額（%）。CashEq は2Q・通期にしか無いので直近3開示まで前に埋める",
    "cfi_mcap": "投資CF（開示時点の累計）÷ 時価総額（%）。負なら投資している",
    "cff_mcap": "財務CF（開示時点の累計）÷ 時価総額（%）。正なら調達、負なら返済・還元",
    "cfo_yoy_sym": "営業CF累計の前年同期比（対称、−100〜100）",
    "fcf_yoy_sym": "フリーCF累計の前年同期比（対称）",
    "sustainable_growth": "サスティナブル成長率 = ROE × (1 − 配当性向)（%）",
    "equity_turnover": "株主資本回転率 = 売上TTM ÷ 自己資本",
    "div_growth_sym": "1株配当（会社予想を優先）の前年同期比（対称）",
    "div_up": "増配（前年同期より1株配当が多い）なら1",
    "bps_yoy": "BPS の前年同期比（%）",
    "shares_yoy": "自己株控除後の株数の前年同期比（%）。増資なら正、自社株買い・消却なら負",
    "acct_ifrs": "会計基準が IFRS / US / 外国なら1、日本基準なら0（DocType から）",
    "cash_chg1_sym": "現金同等物の、直近の開示と1回前の開示の変化（対称、−100〜100）",
    "cash_chg2_sym": "現金同等物の、1回前と2回前の開示の変化（対称）",
    "cfo_yoy_sym_p1": "営業CF累計の、1年前の前年同期比（2年前 → 1年前、対称）",
    "fcf_yoy_sym_p1": "フリーCF累計の、1年前の前年同期比（対称）",
    "cfi_yoy_sym": "投資CF累計の前年同期比（対称）",
    "cfi_yoy_sym_p1": "投資CF累計の、1年前の前年同期比（対称）",
    "cff_yoy_sym": "財務CF累計の前年同期比（対称）",
    "cff_yoy_sym_p1": "財務CF累計の、1年前の前年同期比（対称）",
    "sustainable_growth_chg1": "サスティナブル成長率の、前回開示からの変化（pt）",
    "sustainable_growth_chg2": "サスティナブル成長率の、2回前 → 前回の変化（pt）",
    "equity_turnover_chg1": "株主資本回転率の、前回開示からの変化",
    "equity_turnover_chg2": "株主資本回転率の、2回前 → 前回の変化",
    "div_growth_sym_p1": "1株配当の、1年前の前年同期比（対称）",
    "bps_yoy_p1": "BPS の、1年前の前年同期比（%）",
    "shares_yoy_p1": "株数の、1年前の前年同期比（%）",
    "volume_trend": "その日の出来高 ÷ 直前20日平均（%）",
    "log_trading_value": "20日平均売買代金の対数。流動性",
    "log_market_cap": "時価総額の対数。規模",
    "credit_ratio": "信用買残 ÷ 信用売残。需給の重さ",
    "days_since_disc": "直近の決算開示（実績値のあるもの）から何日経ったか（暦日、上限400）。開示直後と次の開示の直前が良く、その間が悪い",
    "days_since_fy": "直近の通期決算の開示から何日経ったか（暦日、上限800）",

    # --- 会社/市場の見通し（/equities/valuation）------------------------ #
    "jq_fwdeps": "API が出す予想EPS（円）。会社予想にもとづく1株利益",
    "jq_fwdper": "API が出す予想PER（倍）。実績PER より先を見ている",
    "jq_fwdroe": "予想ROE（%）",
    "jq_fwd_earnings_yield": "予想EPS ÷ 株価（%）。予想PER の逆数にあたり、PER が発散しても安定する",
    "jq_roe_gap": "予想ROE − 実績ROE（pt）。会社が改善を見込んでいるか",
    "jq_per_gap": "実績PER ÷ 予想PER（倍。**差ではなく比**）。1より大きいほど、これからの増益が織り込まれている",

    # --- 株主構成: 大量保有報告書（EDINET）------------------------------ #
    "lvs_days": "直近の大量保有報告書の提出から何日経ったか",
    "lvs_ratio": "直近の報告書が示す保有割合（%）",
    "lvs_ratio_chg": "前回の報告書からの保有割合の変化（pt）。買い増しか売り抜けか",
    "lvs_n_20": "直近20**暦日**の提出件数。短期に集まると動きがある",
    "lvs_n_60": "直近60**暦日**の提出件数",
    "lvs_n_250": "直近250**暦日**（約8ヶ月）の提出件数",

    # --- 株主構成: 大株主（EDINET、年1回）------------------------------ #
    "mjr_days": "直近の大株主情報の提出から何日経ったか",
    "mjr_top1": "筆頭株主の保有割合（%）",
    "mjr_top10": "上位10名の保有割合の合計（%）。浮動株の少なさの代理",
    "mjr_n": "保有割合が取れた大株主の人数（最大10）",
    "mjr_conc": "筆頭株主の割合 ÷ 上位10名の合計。1位が突出しているか横並びか",
    "mjr_trust": "大株主のうち信託銀行・カストディ名義の保有割合の合計（%）。機関投資家の粗い代理",
    "mjr_indiv": "大株主のうち法人名に見えない先の保有割合の合計（%）。個人・創業家の粗い代理",

    # --- 株主構成: 政策保有株（EDINET、年1回）-------------------------- #
    "xh_days": "直近の政策保有株の開示から何日経ったか",
    "xh_iss": "政策保有している上場株の銘柄数（ListedIss）",
    "xh_bookval": "政策保有する上場株の貸借対照表計上額（円。ListedBookVal）",
    "xh_dec_amt": "当期に売却して減らした額（円。ListedDecSaleAmt）。持ち合い解消",
    "xh_inc_cost": "当期に取得して増やした額（円。ListedIncAcqCost）",
    "xh_net": "増やした額 − 減らした額（円）。負なら解消が進んでいる",
    "xh_bookval_mc": "政策保有の計上額 ÷ 時価総額（%）。規模で割って比べられる形",
    "xh_net_mc": "政策保有の増減 ÷ 時価総額（%）",

    # --- 信用取引の規制・残高警報（/markets/margin-alert）--------------- #
    "alert_days": "直近の規制・警報の公表から何日経ったか",
    "alert_longoutratio": "公表時点の信用買残の比率（API の LongOutRatio）",
    "alert_shrtoutratio": "公表時点の信用売残の比率（API の ShrtOutRatio）",
    "alert_slratio": "売残 ÷ 買残（API の SLRatio）。踏み上げの余地",

    # --- 次の決算まで（/fins/earnings-date）---------------------------- #
    "days_to_earn": "次の決算発表予定日まで何日か（0〜120で頭打ち）。**その日までに公表済みの予定だけ**を使う",

    # --- 市場全体の需給（/markets/short-ratio, /equities/investor-types）- #
    "short_ratio": "S33=9999（**「その他」業種**）の空売り比率（%）。市場全体ではない（2026-09-24 に判明。取り込みが1日34行を1行に潰しており、残った行を市場全体と取り違えていた）。同じ日はどの銘柄でも同じ値",
    "short_ratio_20": "同じものの20営業日移動平均からの乖離（pt）",
    "short_ratio_mkt": "**市場全体**の空売り比率（%）。33業種とその他の全行の合計から作る。"
                       "業種が揃っていない日は使わない。同じ日はどの銘柄でも同じ値",
    "short_ratio_mkt_20": "同じものの20営業日移動平均からの乖離（pt）",
    "ss_ratio": "空売り残高報告で、報告者ごとの最新の持ち高（0.5%以上）の合計（発行済みに対する%）。"
                "報告は公表日の翌営業日から使い、365日より古い報告と0.5%を下回った報告は数えない",
    "ss_n": "その持ち高を持つ報告者の数",
    "ss_chg_20": "ss_ratio の28暦日（約20営業日）前との差（pt）",
    "ss_days": "どの報告者でも、最後の報告が使えるようになってからの暦日数（上限730。報告が無ければ欠測）",
    "inv_foreign": "**市場全体**の投資部門別で、外国人の差引（買い−売り）が5主体の売買代金合計に占める比（%）。同じ週はどの銘柄でも同じ値",
    "inv_foreign_4w": "同じものの4週合計",
    "inv_trust": "同じ形で、投資信託の差引の比（%）",
    "inv_trust_4w": "同じものの4週合計",
    "inv_indiv": "同じ形で、個人の差引の比（%）",
    "inv_indiv_4w": "同じものの4週合計",
    "inv_prop": "同じ形で、証券会社の自己売買の差引の比（%）",
    "inv_prop_4w": "同じものの4週合計",
    "inv_busco": "同じ形で、事業法人の差引の比（%）。自社株買いを含む",
    "inv_busco_4w": "同じものの4週合計",

    # --- 予想の修正イベント（fins の DocType から作る）------------------ #
    "days_since_rev": "直近の業績予想の修正から何日経ったか",
    "rev_pct": "直近の修正の幅（%）。同じ事業年度の**営業利益予想（FOP）**を直前の開示と比べる。上方修正なら正",
    "rev_up": "直近の修正が上方なら1、下方なら0",
    "rev_n_60": "直近60**暦日**の業績予想の修正回数",
    "rev_n_250": "直近250**暦日**（約8ヶ月）の修正回数。修正が多い会社ほど見通しが動く",
    "rev_up_n_250": "直近250**暦日**（約8ヶ月）の上方修正の回数",
    "rev_dn_n_250": "直近250**暦日**（約8ヶ月）の下方修正の回数",
    "days_since_divrev": "直近の配当予想の修正から何日経ったか",
    "sector_ret_20": "その銘柄の業種指数の直近20営業日リターン（%）。業種の地合い",
    "sector_ret_120": "その銘柄の業種指数の直近120営業日リターン（%）",
    "rel_sector_20": "銘柄の20日リターン − 業種の20日リターン（pt）。業種内での相対的な強さ",
    "sector_vs_topix_20": "業種の20日リターン − TOPIX の20日リターン（pt）。その業種が市場に対して強いか",
    "cap_band": "時価総額の帯（0:〜100億 / 1:100〜300億 / 2:300〜1000億 / 3:1000〜3000億 / 4:3000億〜）",
    "fund_complete": "決算の変化（full4_sym の10列）がすべて作れる行か（0/1）",
    "topix_ret_20": "TOPIX の直近20営業日リターン（%）。相場環境",
    "topix_ret_120": "TOPIX の直近120営業日リターン（%）",
    "topix_vol_20": "TOPIX 日次リターンの直近20営業日標準偏差（%）。局面の荒さ",
    "topix_ma200_gap": "TOPIX が200日移動平均からどれだけ離れているか（%）。長期の傾き",
    "nk225_ret_20": "日経225の直近20営業日リターン（%）。ETF 13210 の調整後終値から算出",
    "nk225_ret_120": "日経225の直近120営業日リターン（%）",
    "gold_ret_20": "金価格の直近20営業日リターン（%）。ETF 15400（純金上場信託）から算出",
    "gold_ret_120": "金価格の直近120営業日リターン（%）",
    "growth250_ret_20": "東証グロース250の直近20営業日リターン（%）。ETF 25160 から算出",
    "growth250_ret_120": "東証グロース250の直近120営業日リターン（%）",
    "risk_off_20": "金 − TOPIX の20日リターン差（pt）。リスクオフの度合い",
    "progress_vs_base": "通期予想に対する累計営業利益の進捗率 − 期間経過率。予想の上振れ度",
    "progress_ratio": "進捗率 ÷ 前年同期の進捗（Q×12.5% 未満なら Q×12.5%、前年が無ければ Q×25%）。"
                      "1.0 が例年どおりのペース。画面の「進捗期待」と同じ比率",
    "progress_pct": "progress_ratio の、同じ四半期・同じ物差しの過去の開示（その日より前）の中での"
                    "順位（0〜100）。四半期ごとの幅の違いをそろえる",
    "listing_years": "一般市場に上場（TOKYO PRO MARKET から移行）してからの年数。5年で打ち止め。"
                     "2016-10 より前から上場している銘柄は 2021-10 までは欠測・その後は 5",
    "per": "株価収益率（株価 ÷ 1株利益TTM）",
    "pbr": "株価純資産倍率（株価 ÷ BPS）",
    "psr": "株価売上高倍率（時価総額 ÷ 売上TTM）",
    "peg": "PER ÷ EPS成長率。成長を織り込んだ割高度",
    "earnings_yield": "PER の逆数（%）。1÷PER なので PER が発散しても安定する",
    "book_yield": "PBR の逆数",
    "sales_yield": "PSR の逆数（%）",
    "div_yield": "配当利回り（%）",
    "has_dividend": "配当を出しているか（0/1）",
    "payout_ratio": "配当性向（%）",
    "cfo_yield": "営業CF ÷ 時価総額（%）",
    "fcf_yield": "フリーCF ÷ 時価総額（%）",
    "cfo_to_op": "営業CF ÷ 営業利益（%）。利益が現金を伴っているか",
    "accruals": "（利益 − 営業CF）÷ 総資産。会計上の利益と現金のずれ",
    "net_margin": "純利益率（%）",
    "ordinary_margin": "経常利益率（%）",
    "asset_turnover": "総資産回転率（売上 ÷ 総資産）",
    "guidance_op_growth": "会社予想営業利益の前年比（%）",
    "guidance_revision": "会社予想営業利益の、前回予想からの修正率（%）",
    "s33_code": "東証33業種コード（時点別）",
    "s17_code": "東証17業種コード（時点別）",
    "mkt_code": "市場区分コード（時点別）。2022年4月の再編を跨ぐので時点別が必須",
    "scalecat_code": "規模区分（TOPIX Core30 など）を符号化したもの",
    "eps_growth_turn": "EPS が赤字から黒字に転じたか（0/1）",
    "sales_growth_turn": "売上成長率がマイナスからプラスに転じたか（0/1）",
}


#: 画面に出す短い日本語名（運用者の依頼 2026-10-13「特徴量の重要度ランキングですが、実際のインプットに使用している
#: 名前ではなく、日本語に変換してほしいです」）。決算の軸 × 接尾辞の列は AXIS_NAME と SUFFIX_NAME から組み立てる
#: （name_ja）。それ以外の列は1列ずつ書く。定義の詳しい説明は describe（COL_JA・AXIS_JA × SUFFIX_JA）
AXIS_NAME = {
    "eps_growth": "EPS成長率",
    "sales_growth": "売上成長率",
    "eps_growth_sym": "EPS成長率・対称版",
    "sales_growth_sym": "売上成長率・対称版",
    "ROE": "ROE",
    "ROA": "ROA",
    "op_margin": "営業利益率",
    "equity_ratio": "自己資本比率",
}
SUFFIX_NAME = {
    "q0": "{axis}（直近）",
    "q1": "{axis}（1期前）",
    "q2": "{axis}（2期前）",
    "q3": "{axis}（3期前）",
    "chg1": "{axis}の変化（前期→今期）",
    "chg2": "{axis}の変化（2期前→前期）",
    "chg3": "{axis}の変化（3期前→2期前）",
    "chg": "{axis}の変化（2期前→今期）",
    "chg_3q": "{axis}の変化（3期前→今期）",
    "accel": "{axis}の変化の加速",
    "up_streak": "{axis}の連続増加期数",
    "pos_ratio": "{axis}がプラスの期の割合",
}
NAME_JA = {
    # 株価・高値更新
    "r_high": "78週高値に対する終値の位置",
    "r_high_3m": "78週高値に対する位置（3か月前）",
    "r_high_6m": "78週高値に対する位置（6か月前）",
    "base_length": "前回の高値更新からの営業日数",
    "break_margin": "78週高値の上抜け幅",
    "broken_high_age": "抜いた78週高値の古さ（営業日）",
    "prev_nh_ratio": "前回の更新日の高値に対する今回の高値（%）",
    "base_depth": "底の深さ（前回の更新日の高値から・%）",
    "pullback_depth": "押しの深さ（抜いた高値から・%）",
    "max_dd_120": "120日の最大ドローダウン（%）",
    "ret_1d": "前日比（%）",
    "ret_2d": "前々日比（%）",
    "gap_open": "寄り付きのギャップ（%）",
    "ret_5d": "5日騰落率（%）",
    "vol_chg_1d": "出来高の前日比（%）",
    "close_position": "日中の値幅での終値の位置",
    "ret_20d": "20日上昇率",
    "vol_20d": "20日ボラティリティ",
    "volume_trend": "出来高の20日平均比",
    "log_trading_value": "売買代金（20日平均・対数）",
    "log_market_cap": "時価総額（対数）",
    "credit_ratio": "信用倍率（買残÷売残）",
    "cap_band": "時価総額の帯",
    # 決算・バリュエーション
    "progress_pct": "決算進捗率の過去比順位",
    "per": "PER",
    "pbr": "PBR",
    "earnings_yield": "益利回り（PERの逆数）",
    "book_yield": "PBRの逆数",
    "psr": "PSR（株価売上高倍率）",
    "sales_yield": "PSRの逆数",
    "peg": "PEGレシオ",
    "div_yield": "配当利回り",
    "payout_ratio": "配当性向",
    "has_dividend": "配当の有無",
    "cfo_yield": "営業CF利回り",
    "fcf_yield": "フリーCF利回り",
    "cfo_to_op": "営業CF÷営業利益",
    "accruals": "アクルーアル（利益−営業CF）",
    "net_margin": "純利益率",
    "ordinary_margin": "経常利益率",
    "asset_turnover": "総資産回転率",
    "guidance_op_growth": "会社予想営業利益の前年比",
    "guidance_revision": "会社予想営業利益の修正率",
    "eps_growth_turn": "EPSの黒字転換",
    "sales_growth_turn": "売上成長率のプラス転換",
    "fund_complete": "決算の変化がそろっているか",
    "jq_fwdeps": "予想EPS",
    "jq_fwdper": "予想PER",
    "jq_fwdroe": "予想ROE",
    "jq_fwd_earnings_yield": "予想益利回り",
    "jq_roe_gap": "予想ROE−実績ROE",
    "jq_per_gap": "実績PER÷予想PER",
    "cash_mcap": "現金同等物÷時価総額",
    "cash_chg1_sym": "現金同等物の変化（前回→今回）",
    "cash_chg2_sym": "現金同等物の変化（2回前→前回）",
    "cfi_mcap": "投資CF÷時価総額",
    "cff_mcap": "財務CF÷時価総額",
    "cfo_yoy_sym": "営業CFの前年同期比",
    "cfo_yoy_sym_p1": "営業CFの前年同期比（1年前）",
    "fcf_yoy_sym": "フリーCFの前年同期比",
    "fcf_yoy_sym_p1": "フリーCFの前年同期比（1年前）",
    "cfi_yoy_sym": "投資CFの前年同期比",
    "cfi_yoy_sym_p1": "投資CFの前年同期比（1年前）",
    "cff_yoy_sym": "財務CFの前年同期比",
    "cff_yoy_sym_p1": "財務CFの前年同期比（1年前）",
    "sustainable_growth": "サスティナブル成長率",
    "sustainable_growth_chg1": "サスティナブル成長率の変化（前回→今回）",
    "sustainable_growth_chg2": "サスティナブル成長率の変化（2回前→前回）",
    "equity_turnover": "株主資本回転率",
    "equity_turnover_chg1": "株主資本回転率の変化（前回→今回）",
    "equity_turnover_chg2": "株主資本回転率の変化（2回前→前回）",
    "div_growth_sym": "1株配当の前年同期比",
    "div_growth_sym_p1": "1株配当の前年同期比（1年前）",
    "div_up": "増配",
    "bps_yoy": "BPSの前年同期比",
    "bps_yoy_p1": "BPSの前年同期比（1年前）",
    "shares_yoy": "株数の前年同期比",
    "shares_yoy_p1": "株数の前年同期比（1年前）",
    "acct_ifrs": "会計基準（IFRS等なら1）",
    # 業種・市場区分
    "s33_code": "東証33業種",
    "s17_code": "東証17業種",
    "scalecat_code": "規模区分（TOPIX Core30 など）",
    "mkt_code": "市場区分",
    "listing_years": "一般市場への上場からの年数",
    # 地合い・業種の動き
    "sector_ret_20": "業種指数の20日リターン",
    "sector_ret_120": "業種指数の120日リターン",
    "rel_sector_20": "業種に対する20日の超過リターン",
    "sector_vs_topix_20": "業種のTOPIXに対する20日の超過",
    "topix_ret_20": "TOPIXの20日リターン",
    "topix_ret_120": "TOPIXの120日リターン",
    "topix_vol_20": "TOPIXの20日ボラティリティ",
    "topix_ma200_gap": "TOPIXの200日線からの乖離",
    "nk225_ret_20": "日経225の20日リターン",
    "nk225_ret_120": "日経225の120日リターン",
    "gold_ret_20": "金価格の20日リターン",
    "gold_ret_120": "金価格の120日リターン",
    "growth250_ret_20": "グロース250の20日リターン",
    "growth250_ret_120": "グロース250の120日リターン",
    "risk_off_20": "金−TOPIXの20日リターン差",
    # 開示・イベントのタイミング
    "days_since_disc": "前回の決算開示からの日数",
    "days_since_fy": "前回の通期決算からの日数",
    "days_to_earn": "次の決算発表までの日数",
    "days_since_rev": "前回の業績予想修正からの日数",
    "rev_pct": "業績予想の修正幅",
    "rev_up": "業績予想の修正の向き（上方=1）",
    "rev_n_60": "業績予想の修正回数（60日）",
    "rev_n_250": "業績予想の修正回数（250日）",
    "rev_up_n_250": "上方修正の回数（250日）",
    "rev_dn_n_250": "下方修正の回数（250日）",
    "days_since_divrev": "前回の配当予想修正からの日数",
    # 大量保有・大株主・政策保有
    "lvs_days": "前回の大量保有報告からの日数",
    "lvs_ratio": "大量保有報告の保有割合",
    "lvs_ratio_chg": "大量保有の保有割合の変化",
    "lvs_n_20": "大量保有報告の件数（20日）",
    "lvs_n_60": "大量保有報告の件数（60日）",
    "lvs_n_250": "大量保有報告の件数（250日）",
    "mjr_days": "前回の大株主情報からの日数",
    "mjr_top1": "筆頭株主の保有割合",
    "mjr_top10": "上位10大株主の保有割合",
    "mjr_n": "大株主の人数",
    "mjr_conc": "筆頭株主への集中度",
    "mjr_trust": "信託・カストディ名義の保有割合",
    "mjr_indiv": "法人名に見えない大株主の保有割合",
    "xh_days": "前回の政策保有株の開示からの日数",
    "xh_iss": "政策保有株の銘柄数",
    "xh_bookval": "政策保有株の計上額",
    "xh_dec_amt": "政策保有株の売却額",
    "xh_inc_cost": "政策保有株の取得額",
    "xh_net": "政策保有株の増減額",
    "xh_bookval_mc": "政策保有株の計上額÷時価総額",
    "xh_net_mc": "政策保有株の増減÷時価総額",
    # 需給（規制・空売り・投資部門別）
    "alert_days": "前回の規制・警報からの日数",
    "alert_longoutratio": "規制・警報時の信用買残の比率",
    "alert_shrtoutratio": "規制・警報時の信用売残の比率",
    "alert_slratio": "規制・警報時の売残÷買残",
    "short_ratio": "空売り比率（その他業種）",
    "short_ratio_20": "空売り比率の20日平均からの乖離",
    "inv_foreign": "投資部門別：外国人の差引",
    "inv_foreign_4w": "投資部門別：外国人の差引（4週）",
    "inv_trust": "投資部門別：投資信託の差引",
    "inv_trust_4w": "投資部門別：投資信託の差引（4週）",
    "inv_indiv": "投資部門別：個人の差引",
    "inv_indiv_4w": "投資部門別：個人の差引（4週）",
    "inv_prop": "投資部門別：証券自己の差引",
    "inv_prop_4w": "投資部門別：証券自己の差引（4週）",
    "inv_busco": "投資部門別：事業法人の差引",
    "inv_busco_4w": "投資部門別：事業法人の差引（4週）",
    # ボラティリティの形
    "vol_rel_long": "ボラティリティの長期比（20日÷120日）",
    "vol_rel_mkt": "ボラティリティのTOPIX比",
    "vol_rel_sector": "ボラティリティの業種比",
    "vol_updown": "上昇日と下落日のボラティリティ比",
    "vol_rel_short": "ボラティリティの短期比（5日÷20日）",
    "vol_gap_ratio": "寄り付きギャップと日中値幅のボラティリティ比",
}


# テクニカル指標111列（実験105 §68）。短い名前は research/technicals.py の JA をそのまま使う（辞書を二か所に持たない）。
# 説明は系統と名前から作る
NAME_JA.update({c: TX.JA[c] for c in TX.COLUMNS})
COL_JA.update({c: f"テクニカル指標（{TX.GROUP_JA[TX.GROUP_OF[c]]}）: {TX.JA[c]}。日足の t の引けまでの値だけから数える"
                  f"（research/technicals.py。実験105）" for c in TX.COLUMNS})

# 直近5営業日の組のランキング学習（research/ltr5.py。実験117 の W5。2026-10-30 から週次で学習。docs/MODEL_ADOPTION_RULES.md
# §82-6）だけが使う値動き4列。候補の日（高値更新の日）から判断日までの動き。定義は ltr5.pool_frame
NAME_JA.update({"r5_days": "候補の日からの営業日数", "r5_ret": "候補の日からの騰落", "r5_high": "候補の日からの最高値の伸び",
                "r5_low": "候補の日からの最安値の下げ"})
COL_JA.update({
    "r5_days": "候補の日から判断日までの営業日数（0 = 判断日に入った候補。0〜4）。直近5営業日の組のランキング学習だけが使う",
    "r5_ret": "候補の日の終値から判断日の終値までの騰落（比。調整後終値）。直近5営業日の組のランキング学習だけが使う",
    "r5_high": "候補の日の翌営業日〜判断日の高値の最大 ÷ 候補の日の終値 − 1（判断日に入った候補は欠測）。直近5営業日の組の"
               "ランキング学習だけが使う",
    "r5_low": "候補の日の翌営業日〜判断日の安値の最小 ÷ 候補の日の終値 − 1（判断日に入った候補は欠測）。直近5営業日の組の"
              "ランキング学習だけが使う",
})


NAME_JA.update({'tv_beta': '対TOPIXベータ（縮小推定）', 'tv_beta_n': 'ベータ推定の有効観測数', 'tv_rf': '国債10年実効利回り', 'tv_rf_age': '金利基準日からの日数', 'tv_fin_age': '財務開示からの日数（評価用）', 'tv_earnings_yield': 'TTM利益利回り（評価用）', 'tv_book_yield': '純資産株価比率（評価用）', 'tv_div_yield': '実績配当利回り（評価用）', 'tv_payout': '実績配当性向（評価用）', 'tv_ri_valid_fraction': '残余利益評価の有効シナリオ割合', 'tv_ddm_valid_fraction': '配当割引評価の有効シナリオ割合', 'missing_tv_ri': '残余利益評価の欠損フラグ', 'missing_tv_ddm': '配当割引評価の欠損フラグ'})
COL_JA.update({k: v + "。E121 Cと同じ計算。財務と金利は候補日より前に利用可能な値を使う。" for k, v in NAME_JA.items() if k.startswith("tv_") or k.startswith("missing_tv_")})


# --- 有価証券報告書（EDINET DB）の年次の値。core 40列 + 時価総額との組み合わせ7列（features.GROUPS["edinet_core_mcap"]。
#     2026-12-19 の週次から本番。docs/MODEL_ADOPTION_RULES.md §124）。名前は「項目 × 種類」で組み立てる（運用者の選択
#     2026-12-13「項目×種類で組み立てる（推奨）」）。J-Quants の決算の列と見分けるため「（有報）」を付ける --- #
_ED_ITEM = {"revenue": ("売上高", "売上高"), "operating_income": ("営業利益", "営業利益"),
            "net_income": ("純利益", "純利益"), "adjusted_eps": ("EPS", "EPS（分割調整済み）")}
_ED_KIND = {
    "yoy1": ("{n}（有報）の前年比", "直近の年度と1年前の年度の変化率"),
    "yoy2": ("{n}（有報）の1年前の前年比", "1年前の年度と2年前の年度の変化率"),
    "yoy3": ("{n}（有報）の2年前の前年比", "2年前の年度と3年前の年度の変化率"),
    "chg2y": ("{n}（有報）の2年前比", "直近の年度と2年前の年度の変化率"),
    "chg3y": ("{n}（有報）の3年前比", "直近の年度と3年前の年度の変化率"),
    "accel": ("{n}（有報）の伸びの加速", "前年比 − 1年前の前年比（伸びが速まったか）"),
    "recovery3": ("{n}（有報）の過去3期の最高比", "直近の年度と、1〜3年前の年度の最高との変化率（4期そろうときだけ）"),
    "dip3": ("{n}（有報）の1年前の落ち込み", "1年前の年度と、2〜3年前の年度の最高との変化率。0以下に切る（4期そろうときだけ）"),
    "vshape3": ("{n}（有報）のV字回復", "1年前の年度が2〜3年前の最高を下回り、直近の年度で1年前を上回ったら 1（4期そろうときだけ）"),
    "high4": ("{n}（有報）の4期の最高更新", "直近の年度が1〜3年前の年度の最高を上回ったら 1（4期そろうときだけ）"),
}
_ED_NOTE = ("有価証券報告書（EDINET DB）の年次の値。変化率は対称変化率 (a − b) / ((|a| + |b|) / 2)（符号をまたいでも定義でき、"
            "−2〜2 に収まる）。年次の値は提出日の125日後から使う（本番の取り込みの遅れに合わせる）")
for _k, (_short, _long) in _ED_ITEM.items():
    for _kind, (_name, _desc) in _ED_KIND.items():
        NAME_JA[f"ed_{_k}_{_kind}"] = _name.format(n=_short)
        COL_JA[f"ed_{_k}_{_kind}"] = f"{_long}の{_desc}。{_ED_NOTE}"
_ED_MCAP = {
    "ed_fcf_yield": ("FCF（設備投資控除）÷時価総額（有報）", "（営業CF − 設備投資）÷ 時価総額"),
    "ed_netcash_mcap": ("ネットキャッシュ÷時価総額（有報）", "（現金 + 短期有価証券 − 有利子負債）÷ 時価総額"),
    "ed_ev_ebitda": ("EV÷EBITDA（有報）", "（時価総額 + 有利子負債 − 現金・短期有価証券）÷（営業利益 + 減価償却費）。EBITDA が正のときだけ"),
    "ed_xhold_mcap": ("政策保有株の簿価÷時価総額（有報）", "政策保有株の貸借対照表計上額 ÷ 時価総額"),
    "ed_div_yield": ("配当支払額÷時価総額（有報）", "キャッシュ・フロー計算書の配当金の支払額 ÷ 時価総額"),
    "ed_buyback_yield": ("自己株の増加額÷時価総額（有報）", "自己株式（貸借対照表）の前年度からの増加額 ÷ 時価総額。自社株買いの目安"),
    "ed_re_mcap": ("利益剰余金÷時価総額（有報）", "利益剰余金 ÷ 時価総額"),
}
for _c, (_name, _desc) in _ED_MCAP.items():
    NAME_JA[_c] = _name
    COL_JA[_c] = (f"{_desc}。有価証券報告書（EDINET DB）の年次の値は提出日の125日後から使う。"
                  "時価総額はその日の値（億円を円に直す）")

# --- 週次の信用残の8列の第2版（features.GROUPS["margin_weekly"]。research/margin_weekly.py。2026-12-19 の週次から本番。
#     docs/MODEL_ADOPTION_RULES.md §133・§133-1） --- #
_MRGW_NOTE = ("週次の信用残（基準日ごとの値）は基準日の翌週の第2営業日から使い、21日より古い週は使わない（信用倍率と同じ）。"
              "株数は分割を調整して今の単位にそろえる")
_MRGW = {
    "mrgw_long_days": ("信用買い残の日数（週次）", "信用買い残（株数）÷ 基準日までの20営業日の平均出来高。何日分の出来高に当たるか"),
    "mrgw_short_days": ("信用売り残の日数（週次）", "信用売り残（株数）÷ 基準日までの20営業日の平均出来高"),
    "mrgw_long_mcap": ("信用買い残÷時価総額（週次）", "信用買い残 × その日の終値 ÷ 時価総額"),
    "mrgw_long_sym_1w": ("信用買い残の前週比（対称）", "信用買い残の前の基準日（前週）からの対称な増減率 (今−前)÷((今+前)÷2)。"
                         "−2〜+2。0株から増えたら +2、0株になったら −2、0株のままなら 0。前の基準日が10日より前なら欠測"),
    "mrgw_long_sym_4w": ("信用買い残の4週前比（対称）", "信用買い残の4つ前の基準日からの対称な増減率（式と範囲は前週比と同じ。"
                         "4つ前の基準日が32日より前なら欠測）"),
    "mrgw_short_sym_1w": ("信用売り残の前週比（対称）", "信用売り残の前の基準日（前週）からの対称な増減率 (今−前)÷((今+前)÷2)。"
                          "−2〜+2。0株から増えたら +2、0株になったら −2、0株のままなら 0。前の基準日が10日より前なら欠測"),
    "mrgw_short_sym_4w": ("信用売り残の4週前比（対称）", "信用売り残の4つ前の基準日からの対称な増減率（式と範囲は前週比と同じ。"
                          "4つ前の基準日が32日より前なら欠測）"),
    "mrgw_sshare_chg_1w": ("信用の売りの割合の前週差", "売りの割合 売り残÷(買い残+売り残) の前の基準日（前週）との差。−1〜+1。"
                           "売り残が0株でも作れ、どちらかの週で買い残・売り残がともに0株なら欠測。前の基準日が10日より前なら欠測"),
}
for _c, (_name, _desc) in _MRGW.items():
    NAME_JA[_c] = _name
    COL_JA[_c] = f"{_desc}。{_MRGW_NOTE}"


def name_ja(col: str) -> str:
    """画面に出す短い日本語名。決算の軸 × 接尾辞は組み立て、それ以外は NAME_JA。無ければ元の列名のまま。"""
    if col in NAME_JA:
        return NAME_JA[col]
    for axis in sorted(AXIS_NAME, key=len, reverse=True):
        if col.startswith(axis + "_"):
            suf = col[len(axis) + 1:]
            if suf in SUFFIX_NAME:
                return SUFFIX_NAME[suf].format(axis=AXIS_NAME[axis])
    return col


def known_columns(model_dir: str = os.path.join(HERE, "model")) -> List[str]:
    """名前を出す列: 本番と並べているモデルの特徴量（meta.json・models/<名前>/meta.json）と、辞書にある列の和。"""
    cols = set(COL_JA) | set(NAME_JA) | {f"{a}_{s}" for a in AXIS_NAME for s in SUFFIX_NAME}
    for path in [os.path.join(model_dir, "meta.json")] + sorted(
            glob.glob(os.path.join(model_dir, "models", "*", "meta.json"))):
        try:
            with open(path, encoding="utf-8") as fh:
                cols |= set(json.load(fh).get("features") or [])
        except (OSError, ValueError):
            continue
    return sorted(cols)


def names_payload(cols: List[str]) -> Dict[str, Dict[str, str]]:
    """画面用の {列名: {name: 短い日本語名, desc: 説明}}（public/data/feature_names.json）。"""
    return {c: {"name": name_ja(c), "desc": describe(c).replace("**", "")} for c in cols}


def describe(col: str) -> str:
    """列名から説明を組み立てる。決算系は 軸 × 接尾辞 で決まる。"""
    if col in COL_JA:
        return COL_JA[col]
    for axis in sorted(AXIS_JA, key=len, reverse=True):
        if col.startswith(axis + "_"):
            suf = col[len(axis) + 1:]
            if suf in SUFFIX_JA:
                note = AXIS_NOTE.get(axis)
                out = f"{AXIS_JA[axis]} の{SUFFIX_JA[suf]}"
                return out + (f"（{note}）" if note and suf == "q0" else "")
    return "（説明未登録）"


def build(stats: Optional[Dict]) -> str:
    used = {g for _, gs, _ in MACRO for g in gs}
    known = {g for g in F.GROUPS if not g.endswith("_rank")}
    missing = sorted(known - used)
    if missing:
        raise SystemExit(f"[fatal] 大区分に割り当てられていない中区分: {missing}")

    n_raw = len(F.columns("all"))
    facts = [
        ("レコードの粒度", "銘柄 × 日", "78週高値を更新した日だけ"),
        ("特徴量（絶対値）", str(n_raw), "順位版を含めて {}".format(len(F.all_columns()))),
        ("大区分", str(len(MACRO)), ""),
        ("中区分", str(len(known)), "features.GROUPS"),
        ("決算の要求", B.FUND_REQUIREMENT, "変化が作れない行は母集団から外す"),
    ]
    head = ('<div class="facts">' + "".join(
        f'<div class="fact"><div class="eyebrow">{e(k)}</div>'
        f'<div class="n">{e(v)}</div><div class="sub">{e(s)}</div></div>'
        for k, v, s in facts) + "</div>")

    secs = []
    for i, (ja, groups, note) in enumerate(MACRO, 1):
        rows = []
        for g in groups:
            cols = F.GROUPS[g]
            for j, c in enumerate(cols):
                miss = ""
                if stats and c in stats:
                    m = stats[c]["missing_pct"]
                    cls = "t-bad" if m >= 40 else "t-warn" if m >= 10 else "t-good"
                    miss = f'<span class="tag {cls}">{m:.1f}%</span>'
                gcell = (f'<td rowspan="{len(cols)}"><code>{e(g)}</code></td>'
                         if j == 0 else "")
                rows.append(f"<tr>{gcell}<td><code>{e(c)}</code></td>"
                            f"<td>{e(describe(c))}</td><td class='v'>{miss}</td></tr>")
        secs.append(
            f'<section><h2><span class="num">{i:02d}</span>{e(ja)}</h2>'
            f'<p class="lede">{e(note)}</p>'
            '<div class="scroll"><table class="dict">'
            '<colgroup><col style="width:13%"><col style="width:21%">'
            '<col style="width:58%"><col style="width:8%"></colgroup>'
            '<thead><tr><th>中区分</th><th>列</th>'
            '<th>意味</th><th>欠損</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div></section>")

    # 順位版の説明
    ranked = sorted(g for g in F.GROUPS if g.endswith("_rank"))
    secs.append(
        f'<section><h2><span class="num">{len(MACRO)+1:02d}</span>順位版（接尾辞 <code>_r</code>）</h2>'
        '<p class="lede">同じ列を「その日の全銘柄の中でのパーセンタイル順位」に'
        '置き換えたもの。PER 15倍ではなく「その日で下から30%の位置」。'
        '相場局面で水準が動く指標を、局面に依らない量にするため。</p>'
        f'<p class="note">対象の中区分: '
        + "、".join(f"<code>{e(g[:-5])}</code>" for g in ranked)
        + "。母集団を絞ったあとに付け直す（順位は母集団の中での位置なので）。</p></section>")

    presets = "".join(
        f"<tr><td><code>{e(p)}</code></td><td class='v'>{len(F.columns(p))}</td>"
        f"<td>{'、'.join(f'<code>{e(g)}</code>' for g in F.PRESETS[p])}</td></tr>"
        for p in sorted(F.PRESETS))
    secs.append(
        f'<section><h2><span class="num">{len(MACRO)+2:02d}</span>特徴量セット</h2>'
        '<p class="lede">学習時はこの単位で選ぶ。データセットには全列を作っておき、'
        'どれを使うかだけを切り替える。</p>'
        '<div class="scroll"><table><thead><tr><th>セット</th><th>列数</th>'
        f'<th>中区分</th></tr></thead><tbody>{presets}</tbody></table></div></section>')

    css = open(CSS, encoding="utf-8").read()
    return (f"<title>ブレイク予測 特徴量辞書</title>{FONTS}<style>{css}"
            "table.dict{table-layout:fixed}"
            "table.dict td{vertical-align:top}"
            "table.dict code{word-break:break-all}"
            "</style>"
            '<div class="wrap"><header><h1>ブレイク予測 特徴量辞書</h1>'
            '<p class="lede">1レコード = <b>銘柄 × 日</b>。'
            '78週高値を更新した日にだけレコードが立つ。'
            'その日の引け時点で分かる情報だけを特徴量にし、'
            '先60営業日の値動きでラベルを付ける。</p>'
            f"{head}</header>{''.join(secs)}"
            '<footer class="note">列の一覧は research/features.py、'
            "説明の組み立ては research/feature_dict.py。"
            "欠損率は research/eda.json（現在のデータセットでの実測）。</footer></div>")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="特徴量辞書のページを作る")
    ap.add_argument("--eda", default=os.path.join(HERE, "eda.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "feature_dict.html"))
    ap.add_argument("--names-json", default=None,
                    help="画面用の日本語名を書き出すだけ（例: public/data/feature_names.json）")
    args = ap.parse_args(argv)

    if args.names_json:
        payload = names_payload(known_columns())
        with open(args.names_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=0, sort_keys=True)
            fh.write("\n")
        print(f"[done] {args.names_json}（{len(payload)}列）")
        return 0

    stats = None
    if os.path.exists(args.eda):
        with open(args.eda, encoding="utf-8") as fh:
            stats = json.load(fh).get("stats")
    out = build(stats)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(out)
    print(f"[done] {args.out} ({len(out)/1000:.1f}KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
