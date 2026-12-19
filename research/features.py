#!/usr/bin/env python3
"""
特徴量セットの定義。

特徴量を足して何パターンか試すことを前提に、**グループ単位で名前を付けて**
組み合わせられるようにしてある。新しい特徴量を試す手順は:

  1. 下の GROUPS に列名を足す（build_dataset.py が列を作る）
  2. データセットを再構築する（Release から読むので数分・API取得なし）
  3. train_model.py --features <セット名> で比較する

セットの追加は PRESETS に1行足すだけ。学習側のコードは触らない。
"""
from __future__ import annotations

import hashlib
from typing import Dict, List

#: テクニカル指標111列の名前と並び（research/technicals.py。列を作るのは build_dataset.attach_technicals）
from technicals import COLUMNS as TECH_COLUMNS

# 決算の軸。build_dataset.py が各軸について q0/q1/q2/chg/chg1/slope を作る。
#
# 充足率は docs/DATA_FIELDS.md と docs/MODEL_FUNDAMENTAL_COVERAGE.md を参照。
# eps_growth / sales_growth は「前年が0以下だと欠測」という定義のため
# 赤字企業が丸ごと落ちる。同じ内容を負値でも定義できる形にした
# *_sym（対称変化率）を併置し、どちらが効くか比較できるようにする。
FUND_AXES = ["eps_growth", "sales_growth", "eps_growth_sym", "sales_growth_sym",
             "ROE", "ROA", "op_margin", "equity_ratio"]

#: 軸を「それ自体が成長率か」で分ける。
#: eps_growth_q0 は今期の成長率なので、水準ではあっても中身は変化量。
#: ROE_q0 は絶対水準。差分だけで組むセットを作るとき、この区別が要る。
GROWTH_AXES = ["eps_growth", "sales_growth", "eps_growth_sym", "sales_growth_sym"]
LEVEL_AXES = ["ROE", "ROA", "op_margin", "equity_ratio"]

#: 特徴量のグループ。キーがグループ名、値が列名。
GROUPS: Dict[str, List[str]] = {
    # --- 決算: 直近の水準 ---
    "fund_level": [f"{a}_q0" for a in FUND_AXES],
    # --- 決算: 成長率そのもの（水準だが中身は変化量）---
    "fund_growth": [f"{a}_q0" for a in GROWTH_AXES],
    # --- 決算: 1〜3期前の水準 ---
    "fund_lag": [f"{a}_{q}" for a in FUND_AXES for q in ("q1", "q2", "q3")],
    # --- 決算: 変化と傾き（CANSLIM の核心は水準より加速）---
    # chg1/chg2/chg3 は決算をまたぐ各段の差。
    # 「直近1回だけ伸びた」と「3期続けて伸びている」を区別するために各段を持つ。
    # 決定木は q1 と q2 から差を作れないため、明示的に列にする必要がある。
    # slope は持たない。(q0-q2)/2 は chg の定数倍で、EDA では8軸すべて
    # chg と r=1.000 だった。木は単調変換に不変なので分岐も変わらない。
    "fund_trend": [f"{a}_{s}" for a in FUND_AXES
                   for s in ("chg1", "chg2", "chg3", "chg", "chg_3q",
                             "accel")],
    # --- 決算: 連続性 ---
    # 何期続けて伸びているか / 何期プラスを保っているか。
    # 連言条件（3期とも増加）は水準の線形結合では表現できない。
    "fund_streak": [f"{a}_{s}" for a in FUND_AXES
                    for s in ("up_streak", "pos_ratio")],
    # --- 株価位置 ---
    # 高値更新の判定は high、r_high は close で作るので、母集団を更新日に
    # しても r_high は定数にならない。当日の高値が窓の最大なので
    # r_high = close/high となり、「抜けたあと終値をどれだけ高値付近で
    # 維持したか」を表す。実測 中央値99.08 / p5 94.02 / 最小66.10 で、
    # 全特徴量中いちばん gain が大きい（docs/MODEL_RESULTS.md）。
    # ラグ版（3ヶ月前・6ヶ月前の位置）は「どこから上がってきたか」を表す。
    "price": ["r_high", "r_high_3m", "r_high_6m"],
    # --- ブレイクの性質 ---
    # 高値更新日を母集団にしたので「どう抜けたか」が主役になる。
    # 効くかどうかは日付内診断と層別評価で測る（現時点では仮説）。
    "breakout": ["base_length", "break_margin", "close_position",
                 "ret_20d", "vol_20d"],
    # --- 出来高 ---
    "volume": ["volume_trend"],
    # --- 流動性・サイズ ---
    "liquidity": ["log_trading_value", "log_market_cap"],
    # --- 需給 ---
    "supply": ["credit_ratio"],
    # --- 決算進捗 ---
    "progress": ["progress_vs_base"],
    # --- バリュエーション ---
    # PER/PBR は API に無いので株価と決算から作った（docs/DATA_FIELDS.md）。
    # 逆数（益回り・純資産倍率の逆数）も持つ。赤字や債務超過で
    # PER/PBR が負になると「割安」と誤読されるが、逆数なら符号が意味を保つ。
    "valuation": ["per", "pbr", "earnings_yield", "book_yield",
                  "psr", "sales_yield", "peg"],
    # --- 配当 ---
    # 優待は J-Quants に項目が無いので入れられない
    # （docs/DATA_FIELDS.md の111項目を機械的に走査して0件）
    "dividend": ["div_yield", "payout_ratio", "has_dividend"],
    # --- キャッシュフロー（充足率 約51%）---
    # 利益の質。利益は出ているが営業CFが伴わない銘柄を分ける
    "cashflow": ["cfo_yield", "fcf_yield", "cfo_to_op", "accruals"],
    # --- 収益性・効率 ---
    "efficiency": ["net_margin", "ordinary_margin", "asset_turnover"],
    # --- 会社予想 ---
    # 「プラスアルファの好材料」に最も近い。上方修正はそれ自体が材料
    "guidance": ["guidance_op_growth", "guidance_revision"],
    # --- 業種・市場区分（時点別）---
    # 最新のマスタを過去に当てると先読みになるため月次スナップショットを使う
    #
    # 規模区分（scalecat_code）は一度外して戻した。100%欠測だった原因は
    # 項目名ではなく（ScaleCat は実際に届いていた）、値が
    # "TOPIX Small 2" のような文字列で、pd.to_numeric が全件 NaN に
    # していたこと。build_dataset.encode_category が符号化する。
    "sector": ["s33_code", "s17_code", "scalecat_code", "mkt_code"],
    # --- 黒字転換 ---
    # 赤字->黒字は小型株で株価が最も動くイベントだが、
    # 従来の成長率定義では欠測として捨てられていた
    "turnaround": ["eps_growth_turn", "sales_growth_turn"],
    # --- 規模・母集団のフラグ ---
    #
    # 母集団の制約（流動性の下限・決算の完全性）を外すと、
    # 規模と決算の揃い方の分布が変わる。どちらの群の行なのかを
    # モデルが直接見られるようにフラグで持たせる。
    #
    # cap_band は log_market_cap の単調な階段関数なので、木にとって
    # 情報は増えない。層別（CV・評価）と特徴量で同じ帯を使うために置く。
    # 順位化はしない（帯の日付内順位は時価総額の順位と同じものになる）。
    "scale": ["cap_band", "fund_complete"],
    # --- 業種指数 ---
    #
    # market グループと違い、ここは**日付内で銘柄ごとに値が変わる**。
    # 同じ日でも業種が違えば違う値になるので、日付内の順位付けに効く
    # （LTR と日付内AUC が使えるのはこちら）。
    #
    # 指数コードと業種の対応は research/identify_indices.py で実測した
    # （docs/INDEX_MAPPING.md）。API は指数の名称を返さないので、
    # 手元の株価から業種別リターンを組んで相関で同定してある。
    #
    # rel_sector_20 が本命。日付内診断で ret_20d は最も強い特徴量の
    # ひとつ（AUC 0.607）だが、そこから業種ぶんを引けば
    # 「地合いでも業種でもなく、その銘柄自身が強いか」になる。
    "sector_index": ["sector_ret_20", "sector_ret_120",
                     "rel_sector_20", "sector_vs_topix_20"],
    # --- 市場環境（これを外すとモデルは相場局面を暗記しやすくなる）---
    #
    # ここの列はすべて「その日は全銘柄同じ値」である。
    # 同じ日の銘柄の順位付けには寄与せず、日ごとの水準を動かすだけ。
    # 日付内AUC や LTR で効かないのはそのため。
    #
    # 元は TOPIX の20日/120日リターンだけだった。
    # 日経225(13210)・金(15400)・東証グロース250(25160) は
    # 既に日次バーに入っている（docs/MARKET_DATA.md の実測）ので、
    # 取得を増やさずに軸を足せる。
    # 効いているかどうかは all と all_no_market の差で測る。
    "market": ["topix_ret_20", "topix_ret_120",
               "topix_vol_20", "topix_ma200_gap",
               "nk225_ret_20", "nk225_ret_120",
               "gold_ret_20", "gold_ret_120",
               "growth250_ret_20", "growth250_ret_120",
               "risk_off_20"],
    # --- 開示のタイミング ---
    # 直近の決算開示からの日数。開示直後（0〜5日）と次の開示の直前
    # （80〜100日）のブレイクが良く、その間（20〜60日）が悪い（実験23）。
    # 本番に足すと PR-AUC 0.257 → 0.275。探索込み・5モデルでも分離力の改善は
    # 再現し、運用の規則（ブースティング3モデルが揃って上位）での正例率は
    # 28.7% → 30.5%（実験27・27b、docs/MODEL_DISCLOSURE_TIMING.md）。
    # 単一モデルの上位10% では窓平均が動かず最悪の窓が悪化するが、
    # 採否は分離力で決める（docs/MODEL_ADOPTION_RULES.md §7、運用者の判断）。
    "timing": ["days_since_disc", "days_since_fy"],
    # --- 2026-09-22 に足した8本（research/extra_features.py）--- #
    # 1本ずつ検証せず、全部入れてから3モデル×5分割で一括評価する。
    # 取り込みが届いていない列は全欠測になるだけで、学習は落ちない。
    #: 予想ベースの指標（/equities/valuation）。自前に対応が無い新しい情報
    "fwd": ["jq_fwdeps", "jq_fwdper", "jq_fwdroe", "jq_fwd_earnings_yield",
            "jq_roe_gap", "jq_per_gap"],
    #: 大量保有報告書。前回比があるので「買い増した」がイベントで取れる
    "holders_lvs": ["lvs_days", "lvs_ratio", "lvs_ratio_chg",
                    "lvs_n_20", "lvs_n_60", "lvs_n_250"],
    #: 大株主10名の集中度と主体の内訳（有報ベース、年1回）
    "holders_major": ["mjr_days", "mjr_top1", "mjr_top10", "mjr_n", "mjr_conc",
                      "mjr_trust", "mjr_indiv"],
    #: 政策保有株。売却はガバナンス改善のシグナルとして読まれる
    "holders_cross": ["xh_days", "xh_iss", "xh_bookval", "xh_dec_amt",
                      "xh_inc_cost", "xh_net", "xh_bookval_mc", "xh_net_mc"],
    #: 信用規制。規制がかかると値動きの性質が変わる
    "margin_alert": ["alert_days", "alert_longoutratio", "alert_shrtoutratio",
                     "alert_slratio"],
    #: 次の決算まで何日か。days_since_disc の裏返し
    "earn_ahead": ["days_to_earn"],
    #: 業績・配当予想の**修正イベント**（DocType。追加の取得はいらない）。
    #: guidance_revision は修正の「幅」、こちらは「発生とタイミング」
    "revision": ["days_since_rev", "rev_pct", "rev_up",
                 "rev_n_60", "rev_n_250", "rev_up_n_250", "rev_dn_n_250",
                 "days_since_divrev"],
    #: 市場全体の需給。地合い11列は指数のリターンだけなので別の軸になる
    "flow": ["short_ratio", "short_ratio_20",
             "inv_foreign", "inv_foreign_4w", "inv_trust", "inv_trust_4w",
             "inv_indiv", "inv_indiv_4w", "inv_prop", "inv_prop_4w",
             "inv_busco", "inv_busco_4w"],
    # --- 2026-09-24 に足した候補。本番（all_plus）には入れていない。実験44で測る --- #
    #: 市場全体の空売り比率（33業種＋その他の合計）。flow の short_ratio は
    #: S33=9999（その他）の1行で、市場全体ではなかった（extra_features.short_ratio）
    "flow_mkt": ["short_ratio_mkt", "short_ratio_mkt_20"],
    #: 空売り残高報告（0.5% 以上の空売りの持ち高。報告者ごとの最新の合計）
    "short_pos": ["ss_ratio", "ss_n", "ss_chg_20", "ss_days"],
    # --- 2026-09-25 の候補。本番（all_plus）には入れていない。実験46で測る --- #
    #: 進捗期待の新しい定義（画面の8軸と同じ。運用者の指示で特徴量にも入れる候補）。
    #: progress_ratio = 進捗率 ÷ 前年同期の進捗（Q×12.5% 未満なら Q×12.5%、無ければ Q×25%）
    #: progress_pct   = その比率の、同じ四半期・同じ物差しの過去の開示の中での順位（0〜100）。
    #:                  母集団は「その開示日より前に出ていた各期の最新の版」（出し直しはその日に
    #:                  差し替える。2026-10-02 から。docs/DATA_TIMING.md）
    #: progress（progress_vs_base = 進捗率 − Q×25）と違い、下期偏重の会社を「遅れ」と
    #: 見ず、四半期どうしの幅の違いも順位でそろう（build_dataset.seasonal_progress）
    "progress_seasonal": ["progress_ratio", "progress_pct"],
    #: 置き換えの腕用。progress_vs_base の位置に順位だけを置く
    "progress_seasonal_pct": ["progress_pct"],
    #: 一般市場に上場（TOKYO PRO MARKET から移行）してからの年数。5年で打ち止め。
    #: 2016-10 より前から上場している銘柄は、2021-10 までは欠測・その後は 5
    #: （J-Quants では上場日が見えないため。運用者の選択 ②。実験47の候補）
    "listing": ["listing_years"],
    # --- ボラの分解（実験51、2026-09-26 運用者の依頼）---
    # vol_20d は特徴量であると同時にラベルの到達しきい値の σ でもあるので、モデルは
    # 「ボラが高い＝正例になりにくい」をほぼしきい値経由で学ぶ（実験50）。
    # 水準は vol_20d に任せ、ここは「どんな種類のボラか」の比だけ。
    #   ① 自分の平常との比 ② 市場・業種との比 ③ 上方÷下方 ④ 直前5日÷20日 ⑤ ギャップ÷日中
    # 採否が決まるまで本番のプリセットには入れない（docs/MODEL_ADOPTION_RULES.md §7）
    "vol_factors": ["vol_rel_long", "vol_rel_mkt", "vol_rel_sector", "vol_updown",
                    "vol_rel_short", "vol_gap_ratio"],
    # 本（ファンダメンタルズ分析の目次）の第2・3章で、取得済みの J-Quants から作れるのに
    # 特徴量にしていなかった12指標（docs/BOOK_INDICATOR_COVERAGE.md の ○。実験56）
    # 各指標に 水準・直近の変化・その前の変化 の3つ（運用者の指示 2026-09-26）。27列
    "fund_book": ["cash_mcap", "cash_chg1_sym", "cash_chg2_sym",
                  "cfi_mcap", "cff_mcap",
                  "cfo_yoy_sym", "cfo_yoy_sym_p1", "fcf_yoy_sym", "fcf_yoy_sym_p1",
                  "cfi_yoy_sym", "cfi_yoy_sym_p1", "cff_yoy_sym", "cff_yoy_sym_p1",
                  "sustainable_growth", "sustainable_growth_chg1", "sustainable_growth_chg2",
                  "equity_turnover", "equity_turnover_chg1", "equity_turnover_chg2",
                  "div_growth_sym", "div_growth_sym_p1", "div_up",
                  "bps_yoy", "bps_yoy_p1", "shares_yoy", "shares_yoy_p1", "acct_ifrs"],
    # --- 抜けた土台の形（実験101、2026-10-17 運用者の決定で本番へ。docs/MODEL_ADOPTION_RULES.md §62）---
    # base_length（前回の更新からの日数）は上限が無く、長く下げて戻った日も何年という1つの数になる。
    # その間の形を2列で足す（build_dataset._breakout_shape）。順位版は作らない（実験101 に無い）
    #   broken_high_age  今回抜いた78週高値を付けた日から何営業日か（1〜368）
    #   prev_nh_ratio    1つ前の更新日の高値に対する今回の高値（%）。前回の更新がデータに無ければ欠測
    "breakout_shape": ["broken_high_age", "prev_nh_ratio"],
    # --- 下げの深さ（実験102、2026-10-17 運用者の決定で本番へ。docs/MODEL_ADOPTION_RULES.md §63）---
    # どれも「下げた幅」（%、0 以上）。build_dataset._drawdown。順位版は作らない（実験102 に無い）
    #   base_depth      1つ前の更新日の高値から、その後の安値の最小までの下げ（底の深さ）
    #   pullback_depth  今回抜いた78週高値を付けた日の高値から、その後の安値の最小までの下げ（押しの深さ）
    #   max_dd_120      直近120営業日の終値の最大ドローダウン
    "drawdown": ["base_depth", "pullback_depth", "max_dd_120"],
    # --- 直近の増減（実験103、2026-10-17 運用者の決定で本番へ。docs/MODEL_ADOPTION_RULES.md §64）---
    # build_dataset._recent_change。順位版は作らない（実験103 に無い）
    #   ret_1d / ret_2d / ret_5d  1・2・5営業日前の終値 → 当日の終値（%）
    #   gap_open                  前の営業日の終値 → 当日の始値（%）
    #   vol_chg_1d                当日の出来高 ÷ 前の営業日の出来高（%）
    "recent_change": ["ret_1d", "ret_2d", "gap_open", "ret_5d", "vol_chg_1d"],
    # --- テクニカル指標111列（実験105、2026-10-18 運用者の決定で本番へ。docs/MODEL_ADOPTION_RULES.md §68）---
    # build_dataset.attach_technicals（research/technicals.py）。トレンド系41・オシレーター26・ボラティリティ14・出来高系18・
    # ローソク足12。どれも t の引けまでの日足だけから数える。並びは technicals.COLUMNS（実験105 の腕 C と同じ）。順位版は作らない
    "tech_indicators": list(TECH_COLUMNS),
}

#: 横断面正規化（同じ日付内でのパーセンタイル順位）を作る対象の列。
#: 絶対値のままだと相場局面に依存するため、順位に直して局面依存を消す。
#: 実測で訓練 6.19% / テスト 21.66% と正例率が3倍以上ずれており、
#: 絶対値の特徴量では学習が成立していなかった。
RAW_FOR_RANK: List[str] = [
    c for g in ("fund_level", "fund_lag", "fund_trend", "fund_streak", "price",
                "breakout", "volume", "liquidity", "supply", "progress",
                "valuation", "dividend", "cashflow", "efficiency", "guidance",
                "sector_index")
    for c in GROUPS[g]
]

#: 順位版のグループ。列名は元の列に `_r` を付けたもの。
# 順位版のグループは自動生成する。
# 対象は RAW_FOR_RANK と揃える。ここがずれると
# 「順位列が存在しないプリセット」が黙って出来てしまう。
# fund_growth は fund_level の部分集合なので、順位列は既に作られている。
# 集合としては何も足さないので上の assert は保たれる。
RANKED_GROUPS = ("fund_level", "fund_growth", "fund_lag", "fund_trend",
                 "fund_streak", "price", "breakout", "volume", "liquidity",
                 "supply", "progress", "valuation", "dividend", "efficiency",
                 "cashflow", "guidance", "sector_index")
GROUPS.update({
    f"{g}_rank": [f"{c}_r" for c in GROUPS[g]] for g in RANKED_GROUPS
})
assert set(RAW_FOR_RANK) == {c for g in RANKED_GROUPS for c in GROUPS[g]}, \
    "RAW_FOR_RANK と RANKED_GROUPS がずれている"

#: 「全部入り」に含めるグループ。
#: `all` と `rank_all` はここから作る。片方に足し忘れる事故を防ぐため、
#: グループ名を書く場所を1箇所に絞る。
ALL_GROUPS: List[str] = [
    "fund_level", "fund_lag", "fund_trend", "fund_streak", "price", "breakout",
    "volume", "liquidity", "supply", "progress", "valuation", "dividend",
    "cashflow", "efficiency", "guidance", "sector", "turnaround", "scale",
    "sector_index", "market", "timing",
]

#: 2026-09-22 に足したぶん。`all` には入れず、A/B の B 側だけで使う。
#: 一括評価（3モデル×5分割チューニング＋OOF）で採否を決めてから
#: ALL_GROUPS に入れる。docs/MODEL_ADOPTION_RULES.md の手順に合わせる。
EXTRA_GROUPS: List[str] = [
    "fwd", "holders_lvs", "holders_major", "holders_cross",
    "margin_alert", "earn_ahead", "flow",
    # 追加の取得がいらない唯一の塊。DocType は元から保存されていた
    "revision",
]

#: 実験用のプリセット。グループ名の並びで指定する。
PRESETS: Dict[str, List[str]] = {
    # 素朴なベースライン。株価位置だけ
    "price_only": ["price"],
    # テクニカル・需給のみ（決算を使わない）
    "technical": ["price", "breakout", "volume", "liquidity", "supply", "market"],
    # ブレイクの性質だけ。高値更新日を母集団にしたときの素朴なベースライン
    "breakout_only": ["breakout"],
    # 決算のみ（株価を使わない）。従来比較用
    "fundamental": ["fund_level", "fund_lag", "fund_trend", "fund_streak", "progress"],
    # 決算は直近の水準だけ（ラグと傾きを落とす）
    "fund_simple": ["fund_level", "price", "volume", "liquidity", "supply",
                    "progress", "market"],
    # 全部（絶対値のみ。順位版は別プリセットで比較する）
    "all": ALL_GROUPS,
    # all から時価総額だけ抜いたもの。
    # log_market_cap は gain 4位で、しかも正例率が規模で 1.8倍違う
    # （〜100億 10.36% / 3000億〜 5.74%）。モデルの優位が
    # 「小型を上に持ってきただけ」でないかを、列ごと外して直接測る。
    # 層別評価では全5層で規模単独を上回っているので、規模以外の情報は
    # あるはず。それがどれだけ残るかがここで分かる。
    "all_no_cap": ALL_GROUPS,
    # バリュエーションのみ
    "valuation_only": ["valuation"],
    # 決算 + バリュエーション + 黒字転換（株価位置を使わない）
    "fundamental_v2": ["fund_level", "fund_lag", "fund_trend", "fund_streak",
                       "progress", "valuation", "dividend", "cashflow",
                       "efficiency", "guidance", "turnaround"],
    # 決算まわり全部 + 業種。算出できるファンダメンタルズを可能な限り入れる
    "fundamental_v3": ["fund_level", "fund_lag", "fund_trend", "fund_streak",
                       "progress", "valuation", "dividend", "cashflow",
                       "efficiency", "guidance", "sector", "turnaround"],
    # 今回足したものだけ。既存の決算軸を抜いた効果を見る
    "extras_only": ["valuation", "dividend", "cashflow", "efficiency",
                    "guidance", "sector"],
    # 市場環境を抜いた全部。
    # all との差が「相場局面をどれだけ暗記していたか」の目安になる。
    # GROUPS から作ると fund_growth（fund_level の部分集合）が二重に入るので
    # ALL_GROUPS から引く
    "all_no_market": [g for g in ALL_GROUPS if g != "market"],
    # 業種指数を抜いた全部。
    # rel_sector_20 は単独では ret_20d に負けており（日付内AUC 0.5686 対 0.5967）、
    # しかも ret_20d と r=0.9632 と冗長性の検出に引っかかっている。
    # 単独で効かなくても、他の列と組み合わせて効く可能性は残る。
    # それを測れるのはこの差だけ。
    "all_no_sector_index": [g for g in ALL_GROUPS if g != "sector_index"],
    # 開示のタイミングを抜いた全部。実験27・27b の腕 A（151列）を再現する
    "all_no_timing": [g for g in ALL_GROUPS if g != "timing"],

    # --- 2026-09-22 に足した8本の一括評価用（実験39）--- #
    # A = all（153列、いまの本番）/ B = all_plus（197列）
    # 1本ずつではなく全部入れて、3モデル×5分割チューニング＋OOF で判定する
    "all_plus": ALL_GROUPS + EXTRA_GROUPS,
    # 内訳を見たいとき用。どの塊が効いたかを切り分ける
    "all_fwd": ALL_GROUPS + ["fwd"],
    "all_holders": ALL_GROUPS + ["holders_lvs", "holders_major", "holders_cross"],
    "all_flow": ALL_GROUPS + ["flow", "margin_alert"],
    "all_earn": ALL_GROUPS + ["earn_ahead"],
    "all_revision": ALL_GROUPS + ["revision"],
    # --- 2026-09-24 の候補（実験44）。本番の205列 + 空売り残高報告 / 市場全体の空売り比率 --- #
    # どちらも採用しなかった（docs/MODEL_ADOPTION_RULES.md §9）。比べ直すときのために残す
    "all_plus_ss": ALL_GROUPS + EXTRA_GROUPS + ["short_pos"],
    "all_plus_ss_mkt": ALL_GROUPS + EXTRA_GROUPS + ["short_pos", "flow_mkt"],
    # --- 2026-09-25 の候補（実験46）。進捗期待の新しい定義 --- #
    # 置き換え: progress_vs_base の代わりに順位（列数は205のまま、並びも同じ位置）
    "all_plus_prog_swap": [("progress_seasonal_pct" if g == "progress" else g)
                           for g in ALL_GROUPS] + EXTRA_GROUPS,
    # 追加: 205列 + 比率と順位（207列）
    "all_plus_prog": ALL_GROUPS + EXTRA_GROUPS + ["progress_seasonal"],
    # --- 2026-09-25 の候補（実験47）。上場からの年数 --- #
    "all_plus_listing": ALL_GROUPS + EXTRA_GROUPS + ["listing"],
    # --- 2026-09-25 から本番（運用者の決定。DEFAULT_PRESET の説明） --- #
    # 実験46 の B（progress_vs_base の位置に progress_pct）+ 実験47 の L（listing_years）。206列
    # --- 2026-09-26 の候補（実験51）。本番の206列 + ボラの分解6列 --- #
    "all_plus_prog_listing_vol": [("progress_seasonal_pct" if g == "progress" else g)
                                  for g in ALL_GROUPS] + EXTRA_GROUPS + ["listing", "vol_factors"],
    # --- 2026-09-26 の候補（実験56）。本番の206列 + 本の第2・3章の抜け27列（12指標 × 水準・変化・その前の変化） --- #
    "all_plus_prog_listing_book": [("progress_seasonal_pct" if g == "progress" else g)
                                   for g in ALL_GROUPS] + EXTRA_GROUPS + ["listing", "fund_book"],
    # --- 2026-09-26 から本番（運用者の決定。DEFAULT_PRESET の説明） --- #
    # 206列 + ボラの分解6列（実験51）+ 本の27列（実験56）。239列
    "all_plus_prog_listing_vol_book": [("progress_seasonal_pct" if g == "progress" else g)
                                       for g in ALL_GROUPS] + EXTRA_GROUPS
                                      + ["listing", "vol_factors", "fund_book"],
    # --- 2026-10-17 の運用者の決定（実験101 §62）。239列 + 抜けた土台の形2列。241列 --- #
    # 並びは実験101 の腕 C と同じ（239列の後ろに2列）。既定にはしない（同じ日に実験102 の3列も入れることになり、既定は下の244列）
    "all_plus_prog_listing_vol_book_shape": [("progress_seasonal_pct" if g == "progress" else g)
                                             for g in ALL_GROUPS] + EXTRA_GROUPS
                                            + ["listing", "vol_factors", "fund_book", "breakout_shape"],
    # --- 2026-10-17 の運用者の決定（実験102 §63）。241列 + 下げの深さ3列。244列 --- #
    # 並びは実験102 の腕 C と同じ（241列の後ろに3列）。既定にはしない（同じ日に実験103 の5列も入れることになり、既定は下の249列）
    "all_plus_prog_listing_vol_book_shape_dd": [("progress_seasonal_pct" if g == "progress" else g)
                                                for g in ALL_GROUPS] + EXTRA_GROUPS
                                               + ["listing", "vol_factors", "fund_book", "breakout_shape", "drawdown"],
    # --- 2026-10-17 の運用者の決定（実験103 §64）。244列 + 直近の増減5列。249列 --- #
    # 並びは実験103 の腕 C と同じ（244列の後ろに5列）。2026-10-18（日曜の再学習の後）から既定（DEFAULT_PRESET）。同じ日の夕方に
    # 下の360列へ切り替えたので、249列で探索・学習した週は無い
    "all_plus_prog_listing_vol_book_shape_dd_recent": [("progress_seasonal_pct" if g == "progress" else g)
                                                       for g in ALL_GROUPS] + EXTRA_GROUPS
                                                      + ["listing", "vol_factors", "fund_book", "breakout_shape",
                                                         "drawdown", "recent_change"],
    # --- 2026-10-18 の運用者の決定（実験105 §68「入れる（2段階）」）。249列 + テクニカル指標111列。360列 --- #
    # 並びは実験105 の腕 C と同じ（249列の後ろに111列。指紋 a0638dfd0880）。2026-10-18 の夕方から既定（DEFAULT_PRESET。第2段階）
    "all_plus_prog_listing_vol_book_shape_dd_recent_tx": [("progress_seasonal_pct" if g == "progress" else g)
                                                          for g in ALL_GROUPS] + EXTRA_GROUPS
                                                         + ["listing", "vol_factors", "fund_book", "breakout_shape",
                                                            "drawdown", "recent_change", "tech_indicators"],
    "all_plus_prog_listing": [("progress_seasonal_pct" if g == "progress" else g)
                              for g in ALL_GROUPS] + EXTRA_GROUPS + ["listing"],

    # --- 決算を「変化」だけで組むセット --- #
    # 絶対水準（ROE 何%、営業利益率 何%）ではなく、
    # 前期との差分・前々期との差分・成長率・連続性で判断させる。
    # 水準は業種や事業モデルで決まる部分が大きく、
    # 「良くなっているか」とは別のことを測っている。
    "fund_delta": ["fund_growth", "fund_trend", "fund_streak", "turnaround",
                   "guidance"],
    # 会社予想を抜いた版。決算の完全性で絞ったあとも guidance だけは
    # 42〜57%欠測が残る（会社予想の開示率が低いため）。
    # 「欠測を学習させない」という主旨を徹底するとこちらになる
    "fund_delta_core": ["fund_growth", "fund_trend", "fund_streak", "turnaround"],
    # 変化だけの決算 + テクニカル。実運用に近い形
    "delta_technical": ["fund_growth", "fund_trend", "fund_streak", "turnaround",
                        "guidance", "price", "breakout", "volume", "liquidity",
                        "supply", "market"],
    "delta_core_technical": ["fund_growth", "fund_trend", "fund_streak",
                             "turnaround", "price", "breakout", "volume",
                             "liquidity", "supply", "market"],
    # その順位版
    "rank_delta_technical": ["fund_growth_rank", "fund_trend_rank",
                             "fund_streak_rank", "turnaround", "guidance_rank",
                             "price_rank", "breakout_rank", "volume_rank",
                             "liquidity_rank", "supply_rank", "market"],

    # --- 横断面正規化版（同じ日付内でのパーセンタイル順位）---
    # 株価位置の順位だけ。price_only と直接比較する
    "rank_price_only": ["price_rank"],
    # テクニカル・需給の順位版
    "rank_technical": ["price_rank", "volume_rank", "liquidity_rank",
                       "supply_rank", "market"],
    # 決算の順位版のみ
    "rank_fundamental": ["fund_level_rank", "fund_lag_rank", "fund_trend_rank",
                         "fund_streak_rank", "progress_rank"],
    # 全部の順位版。ALL_GROUPS から機械的に導出する。
    # グループ名を2箇所に手書きしていたため、`all` に足したときに追随せず
    # 列数がずれた。今度は同じ一覧から作る。
    "rank_all": [f"{g}_rank" if f"{g}_rank" in GROUPS else g for g in ALL_GROUPS],
    # 決算 + バリュエーションの順位版
    "rank_fundamental_v2": ["fund_level_rank", "fund_lag_rank", "fund_trend_rank",
                            "fund_streak_rank", "progress_rank",
                            "valuation_rank", "dividend_rank", "cashflow_rank",
                            "efficiency_rank", "guidance_rank", "turnaround"],
    # 絶対値と順位の両方（順位が絶対値に上乗せの情報を持つかを見る）
    "raw_and_rank": ["fund_level", "fund_trend", "price", "volume", "liquidity",
                     "supply", "progress", "market",
                     "fund_level_rank", "fund_trend_rank", "price_rank",
                     "volume_rank", "liquidity_rank", "supply_rank",
                     "progress_rank"],
}

#: 本番で使うプリセット。**ここが正本。**
#:
#: 2026-09-22、実験39 で 153列 -> 205列 に切り替えた（運用者の決定）。
#: 3モデルとも足切り（PR-AUC の差 > 0.0048）を超えた:
#:   lgbm 0.2735 -> 0.2818 (+0.0083)
#:   xgb  0.2637 -> 0.2749 (+0.0112)
#:   cat  0.2686 -> 0.2780 (+0.0094)
#:
#: **パラメータもこの205列で探索する**（2026-09-23、運用者の指示）。
#: 「チューニングは実際に学習するモデルの特徴量で行う。out-of-fold を
#:   最良にすることがチューニングの目的ではない」。
#: 実験39 では 205列で探索し直した腕（B2）の out-of-fold が B1（153列で
#: 探索したパラメータのまま）を下回ったが、それはバックテストの結果であって
#: 探索の列を学習と変えてよい理由にはならない。本番は B2 の形になる:
#:   research/tune_presets.txt の先頭が all_plus（LightGBM の週次探索）
#:   research/exp/e15_tune_all.py も DEFAULT_PRESET で探索（追加4モデル）
#:   train_production.py の --params は既定で --features と同じ鍵
#: 探索した列と学習する列が違えば学習を止める（tuning.tuned_mismatch）。
#:
#: 実収益（3モデル90以上、out-of-fold。B2 の形）
#:   窓平均超過 +0.50pt -> +1.46pt / SE 1.20 -> 0.76
#:   最悪の窓 -9.35pt -> -1.43pt
#:
#: 2026-09-25、205列（all_plus）-> 206列（all_plus_prog_listing）に切り替えた
#: （運用者の決定）。「精度うんぬんではなく、データのいろいろなミスがあったので、
#: 上場経過年数と進捗率は入れたほうがいい」。分離力の足切り（§7）で決めたのではない:
#:   - progress_vs_base（進捗率 − Q×25）を progress_pct に置き換える。旧の列は
#:     下期に利益が偏る会社をいつも「遅れ」と見て、四半期ごとの幅の違いもそろえて
#:     いなかった。新しい列は画面の8軸と同じ定義（前年同期の進捗で割った比率の、
#:     それより前の開示だけで付けた順位）
#:   - listing_years（一般市場に上場してからの年数。5年で打ち止め）を足す
#:   - 母集団も直す: TOKYO PRO MARKET の時期の空の行を78週の履歴に数えない
#:     （build_dataset.GENERAL_MARKET_START）
#: 実験46（ずらし0か月の窓）で PR-AUC の差（置き換え − 205列）は
#: lgbm +0.0013 / xgb +0.0010 / cat +0.0024。3モデルとも同じ向きだが足切り 0.0048 の
#: 内側。全部の結果は docs/MODEL_ADOPTION_RULES.md に記録する。
#: パラメータは週次の探索（日曜）がこの206列で探し直す。探索の結果が無いあいだ、
#: train_production.py は学習を止めて先週のモデルが残る（tuning.tuned_mismatch）
#:
#: 2026-09-26、206列（all_plus_prog_listing）-> 239列（all_plus_prog_listing_vol_book）に切り替えた
#: （運用者の決定。docs/MODEL_ADOPTION_RULES.md §20）。§7 の採否基準を「LightGBM 単独」から
#: 「3モデルのうち2つ以上で PR-AUC の改善が正（対照を上回り、上の窓が過半）」に改めた。
#:   - ボラの分解6列（実験51 §14）: lgbm +0.0010 / xgb +0.0036 / cat +0.0049
#:   - 本の第2・3章の抜け27列（実験56 §19）: lgbm −0.0005 / xgb +0.0027 / cat +0.0044
#: どちらも LightGBM は改善せず、xgb / cat は対照（列を日付内で入れ替えたもの）を上回った。
#: 運用の選定は3モデルの合議なので、2モデルの改善で採用する。239列の探索・学習は 2026-09-27（日曜）の
#: 定時の週次実行から（research/tune_presets.txt の先頭。実験57 §21 と同じ結果になった）。
#:
#: 2026-10-18、239列（all_plus_prog_listing_vol_book）-> 249列（all_plus_prog_listing_vol_book_shape_dd_recent）に切り替えた
#: （運用者の決定 2026-10-17「本番に入れる」×3。docs/MODEL_ADOPTION_RULES.md §62〜§64）。239列の後ろに:
#:   - 抜けた土台の形の2列（broken_high_age・prev_nh_ratio。build_dataset._breakout_shape。実験101）: lgbm 1.5σ の
#:     32窓の PR-AUC で C−A +0.0019（上の窓 21/32）・対照 P−A +0.0015・C−P +0.0004（SE 0.0014）
#:   - 下げの深さの3列（base_depth・pullback_depth・max_dd_120。build_dataset._drawdown。実験102）: 同じく
#:     C−A −0.0012（上の窓 15/32）・P−A −0.0008・C−P −0.0005
#:   - 直近の増減の5列（ret_1d・ret_2d・gap_open・ret_5d・vol_chg_1d。build_dataset._recent_change。実験103）: 同じく
#:     C−A +0.0021（上の窓 16/32）・P−A +0.0032・C−P −0.0012
#: 実験102・103 は §7 の1モデル分の3条件を満たさず、勧めは「入れない」だった。どれも運用者が結果を見たうえで本番に入れることを
#: 選んだ（分離力の足切りで決めたのではない）。切り替えたのは日曜 10/18 の 1.2σ の再学習（239列）が終わった後。249列の探索・
#: 学習は 土曜 10/24 の 1.5σ・1.8σ と日曜 10/25 の 1.2σ から（それまでのモデルは239列のまま、日次の予測はモデルごとに学習した
#: 列で採点する）。
#:
#: 2026-10-18 の夕方、249列 -> 360列（all_plus_prog_listing_vol_book_shape_dd_recent_tx）に切り替えた（運用者の決定
#: 2026-10-18「入れる（2段階）」・第2段階の時期「今すぐ（今週末から）」。docs/MODEL_ADOPTION_RULES.md §68）。249列の後ろに
#: テクニカル指標111列（tech_indicators。build_dataset.attach_technicals。実験105）: lgbm の32窓の PR-AUC で 1.5σ C−A +0.0016
#: （上の窓 18/32）・P−A −0.0016・C−P +0.0032・探索し直した B−A +0.0051、1.2σ C−A +0.0046（17/32）・P−A +0.0018・
#: C−P +0.0028・B−A +0.0011。§7 の1モデル分の3条件はどちらのラベルでも満たす。勧めは「1.5σ の xgb・cat でも確かめてから」、
#: 時期の勧めは「249列の再学習を1回通してから」だった。249列で探索・学習した週は無く、360列の探索・学習は 土曜 10/24 の
#: 1.5σ・1.8σ と日曜 10/25 の 1.2σ から（それまでのモデルは239列のまま、日次の予測はモデルごとに学習した列で採点する）。
# The historical 360-column preset remains reproducible for research.
LEGACY_PRESET = "all_plus_prog_listing_vol_book_shape_dd_recent_tx"
from financial_schema import COLUMNS as FINANCIAL_INPUT_COLUMNS
GROUPS["financial_inputs"] = list(FINANCIAL_INPUT_COLUMNS)
#: 373列（2026-11-04〜2026-12-18 の週次まで本番。財務の13列を足したもの）。実験の土台に名前で残す
FINANCIAL_PRESET = LEGACY_PRESET + "_financial"
PRESETS[FINANCIAL_PRESET] = PRESETS[LEGACY_PRESET] + ["financial_inputs"]
#: EDINET DB の有価証券報告書の年次の値から作る47列（research/edinet_features.py の core 40列 + 時価総額との組み合わせ7列）。
#: 年次の値は提出日の125日後から使う（本番の取り込みが各社を約4か月ごとに取り直すのに合わせる。build_dataset.EDINET_LAG_DAYS）。
#: 実験150（docs/MODEL_ADOPTION_RULES.md §124）で8本とも「下がらない」（全行の窓の C−A の z > −2）、参考の §7 は +10% の
#: lgbm・cat が満たす。運用者の選択（2026-12-13）「12/19 の週次から入れる（推奨）」で、2026-12-19（土）の週次から8本とも420列。
from edinet_features import columns as _edinet_columns
GROUPS["edinet_core_mcap"] = list(_edinet_columns("core")) + list(_edinet_columns("mcap"))
#: 420列（373列 + 有報の47列）。実験の土台に名前で残す（実験152〜158 の「列無し」はこの420列）
EDINET_PRESET = FINANCIAL_PRESET + "_edinet"
PRESETS[EDINET_PRESET] = PRESETS[FINANCIAL_PRESET] + ["edinet_core_mcap"]
#: 週次の信用残から作る8列の第2版（research/margin_weekly.py の COLUMNS_V2。build_dataset.MARGIN_WEEKLY = 2）。
#: 買い残・売り残の日数（÷20日平均出来高）・買い残÷時価総額、買い残・売り残の対称な増減率（前週比・4週前比。−2〜+2）、
#: 売りの割合の前週との差（−1〜+1）。実験158（docs/MODEL_ADOPTION_RULES.md §133・§133-1）で §7 を満たしたのは +10% の
#: lgbm・cat の2本（3本のうち2本以上で「満たす」。差は小さい）。運用者（2026-12-18）「すいません、今晩の更新から428特徴量で
#: お願いします。」で、2026-12-19（土）の週次から8本とも428列（その前の選択「12/26の週次から」を変えた）。
from margin_weekly import COLUMNS_V2 as _MARGIN_WEEKLY_V2
GROUPS["margin_weekly"] = list(_MARGIN_WEEKLY_V2)
DEFAULT_PRESET = EDINET_PRESET + "_mrgw"
PRESETS[DEFAULT_PRESET] = PRESETS[EDINET_PRESET] + ["margin_weekly"]

#: 値の定義を変えた列と、その日（予測日）。学習と予測の一致チェック（check_train_serve）は、
#: この日より前に控えた行をその列では比べない。前の定義で控えた値と新しい定義で作り直した
#: 値は一致しないのが当たり前で、食い違いの検出にならないため（控えは400日残る）。
#: 変えた理由は docs/DATA_TIMING.md
REDEFINED: Dict[str, str] = {
    # 順位の母集団を「その日までに出ていた各期の最新の版」で持つようにした（出し直しで元の版が
    # 母集団から消えなくなった）。差は最大 0.5 パーセンタイル点だが、比較は rtol 1e-6
    "progress_pct": "2026-10-02",
    # 同じ日に2件以上ある業績予想の修正を (開示日, 開示時刻, 開示番号) の順に並べ、その日の最後の
    # 開示を付けるようにした（それまでは安定でない並べ替えの偶然。build_dataset.forecast_revisions）。
    # 向きの比較相手（同じ事業年度の直前の開示）も同じ並びで決まるので、上方・下方の回数も入れる。
    # 2026-10-07 の予測から新しい作り
    "rev_pct": "2026-10-07",
    "rev_up": "2026-10-07",
    "rev_up_n_250": "2026-10-07",
    "rev_dn_n_250": "2026-10-07",
    # 値の定義ではなく元のデータを直した（日経225 ETF の 10/05 の 1:100 の分割が手元の調整後終値に未調整で、
    # 10/05〜10/16 の予測ではこの2列が −99% だった。2026-10-16 に日次バーを全期間取り直し、係数で付け直す
    # 仕組みを入れた。docs/MODEL_ADOPTION_RULES.md §61）。直した日足で予測する最初の日から比べる
    "nk225_ret_20": "2026-10-19",
    "nk225_ret_120": "2026-10-19",
    # 同じ付け直し（2026-10-16 夜）で、分割・併合のあった銘柄の過去の調整後終値も変わった。BPS・株数の前年同期比は開示日の
    # close_raw ÷ close で分割をならすので（build_dataset.add_book_ratios）、付け直す前に控えた値は作り直した値と一致しない
    # のが当たり前。2026-10-22 に行ごとに確かめた（手元の作り直しでチェックと同じ 157行中 2行・4行を再現。食い違いはすべて
    # 分割・併合のあった銘柄を 9/28〜10/16 に予測した行で、10/19 以降の行は一致。docs/MODEL_ADOPTION_RULES.md §61）
    "bps_yoy": "2026-10-19",
    "bps_yoy_p1": "2026-10-19",
    "shares_yoy": "2026-10-19",
    "shares_yoy_p1": "2026-10-19",
    # 同じ銘柄に同じ提出日の大量保有報告書が2件以上あるとき、保有割合がいちばん大きい報告書を使うようにした（それまでは
    # 安定でない並べ替えの偶然で決まり、生データの行の順番が変わると過去の行の値も変わった。extra_features.LVS_SAME_DAY。
    # 実験145・docs/MODEL_ADOPTION_RULES.md §118、docs/DATA_TIMING.md）。2026-12-14 の予測から新しい作り
    "lvs_ratio": "2026-12-14",
    "lvs_ratio_chg": "2026-12-14",
}

#: 株式分割の前後で、決算の株数・1株の値を株価と同じ単位にそろえた（build_dataset.SPLIT_UNITS。実験153・
#: docs/MODEL_ADOPTION_RULES.md §127）。運用者の選択（2026-12-14）「12/19 の週次から入れる（推奨）」で、2026-12-19（土）の
#: 学習と、その日の 12:00 の予測（12/18 の分）から新しい作り。列は実験153 で値が変わった64列（すべて変わってよい列の中）。
#: 前の作りで控えた行と、直した作りで作り直した値は、分割をまたぐ行で一致しないのが当たり前なので、12/18 以降の行だけ比べる。
#: bps_yoy・bps_yoy_p1・shares_yoy・shares_yoy_p1（上の 10/19）も、ここで 12/18 に変わる
SPLIT_UNITS_REDEFINED = (
    # 1株利益の伸び（前の期の1株利益を同じ単位に直して比べる。4四半期の和も）
    "eps_growth_q0", "eps_growth_q1", "eps_growth_q2", "eps_growth_q3",
    "eps_growth_sym_q0", "eps_growth_sym_q1", "eps_growth_sym_q2", "eps_growth_sym_q3",
    "eps_growth_chg", "eps_growth_chg1", "eps_growth_chg2", "eps_growth_chg3", "eps_growth_chg_3q",
    "eps_growth_sym_chg", "eps_growth_sym_chg1", "eps_growth_sym_chg2", "eps_growth_sym_chg3", "eps_growth_sym_chg_3q",
    "eps_growth_accel", "eps_growth_sym_accel", "eps_growth_pos_ratio", "eps_growth_sym_pos_ratio",
    "eps_growth_up_streak", "eps_growth_sym_up_streak", "eps_growth_turn",
    # 時価総額（未調整の終値 × 行の日の単位の株数）と、それで割る列
    "log_market_cap", "cap_band", "cash_mcap", "cfi_mcap", "cff_mcap", "xh_bookval_mc", "xh_net_mc",
    "ed_netcash_mcap", "ed_re_mcap", "ed_ev_ebitda", "ed_div_yield", "ed_buyback_yield", "ed_fcf_yield", "ed_xhold_mcap",
    # 利回り・倍率（1株の値 ÷ 終値、または時価総額で割る）
    "earnings_yield", "book_yield", "div_yield", "sales_yield", "cfo_yield", "fcf_yield", "psr", "per", "pbr", "peg",
    "jq_per_gap", "payout_ratio", "sustainable_growth", "sustainable_growth_chg1", "sustainable_growth_chg2",
    # 前年比（1株の値・株数どうし）と配当の伸び
    "bps_yoy", "bps_yoy_p1", "shares_yoy", "shares_yoy_p1", "div_growth_sym", "div_growth_sym_p1", "div_up",
    # 理論株価の利回り（評価用の株数）
    "tv_book_yield", "tv_earnings_yield", "tv_div_yield",
)
REDEFINED.update({c: "2026-12-18" for c in SPLIT_UNITS_REDEFINED})

#: 学習と予測の特徴量を 2009年からのデータで作るようにした（research/ext_data.py。運用者の選択 2026-12-19「予測も2009年〜で作る」。
#: docs/MODEL_ADOPTION_RULES.md §135-2）。data-raw（2016-10〜）だけで作った値と、昔の履歴まで見た値が、直近の行でも違う列
#: （その日より前の開示すべての中の順位、最後の出来事からの日数など、履歴の長さに上限の無い列）。実験160 の確かめ
#: （e160_lgbm.py --verify-base。2018-04-03 以降の同じ行）で、予測の控えを残す400日の中にも違う行があった12列。ほかに昔の行
#: だけ違う列が102本あるが（履歴が短かった頃の値）、直近の値は同じなので今までどおり全部の控えと比べる。
#: 12/18（金）の分の予測（週末に新しいモデルで出す）から 2009年〜の値で控える
EXT_DATA_REDEFINED = (
    "progress_pct",
    "days_since_divrev",
    "alert_days", "alert_slratio", "alert_shrtoutratio", "alert_longoutratio",
    "days_since_rev", "rev_up", "rev_pct",
    "base_length", "base_depth", "prev_nh_ratio",
)
REDEFINED.update({c: "2026-12-18" for c in EXT_DATA_REDEFINED})


#: プリセットごとに、グループから抜く列。
#:
#: グループを分割して表現することもできるが、liquidity を割ると
#: RAW_FOR_RANK / RANKED_GROUPS / ALL_GROUPS と既存プリセット全部を
#: 触ることになり、どれか1つ書き漏らせば黙って壊れる
#: （このリポジトリで実際に何度も起きた種類の事故）。
#: 「1列だけ抜いたセット」のためにその risk は負わない。
PRESET_DROP: Dict[str, frozenset] = {
    # cap_band も落とす。log_market_cap だけ抜いても帯が残っていては
    # 規模の情報が別の入口から戻ってきて、この対照実験が成立しない
    "all_no_cap": frozenset({"log_market_cap", "cap_band"}),
}
assert set(PRESET_DROP) <= set(PRESETS), \
    f"PRESET_DROP に未知のプリセット: {sorted(set(PRESET_DROP) - set(PRESETS))}"


def columns(preset: str) -> List[str]:
    """プリセット名から列名の一覧を返す。"""
    if preset not in PRESETS:
        raise KeyError(f"未知のプリセット: {preset}. 利用可能: {sorted(PRESETS)}")
    out: List[str] = []
    for g in PRESETS[preset]:
        out.extend(GROUPS[g])
    drop = PRESET_DROP.get(preset, frozenset())
    # 順序を保ったまま重複を除く
    seen = set()
    return [c for c in out
            if c not in drop and not (c in seen or seen.add(c))]


def signature(cols: List[str]) -> str:
    """
    列の並びの指紋（12桁）。探索したときの列と学習する列が同じかを確かめる。

    列数だけで比べると、同じ本数の別の列（入れ替え・並べ替え）を見逃す。
    並び順も学習器への入力の一部なので、並びごと比べる。
    """
    return hashlib.sha1("\n".join(cols).encode("utf-8")).hexdigest()[:12]


def group_of(col: str) -> str:
    """
    列がどのグループのものかを返す。分からなければ空文字。

    寄与分解を「地合い」「決算」のような大区分にまとめるときに使う。
    グループは重なりがある（fund_level と fund_growth は同じ列を含む）ので、
    先に見つかったほうを返す。順位版（_rank）は元のグループに寄せると
    同じ軸が二重に数えられるので、_rank グループとして別に返す。
    """
    for name, cols in GROUPS.items():
        if col in cols:
            return name
    return ""


def column_groups() -> Dict[str, str]:
    """列 -> グループ の対応をまとめて作る（毎回 group_of を回すより速い）。"""
    out: Dict[str, str] = {}
    for name, cols in GROUPS.items():
        for c in cols:
            out.setdefault(c, name)
    return out


def all_columns() -> List[str]:
    """データセットに作るべき全列。build_dataset.py が使う。

    どのプリセットからでも参照されうる列の和集合を返す。
    `columns("all")` ではないことに注意。"all" は絶対値のみのプリセットであり、
    それを使うと横断面正規化した `*_r` 列がデータセットから落ちてしまう。
    """
    out: List[str] = []
    seen = set()
    for preset in PRESETS:
        for c in columns(preset):
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


def describe(preset: str) -> str:
    groups = PRESETS[preset]
    return f"{preset} ({len(columns(preset))}列): " + " + ".join(groups)
