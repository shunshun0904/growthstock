#!/usr/bin/env python3
"""
生データの保存と差分取得の管理。

J-Quants からの全期間取得は約2.5時間かかる。毎回取り直すのは無駄なので、
取得済みの生データを GitHub Release に置き、次回は**まだ取っていない日だけ**を取る。

  初回        : 2.5時間（変わらない）
  日次更新    : 約5秒（1営業日ぶんのみ）
  定義の再検証: 0秒（取得不要）

保存先は GitHub Release（タグ `data-raw`）。外部の認証情報が不要で永続する。
アップロード/ダウンロードは Actions の `gh` CLI が行い、
本モジュールは「どの日を取得済みか」を manifest で管理する。
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
from typing import Dict, Iterable, List, Optional, Set

MANIFEST_NAME = "manifest.json"

#: manifest で「取得済みの日」を管理するデータ種別。
#: master は日付ごとの蓄積ではなく毎回最新に上書きするため、ここには含めない。
KINDS = ("bars", "fins", "margin", "topix", "indices", "master_hist")


def manifest_path(data_dir: str) -> str:
    return os.path.join(data_dir, MANIFEST_NAME)


def load_manifest(data_dir: str) -> Dict[str, Dict]:
    """
    取得済みの日付を記録した manifest を読む。無ければ空で返す。

    「その日を取得しに行ったか」を記録する（行数ではなく）。
    財務のようにその日に開示が0件でも「取得済み」であり、再取得の必要はないため。
    公表前に叩いてしまった日だけは例外扱いにする（confirmed_days）。
    """
    p = manifest_path(data_dir)
    if not os.path.exists(p):
        return {k: {"fetched_days": []} for k in KINDS}
    with open(p, encoding="utf-8") as fh:
        m = json.load(fh)
    for k in KINDS:
        m.setdefault(k, {"fetched_days": []})
    return m


def save_manifest(data_dir: str, manifest: Dict[str, Dict]) -> None:
    os.makedirs(data_dir, exist_ok=True)
    for k in KINDS:
        days = sorted(set(manifest.get(k, {}).get("fetched_days", [])))
        manifest[k] = {"fetched_days": days, "count": len(days),
                       "from": days[0] if days else None,
                       "to": days[-1] if days else None}
    # master は日付リストを持たない（毎回最新に上書き）ので、そのまま残す
    manifest["updatedAt"] = dt.datetime.now(dt.timezone.utc).isoformat()
    with open(manifest_path(data_dir), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)


def fetched_days(manifest: Dict[str, Dict], kind: str) -> Set[str]:
    return set(manifest.get(kind, {}).get("fetched_days", []))


def missing_days(manifest: Dict[str, Dict], kind: str,
                 candidates: Iterable[dt.date]) -> List[dt.date]:
    """まだ取得していない営業日だけを返す。"""
    have = fetched_days(manifest, kind)
    return [d for d in candidates if d.isoformat() not in have]


def mark_fetched(manifest: Dict[str, Dict], kind: str, days: Iterable[dt.date]) -> None:
    cur = set(manifest.setdefault(kind, {"fetched_days": []})["fetched_days"])
    cur.update(d.isoformat() for d in days)
    manifest[kind]["fetched_days"] = sorted(cur)


#: 「その日ぶんがまだ公表されていないかもしれない」とみなす日数。
#: 当日を1日目と数えるので、1 は「当日だけ」の意味。
#:
#: 取得済みの記録は**行数ではなく「叩きに行ったか」**で付けている
#: （開示0件の日を毎回叩き直さないため）。だが公表前に叩いた日まで
#: それで記録すると、**その日のデータは二度と取りに行かない**。
#: missing_days は「候補 − 記録」なので、一度記録した日は候補から消える。
#:
#: 取り込みを 21:30 JST から 16:05 JST に前倒ししたことで、これが
#: 実害になった。実測（research/probe_update_time.py, 2026-09-18）:
#:
#:   bars / master_hist  16:00 までに出ている（初回ポーリング時点で既にあり）
#:   indices / topix     16:30
#:   fins                18:00
#:   margin              週次。金曜ぶんが翌週に出る（20:30 までには出ない）
#:
#: margin だけ長いのは、これが既に起きていたため。Release の保存データを
#: 確認すると、記録は 2026-09-14 まであるのに実データは 2026-08-28 が
#: 最後だった（2026-09-18 時点）。公表前に叩いた週が取得済みとして
#: 記録され、そのまま失われている。戻すには --forget を使う。
PUBLISH_LAG_DAYS = {
    "bars": 1,
    "indices": 1,
    "topix": 1,
    "fins": 1,
    "master_hist": 1,
    "margin": 10,   # 営業日3日ぶんの公表ラグ＋連休ぶんの余裕
    # 日次の信用残（jq_bulk.DAILY_KINDS の margindaily）。基準日の翌営業日に公表（実測: 基準日から1〜4暦日）。
    # 年末年始の連休でも0件のまま取得済みにしないよう余裕を持つ
    "margindaily": 7,
}
DEFAULT_PUBLISH_LAG_DAYS = 1


def confirmed_days(kind: str, requested: Iterable[dt.date],
                   got: Iterable[dt.date], today: dt.date) -> List[dt.date]:
    """
    叩きに行った日のうち、**取得済みとして記録してよい日**だけを返す。

    行が取れた日は当然よい。取れなかった日は「本当に0件」か
    「まだ公表されていない」かを区別できないので、公表ラグの中に
    入っている日は記録しない（次回また取りに行く）。

    公表ラグを過ぎても0件なら、それは本当に0件（祝日・開示なし）なので
    記録する。ここで記録しないと、その日を永久に叩き続けることになる。
    """
    lag = PUBLISH_LAG_DAYS.get(kind, DEFAULT_PUBLISH_LAG_DAYS)
    have = {d for d in got}
    return [d for d in requested
            if d in have or (today - d).days >= lag]


def forget_days(manifest: Dict[str, Dict], kind: str,
                since: Optional[dt.date] = None) -> List[str]:
    """
    取得記録だけを外す。**保存済みの parquet は消さない。**

    `reset_kind` は保存データごと消して全期間を取り直す。公表前に叩いて
    しまった数日を取り直したいだけのときには重すぎるうえ、取り直しの
    途中で落ちると保存データが欠けたまま残る。

    こちらは記録を外すだけなので、次の差分取得が同じ日を取りに行き、
    `merge_into_years` が既存ファイルに上書きマージする。取れなければ
    現状のまま何も変わらない。外した日のリストを返す。
    """
    cur = sorted(fetched_days(manifest, kind))
    keep, dropped = [], []
    for d in cur:
        if since is None or dt.date.fromisoformat(d) >= since:
            dropped.append(d)
        else:
            keep.append(d)
    manifest.setdefault(kind, {})["fetched_days"] = keep
    return dropped


def summarize(manifest: Dict[str, Dict]) -> str:
    lines = []
    for k in KINDS:
        d = manifest.get(k, {})
        days = d.get("fetched_days", [])
        if days:
            lines.append(f"  {k:<8} {len(days):>5}日  {days[0]} 〜 {days[-1]}")
        else:
            lines.append(f"  {k:<8} {'0':>5}日  (未取得)")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 年別ファイルへの分割保存
# --------------------------------------------------------------------------- #

def reset_kind(data_dir: str, manifest: Dict[str, Dict], kind: str) -> List[str]:
    """
    ある種別の保存済みデータと取得記録を消す。

    列を増やしたときに使う。取得済みの parquet には新しい列が入っていないが、
    manifest 上は「取得済み」なので incremental では永久に取り直されない。
    その状態を解消するために、その種別だけを取得前の状態に戻す。

    他の種別（株価など）には触らない。株価は取り直すと数時間かかる。
    """
    removed = []
    for path in sorted(glob.glob(os.path.join(data_dir, f"{kind}_*.parquet"))):
        os.remove(path)
        removed.append(os.path.basename(path))
    manifest.pop(kind, None)
    return removed


def year_path(data_dir: str, kind: str, year: int) -> str:
    return os.path.join(data_dir, f"{kind}_{year}.parquet")


#: 年別ファイルにマージするとき「同じ行」とみなすキー（種別ごと）。
#:
#: 2026-09-24 まで全種別で (日付列, Code) を使っていて、同じ日に同じ銘柄の行が
#: 複数あるデータを黙って1行に潰していた。取り込みと同じ引数で8日ぶんを叩いた
#: 実測（research/probe_dedupe_keys.py）で捨てていた割合は、業種別の空売り比率
#: 97%（銘柄の列が無いので「同じ日」で潰れ、1日34行が1行になっていた）、大量保有
#: 報告書 15%、大株主 8%、決算発表予定 6%、決算 3%。
#:
#: どのキーも API の応答で一意になることを実測で確かめたもの。**ここに無い種別は
#: 保存しない**（KeyError）。種別を足したら、ここにキーを書いてテストで確かめる。
#: 一意かどうかは**日をまたいで**確かめる（probe_dedupe_keys.py --span）。EDINET の
#: 3種別は最初 DocId にしていたが、同じ文書が別の提出日でも出る（大株主で612文書）ため、
#: 全期間の取り直しで下の「保存しない」が働いて止まった。提出日を足して一意になる
#: （問い合わせた日と提出日が常に一致し、1日の中では DocId が一意なので）。
#: None は行そのもの（全列）で見分ける。報告に ID が無い空売り残高報告は、
#: 同じ報告者・同じ計算日でも比率の違う行があり、どの列の組でも一意にならない。
ROW_KEYS: Dict[str, Optional[List[str]]] = {
    "bars": ["Date", "Code"],
    "fins": ["DiscNo"],
    "margin": ["Date", "Code"],
    "topix": ["Date"],
    "indices": ["Date", "Code"],
    "master_hist": ["Date", "Code"],
    "valuation": ["Date", "Code"],
    "shortratio": ["Date", "S33"],
    # 行そのもの（全列）。(PubDate, Code) は8日ぶんの実測では一意だったが、全期間の
    # 取り直しで 808行が重なり、保存を止めた（2026-09-24。同じ日・同じ銘柄に中身の違う
    # 規制の行が複数ある）。一意になる列の組を全期間で確かめるまでは、まったく同じ行
    # だけを1行にする
    "marginalert": None,
    "earndate": ["PubDate", "Code", "FQName", "SchDate"],
    "lvshld": ["DocId", "SubDate"],
    "mjrshld": ["DocId", "SubDate"],
    "xhold": ["DocId", "SubDate"],
    "shortsale": None,
    # 日次の信用残。(Date, Code) で一意（2026-09-25〜11-30 の 187,096行で重なり 0。保管の一括ファイルで確かめた）
    "margindaily": ["Date", "Code"],
}


def _comparable(df):
    """入れ子の列（list / dict / ndarray）を文字列にした写し。行の比較だけに使う。"""
    import numpy as np

    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object and out[c].map(
                lambda v: isinstance(v, (list, dict, tuple, np.ndarray))).any():
            out[c] = out[c].map(lambda v: repr(v.tolist() if isinstance(v, np.ndarray) else v))
    return out


def _is_id_column(name: str) -> bool:
    """識別子の列（Code / *Code / DocId）。jq_bulk._is_id_column と同じ決め方。"""
    return name == "DocId" or name.endswith("Code")


def _as_id_str(s):
    """識別子を文字列にそろえる。数値で来た "72030" は小数点なしの "72030" に（72030.0 にしない）。"""
    import numpy as np
    import pandas as pd

    def one(x):
        if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA:
            return None
        if isinstance(x, (bool, np.bool_)):
            return str(x)
        if isinstance(x, (int, np.integer)):
            return str(int(x))
        if isinstance(x, (float, np.floating)) and float(x).is_integer():
            return str(int(x))
        return str(x)
    return s.map(one).astype("string")


def align_id_columns(old, new):
    """
    保存済み（old）と今回（new）で識別子の列の型が違えば、両方とも文字列にそろえる。

    実測（2026-10-08〜09）: 大株主・政策保有の Code が、行数の少ない日に数値列で来て
    （jq_bulk._sanitize が直す前の作り）、文字列の保存済みと concat した列に str と int が
    混ざり parquet が書けなかった。取り込み側で直したうえで、ここでも型をそろえておく
    （どちらかが数値のまま保存されていても、次の取り込みで壊れない）。
    """
    for c in new.columns:
        if c in old.columns and _is_id_column(c) and str(old[c].dtype) != str(new[c].dtype):
            old = old.copy()
            new = new.copy()
            old[c] = _as_id_str(old[c])
            new[c] = _as_id_str(new[c])
    return old, new


def row_key(kind: str, df) -> List[str]:
    """その種別の行のキー（列名の並び）。登録が無い・列が無いなら例外。"""
    if kind not in ROW_KEYS:
        raise KeyError(f"{kind}: 行のキーが決まっていない（data_store.ROW_KEYS に足す）")
    key = ROW_KEYS[kind]
    if key is None:
        return list(df.columns)
    missing = [c for c in key if c not in df.columns]
    if missing:
        raise KeyError(f"{kind}: キーの列が無い {missing}（列: {list(df.columns)[:12]}）")
    return list(key)


def merge_into_years(data_dir: str, kind: str, new_df, date_col: str = "Date") -> List[str]:
    """
    新しく取得したデータを年別 parquet にマージする。

    年で分けるのは、更新時に触るファイルを最小限にするため
    （今年ぶんだけ書き換えれば済み、過去年は再アップロード不要）。

    同じキーの行は後勝ち（訂正を反映）。キーは種別ごと（ROW_KEYS）。
    **今回取った行どうしでキーが重なり、ほかの列が違うなら保存しない**
    （ValueError）。キーの決め方が誤っていて、別々の行を潰すことになるため。
    まったく同じ行の重なりは1行にする。
    """
    import pandas as pd

    if new_df is None or len(new_df) == 0:
        return []
    df = new_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    key = row_key(kind, df)

    cmp_new = _comparable(df)
    df = df.loc[~cmp_new.duplicated()]                     # まったく同じ行は1行に
    cmp_new = cmp_new.loc[df.index]
    clash = cmp_new.duplicated(subset=key, keep=False)
    if clash.any():
        raise ValueError(
            f"{kind}: 今回取った行の中でキー {key} が重なり、ほかの列が違う行が "
            f"{int(clash.sum())}行ある。別々の行を潰すことになるので保存しない"
            f"（data_store.ROW_KEYS を見直す）")

    written: List[str] = []
    for year, part in df.groupby(df[date_col].dt.year):
        p = year_path(data_dir, kind, int(year))
        if os.path.exists(p):
            old = pd.read_parquet(p)
            old[date_col] = pd.to_datetime(old[date_col])
            old, part = align_id_columns(old, part)
            part = pd.concat([old, part], ignore_index=True)
        # 同じキーの行は後勝ち（訂正を反映）
        cmp = _comparable(part)
        part = part.loc[~cmp.duplicated(subset=key, keep="last")]
        order = [c for c in (date_col, "Code") if c in part.columns]
        part = part.sort_values(order, kind="stable").reset_index(drop=True)
        part.to_parquet(p, index=False, compression="zstd")
        written.append(p)

    return written

# --------------------------------------------------------------------------- #
# 分割・併合の後の調整後の値の付け直し
# --------------------------------------------------------------------------- #

#: 分割・併合の係数の列（J-Quants の AdjFactor）。権利落ち日の行に入り、その日より前の行の株価に掛ける
#: （1:2 の分割なら 0.5、10:1 の併合なら 10）。係数が無い行（NaN）は 1 とみなす
FACTOR_COL = "AdjFactor"
#: 調整後の列 -> 素の列。株価は係数を掛け、出来高は割る
ADJ_PRICE = {"AdjO": "O", "AdjH": "H", "AdjL": "L", "AdjC": "C"}
ADJ_VOLUME = {"AdjVo": "Vo"}


def split_codes(df) -> List[str]:
    """係数が 1 でない行（分割・併合の権利落ち日）のある銘柄。"""
    import pandas as pd

    if df is None or not len(df) or FACTOR_COL not in df.columns or "Code" not in df.columns:
        return []
    f = pd.to_numeric(df[FACTOR_COL], errors="coerce")
    hit = f.notna() & (f > 0) & (f != 1.0)
    return sorted(df.loc[hit, "Code"].astype(str).str.strip().unique().tolist())


def cumulative_factor(df):
    """
    行ごとの「その日より後の分割・併合の係数の積」（銘柄ごと、日付の昇順）。
    調整後の株価 = 素の株価 × この値。係数は権利落ち日の行にあり、その日自身の行には掛けない。
    """
    import numpy as np
    import pandas as pd

    f = pd.to_numeric(df[FACTOR_COL], errors="coerce") if FACTOR_COL in df.columns else pd.Series(np.nan, index=df.index)
    f = f.where(f.notna() & (f > 0), 1.0).astype(float)
    order = df.sort_values(["Code", "Date"], kind="stable").index
    fo = f.loc[order]
    codes = df.loc[order, "Code"]
    # 包含の累積積（その日まで）と銘柄の総積から、「その日より後」の積を出す
    upto = fo.groupby(codes, sort=False).cumprod()
    total = fo.groupby(codes, sort=False).transform("prod")
    cum = (total / upto).reindex(df.index)
    return cum


def readjust_bars(df):
    """
    調整後の列（AdjO/AdjH/AdjL/AdjC/AdjVo）を、素の値と係数から作り直す。

    差分で取り足した日次バーは、取得した時点の違いで AdjC ÷ C の比が食い違う（分割の前に取った行は未調整の
    まま）。係数の列があれば、どの行もその日より後の係数の積で揃えられる。素の値が無い行は元のまま。
    戻り値: (作り直した DataFrame, info)。info は行数・係数のある銘柄数・AdjC が変わった行数・変わった行の相対差の最大。
    """
    import numpy as np
    import pandas as pd

    out = df.copy()
    info = {"rows": int(len(out)), "codes_with_factor": 0, "changed": 0, "max_rel_diff": 0.0}
    if not len(out) or FACTOR_COL not in out.columns:
        return out, info
    out["Date"] = pd.to_datetime(out["Date"])
    cum = cumulative_factor(out)
    info["codes_with_factor"] = len(split_codes(out))
    before = pd.to_numeric(out["AdjC"], errors="coerce") if "AdjC" in out.columns else None
    for adj, raw in ADJ_PRICE.items():
        if raw in out.columns:
            r = pd.to_numeric(out[raw], errors="coerce")
            new = r * cum
            old = pd.to_numeric(out[adj], errors="coerce") if adj in out.columns else pd.Series(np.nan, index=out.index)
            out[adj] = new.where(r.notna(), old)
    for adj, raw in ADJ_VOLUME.items():
        if raw in out.columns:
            r = pd.to_numeric(out[raw], errors="coerce")
            new = r / cum
            old = pd.to_numeric(out[adj], errors="coerce") if adj in out.columns else pd.Series(np.nan, index=out.index)
            out[adj] = new.where(r.notna(), old)
    if before is not None and "AdjC" in out.columns:
        after = pd.to_numeric(out["AdjC"], errors="coerce")
        both = before.notna() & after.notna() & (before != 0)
        rel = ((after - before).abs() / before.abs()).where(both, 0.0)
        changed = rel > 1e-9
        info["changed"] = int(changed.sum())
        info["max_rel_diff"] = float(rel.max()) if len(rel) else 0.0
    return out, info


def readjust_store(data_dir: str, codes: Iterable[str]) -> List[str]:
    """
    年別ファイルに保存した日次バーのうち、指定の銘柄の調整後の値を全期間で作り直す。
    分割・併合の係数が来た日に呼ぶ（jq_bulk の差分取得）。値が変わった年のファイルだけ書き換え、その一覧を返す。
    """
    import numpy as np
    import pandas as pd

    codes = sorted({str(c).strip() for c in codes})
    if not codes:
        return []
    paths = sorted(glob.glob(os.path.join(data_dir, "bars_*.parquet")))
    parts = []
    for p in paths:
        d = pd.read_parquet(p)
        if "Code" not in d.columns:
            continue
        sel = d[d["Code"].astype(str).str.strip().isin(codes)].copy()
        if len(sel):
            sel["_path"] = p
            parts.append(sel)
    if not parts:
        return []
    sub = pd.concat(parts, ignore_index=True)
    sub["Date"] = pd.to_datetime(sub["Date"])
    fixed, _ = readjust_bars(sub)
    written: List[str] = []
    cols = [c for c in list(ADJ_PRICE) + list(ADJ_VOLUME) if c in fixed.columns]
    for p, grp in fixed.groupby("_path", sort=False):
        d = pd.read_parquet(p)
        d["Date"] = pd.to_datetime(d["Date"])
        key = d["Code"].astype(str).str.strip() + "|" + d["Date"].dt.strftime("%Y-%m-%d")
        gkey = grp["Code"].astype(str).str.strip() + "|" + grp["Date"].dt.strftime("%Y-%m-%d")
        pos = pd.Series(d.index, index=key)
        pos = pos[~pos.index.duplicated(keep="last")]
        idx = pos.reindex(gkey).to_numpy()
        ok = pd.notna(idx)
        if not ok.any():
            continue
        idx = idx[ok].astype(int)
        changed = False
        for c in cols:
            new = pd.to_numeric(grp.loc[ok, c], errors="coerce").to_numpy(dtype=float)
            old = pd.to_numeric(d.loc[idx, c], errors="coerce").to_numpy(dtype=float)
            # 浮動小数点の端数（J-Quants の丸めと掛け算の差）だけなら書き換えない。2026-10-16 の全期間の取り直しでは
            # 等号の比較で 11 ファイル全部を書き換えていた
            same = np.isclose(old, new, rtol=1e-9, atol=1e-9) | (np.isnan(old) & np.isnan(new))
            if (~same).any():
                d.loc[idx, c] = np.where(same, old, new)
                changed = True
        if changed:
            d.to_parquet(p, index=False, compression="zstd")
            written.append(p)
    return written
