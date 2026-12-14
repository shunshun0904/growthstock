"""
株式分割の前後で、決算の株数と1株あたりの値を株価と同じ単位にそろえる（実験153。運用者の決定 2026-12-14）。

見つけた問題（2026-12-14、昔の学習期間の検証。docs/MODEL_ADOPTION_RULES.md §127）:
  未調整の終値は分割の権利落ち日から分割後の単位になるが、決算の株数・1株利益・1株純資産・1株配当は、その決算の
  単位のまま次の決算まで使われる。時価総額（終値 × 株数）・利回り（1株の値 ÷ 終値）・前年同期比（今の1株の値 ÷
  1年前の1株の値）が、分割の比だけずれていた。J-Quants の日々の時価総額と比べると、行の約1%が分割の比で食い違う。

単位の数え方:
  銘柄ごとに、分割の権利落ち日 E と比 r（= 1 ÷ 調整係数 AdjFactor。1株を2株は 2、2株を1株は 0.5）を並べ、
  U(d) = （E ≦ d の分割の log r の合計）とする。「d の単位」の値を「d2 の単位」に直すには
      株数       × exp(U(d2) − U(d))
      1株の値    × exp(U(d) − U(d2))
  間に分割が無ければ U は同じ値（同じ足し算の結果）なので、値には何も掛けない（今と1ビットも変わらない）。

決算の値がどの日の単位か（データで決める。2026-12-14 の実測）:
  分割の効力は基準日の翌日。基準日は権利落ち日の2営業日後（受渡し T+3。2019-07-16 からは T+2 で1営業日後）。
  よって日 B に効力が出ている分割は、権利落ち日が cutoff(B)（B 以前の最後の営業日の3営業日前。T+2 は2営業日前）
  以前のもの。決算の値の単位の候補は
      期末の単位      U(cutoff(期末))
      開示日の単位    U(cutoff(開示日))
  期末と開示日の間に分割の効力が出た決算（5,323件）では、株数は開示日の単位で書いたものが大半（期末の直前が
  権利落ちの分割 2,975件のうち 94%）で、期末の単位のまま（分割前）のものもある。どちらかは決算ごとに
      株数        前の決算の株数に近いほう（株数はふだん大きく動かない）。前が無ければ開示日の単位
      1株の値     株数と組んで合計（純資産、無ければ純利益）に合うほう。決め手が無ければ株数と同じ
      予想の配当  開示日の単位。ただし開示日の後 120日以内に分割があり、前の決算の配当（同じ単位）に分割後の
                  単位のほうが近ければ、その分割を見越した単位（予想は分割後の単位で書く会社がある。実測で
                  分割前の決算の予想配当のおよそ3割）。この見越しは分割の権利落ち日より後の行だけに使う
                  （その前の日には分割がデータに無いので、予測の時と同じにする）
  で決める。期末と開示日の間に分割が無い決算は、候補が同じなので決める必要が無い。
"""
from __future__ import annotations

import datetime as dt
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

#: 受渡しが T+2 になった日（この日以後の権利落ちは、基準日の1営業日前）
T2_FROM = np.datetime64("2019-07-16", "D")
#: 予想の値を「開示の後の分割を見越した単位」と見てよい、開示日の cutoff からの暦日数
FORECAST_LOOKAHEAD_DAYS = 120
#: 2つの候補のどちらかに決めるときの近さ（2つの候補の対数の差に対する割合。これより遠ければ決めない）
DECISIVE = 0.35
#: 分割として数える調整係数の幅（1 から log で 1% 以上離れたもの）
MIN_LOG_RATIO = np.log(1.01)

NAT = np.datetime64("NaT", "ns")


def business_days(days: Iterable[dt.date] = ()) -> np.ndarray:
    """営業日（datetime64[D] の昇順）。カレンダーが無ければ平日で数える（祝日の分だけ1日ずれることがある）。"""
    d = np.array(sorted(days), dtype="datetime64[D]")
    if len(d):
        return d
    allw = np.arange(np.datetime64("2000-01-01"), np.datetime64("2040-01-01"), dtype="datetime64[D]")
    return allw[np.is_busday(allw)]


def _ns(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(np.asarray(dates)), errors="coerce").to_numpy(dtype="datetime64[ns]")


def cutoff(dates, days: np.ndarray) -> np.ndarray:
    """
    cutoff(B)（datetime64[ns]）。日 B に効力が出ている分割の、権利落ち日の上限。B が欠測なら NaT。
    B 以前の最後の営業日から3営業日前（そこが 2019-07-16 以後になる T+2 の時代は2営業日前）。
    """
    x = _ns(dates)
    ok = ~np.isnat(x)
    out = np.full(len(x), NAT)
    if not ok.any():
        return out
    xd = x[ok].astype("datetime64[D]")
    j = np.searchsorted(days, xd, side="right") - 1
    c1 = days[np.clip(j - 2, 0, len(days) - 1)]
    c2 = days[np.clip(j - 3, 0, len(days) - 1)]
    out[ok] = np.where(c1 >= T2_FROM, c1, c2).astype("datetime64[ns]")
    return out


class Splits:
    """
    銘柄ごとの分割（権利落ち日の昇順と、log r の累積）。adj は日足（Code / Date / AdjFactor）。
    AdjFactor が無い・すべて 1 なら分割は無いものとして扱う（値は何も変わらない）。
    """

    def __init__(self, adj: Optional[pd.DataFrame]):
        self.by: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if adj is None or not len(adj) or "AdjFactor" not in adj.columns:
            return
        a = pd.DataFrame({"Code": adj["Code"].astype(str).to_numpy(), "Date": _ns(adj["Date"]),
                          "f": pd.to_numeric(adj["AdjFactor"], errors="coerce").to_numpy(dtype=float)})
        a = a[np.isfinite(a["f"]) & (a["f"] > 0) & ~np.isnat(a["Date"].to_numpy())]
        a = a.assign(lr=-np.log(a["f"].to_numpy()))
        a = a[np.abs(a["lr"]) >= MIN_LOG_RATIO]
        a = a.drop_duplicates(["Code", "Date"]).sort_values(["Code", "Date"], kind="mergesort")
        for code, g in a.groupby("Code", sort=False):
            self.by[code] = (g["Date"].to_numpy(dtype="datetime64[ns]"), np.cumsum(g["lr"].to_numpy()))

    def __bool__(self) -> bool:
        return bool(self.by)

    def index(self, codes, dates) -> np.ndarray:
        """U(d): 権利落ち日が d 以前の分割の log r の合計。分割の無い銘柄は 0。d が欠測なら NaN。"""
        codes = pd.Series(np.asarray(codes)).astype(str).to_numpy()
        d = _ns(dates)
        out = np.zeros(len(codes), dtype=float)
        out[np.isnat(d)] = np.nan
        if not self.by or not len(codes):
            return out
        pos = pd.Series(np.arange(len(codes)))
        for code, idx in pos.groupby(codes, sort=False):
            ev = self.by.get(code)
            if ev is None:
                continue
            ii = idx.to_numpy()
            dd = d[ii]
            j = np.searchsorted(ev[0], dd, side="right")
            val = np.where(j > 0, ev[1][np.maximum(j - 1, 0)], 0.0)
            val[np.isnat(dd)] = np.nan
            out[ii] = val
        return out

    def first_after(self, codes, starts, limit_days: int) -> Tuple[np.ndarray, np.ndarray]:
        """starts の後（starts < E ≦ starts + limit_days 日）の最初の権利落ち日と、その日の U。無ければ NaT / NaN。"""
        codes = pd.Series(np.asarray(codes)).astype(str).to_numpy()
        s = _ns(starts)
        e_out = np.full(len(codes), NAT)
        u_out = np.full(len(codes), np.nan)
        if not self.by or not len(codes):
            return e_out, u_out
        lim = np.timedelta64(int(limit_days), "D")
        pos = pd.Series(np.arange(len(codes)))
        for code, idx in pos.groupby(codes, sort=False):
            ev = self.by.get(code)
            if ev is None:
                continue
            ii = idx.to_numpy()
            ss = s[ii]
            j = np.searchsorted(ev[0], ss, side="right")
            has = (j < len(ev[0])) & ~np.isnat(ss)
            jj = np.minimum(j, len(ev[0]) - 1)
            e = ev[0][jj]
            has &= e <= ss + lim
            e_out[ii[has]] = e[has]
            u_out[ii[has]] = ev[1][jj[has]]
        return e_out, u_out


def convert(values, u_from, u_to, per_share: bool) -> np.ndarray:
    """
    値を「U = u_from の単位」から「U = u_to の単位」に直す。u が同じ（または欠測）行は値をそのまま返す（何も掛けない）。
    株数は × exp(u_to − u_from)、1株の値は × exp(u_from − u_to)。
    """
    v = np.asarray(values, dtype=float)
    a = np.asarray(u_from, dtype=float)
    b = np.asarray(u_to, dtype=float)
    diff = np.isfinite(a) & np.isfinite(b) & (a != b)
    if not diff.any():
        return v.copy()
    out = v.copy()
    k = (b - a) if not per_share else (a - b)
    out[diff] = v[diff] * np.exp(k[diff])
    return out


def _pick(x_log: np.ndarray, cand_a: np.ndarray, cand_b: np.ndarray, default: np.ndarray) -> np.ndarray:
    """
    x_log（観測した対数）に近い候補を選ぶ。候補が同じ・観測が無い・決め手が無い（近いほうでも 2候補の差の DECISIVE
    倍より遠い）なら default。
    """
    out = default.copy()
    gap = np.abs(cand_a - cand_b)
    ok = np.isfinite(x_log) & np.isfinite(cand_a) & np.isfinite(cand_b) & (gap > 0)
    da = np.abs(x_log - cand_a)
    db = np.abs(x_log - cand_b)
    near = np.minimum(da, db)
    ok &= near < DECISIVE * gap
    out[ok & (da < db)] = cand_a[ok & (da < db)]
    out[ok & (db <= da)] = cand_b[ok & (db <= da)]
    return out


def _num(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)


def disclosure_units(fins: pd.DataFrame, splits: Splits, days: np.ndarray) -> pd.DataFrame:
    """
    決算の行ごとに、値の単位（U）を決める。fins と同じ index・同じ行数の表を返す:
      _u_sh    株数（ShOutFY・TrShFY）の単位
      _u_ps    実績の1株の値（EPS・BPS・DivAnn）の単位
      _u_fc    予想の1株配当（FDivAnn）の単位（開示日の時点で分かること。開示日の単位）
      _c_post / _u_post   予想の1株配当を、開示の後の分割を見越した単位と見た分割の権利落ち日と、その単位の U
                          （見越していないなら NaT / NaN）。権利落ち日以後の行だけに使う
    分割の無い銘柄は、すべて開示日の単位（期末の単位と同じ値）になる。
    決め方は前の決算（同じ銘柄の、開示日・時刻の順で前）だけを見る。後の決算は見ない（その日に分かっていたことだけ）。
    """
    n = len(fins)
    out = pd.DataFrame(index=fins.index)
    if not n:
        for c in ("_u_sh", "_u_ps", "_u_fc", "_u_post", "_u_pe", "_u_dd"):
            out[c] = np.zeros(0)
        out["_c_post"] = np.array([], dtype="datetime64[ns]")
        return out
    codes = fins["Code"].astype(str).to_numpy()
    disc = _ns(fins["DiscDate"])
    pe = _ns(fins["CurPerEn"]) if "CurPerEn" in fins.columns else np.full(n, NAT)
    c_disc = cutoff(disc, days)
    c_pe = cutoff(pe, days)
    u_b = splits.index(codes, c_disc)                      # 開示日の単位
    u_a = splits.index(codes, c_pe)                        # 期末の単位
    u_a = np.where(np.isfinite(u_a), u_a, u_b)
    so = _num(fins, "ShOutFY")
    tr = _num(fins, "TrShFY")
    sh = so - np.where(np.isfinite(tr), tr, 0.0)
    fdiv = _num(fins, "FDivAnn")

    # 並び（銘柄・開示日・時刻・元の順）。前の決算だけを見るので、この順に1行ずつ決める
    t = fins["DiscTime"].astype(str).to_numpy() if "DiscTime" in fins.columns else np.full(n, "")
    order = np.lexsort((np.arange(n), t, disc.astype("int64"), codes))
    u_sh = u_b.copy()
    prev_so: Dict[str, Tuple[float, float]] = {}          # 銘柄 -> (株数, その単位)
    for i in order:
        c = codes[i]
        if u_a[i] != u_b[i] and np.isfinite(so[i]) and so[i] > 0:
            p = prev_so.get(c)
            if p is not None:
                # 候補の単位で読んだ株数を、前の決算の単位に直して比べる（株数 × exp(U前 − U候補)）
                la = np.log(so[i]) + (p[1] - u_a[i]) - np.log(p[0])
                lb = np.log(so[i]) + (p[1] - u_b[i]) - np.log(p[0])
                gap = abs(u_a[i] - u_b[i])
                if min(abs(la), abs(lb)) < DECISIVE * gap:
                    u_sh[i] = u_a[i] if abs(la) < abs(lb) else u_b[i]
        if np.isfinite(so[i]) and so[i] > 0 and np.isfinite(u_sh[i]):
            prev_so[c] = (so[i], u_sh[i])

    # 実績の1株の値: 株数と組んで合計に合う単位。x = 1株の値 × 株数 ÷ 合計 ≒ exp(U株数 − U1株)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_bps = np.log(_num(fins, "BPS") * sh / _num(fins, "ShEq"))
        x_eps = np.log(_num(fins, "EPS") * sh / _num(fins, "NP"))
    x = np.where(np.isfinite(x_bps), x_bps, x_eps)
    u_ps = u_sh - _pick(x, u_sh - u_a, u_sh - u_b, np.zeros(n))
    u_ps = np.where(np.isfinite(u_ps), u_ps, u_sh)

    # 予想の1株配当: 開示日の単位。開示の後 120日以内の分割を見越した単位のほうが、前の決算の配当に近ければそちら
    u_fc = u_b.copy()
    e_next, u_next = splits.first_after(codes, c_disc, FORECAST_LOOKAHEAD_DAYS)
    c_post = np.full(n, NAT)
    u_post = np.full(n, np.nan)
    div_act = _num(fins, "DivAnn")
    dps = np.where(np.isfinite(fdiv), fdiv, div_act)
    u_dps = np.where(np.isfinite(fdiv), u_fc, u_ps)
    prev_dps: Dict[str, Tuple[float, float]] = {}
    for i in order:
        c = codes[i]
        if np.isfinite(fdiv[i]) and fdiv[i] > 0 and np.isfinite(u_next[i]) and u_next[i] != u_fc[i]:
            p = prev_dps.get(c)
            if p is not None:
                # 候補の単位で読んだ配当を前の決算の単位に直して比べる（1株の値 × exp(U候補 − U前)）
                lb = np.log(fdiv[i]) + (u_fc[i] - p[1]) - np.log(p[0])
                le = np.log(fdiv[i]) + (u_next[i] - p[1]) - np.log(p[0])
                gap = abs(u_next[i] - u_fc[i])
                if abs(le) < abs(lb) and abs(le) < DECISIVE * gap:
                    c_post[i] = e_next[i]
                    u_post[i] = u_next[i]
        if np.isfinite(dps[i]) and dps[i] > 0 and np.isfinite(u_dps[i]):
            # 次の決算と比べるときは、その配当の本当の単位（見越していればその単位）で持つ
            prev_dps[c] = (dps[i], u_post[i] if np.isfinite(u_post[i]) else u_dps[i])
    out["_u_sh"] = u_sh
    out["_u_ps"] = u_ps
    out["_u_fc"] = u_fc
    out["_c_post"] = c_post
    out["_u_post"] = u_post
    # 今の作りの値をそのまま残してよいかの判定に使う: 期末の単位と、開示日そのもの（cutoff でない）の U
    out["_u_pe"] = u_a
    out["_u_dd"] = splits.index(codes, disc)
    return out
