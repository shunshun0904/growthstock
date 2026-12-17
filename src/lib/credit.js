/**
 * 信用取引タブの計算（表示専用）。データは stocks[].credit（scripts/credit_view.py。2026-09-25 からの日々の信用残）。
 * 値は作り直さない。行を読み、図の目盛りと表示の書式を決めるだけ。
 */
import { normalizeSupplyCode } from './supplyDemandData.js';
import { DASH, fmt, fmtInt } from './format.js';
import { orderRows } from './strategy.js';

export const finite = (v) => typeof v === 'number' && Number.isFinite(v);

/**
 * stocks[].credit の行（列の並び + 配列）を、基準日の古い順のオブジェクトにする。status が ok でなければ空。
 * 売り残の前日比（shortChg1）は1つ前の基準日の行からの増減率（実験155 の short_chg_1 と同じ定義。株数はどちらも
 * 最新の単位なので分割をまたいでもそろう）。1つ前の行が無い（直近2か月の最初の日）か、その売り残が 0 株なら出さない
 */
export function creditRows(credit) {
  if (!credit || credit.status !== 'ok' || !Array.isArray(credit.rows) || !Array.isArray(credit.columns)) return [];
  const cols = credit.columns;
  const rows = credit.rows
    .map((r) => Object.fromEntries(cols.map((c, i) => [c, Array.isArray(r) ? (r[i] ?? null) : null])))
    .filter((r) => typeof r.date === 'string' && r.date.length >= 10)
    .sort((a, b) => a.date.localeCompare(b.date))
    .map((r) => ({
      ...r,
      longAvg: finite(r.longValue) && finite(r.longShares) && r.longShares > 0 && r.longValue > 0 ? r.longValue / r.longShares : null,
      shortAvg: finite(r.shortValue) && finite(r.shortShares) && r.shortShares > 0 && r.shortValue > 0 ? r.shortValue / r.shortShares : null,
    }));
  return rows.map((r, i) => {
    const prev = i > 0 ? rows[i - 1] : null;
    const comparable = prev && finite(prev.shortShares) && prev.shortShares > 0 && finite(r.shortShares);
    return {
      ...r,
      shortPrevDate: prev ? prev.date : null,
      shortPrevShares: prev && finite(prev.shortShares) ? prev.shortShares : null,
      shortChg1: comparable ? r.shortShares / prev.shortShares - 1 : null,
    };
  });
}

/**
 * 棒の図の目盛りの範囲。極端な日（小さな売り残からの急増など。実データで +3,800% を超える日がある）に目盛りを
 * 合わせると、ほかの日の棒がつぶれる。四分位の外へ四分位範囲の k 倍までに収め、それを越える日だけを端で切る。
 * 0 は必ず含める。四分位範囲が 0（ほとんど同じ値）なら全体の範囲を使う
 */
export function robustRange(values, k = 3) {
  const v = values.filter(finite).sort((a, b) => a - b);
  if (!v.length) return { lo: 0, hi: 0 };
  const q = (p) => {
    const i = (v.length - 1) * p;
    const a = Math.floor(i);
    const b = Math.ceil(i);
    return v[a] + (v[b] - v[a]) * (i - a);
  };
  const q1 = q(0.25);
  const q3 = q(0.75);
  const iqr = q3 - q1;
  const lo = iqr > 0 ? Math.max(v[0], q1 - k * iqr) : v[0];
  const hi = iqr > 0 ? Math.min(v[v.length - 1], q3 + k * iqr) : v[v.length - 1];
  return { lo: Math.min(0, lo), hi: Math.max(0, hi) };
}

/** 売り残の前日比のタイルの添え書き（何と比べたか。比べられないときはその理由） */
export function shortChangeNote(row) {
  if (!row) return null;
  if (!row.shortPrevDate) return '前の基準日は表示の期間より前';
  if (finite(row.shortChg1)) return `前の基準日 ${row.shortPrevDate} から`;
  if (row.shortPrevShares === 0) return `前の基準日 ${row.shortPrevDate} の売り残が 0株`;
  return `前の基準日 ${row.shortPrevDate} の売り残が無い`;
}

/** stocks[].credit の日足（priceColumns + prices）を、日付の古い順のオブジェクトにする。値段の欠けた日は落とす */
export function creditPrices(credit) {
  if (!credit || !Array.isArray(credit.prices) || !Array.isArray(credit.priceColumns)) return [];
  const cols = credit.priceColumns;
  return credit.prices
    .map((r) => Object.fromEntries(cols.map((c, i) => [c, Array.isArray(r) ? (r[i] ?? null) : null])))
    .filter((r) => typeof r.date === 'string' && ['open', 'high', 'low', 'close'].every((k) => finite(r[k]) && r[k] > 0))
    .sort((a, b) => a.date.localeCompare(b.date));
}

/**
 * 図と表の日付の軸（日足の日と信用残の基準日を合わせた1本）。行は { date, candle, credit }。
 * 最新の日は日足だけ（信用残は翌営業日に公表）、約定の無い日は信用残だけ、になることがある。
 */
export function creditTimeline(credit) {
  const byDate = new Map();
  const at = (date) => {
    if (!byDate.has(date)) byDate.set(date, { date, candle: null, credit: null });
    return byDate.get(date);
  };
  for (const p of creditPrices(credit)) at(p.date).candle = p;
  for (const r of creditRows(credit)) at(r.date).credit = r;
  return [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date));
}

export const creditStatus = (stock) => stock?.credit?.status ?? null;

/**
 * 選べる銘柄。運用者の依頼（2026-12-17）「推論対象銘柄かつブレイク予測タブのランキング順のほうが実用的です。（上のほうが最近に
 * 予測された銘柄）」→ 選択「予測日ごとに順位を添える」。ブレイク予測の候補だけ（手で足した銘柄は出さない）を、予測日の新しい順、
 * 同じ日の中はブレイク予測の一覧と同じ順（strategy.js の orderRows。規則の3本の百分位の最小が高い順）に並べる。2日以上候補に
 * なった銘柄は新しい日に1回だけ。信用残は同じ番号の stocks の行（同じ番号が2つあればデータがある方）から取る。
 * 各行に predDate（予測日）・predOrder（その日の一覧の順位）・predN（その日の候補の数）を足す（元の行は変えない）。
 */
export function creditChoices(stocks = [], candidates = []) {
  const key = (s) => normalizeSupplyCode(s.jqCode || s.code) || String(s.jqCode || s.code);
  const byCode = new Map();
  for (const s of Array.isArray(stocks) ? stocks : []) {
    if (!s || !(s.jqCode || s.code)) continue;
    const k = key(s);
    const prev = byCode.get(k);
    if (!prev || (creditStatus(prev) !== 'ok' && creditStatus(s) === 'ok')) byCode.set(k, s);
  }
  const list =(Array.isArray(candidates) ? candidates : []).filter((c) => c && typeof c.date === 'string' && (c.jqCode || c.code));
  const days = [...new Set(list.map((c) => c.date))].sort().reverse();
  const seen = new Set();
  const out = [];
  for (const day of days) {
    const rows = orderRows(list.filter((c) => c.date === day));
    for (const c of rows) {
      const k = key(c);
      if (seen.has(k)) continue;
      seen.add(k);
      const s = byCode.get(k);
      out.push({ ...(s || { ...c, id: `pred:${k}` }), predDate: day, predOrder: c.order, predN: rows.length });
    }
  }
  return out;
}

/** プルダウンの見出し（予測日ごと）。creditChoices の並びのまま、続く同じ予測日をまとめる */
export function creditGroups(choices = []) {
  const groups = [];
  for (const s of choices) {
    const last = groups[groups.length - 1];
    if (last && last.date === s.predDate) last.items.push(s);
    else groups.push({ date: s.predDate, n: s.predN, items: [s] });
  }
  return groups;
}

/** 目盛りの刻み（1・2・5 × 10 の累乗） */
export function niceStep(range, count = 4) {
  const raw = Math.abs(range) / Math.max(1, count);
  if (!(raw > 0)) return 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  return (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
}

/** 線形の目盛り。include の値（0 など）を必ず範囲に入れる */
export function linearTicks(values, { include = [], count = 4 } = {}) {
  const v = [...values.filter(finite), ...include.filter(finite)];
  if (!v.length) return { min: 0, max: 1, ticks: [0, 1] };
  let lo = Math.min(...v);
  let hi = Math.max(...v);
  if (lo === hi) {
    const pad = Math.abs(lo) * 0.1 || 1;
    lo -= pad;
    hi += pad;
  }
  const step = niceStep(hi - lo, count);
  const min = Math.floor(lo / step) * step;
  const max = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let t = min; t <= max + step / 2; t += step) ticks.push(Number(t.toPrecision(12)));
  return { min, max, ticks };
}

/** 対数の目盛り（正の値だけ）。1・2・5 の刻みで、多すぎれば 10 の累乗だけ */
export function logTicks(values, { include = [] } = {}) {
  const v = [...values, ...include].filter((x) => finite(x) && x > 0);
  if (!v.length) return { min: 0.5, max: 2, ticks: [0.5, 1, 2] };
  let lo = Math.min(...v) / 1.2;
  let hi = Math.max(...v) * 1.2;
  if (hi / lo < 4) {
    const mid = Math.sqrt(lo * hi);
    lo = mid / 2;
    hi = mid * 2;
  }
  const ticks = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e += 1) {
    for (const m of [1, 2, 5]) {
      const t = Number((m * 10 ** e).toPrecision(12));
      if (t >= lo && t <= hi) ticks.push(t);
    }
  }
  const sparse = ticks.length > 7 ? ticks.filter((t) => Math.abs(Math.log10(t) - Math.round(Math.log10(t))) < 1e-9) : ticks;
  return { min: lo, max: hi, ticks: sparse.length >= 2 ? sparse : ticks };
}

/** 月の初めの営業日の位置（横軸の目盛り）。年が変わる月は年も書く */
export function monthTicks(dates) {
  const out = [];
  let prev = null;
  dates.forEach((d, i) => {
    const ym = d.slice(0, 7);
    if (ym !== prev) {
      if (prev !== null) {
        const [y, m] = ym.split('-').map(Number);
        out.push({ index: i, label: m === 1 ? `${y}年1月` : `${m}月` });
      }
      prev = ym;
    }
  });
  return out;
}

/** 株数の単位（目盛りの最大で決める） */
export function sharesUnit(max) {
  if (finite(max) && max >= 1e8) return { div: 1e8, label: '億株' };
  if (finite(max) && max >= 1e4) return { div: 1e4, label: '万株' };
  return { div: 1, label: '株' };
}

/** 金額の単位（目盛りの最大で決める） */
export function yenUnit(max) {
  if (finite(max) && max >= 1e8) return { div: 1e8, label: '億円' };
  return { div: 1e6, label: '百万円' };
}

export const pct = (v, digits = 1) => (finite(v) ? `${v > 0 ? '+' : ''}${fmt(v * 100, digits)}%` : DASH);
export const ratioText = (v) => (finite(v) ? (v >= 100 ? `${fmtInt(v)}倍` : `${fmt(v, 2)}倍`) : DASH);
export const sharesText = (v) => (finite(v) ? `${fmtInt(v)}株` : DASH);
export function yenText(v) {
  if (!finite(v)) return DASH;
  if (Math.abs(v) >= 1e8) return `${fmt(v / 1e8, 2)}億円`;
  if (Math.abs(v) >= 1e6) return `${fmt(v / 1e6, 1)}百万円`;
  return `${fmtInt(v)}円`;
}
export const priceText = (v) => (finite(v) ? `${fmt(v, v >= 1000 ? 0 : 1)}円` : DASH);

/** 目盛りの数字（単位は軸の見出しに書く） */
export function tickText(v, kind, unit) {
  if (!finite(v)) return '';
  if (kind === 'pct') return `${v > 0 ? '+' : ''}${Number((v * 100).toPrecision(6))}%`;
  if (kind === 'ratio') return v >= 1 ? `${Number(v.toPrecision(6))}` : `${Number(v.toPrecision(3))}`;
  const x = v / (unit?.div || 1);
  return Number(x.toPrecision(6)).toLocaleString('ja-JP', { maximumFractionDigits: 2 });
}

/** 最新の行（損益率か株数のある最後の基準日） */
export function latestRow(rows) {
  for (let i = rows.length - 1; i >= 0; i -= 1) {
    const r = rows[i];
    if (finite(r.longShares) || finite(r.shortShares)) return r;
  }
  return null;
}
