import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  creditChoices, creditGroups, creditRows, creditStatus, creditTimeline, finite, latestRow, linearTicks, logTicks, monthTicks, pct,
  priceText, ratioText, robustRange, sharesText, sharesUnit, shortChangeNote, tickText, yenText, yenUnit,
} from '../lib/credit.js';
import { fmtDate } from '../lib/format.js';

/*
 * 信用取引タブ（運用者の依頼 2026-12-17。ブレイク予測の右）。候補ごとに、直近2か月の日足（ローソク足）と、日々の信用残
 * （株数・金額）・買い方と売り方の評価損益率・信用倍率の推移。株価の図には買い・売りの平均建値の線を重ねる（同日の続きの依頼
 * 「日次の株価自体も載せて欲しい」「直近2ヶ月のみで良い」→ 選択「ローソク足」「平均建値の線を重ねる」）。
 * 実験155（docs/MODEL_ADOPTION_RULES.md §130-1）の後、運用者の依頼「有意差ありと出た2つの変数の推移のグラフを載せて」
 * 「推移のグラフは全部、株価と重ねて」→ 選択「右に株価の目盛り」「棒」: 売り残の前日比の棒の図を足し、2枚目からの図すべてに
 * 株価（終値）の灰色の線を右の目盛りで重ねる。
 * 銘柄の並び（運用者の依頼 2026-12-17「推論対象銘柄かつブレイク予測タブのランキング順のほうが実用的です。（上のほうが最近に
 * 予測された銘柄）」→ 選択「予測日ごとに順位を添える」）: ブレイク予測の候補だけを、予測日の新しい順・同じ日の中はブレイク予測の
 * 一覧の順に並べ、プルダウンは予測日ごとの見出しの下に「n位 コード 銘柄名」で出す（src/lib/credit.js の creditChoices）。
 * 開いたときは並びの一番上（信用残のデータがある最初の銘柄）を出し、ほかのタブで選んだ銘柄には合わせない（選択「並びの一番上」）。
 * データは stocks[].credit（scripts/credit_view.py。日次の更新で作る）。推定は無い（本物の公表値だけ）。
 * 予測モデルの学習・推論とは独立した表示。
 */

// 2系列の区別の色（dataviz の検証済みの順。カード #141b2b で 3:1 以上・色覚の差 ΔE 26.8）。信用倍率は紫（株価の灰色の線と
// 見分けるため。2026-12-17 に中立の灰色から替えた。青・橙・紫は色覚の差 ΔE 21.8 以上・3:1 以上）。
// ローソク足と、各図に重ねる株価の線は色を使わない灰色（運用者の選択 2026-12-17「右に株価の目盛り」。右の目盛りも同じ灰色）
const LONG = '#3987e5';
const SHORT = '#d95926';
const RATIO = '#9887ef';
const H = 176;
const H_PRICE = 236;

const STATUS_TEXT = {
  missing_balance: '直近2か月の信用残がありません（信用取引の対象でない銘柄など）。',
  missing_price: '株価を取得できていないため、表示できません。',
  error: '信用残のデータを作れませんでした（次の日次の更新で作り直します）。',
};

/** 図の枠の幅（実際の幅で描くと、狭い画面でも文字が縮まない）。枠が後から出てきても測れるように callback ref */
function useWidth(fallback = 720) {
  const [width, setWidth] = useState(fallback);
  const observer = useRef(null);
  const ref = useCallback((el) => {
    observer.current?.disconnect();
    observer.current = null;
    if (!el) return;
    const measure = () => {
      const w = Math.round(el.getBoundingClientRect().width);
      if (w > 0) setWidth(w);
    };
    measure();
    if (typeof ResizeObserver !== 'undefined') {
      observer.current = new ResizeObserver(measure);
      observer.current.observe(el);
    }
  }, []);
  useEffect(() => () => observer.current?.disconnect(), []);
  return [ref, width];
}

/** 値の続く区間ごとの折れ線（欠けた日は線を切る）と、前後の無い1点 */
function segments(points) {
  const lines = [];
  const dots = [];
  let cur = [];
  const flush = () => {
    if (cur.length > 1) lines.push(cur);
    else if (cur.length === 1) dots.push(cur[0]);
    cur = [];
  };
  points.forEach((p) => (p ? cur.push(p) : flush()));
  flush();
  return { lines, dots };
}

function LineChart({
  title, kind, scale = 'linear', include = [], series, rows, width, hover, onHover, reference, candles, price, bars, flag,
  height = H,
}) {
  const narrow = width < 520;
  // price（日ごとの終値の取り出し方）があれば、株価の灰色の線を右の目盛りで重ねる。右の端は目盛りに使うので線の名前は書かない
  const m = { top: 12, right: price ? (narrow ? 50 : 64) : (narrow ? 14 : 92), bottom: 24, left: kind === 'price' ? 64 : 56 };
  const n = rows.length;
  const plotW = Math.max(40, width - m.left - m.right);
  const x = (i) => m.left + (n <= 1 ? plotW / 2 : (i * plotW) / (n - 1));
  const ok = (v) => finite(v) && (scale !== 'log' || v > 0);
  const raw = series.flatMap((s) => rows.map(s.value)).filter(ok);
  // 棒の図は極端な日に目盛りを合わせない（robustRange。越える日は端で切って印を付ける）
  const range = bars ? robustRange(raw) : null;
  const vals = bars ? [range.lo, range.hi] : raw;
  if (candles) rows.forEach((r) => { const c = candles(r); if (c) vals.push(c.high, c.low); });
  const axis = scale === 'log' ? logTicks(vals, { include }) : linearTicks(vals, { include });
  const clamp = (v) => Math.max(axis.min, Math.min(axis.max, v));
  const clipped = bars && raw.some((v) => v < axis.min || v > axis.max);
  const unit = kind === 'shares' ? sharesUnit(axis.max) : kind === 'yen' ? yenUnit(axis.max) : null;
  const y = (v) => {
    const lo = scale === 'log' ? Math.log10(axis.min) : axis.min;
    const hi = scale === 'log' ? Math.log10(axis.max) : axis.max;
    const t = ((scale === 'log' ? Math.log10(v) : v) - lo) / (hi - lo || 1);
    return height - m.bottom - t * (height - m.top - m.bottom);
  };
  const pv = price ? rows.map(price).filter((v) => finite(v) && v > 0) : [];
  const pAxis = pv.length ? linearTicks(pv, { count: 3 }) : null;
  const yP = (v) => height - m.bottom - ((v - pAxis.min) / (pAxis.max - pAxis.min || 1)) * (height - m.top - m.bottom);
  const pOk = (r) => pAxis && finite(price(r)) && price(r) > 0;
  const priceLine = pAxis ? segments(rows.map((r, i) => (pOk(r) ? [x(i), yP(price(r))] : null))) : null;
  const drawn = bars ? [] : series.map((s) => ({ ...s, ...segments(rows.map((r, i) => (ok(s.value(r)) ? [x(i), y(s.value(r))] : null))) }));
  // 右端の名前（2系列までは線の終わりに直接書く。近すぎれば上下に離す）。株価を重ねる図は右を目盛りに使うので書かない
  const ends = narrow || price ? [] : series.map((s) => {
    for (let i = n - 1; i >= 0; i -= 1) if (ok(s.value(rows[i]))) return { ...s, yy: y(s.value(rows[i])), xx: x(i) };
    return null;
  }).filter(Boolean);
  if (ends.length === 2 && Math.abs(ends[0].yy - ends[1].yy) < 14) {
    const [a, b] = ends[0].yy <= ends[1].yy ? [ends[0], ends[1]] : [ends[1], ends[0]];
    const mid = (a.yy + b.yy) / 2;
    a.yy = mid - 7;
    b.yy = mid + 7;
  }
  const ticksX = monthTicks(rows.map((r) => r.date));
  const unitLabel = (kind === 'pct' ? '%' : kind === 'ratio' ? '倍・対数目盛り' : kind === 'price' ? '円' : unit?.label)
    + (clipped ? '・目盛りの外の日は端に▲▼' : '');
  const bodyW = Math.max(1, Math.min(9, (plotW / Math.max(1, n)) * 0.62));
  const move = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (!rect.width || !n) return;
    const sx = ((e.clientX - rect.left) * width) / rect.width;
    const i = n <= 1 ? 0 : Math.round(((sx - m.left) / plotW) * (n - 1));
    onHover(Math.max(0, Math.min(n - 1, i)));
  };
  const hv = hover != null && hover < n ? hover : null;
  return (
    <figure className="cr-chart">
      <figcaption>{title}<span className="cr-unit">（{unitLabel}）</span>{flag && <span className="cr-flag">{flag}</span>}</figcaption>
      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img"
        aria-label={`${title}の推移（${rows[0]?.date ?? ''}〜${rows[n - 1]?.date ?? ''}、${n}日）`}
        onPointerMove={move} onPointerDown={move} onPointerLeave={() => onHover(null)}>
        {axis.ticks.map((t) => (
          <g key={t}>
            <line className="cr-grid" x1={m.left} x2={m.left + plotW} y1={y(t)} y2={y(t)} />
            <text className="cr-tick" x={m.left - 6} y={y(t) + 4} textAnchor="end">
              {kind === 'price' ? Number(t.toPrecision(8)).toLocaleString('ja-JP') : tickText(t, kind, unit)}
            </text>
          </g>
        ))}
        {reference != null && ok(reference) && reference >= axis.min && reference <= axis.max && (
          <line className="cr-ref" x1={m.left} x2={m.left + plotW} y1={y(reference)} y2={y(reference)} />
        )}
        {ticksX.map((t) => (
          <g key={t.index}>
            <line className="cr-xtick" x1={x(t.index)} x2={x(t.index)} y1={height - m.bottom} y2={height - m.bottom + 4} />
            <text className="cr-tick" x={x(t.index)} y={height - 6} textAnchor="middle">{t.label}</text>
          </g>
        ))}
        <line className="cr-axis" x1={m.left} x2={m.left + plotW} y1={height - m.bottom} y2={height - m.bottom} />
        {pAxis && (
          <g className="cr-price">
            {pAxis.ticks.map((t) => (
              <text key={t} className="cr-tick cr-tick-price" x={m.left + plotW + 6} y={yP(t) + 4} textAnchor="start">
                {Number(t.toPrecision(8)).toLocaleString('ja-JP')}
              </text>
            ))}
            {priceLine.lines.map((pts, k) => (
              <polyline key={k} className="cr-price-line" points={pts.map((p) => p.join(',')).join(' ')} fill="none"
                strokeLinejoin="round" strokeLinecap="round" />
            ))}
            {priceLine.dots.map((p, k) => <circle key={k} className="cr-price-dot" cx={p[0]} cy={p[1]} r="2.5" />)}
          </g>
        )}
        {bars && series.map((s) => rows.map((r, i) => {
          const v = s.value(r);
          if (!ok(v)) return null;
          const end = y(clamp(v));
          const base = y(0);
          const cut = v > axis.max || v < axis.min;
          return (
            <g key={`${s.key}-${r.date}`} className="cr-bar">
              <rect x={x(i) - bodyW / 2} y={Math.min(base, end)} width={bodyW} height={Math.max(1, Math.abs(end - base))} fill={s.color} />
              {cut && (
                <path className="cr-bar-cut" d={v > 0
                  ? `M${x(i) - 4},${end + 6} L${x(i) + 4},${end + 6} L${x(i)},${end} Z`
                  : `M${x(i) - 4},${end - 6} L${x(i) + 4},${end - 6} L${x(i)},${end} Z`} />
              )}
            </g>
          );
        }))}
        {candles && rows.map((r, i) => {
          const c = candles(r);
          if (!c) return null;
          const up = c.close >= c.open;
          const top = y(Math.max(c.open, c.close));
          const bottom = y(Math.min(c.open, c.close));
          return (
            <g key={r.date} className={`cr-candle ${up ? 'cr-candle-up' : 'cr-candle-down'}`}>
              <line x1={x(i)} x2={x(i)} y1={y(c.high)} y2={y(c.low)} />
              <rect x={x(i) - bodyW / 2} y={top} width={bodyW} height={Math.max(1, bottom - top)} />
            </g>
          );
        })}
        {drawn.map((s) => (
          <g key={s.key}>
            {s.lines.map((pts, k) => (
              <polyline key={k} points={pts.map((p) => p.join(',')).join(' ')} fill="none" stroke={s.color}
                strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
            ))}
            {s.dots.map((p, k) => <circle key={k} cx={p[0]} cy={p[1]} r="3" fill={s.color} />)}
          </g>
        ))}
        {ends.map((e) => (
          <text key={e.key} className="cr-end" x={e.xx + 8} y={e.yy + 4}>{e.label}</text>
        ))}
        {hv != null && (
          <g pointerEvents="none">
            <line className="cr-cross" x1={x(hv)} x2={x(hv)} y1={m.top} y2={height - m.bottom} />
            {pOk(rows[hv]) && (
              <circle cx={x(hv)} cy={yP(price(rows[hv]))} r="4" className="cr-price-dot" stroke="var(--bg-card)" strokeWidth="2" />
            )}
            {series.map((s) => ok(s.value(rows[hv])) && (
              <circle key={s.key} cx={x(hv)} cy={y(clamp(s.value(rows[hv])))} r="4.5" fill={s.color} stroke="var(--bg-card)" strokeWidth="2" />
            ))}
          </g>
        )}
        <rect x={m.left} y={m.top} width={plotW} height={height - m.top - m.bottom} fill="transparent" />
      </svg>
    </figure>
  );
}

function Tile({ label, value, sub, tone }) {
  return (
    <div className="cr-tile">
      <span className="cr-tile-label">{label}</span>
      <b className={`cr-tile-value${tone ? ` ${tone}` : ''}`}>{value}</b>
      {sub && <span className="cr-tile-sub">{sub}</span>}
    </div>
  );
}

const tone = (v) => (finite(v) ? (v > 0 ? 'sd-profit' : v < 0 ? 'sd-loss' : '') : '');

function Readout({ row, latest }) {
  if (!row) return <p className="cr-readout" aria-live="polite">図に指やマウスを当てるか、図を選んで左右の矢印キーで日を動かすと、その日の値を出します。</p>;
  const c = row.credit;
  const k = row.candle;
  return (
    <p className="cr-readout" aria-live="polite">
      <b>{row.date}</b>{c?.publishedOn ? `（信用残の公表 ${c.publishedOn}）` : ''}{latest ? ' 最新の信用残' : ''}：
      {k && <span>株価 始 {priceText(k.open)}・高 {priceText(k.high)}・安 {priceText(k.low)}・終 {priceText(k.close)}</span>}
      {!k && c && <span>約定なし（評価損益率は {c.priceDate} の終値 {priceText(c.close)} で計算）</span>}
      {c ? (
        <>
          <span className="cr-key" style={{ '--c': LONG }}>買い方 {pct(c.longPnl)}（平均建値 {priceText(c.longAvg)}）</span>
          <span className="cr-key" style={{ '--c': SHORT }}>売り方 {pct(c.shortPnl)}（平均建値 {priceText(c.shortAvg)}）</span>
          <span>買い残 {sharesText(c.longShares)}・{yenText(c.longValue)}</span>
          <span>売り残 {sharesText(c.shortShares)}・{yenText(c.shortValue)}（前日比 {pct(c.shortChg1)}）</span>
          <span>信用倍率 {ratioText(c.creditRatio)}</span>
        </>
      ) : <span>この日の信用残はまだ公表されていません（公表は翌営業日）</span>}
    </p>
  );
}

export default function CreditView({ stocks = [], candidates = [], onSelect }) {
  const choices = useMemo(() => creditChoices(stocks, candidates), [stocks, candidates]);
  // このタブで選んだ銘柄。開いたときは並びの一番上（最新の予測日の上位から、信用残のデータがある最初の銘柄）で、ほかのタブで
  // 選んだ銘柄には合わせない（運用者の選択 2026-12-17「並びの一番上」）。ここで選んだ銘柄はほかのタブへは今までどおり渡す
  const [picked, setPicked] = useState(null);
  const [search, setSearch] = useState('');
  const [hover, setHover] = useState(null);
  const [chartsRef, width] = useWidth();
  const stock = choices.find((s) => s.id === picked) || choices.find((s) => creditStatus(s) === 'ok') || choices[0];
  const credits = useMemo(() => creditRows(stock?.credit), [stock]);
  const timeline = useMemo(() => creditTimeline(stock?.credit), [stock]);
  useEffect(() => setHover(null), [stock?.id]);
  const latest = latestRow(credits);
  const latestIndex = latest ? timeline.findIndex((r) => r.date === latest.date) : timeline.length - 1;
  const lastCandle = [...timeline].reverse().find((r) => r.candle)?.candle;
  const filtered = choices.filter((s) => `${s.code} ${s.name}`.toLowerCase().includes(search.trim().toLowerCase()));
  // 検索に合わない銘柄でも、今選んでいる銘柄はその位置に残す（並びと見出しを崩さない）
  const options = choices.filter((s) => s === stock || filtered.includes(s));
  const groups = creditGroups(options);
  const ready = choices.filter((s) => creditStatus(s) === 'ok').length;
  const label = (s) => (creditStatus(s) === 'ok' ? '' : '（信用残のデータなし）');
  const shown = hover != null ? timeline[hover] : timeline[latestIndex];
  const onKey = (e) => {
    if (!timeline.length) return;
    const last = timeline.length - 1;
    const cur = hover ?? latestIndex;
    const next = { ArrowLeft: cur - 1, ArrowRight: cur + 1, Home: 0, End: last }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    setHover(Math.max(0, Math.min(last, next)));
  };
  const v = (key) => (r) => r.credit?.[key];
  const priceSeries = [
    { key: 'long', label: '買い建値', color: LONG, value: v('longAvg') },
    { key: 'short', label: '売り建値', color: SHORT, value: v('shortAvg') },
  ];
  const pnlSeries = [
    { key: 'long', label: '買い方', color: LONG, value: v('longPnl') },
    { key: 'short', label: '売り方', color: SHORT, value: v('shortPnl') },
  ];
  const sharesSeries = [
    { key: 'long', label: '買い残', color: LONG, value: v('longShares') },
    { key: 'short', label: '売り残', color: SHORT, value: v('shortShares') },
  ];
  const valueSeries = [
    { key: 'long', label: '買い残', color: LONG, value: v('longValue') },
    { key: 'short', label: '売り残', color: SHORT, value: v('shortValue') },
  ];
  const ratioSeries = [{ key: 'ratio', label: '信用倍率', color: RATIO, value: v('creditRatio') }];
  const shortChgSeries = [{ key: 'shortchg', label: '売り残の前日比', color: SHORT, value: v('shortChg1') }];
  // 各図に重ねる株価（その日の日足の終値。最新の単位。約定の無い日は線を切る）
  const px = (r) => r.candle?.close ?? null;
  const common = { rows: timeline, width, hover, onHover: setHover };

  return (
    <div className="credit-view">
      <section className="card">
        <div className="card-head">
          <h2>信用取引 <span className="cr-badge">日次・公表値・直近2か月</span></h2>
          <span className="sub">データあり {ready}銘柄</span>
        </div>
        <p className="cr-intro">
          候補ごとに、直近2か月の日足（ローソク足）と、日々の信用残（基準日ごと。公表は翌営業日）から出す買い方・売り方の評価損益率・信用倍率の推移です。推定は使っていません。
        </p>
        <div className="sd-controls">
          <label>銘柄を検索<input aria-label="信用取引の銘柄検索" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="証券コード・銘柄名" /></label>
          <label className="sd-stock-select">銘柄<select aria-label="信用取引の銘柄" value={stock?.id || ''}
            onChange={(e) => { setPicked(e.target.value); onSelect?.(e.target.value); }}>
            {!options.length && <option value="">該当する銘柄がありません</option>}
            {groups.map((g) => (
              <optgroup key={g.date} label={`${fmtDate(g.date)} の予測（候補 ${g.n}銘柄）`}>
                {g.items.map((s) => <option key={s.id} value={s.id}>{s.predOrder}位 {s.code} {s.name}{label(s)}</option>)}
              </optgroup>
            ))}
          </select></label>
        </div>
        <p className="cr-order-note">ブレイク予測の候補を、予測日の新しい順に、同じ日の中はブレイク予測の一覧の順位で並べています。2日以上候補になった銘柄は新しい日に出します。</p>
        {search && filtered.length === 0 && <p role="status">検索条件に一致する銘柄がありません。</p>}
      </section>

      {!stock ? (
        <section className="card" role="status"><p>ブレイク予測の候補がありません（予測のデータを読み込めないときも出ません）。</p></section>
      ) : !credits.length ? (
        <section className="card" role="status">
          <h3>{stock.code} {stock.name}</h3>
          <p>{STATUS_TEXT[creditStatus(stock)] || 'この銘柄の信用残のデータはまだありません（毎日の更新で作ります）。'}</p>
        </section>
      ) : (
        <>
          <section className="card">
            <div className="card-head">
              <h2>{stock.code} {stock.name}</h2>
              <span className="sub">信用残の基準日 {latest?.date}{latest?.publishedOn ? `（公表 ${latest.publishedOn}）` : ''}</span>
            </div>
            <div className="cr-tiles">
              <Tile label="買い方の評価損益率" value={pct(latest?.longPnl)} tone={tone(latest?.longPnl)}
                sub={`平均建値 ${priceText(latest?.longAvg)}`} />
              <Tile label="売り方の評価損益率" value={pct(latest?.shortPnl)} tone={tone(latest?.shortPnl)}
                sub={`平均建値 ${priceText(latest?.shortAvg)}`} />
              <Tile label="信用倍率" value={ratioText(latest?.creditRatio)}
                sub={finite(latest?.shortShares) && latest.shortShares === 0 ? '売り残 0株' : null} />
              <Tile label="買い残" value={sharesText(latest?.longShares)} sub={yenText(latest?.longValue)} />
              <Tile label="売り残" value={sharesText(latest?.shortShares)} sub={yenText(latest?.shortValue)} />
              <Tile label="売り残の前日比" value={pct(latest?.shortChg1)} sub={shortChangeNote(latest)} />
              <Tile label="株価（終値）" value={priceText(lastCandle?.close)} sub={lastCandle ? `${lastCandle.date} の終値` : null} />
            </div>
          </section>

          <section className="card">
            <div className="card-head">
              <h2>推移</h2>
              <span className="sub">{timeline[0].date} 〜 {timeline[timeline.length - 1].date}（{timeline.length}日）</span>
            </div>
            <div className="cr-legend" aria-hidden="true">
              <span className="cr-key cr-key-candle">株価（ローソク足。白抜きは上げた日）</span>
              <span className="cr-key" style={{ '--c': LONG }}>買い（平均建値・買い方・買い残）</span>
              <span className="cr-key" style={{ '--c': SHORT }}>売り（平均建値・売り方・売り残・売り残の前日比）</span>
              <span className="cr-key" style={{ '--c': RATIO }}>信用倍率</span>
              <span className="cr-key cr-key-price">株価（2枚目からの灰色の線。右の目盛り・円）</span>
            </div>
            <Readout row={shown} latest={hover == null} />
            <div className="cr-charts" ref={chartsRef} tabIndex={0} role="group" onKeyDown={onKey}
              aria-label="信用取引の推移の図。左右の矢印キーで日を動かします">
              <LineChart title="株価（日足）と平均建値" kind="price" height={H_PRICE} series={priceSeries}
                candles={(r) => r.candle} {...common} />
              <LineChart title="評価損益率" kind="pct" include={[0]} reference={0} series={pnlSeries} price={px} {...common} />
              <LineChart title="信用残の株数" kind="shares" include={[0]} series={sharesSeries} price={px} {...common} />
              <LineChart title="売り残の前日比" kind="pct" bars include={[0]} reference={0} series={shortChgSeries} price={px}
                flag="実験155で差あり" {...common} />
              <LineChart title="信用残の金額（約定代金）" kind="yen" include={[0]} series={valueSeries} price={px} {...common} />
              <LineChart title="信用倍率（買い残 ÷ 売り残）" kind="ratio" scale="log" include={[1]} reference={1}
                series={ratioSeries} price={px} flag="実験155で差あり" {...common} />
            </div>
            <details className="sd-table">
              <summary>日ごとの値を表で見る</summary>
              <div className="table-scroll">
                <table className="cr-table">
                  <thead><tr>
                    <th>日付</th><th>始値</th><th>高値</th><th>安値</th><th>終値</th><th>信用残の公表日</th>
                    <th>買い方の評価損益率</th><th>売り方の評価損益率</th><th>信用倍率</th>
                    <th>買い残（株）</th><th>買い残（金額）</th><th>売り残（株）</th><th>売り残の前日比</th><th>売り残（金額）</th>
                  </tr></thead>
                  <tbody>
                    {[...timeline].reverse().map((r) => {
                      const c = r.credit;
                      const k = r.candle;
                      return (
                        <tr key={r.date}>
                          <td>{r.date}</td>
                          <td>{priceText(k?.open)}</td><td>{priceText(k?.high)}</td><td>{priceText(k?.low)}</td>
                          <td>{k ? priceText(k.close) : c?.priceDate ? `約定なし（${c.priceDate} ${priceText(c.close)}）` : '—'}</td>
                          <td>{c ? (c.publishedOn || '—') : '未公表'}</td>
                          <td>{pct(c?.longPnl)}</td><td>{pct(c?.shortPnl)}</td><td>{ratioText(c?.creditRatio)}</td>
                          <td>{sharesText(c?.longShares)}</td><td>{yenText(c?.longValue)}</td>
                          <td>{sharesText(c?.shortShares)}</td><td>{pct(c?.shortChg1)}</td><td>{yenText(c?.shortValue)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </details>
          </section>
        </>
      )}

      <section className="card cr-method">
        <h3>見かたと計算</h3>
        <p>出すのは直近2か月（株価の最新日の2か月前の同じ日より後）です。株価の図は日足のローソク足（白抜きは終値が始値以上の日、塗りつぶしは下げた日）で、青・橙の線は買い・売りの平均建値です。株価と平均建値の差が評価損益率になります。</p>
        <p>2枚目からの図には、株価（その日の終値）を灰色の線で重ね、右に株価の目盛りを付けています。左右で目盛りが違うので、線どうしが交わる位置や高さの比べには意味がありません。動きの向きと時期を見比べるためのものです。売り残の前日比は棒で、売り残が増えた日は 0% の線より上、減った日は下に描きます。小さな売り残からの急増などで目盛りに収まらない日は、棒を端で切って ▲▼ を付けます（値は表と読み取りの行で見られます）。「実験155で差あり」は、+10% に届いた候補と届かなかった候補で差が出た項目です（下の売り残の前日比の説明）。</p>
        <p>買い方の評価損益率 ＝ 終値 ÷ 買いの平均建値 − 1、売り方の評価損益率 ＝ 1 − 終値 ÷ 売りの平均建値。平均建値は信用残の金額 ÷ 株数で、終値は基準日の終値（その日に約定が無ければ直前の終値。表に日付を添える）です。</p>
        <p>一般に「信用評価損益率」というと、市場全体の信用買いの評価損益 ÷ 買い残の金額（約定代金）の値（日本経済新聞に週1回載る QUICK の値や、証券会社が自社の顧客の建玉で出す値など）を指します。このタブの買い方の評価損益率は、同じ式を銘柄ごとに当てたものです（銘柄ごとの値は公表されていません）。公表値とは、対象の建玉や取得金額の出し方が違うので、数字は一致しません。「−20% 前後で底」といった目安も、市場全体の値について言われているものです。売り方の評価損益率は、一般の信用評価損益率（買い方の指標）には無い、追加の情報です。</p>
        <p>信用残の金額は建てたときの約定代金で、日々の値洗いはしません。評価損益率に手数料・金利・貸株料・逆日歩は入っていません。制度信用と一般信用の合計です。信用残の公表は基準日の翌営業日なので、最新の株価の日の信用残はまだありません。</p>
        <p>値段と株数は、株式分割・併合をそろえて最新の株価の日の単位で表示します（損益率・信用倍率は単位によりません）。売り残が 0 株の日は、売り方の評価損益率と信用倍率を出しません。信用倍率の図は、桁が大きく動くので対数目盛りです。</p>
        <p>売り残の前日比 ＝ 売り残（株数）÷ 1つ前の基準日の売り残 − 1 です（株数は最新の単位にそろえた値。1つ前の基準日の売り残が 0 株のときと、表示の期間の最初の日は出しません）。実験155（候補 365件・うち +10% に届いた 52件。候補日 2026-09-28〜11-17）で、+10% に届いた候補は届かなかった候補より、売り残の前日比が小さい（売り残が減っていた）ことが多く（AUC 0.33）、同じ日の候補どうしで比べても、直近20日の値上がりを除いても同じ向きでした。2か月弱の1つの相場の局面だけで確かめたもので、原因かどうかは分かりません。予測や買いの規則には使っていません。</p>
        <p>信用残の金額は 2026-09-25 申込分から公表されています。予測モデルの学習・推論とは独立した表示です。</p>
        <p>出典：<a href="https://jpx-jquants.com/ja/spec/mkt-margin-int" target="_blank" rel="noreferrer">J-Quants 信用取引残高</a>・日次株価。</p>
      </section>
    </div>
  );
}
