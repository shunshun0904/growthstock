import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  creditChoices, creditRows, creditStatus, finite, latestRow, linearTicks, logTicks, monthTicks, pct, priceText,
  ratioText, sharesText, sharesUnit, tickText, yenText, yenUnit,
} from '../lib/credit.js';
import { normalizeSupplyCode } from '../lib/supplyDemandData.js';

/*
 * 信用取引タブ（運用者の依頼 2026-12-17。ブレイク予測の右）。候補ごとに、2026-09-25 からの日々の信用残（株数・金額）と、
 * 買い方・売り方の評価損益率・信用倍率の推移。データは stocks[].credit（scripts/credit_view.py。日次の更新で作る）。
 * 推定は無い（本物の公表値だけ）。予測モデルの学習・推論とは独立した表示。
 */

// 2系列の区別の色（dataviz の検証済みの順。カード #141b2b で 3:1 以上・色覚の差 ΔE 26.8）。1系列は意味を持たない中立の色
const LONG = '#3987e5';
const SHORT = '#d95926';
const NEUTRAL = '#94a3b8';
const H = 176;

const STATUS_TEXT = {
  missing_balance: '2026-09-25 からの信用残がありません（信用取引の対象でない銘柄など）。',
  missing_price: '株価を取得できていないため、評価損益率を出せません。',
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

function LineChart({ title, kind, scale = 'linear', include = [], series, rows, width, hover, onHover, reference }) {
  const narrow = width < 520;
  const m = { top: 12, right: narrow ? 14 : 92, bottom: 24, left: 56 };
  const n = rows.length;
  const plotW = Math.max(40, width - m.left - m.right);
  const x = (i) => m.left + (n <= 1 ? plotW / 2 : (i * plotW) / (n - 1));
  const vals = series.flatMap((s) => rows.map(s.value)).filter((v) => finite(v) && (scale !== 'log' || v > 0));
  const axis = scale === 'log' ? logTicks(vals, { include }) : linearTicks(vals, { include });
  const unit = kind === 'shares' ? sharesUnit(axis.max) : kind === 'yen' ? yenUnit(axis.max) : null;
  const y = (v) => {
    const lo = scale === 'log' ? Math.log10(axis.min) : axis.min;
    const hi = scale === 'log' ? Math.log10(axis.max) : axis.max;
    const t = ((scale === 'log' ? Math.log10(v) : v) - lo) / (hi - lo || 1);
    return H - m.bottom - t * (H - m.top - m.bottom);
  };
  const ok = (v) => finite(v) && (scale !== 'log' || v > 0);
  const drawn = series.map((s) => ({ ...s, ...segments(rows.map((r, i) => (ok(s.value(r)) ? [x(i), y(s.value(r))] : null))) }));
  // 右端の名前（2系列までは線の終わりに直接書く。近すぎれば上下に離す）
  const ends = narrow ? [] : series.map((s) => {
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
  const unitLabel = kind === 'pct' ? '%' : kind === 'ratio' ? '倍・対数目盛り' : unit?.label;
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
      <figcaption>{title}<span className="cr-unit">（{unitLabel}）</span></figcaption>
      <svg width={width} height={H} viewBox={`0 0 ${width} ${H}`} role="img"
        aria-label={`${title}の推移（${rows[0]?.date ?? ''}〜${rows[n - 1]?.date ?? ''}、${n}日）`}
        onPointerMove={move} onPointerDown={move} onPointerLeave={() => onHover(null)}>
        {axis.ticks.map((t) => (
          <g key={t}>
            <line className="cr-grid" x1={m.left} x2={m.left + plotW} y1={y(t)} y2={y(t)} />
            <text className="cr-tick" x={m.left - 6} y={y(t) + 4} textAnchor="end">{tickText(t, kind, unit)}</text>
          </g>
        ))}
        {reference != null && ok(reference) && reference >= axis.min && reference <= axis.max && (
          <line className="cr-ref" x1={m.left} x2={m.left + plotW} y1={y(reference)} y2={y(reference)} />
        )}
        {ticksX.map((t) => (
          <g key={t.index}>
            <line className="cr-xtick" x1={x(t.index)} x2={x(t.index)} y1={H - m.bottom} y2={H - m.bottom + 4} />
            <text className="cr-tick" x={x(t.index)} y={H - 6} textAnchor="middle">{t.label}</text>
          </g>
        ))}
        <line className="cr-axis" x1={m.left} x2={m.left + plotW} y1={H - m.bottom} y2={H - m.bottom} />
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
            <line className="cr-cross" x1={x(hv)} x2={x(hv)} y1={m.top} y2={H - m.bottom} />
            {series.map((s) => ok(s.value(rows[hv])) && (
              <circle key={s.key} cx={x(hv)} cy={y(s.value(rows[hv]))} r="4.5" fill={s.color} stroke="var(--bg-card)" strokeWidth="2" />
            ))}
          </g>
        )}
        <rect x={m.left} y={m.top} width={plotW} height={H - m.top - m.bottom} fill="transparent" />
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
  return (
    <p className="cr-readout" aria-live="polite">
      <b>{row.date}</b>{row.publishedOn ? `（公表 ${row.publishedOn}）` : ''}{latest ? ' 最新' : ''}：
      <span className="cr-key" style={{ '--c': LONG }}>買い方 {pct(row.longPnl)}</span>
      <span className="cr-key" style={{ '--c': SHORT }}>売り方 {pct(row.shortPnl)}</span>
      <span>買い残 {sharesText(row.longShares)}・{yenText(row.longValue)}</span>
      <span>売り残 {sharesText(row.shortShares)}・{yenText(row.shortValue)}</span>
      <span>信用倍率 {ratioText(row.creditRatio)}</span>
      <span>終値 {priceText(row.close)}{row.priceDate ? `（${row.priceDate}）` : ''}</span>
    </p>
  );
}

export default function CreditView({ stocks = [], candidates = [], selectedId, onSelect }) {
  const choices = useMemo(() => creditChoices(stocks, candidates), [stocks, candidates]);
  const [search, setSearch] = useState('');
  const [hover, setHover] = useState(null);
  const [chartsRef, width] = useWidth();
  const selectedEntry = stocks.find((s) => s.id === selectedId);
  const selectedCode = normalizeSupplyCode(selectedEntry?.jqCode || selectedEntry?.code || String(selectedId ?? '').replace(/^(jq-|pred:)/, ''));
  const stock = choices.find((s) => s.id === selectedId)
    || (selectedCode && choices.find((s) => normalizeSupplyCode(s.jqCode || s.code) === selectedCode))
    || choices.find((s) => creditStatus(s) === 'ok') || choices[0];
  const rows = useMemo(() => creditRows(stock?.credit), [stock]);
  useEffect(() => setHover(null), [stock?.id]);
  const latest = latestRow(rows);
  const filtered = choices.filter((s) => `${s.code} ${s.name}`.toLowerCase().includes(search.trim().toLowerCase()));
  const options = stock && !filtered.includes(stock) ? [stock, ...filtered] : filtered;
  const ready = choices.filter((s) => creditStatus(s) === 'ok').length;
  const label = (s) => (creditStatus(s) === 'ok' ? '' : '（信用残のデータなし）');
  const hoverRow = hover != null ? rows[hover] : null;
  const onKey = (e) => {
    if (!rows.length) return;
    const last = rows.length - 1;
    const cur = hover ?? last;
    const next = { ArrowLeft: cur - 1, ArrowRight: cur + 1, Home: 0, End: last }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    setHover(Math.max(0, Math.min(last, next)));
  };
  const pnlSeries = [
    { key: 'long', label: '買い方', color: LONG, value: (r) => r.longPnl },
    { key: 'short', label: '売り方', color: SHORT, value: (r) => r.shortPnl },
  ];
  const sharesSeries = [
    { key: 'long', label: '買い残', color: LONG, value: (r) => r.longShares },
    { key: 'short', label: '売り残', color: SHORT, value: (r) => r.shortShares },
  ];
  const valueSeries = [
    { key: 'long', label: '買い残', color: LONG, value: (r) => r.longValue },
    { key: 'short', label: '売り残', color: SHORT, value: (r) => r.shortValue },
  ];
  const ratioSeries = [{ key: 'ratio', label: '信用倍率', color: NEUTRAL, value: (r) => r.creditRatio }];
  const common = { rows, width, hover, onHover: setHover };

  return (
    <div className="credit-view">
      <section className="card">
        <div className="card-head">
          <h2>信用取引 <span className="cr-badge">日次・公表値</span></h2>
          <span className="sub">データあり {ready}銘柄</span>
        </div>
        <p className="cr-intro">
          候補ごとに、2026-09-25 申込分からの日々の信用残（基準日ごと。公表は翌営業日）と、そこから出す買い方・売り方の評価損益率・信用倍率の推移です。推定は使っていません。
        </p>
        <div className="sd-controls">
          <label>銘柄を検索<input aria-label="信用取引の銘柄検索" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="証券コード・銘柄名" /></label>
          <label className="sd-stock-select">銘柄<select aria-label="信用取引の銘柄" value={stock?.id || ''} onChange={(e) => onSelect(e.target.value)}>
            {!options.length && <option value="">該当する銘柄がありません</option>}
            {options.map((s) => <option key={s.id} value={s.id}>{s.code} {s.name}{label(s)}</option>)}
          </select></label>
        </div>
        {search && filtered.length === 0 && <p role="status">検索条件に一致する銘柄がありません。</p>}
      </section>

      {!stock ? (
        <section className="card" role="status"><p>銘柄がありません。</p></section>
      ) : !rows.length ? (
        <section className="card" role="status">
          <h3>{stock.code} {stock.name}</h3>
          <p>{STATUS_TEXT[creditStatus(stock)] || 'この銘柄の信用残のデータはまだありません（毎日の更新で作ります）。'}</p>
        </section>
      ) : (
        <>
          <section className="card">
            <div className="card-head">
              <h2>{stock.code} {stock.name}</h2>
              <span className="sub">基準日 {latest?.date}{latest?.publishedOn ? `（公表 ${latest.publishedOn}）` : ''}</span>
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
              <Tile label="終値" value={priceText(latest?.close)} sub={latest?.priceDate ? `${latest.priceDate} の終値（基準日は約定なし）` : `${latest?.date} の終値`} />
            </div>
          </section>

          <section className="card">
            <div className="card-head">
              <h2>推移</h2>
              <span className="sub">{rows[0].date} 〜 {rows[rows.length - 1].date}（{rows.length}日）</span>
            </div>
            <div className="cr-legend" aria-hidden="true">
              <span className="cr-key" style={{ '--c': LONG }}>買い（買い方・買い残）</span>
              <span className="cr-key" style={{ '--c': SHORT }}>売り（売り方・売り残）</span>
              <span className="cr-key" style={{ '--c': NEUTRAL }}>信用倍率</span>
            </div>
            <Readout row={hoverRow || latest} latest={!hoverRow} />
            <div className="cr-charts" ref={chartsRef} tabIndex={0} role="group" onKeyDown={onKey}
              aria-label="信用取引の推移の図。左右の矢印キーで日を動かします">
              <LineChart title="評価損益率" kind="pct" include={[0]} reference={0} series={pnlSeries} {...common} />
              <LineChart title="信用残の株数" kind="shares" include={[0]} series={sharesSeries} {...common} />
              <LineChart title="信用残の金額（約定代金）" kind="yen" include={[0]} series={valueSeries} {...common} />
              <LineChart title="信用倍率（買い残 ÷ 売り残）" kind="ratio" scale="log" include={[1]} reference={1}
                series={ratioSeries} {...common} />
            </div>
            <details className="sd-table">
              <summary>基準日ごとの値を表で見る</summary>
              <div className="table-scroll">
                <table className="cr-table">
                  <thead><tr>
                    <th>基準日</th><th>公表日</th><th>終値</th><th>買い方の評価損益率</th><th>売り方の評価損益率</th><th>信用倍率</th>
                    <th>買い残（株）</th><th>買い残（金額）</th><th>売り残（株）</th><th>売り残（金額）</th>
                  </tr></thead>
                  <tbody>
                    {[...rows].reverse().map((r) => (
                      <tr key={r.date}>
                        <td>{r.date}</td><td>{r.publishedOn || '—'}</td>
                        <td>{priceText(r.close)}{r.priceDate ? `（${r.priceDate}）` : ''}</td>
                        <td>{pct(r.longPnl)}</td><td>{pct(r.shortPnl)}</td><td>{ratioText(r.creditRatio)}</td>
                        <td>{sharesText(r.longShares)}</td><td>{yenText(r.longValue)}</td>
                        <td>{sharesText(r.shortShares)}</td><td>{yenText(r.shortValue)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </section>
        </>
      )}

      <section className="card cr-method">
        <h3>見かたと計算</h3>
        <p>買い方の評価損益率 ＝ 終値 ÷ 買いの平均建値 − 1、売り方の評価損益率 ＝ 1 − 終値 ÷ 売りの平均建値。平均建値は信用残の金額 ÷ 株数で、終値は基準日の終値（その日に約定が無ければ直前の終値。表に日付を添える）です。</p>
        <p>信用残の金額は建てたときの約定代金で、日々の値洗いはしません。評価損益率に手数料・金利・貸株料・逆日歩は入っていません。制度信用と一般信用の合計です。</p>
        <p>株数と終値は、株式分割・併合をそろえて最新の株価の日の単位で表示します（損益率・信用倍率は単位によりません）。売り残が 0 株の日は、売り方の評価損益率と信用倍率を出しません。信用倍率の図は、桁が大きく動くので対数目盛りです。</p>
        <p>2026-09-25 申込分から信用残が日次になり、金額が公表されるようになりました。それより前（週次・金額なし）は出していません。予測モデルの学習・推論とは独立した表示です。</p>
        <p>出典：<a href="https://jpx-jquants.com/ja/spec/mkt-margin-int" target="_blank" rel="noreferrer">J-Quants 信用取引残高</a>・日次株価。</p>
      </section>
    </div>
  );
}
