// 信用取引タブの計算（src/lib/credit.js）のテスト。値と銘柄はすべて作り物。
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  creditChoices, creditGroups, creditPrices, creditRows, creditTimeline, latestRow, linearTicks, logTicks, monthTicks, niceStep, pct,
  ratioText, robustRange, sharesUnit, shortChangeNote, tickText, yenText, yenUnit,
} from '../src/lib/credit.js';

const COLUMNS = ['date', 'publishedOn', 'priceDate', 'close', 'longShares', 'longValue', 'shortShares', 'shortValue',
  'longPnl', 'shortPnl', 'creditRatio'];
const credit = (rows, status = 'ok') => ({ schemaVersion: 1, status, columns: COLUMNS, rows });

test('rows become objects in date order with average prices; nothing is invented', () => {
  const rows = creditRows(credit([
    ['2026-09-29', '2026-09-30', null, 110, 1000, 100000, 0, 0, 0.1, null, null],
    ['2026-09-25', '2026-09-26', null, 100, 1000, 100000, 500, 60000, 0, 1 - 100 / 120, 2],
  ]));
  assert.deepEqual(rows.map((r) => r.date), ['2026-09-25', '2026-09-29']);
  assert.equal(rows[0].longAvg, 100);
  assert.equal(rows[0].shortAvg, 120);
  assert.equal(rows[1].shortAvg, null);          // 売り残 0 株は平均建値を出さない（0 で埋めない）
  assert.equal(rows[1].shortPnl, null);
  assert.equal(rows[1].creditRatio, null);
});

test('short change is against the previous balance date; not shown when it cannot be compared', () => {
  // 売り残の前日比（実験155 の short_chg_1 と同じ定義）。株数は最新の単位で届く
  const data = [
    ['2026-10-01', null, null, 100, 0, 0, 100, 10000, null, null, null],
    ['2026-10-02', null, null, 100, 0, 0, 120, 12000, null, null, null],
    ['2026-10-05', null, null, 100, 0, 0, 0, 0, null, null, null],
    ['2026-10-06', null, null, 100, 0, 0, 50, 5000, null, null, null],
  ];
  const rows = creditRows(credit(data));
  assert.equal(rows[0].shortChg1, null);                       // 表示の期間の最初の日は前の行が無い
  assert.ok(Math.abs(rows[1].shortChg1 - 0.2) < 1e-12);
  assert.equal(rows[2].shortChg1, -1);                         // 売り残が 0 株になった日は −100%
  assert.equal(rows[3].shortChg1, null);                       // 前の基準日が 0 株なら比べない（無限大にしない）
  assert.deepEqual(creditRows(credit([...data].reverse())).map((r) => r.shortChg1), rows.map((r) => r.shortChg1));
  assert.equal(pct(rows[2].shortChg1), '-100.0%');
  assert.equal(shortChangeNote(rows[0]), '前の基準日は表示の期間より前');
  assert.equal(shortChangeNote(rows[1]), '前の基準日 2026-10-01 から');
  assert.equal(shortChangeNote(rows[3]), '前の基準日 2026-10-05 の売り残が 0株');
  assert.equal(shortChangeNote(null), null);
});

test('bar range leaves out extreme days but always keeps zero', () => {
  // 売り残の前日比の棒の目盛り。小さな売り残からの急増（+3,890%）に合わせると、ほかの日の棒がつぶれる
  const r = robustRange([0.01, -0.02, 0.03, 0, -0.01, 0.02, 38.9]);
  assert.equal(r.lo, -0.02);
  assert.ok(Math.abs(r.hi - 0.115) < 1e-12);                  // 四分位 0.025 + 四分位範囲 0.03 × 3
  assert.deepEqual(robustRange([]), { lo: 0, hi: 0 });
  assert.deepEqual(robustRange([0, 0, 0, 0, 0.5]), { lo: 0, hi: 0.5 });   // 四分位範囲 0 なら全体の範囲
  assert.deepEqual(robustRange([0.2, 0.3]), { lo: 0, hi: 0.3 });          // 0 を必ず含める
  assert.deepEqual(robustRange([null, NaN, -0.1]), { lo: -0.1, hi: 0 });
});

test('only status ok is drawn; broken rows are dropped', () => {
  assert.deepEqual(creditRows(credit([['2026-09-25']], 'missing_balance')), []);
  assert.deepEqual(creditRows(undefined), []);
  assert.deepEqual(creditRows({ status: 'ok', rows: 'x' }), []);
  assert.equal(creditRows(credit([[null], ['2026-09-25'], 'bad'])).length, 1);
});

test('latest row is the last day with any balance', () => {
  const rows = creditRows(credit([
    ['2026-09-25', null, null, 100, 1000, 100000, 0, 0, 0, null, null],
    ['2026-09-26', null, null, 100, null, null, null, null, null, null, null],
  ]));
  assert.equal(latestRow(rows).date, '2026-09-25');
  assert.equal(latestRow([]), null);
});

// 運用者の依頼 2026-12-17「推論対象銘柄かつブレイク予測タブのランキング順のほうが実用的です。（上のほうが最近に予測された銘柄）」
// → 選択「予測日ごとに順位を添える」。同じ日の中はブレイク予測の一覧と同じ orderRows（規則の3本の百分位の最小が高い順）
const cand = (code, date, pcts, score = 0.5) => ({
  code, jqCode: `${code}0`, name: `作り物${code}`, date, score,
  byModel: Object.fromEntries(Object.entries(pcts).map(([m, p]) => [m, { score: 0.1, pctHistorical: p }])),
});

test('choices are the prediction candidates only: newest prediction day first, then the prediction tab order', () => {
  const withData = { id: 'jq-99990', jqCode: '99990', code: '9999', credit: { status: 'ok' } };
  const without = { id: 'manual-9999', code: '9999' };                                  // 同じ番号を手で足したもの
  const manualOnly = { id: 'manual-9990', code: '9990', credit: { status: 'ok' } };      // 候補でない銘柄は出さない
  const candidates = [
    cand('9998', '2026-12-16', { lgbm: 99, xgb: 99, cat: 99 }),
    cand('9999', '2026-12-17', { lgbm: 90, xgb: 80, cat: 95 }),     // 最小 80
    cand('9997', '2026-12-17', { lgbm: 70, xgb: 96, cat: 97 }),     // 最小 70
    cand('9996', '2026-12-17', { lgbm: 99, xgb: 99 }),              // cat が欠ける → その日の最後（一覧と同じ）
    cand('9995', '2026-12-17', { lgbm: 85, xgb: 85, cat: 85 }),     // 最小 85 → 1位
    cand('9997', '2026-12-16', { lgbm: 50, xgb: 50, cat: 50 }),     // 12/16 にも候補 → 新しい日（12/17）に1回だけ
  ];
  const before = JSON.stringify(candidates);
  const choices = creditChoices([without, withData, manualOnly], candidates);
  assert.deepEqual(choices.map((c) => [c.predDate, c.predOrder, c.predN, c.code]), [
    ['2026-12-17', 1, 4, '9995'], ['2026-12-17', 2, 4, '9999'], ['2026-12-17', 3, 4, '9997'], ['2026-12-17', 4, 4, '9996'],
    ['2026-12-16', 1, 2, '9998'],
  ]);
  assert.equal(choices.find((c) => c.code === '9999').id, 'jq-99990');          // 信用残は同じ番号のデータがある方から
  assert.equal(choices.find((c) => c.code === '9995').id, 'pred:99950');        // 詳細の無い候補も選べる（データなしと出す）
  assert.equal(choices.some((c) => c.code === '9990'), false);
  assert.equal(JSON.stringify(candidates), before);                             // 元の行は変えない
  assert.deepEqual(creditGroups(choices).map((g) => [g.date, g.n, g.items.length]), [['2026-12-17', 4, 4], ['2026-12-16', 2, 1]]);
});

test('choices are empty without candidates; broken candidate rows are skipped', () => {
  const withData = { id: 'jq-99990', jqCode: '99990', code: '9999', credit: { status: 'ok' } };
  assert.deepEqual(creditChoices([withData], []), []);
  assert.deepEqual(creditChoices([withData], undefined), []);
  assert.deepEqual(creditChoices(undefined, null), []);
  assert.deepEqual(creditChoices([withData], [null, { code: '9999' }, { date: '2026-12-17' }]), []);
  const one = creditChoices([null, withData], [cand('9999', '2026-12-17', {})]);  // 百分位が無くても一覧と同じく後ろに並べて出す
  assert.deepEqual(one.map((c) => [c.id, c.predOrder]), [['jq-99990', 1]]);
  assert.deepEqual(creditGroups([]), []);
});

test('nice linear ticks cover the values and the included zero', () => {
  assert.equal(niceStep(10, 4), 2);
  assert.equal(niceStep(0, 4), 1);
  const t = linearTicks([-0.123, 0.31], { include: [0] });
  assert.ok(t.min <= -0.123 && t.max >= 0.31);
  assert.ok(t.ticks.includes(0));
  const s = linearTicks([1200, 5600], { include: [0] });
  assert.equal(s.min, 0);
  assert.ok(s.max >= 5600);
  assert.deepEqual(linearTicks([], {}), { min: 0, max: 1, ticks: [0, 1] });
  const flat = linearTicks([5, 5]);
  assert.ok(flat.min < 5 && flat.max > 5);
});

test('log ticks stay positive, include 1 and thin out over many decades', () => {
  const a = logTicks([0.8, 3.5], { include: [1] });
  assert.ok(a.min > 0 && a.min <= 0.8 && a.max >= 3.5);
  assert.ok(a.ticks.includes(1));
  const b = logTicks([0.05, 20000, 0, -1], { include: [1] });
  assert.ok(b.ticks.length <= 7);
  assert.ok(b.ticks.every((t) => t > 0));
});

test('month ticks mark the first trading day of each new month', () => {
  assert.deepEqual(monthTicks(['2026-09-29', '2026-09-30', '2026-10-01', '2026-10-02', '2026-11-04', '2027-01-05']),
    [{ index: 2, label: '10月' }, { index: 4, label: '11月' }, { index: 5, label: '2027年1月' }]);
});

test('units and text never turn missing values into zero', () => {
  assert.deepEqual(sharesUnit(5e4), { div: 1e4, label: '万株' });
  assert.deepEqual(sharesUnit(900), { div: 1, label: '株' });
  assert.deepEqual(yenUnit(3e8), { div: 1e8, label: '億円' });
  assert.deepEqual(yenUnit(3e7), { div: 1e6, label: '百万円' });
  assert.equal(pct(0.0523), '+5.2%');
  assert.equal(pct(-0.1), '-10.0%');
  assert.equal(pct(null), '—');
  assert.equal(ratioText(2.345), '2.35倍');
  assert.equal(ratioText(12345.6), '12,346倍');
  assert.equal(ratioText(undefined), '—');
  assert.equal(yenText(123456789), '1.23億円');
  assert.equal(yenText(2500000), '2.5百万円');
  assert.equal(yenText(NaN), '—');
  assert.equal(tickText(0.1, 'pct'), '+10%');
  assert.equal(tickText(-0.05, 'pct'), '-5%');
  assert.equal(tickText(20000, 'shares', { div: 1e4 }), '2');
});

const PRICE_COLUMNS = ['date', 'open', 'high', 'low', 'close'];

test('daily candles are read in date order and broken ones are dropped', () => {
  const prices = creditPrices({ priceColumns: PRICE_COLUMNS, prices: [
    ['2026-12-11', 101, 105, 99, 104], ['2026-12-10', 100, 102, 98, 99], ['2026-12-09', null, 1, 1, 1], 'x',
  ] });
  assert.deepEqual(prices.map((p) => p.date), ['2026-12-10', '2026-12-11']);
  assert.deepEqual(creditPrices({}), []);
});

test('the timeline joins candles and balances by date; the newest day can be price only', () => {
  const t = creditTimeline({
    status: 'ok', columns: COLUMNS, priceColumns: PRICE_COLUMNS,
    rows: [['2026-12-09', '2026-12-10', '2026-12-08', 99, 1000, 100000, 0, 0, -0.01, null, null],
      ['2026-12-10', '2026-12-11', null, 99, 1000, 100000, 0, 0, -0.01, null, null]],
    prices: [['2026-12-08', 100, 101, 98, 99], ['2026-12-10', 100, 102, 98, 99], ['2026-12-11', 99, 105, 99, 104]],
  });
  assert.deepEqual(t.map((r) => r.date), ['2026-12-08', '2026-12-09', '2026-12-10', '2026-12-11']);
  assert.equal(t[1].candle, null);                 // 約定なしの日は信用残だけ
  assert.equal(t[1].credit.priceDate, '2026-12-08');
  assert.equal(t[3].credit, null);                 // 最新の日の信用残はまだ公表されていない
  assert.equal(t[3].candle.close, 104);
  assert.equal(t[0].credit, null);
});
