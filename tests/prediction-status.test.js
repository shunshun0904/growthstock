/**
 * 予測の状態の表示（src/lib/predictions.js predictionStatusView / noCandidateReason / dayOrigin）。
 *
 * 2026-12-01 は高値更新が25銘柄あったが、20営業日のクールダウンで全部落ちて候補が0件になり、画面は前の日（11/30）の
 * 予測を最新の予測のように出し続けた（運用者の依頼 2026-12-03「ダッシュボードの予測対象なし表示の改善」）。
 *
 * - 候補あり（success）: 状態の枠は出さない（今の表示のまま。運用者の選択「出さない」）
 * - 0件（no_candidates）: 「本日の予測対象銘柄はありません」と理由・各段の件数・予測基準日。下の候補は過去の予測と明示
 * - どの段で0件になったか（売買代金・市場区分・普通株式）。特定できなければ推測しない
 * - データ不足（data_unavailable）・失敗（failed）は、通常の0件と別の表示
 * - 状態ファイルが無い・古い（予測ファイルの最新の日より前）なら今までどおり
 *
 * 2026-12-01 の状態は research/prediction_status.py が作った形そのまま（tests/fixtures/prediction-status-2026-12-01.json）。
 *
 *   node --test tests/prediction-status.test.js
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { predictionStatusView, noCandidateReason, dayOrigin, fmtJaDate } from '../src/lib/predictions.js';

const DEC1 = JSON.parse(readFileSync(new URL('./fixtures/prediction-status-2026-12-01.json', import.meta.url), 'utf8'));
const PRED = { asOf: '2026-11-30', dates: ['2026-11-24', '2026-11-25', '2026-11-26', '2026-11-27', '2026-11-30'],
               model: { trainedAt: '2026-11-28T00:00:00' } };

/** 状態ファイル（research/prediction_status.py build_status の形）。counts は段の順の件数 */
function status(date, kind, reason, counts, latest = '2026-11-30') {
  const keys = ['raw_bars', 'new_high', 'cooldown', 'high_window', 'liquidity', 'market_cap', 'market_filter',
                'common_stock', 'fund_filter', 'final'];
  const labels = { raw_bars: '当日の日足データ', new_high: '約78週の高値更新', cooldown: '20営業日クールダウン適用後',
                   high_window: '高値の窓が定まる銘柄（上場直後を除く）',
                   liquidity: '売買代金フィルター適用後（20日平均 0.1億円以上）', market_cap: '時価総額の帯の適用後',
                   market_filter: '市場区分フィルター適用後（ETF・REIT などを除く）',
                   common_stock: '普通株式フィルター適用後（優先株などを除く）', fund_filter: '財務の条件の適用後',
                   final: '最終予測候補' };
  const stages = keys.map((k, i) => ({ key: k, label: labels[k], count: counts[i],
                                       active: !['market_cap', 'fund_filter'].includes(k) }));
  const at = (k) => counts[keys.indexOf(k)];
  return {
    schemaVersion: 1, generatedAt: '2026-12-02T11:00:00+00:00', prediction_date: date, prediction_status: kind,
    no_candidate_reason: reason, raw_bar_count: at('raw_bars'), new_high_count: at('new_high'),
    cooldown_pass_count: at('cooldown'), liquidity_pass_count: at('liquidity'),
    market_filter_pass_count: at('market_filter'), common_stock_pass_count: at('common_stock'),
    final_candidate_count: at('final'), latest_candidate_date: latest, stages,
    conditions: { highWindow: 368, cooldown: 20, minTradingValue: 0.1 }, detail: null, run: null,
  };
}

test('2026-12-01 の実際の形: 高値更新 25 → クールダウン後 0 → 予測対象なし（理由はクールダウン）', () => {
  assert.equal(DEC1.prediction_status, 'no_candidates');
  const v = predictionStatusView(PRED, DEC1);
  assert.equal(v.show, true);
  assert.equal(v.kind, 'no_candidates');
  assert.equal(v.badge, '予測対象なし');
  assert.equal(v.title, '本日の予測対象銘柄はありません');
  assert.equal(v.reason, '高値更新銘柄は25銘柄ありましたが、20営業日以内の高値更新履歴による'
    + 'クールダウン条件に該当したため、すべて除外されました。');
  assert.deepEqual(v.facts, [
    { label: '高値更新銘柄数', value: '25銘柄' },
    { label: 'クールダウン適用後', value: '0銘柄' },
    { label: '予測対象銘柄', value: '0銘柄' },
    { label: '予測基準日', value: '2026年12月1日' },
  ]);
  // 予測の日（12/1）と、下に出している候補の日（11/30）を取り違えない
  assert.equal(v.date, '2026-12-01');
  assert.equal(v.latest, '2026-11-30');
  assert.equal(v.pastNote, '下に出している候補は2026年11月30日の予測（過去の予測）です。2026年12月1日の予測ではありません。');
  // 各段の件数（掛けていない段は出さない）
  assert.deepEqual(v.stages.map((s) => [s.key, s.count]), [
    ['raw_bars', 4449], ['new_high', 25], ['cooldown', 0], ['high_window', 0], ['liquidity', 0],
    ['market_filter', 0], ['common_stock', 0], ['final', 0]]);
  // 表で目立たせるのは最初に0件になった段（クールダウン）だけ
  assert.equal(v.zeroKey, 'cooldown');
  // 11/30 の候補は「過去の予測」（今日の戦略の見出し・サマリーの印）
  assert.equal(dayOrigin(PRED, '2026-11-30', DEC1).past, true);
});

test('売買代金で0件: 25 → クールダウン後 10 → 売買代金 0（減らなかった段の名前は出さない）', () => {
  const s = status('2026-12-02', 'no_candidates', 'liquidity', [4449, 25, 10, 10, 0, 0, 0, 0, 0, 0]);
  const v = predictionStatusView(PRED, s);
  assert.equal(v.show, true);
  assert.equal(v.reason, '20営業日クールダウン適用後に残った10銘柄は、売買代金の条件（20日平均 0.1億円以上）に届かず、'
    + 'すべて除外されました。');
  assert.deepEqual(v.facts.map((f) => [f.label, f.value]), [
    ['高値更新銘柄数', '25銘柄'], ['クールダウン適用後', '10銘柄'],
    ['売買代金フィルター適用後（20日平均 0.1億円以上）', '0銘柄'], ['予測対象銘柄', '0銘柄'],
    ['予測基準日', '2026年12月2日']]);
  assert.equal(v.zeroKey, 'liquidity');
});

test('市場区分・普通株式で0件: 0件になった段の条件を出す', () => {
  const mf = status('2026-12-02', 'no_candidates', 'market_filter', [4449, 25, 3, 3, 2, 2, 0, 0, 0, 0]);
  assert.equal(noCandidateReason(mf), '売買代金フィルター適用後（20日平均 0.1億円以上）に残った2銘柄は、'
    + '市場区分の条件（ETF・REIT などを除く）で、すべて除外されました。');
  const cs = status('2026-12-02', 'no_candidates', 'common_stock_filter', [4449, 25, 1, 1, 1, 1, 1, 0, 0, 0]);
  assert.equal(noCandidateReason(cs), '20営業日クールダウン適用後に残った1銘柄は、普通株式の条件（優先株などを除く）で、'
    + 'すべて除外されました。');
  // クールダウンで減らなければ、高値更新の数で言う
  const all = status('2026-12-02', 'no_candidates', 'liquidity', [4449, 4, 4, 4, 0, 0, 0, 0, 0, 0]);
  assert.equal(noCandidateReason(all), '高値更新銘柄は4銘柄ありましたが、売買代金の条件（20日平均 0.1億円以上）に届かず、'
    + 'すべて除外されました。');
});

test('高値更新が無い日・原因が特定できない日（推測で理由を書かない）', () => {
  const none = status('2026-12-02', 'no_candidates', 'no_new_high', [4449, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  assert.equal(noCandidateReason(none), 'この日に約78週の高値を更新した銘柄はありませんでした。');
  const unknown = status('2026-12-02', 'no_candidates', 'unknown', [4449, 25, 3, 3, 3, 3, 3, 3, 3, 0]);
  const v = predictionStatusView(PRED, unknown);
  assert.equal(v.show, true);
  assert.equal(v.reason, '絞り込みの途中に残った銘柄はありましたが、予測対象に残りませんでした。原因は特定できていません。');
  assert.ok(!/クールダウン条件|売買代金の条件|市場区分の条件|普通株式の条件/.test(v.reason));
  assert.equal(v.zeroKey, null);                                     // 特定できない段は目立たせない
  // 件数が欠けていても推測しない
  const gap = status('2026-12-02', 'no_candidates', 'liquidity', [4449, 25, null, null, 0, 0, 0, 0, 0, 0]);
  assert.match(noCandidateReason(gap), /原因は特定できていません/);
});

test('候補あり（最終 5）: 状態の枠は出さず、今の表示のまま', () => {
  const s = status('2026-12-02', 'success', null, [4449, 30, 6, 6, 5, 5, 5, 5, 5, 5], '2026-12-02');
  const pred = { ...PRED, asOf: '2026-12-02' };
  const v = predictionStatusView(pred, s);
  assert.equal(v.show, false);
  assert.equal(v.pastNote, null);
  assert.equal(dayOrigin(pred, '2026-12-02', s).past, false);
  assert.equal(dayOrigin(pred, '2026-11-30', s).past, true);           // 前の日を選べば今までどおり過去の日
});

test('日足が無い（データ不足）: 通常の0件と別の表示', () => {
  const s = { schemaVersion: 1, generatedAt: '2026-12-02T11:00:00+00:00', prediction_date: '2026-12-02',
              prediction_status: 'data_unavailable', no_candidate_reason: null, raw_bar_count: 0,
              new_high_count: null, cooldown_pass_count: null, liquidity_pass_count: null,
              market_filter_pass_count: null, common_stock_pass_count: null, final_candidate_count: null,
              latest_candidate_date: '2026-12-01', stages: [], conditions: null,
              detail: { failed_step: null, failed_step_label: null,
                        message: '2026-12-02 の日足が保存データに無い（最終バー 2026-12-01）。取り込みを疑う' },
              run: { id: '1', url: 'https://github.com/o/r/actions/runs/1' } };
  const v = predictionStatusView({ ...PRED, asOf: '2026-12-01' }, s);
  assert.equal(v.show, true);
  assert.equal(v.kind, 'data_unavailable');
  assert.equal(v.badge, 'データ不足');
  assert.notEqual(v.title, '本日の予測対象銘柄はありません');
  assert.match(v.reason, /2026年12月2日の日足データが保存データにありません。予測対象なしではありません。/);
  assert.equal(v.note, s.detail.message);
  assert.equal(v.runUrl, 'https://github.com/o/r/actions/runs/1');
  assert.deepEqual(v.facts, [{ label: '予測基準日', value: '2026年12月2日' }, { label: '当日の日足データ', value: '0件' }]);
  assert.match(v.pastNote, /2026年12月1日の予測（過去の予測）/);
});

test('処理の失敗: エラーとして出す（0件とは別）', () => {
  const s = { schemaVersion: 1, generatedAt: '2026-12-02T11:00:00+00:00', prediction_date: '2026-12-02',
              prediction_status: 'failed', no_candidate_reason: null, raw_bar_count: null, new_high_count: null,
              cooldown_pass_count: null, liquidity_pass_count: null, market_filter_pass_count: null,
              common_stock_pass_count: null, final_candidate_count: null, latest_candidate_date: '2026-12-01',
              stages: [], conditions: null,
              detail: { failed_step: 'build', failed_step_label: '予測用データの作成', message: null }, run: null };
  const v = predictionStatusView({ ...PRED, asOf: '2026-12-01' }, s);
  assert.equal(v.show, true);
  assert.equal(v.kind, 'failed');
  assert.equal(v.tone, 'red');
  assert.equal(v.badge, 'エラー');
  assert.equal(v.title, '予測処理が失敗しました');
  assert.equal(v.reason, '2026年12月2日の予測は出ていません。予測対象なしではありません。失敗した段：予測用データの作成。');
  assert.deepEqual(v.facts, [{ label: '予測基準日', value: '2026年12月2日' }, { label: '失敗した段', value: '予測用データの作成' }]);
  // 日付が分からない失敗（生データの取り出しで止まった）も出す
  const early = { ...s, prediction_date: null, detail: { failed_step: 'download', failed_step_label: '生データの取り出し' } };
  const e = predictionStatusView({ ...PRED, asOf: '2026-12-01' }, early);
  assert.equal(e.show, true);
  assert.match(e.reason, /^最新の予測は出ていません。/);
});

test('過去の予測との分離: 状態が予測ファイルの最新の日より古ければ出さない（後から予測が出ている）', () => {
  // 12/1 は0件だったが、その後 12/2 の予測が出た（予測ファイルの asOf が 12/2）
  const v = predictionStatusView({ ...PRED, asOf: '2026-12-02' }, DEC1);
  assert.equal(v.show, false);
  assert.equal(v.pastNote, null);
  assert.equal(dayOrigin({ ...PRED, asOf: '2026-12-02' }, '2026-12-02', DEC1).past, false);
  // 失敗も、その日の予測が出ていれば出さない
  const failedOld = { ...DEC1, prediction_status: 'failed', prediction_date: '2026-11-30', stages: [],
                      detail: { failed_step: 'commit', failed_step_label: '予測のコミット', message: null } };
  assert.equal(predictionStatusView(PRED, failedOld).show, false);
});

test('状態ファイルが無い・形が違う: 今までどおり（枠を出さず、最新の日は過去の日にしない）', () => {
  assert.equal(predictionStatusView(PRED, null), null);
  assert.equal(predictionStatusView(PRED, { prediction_status: 'maybe' }), null);
  assert.equal(predictionStatusView(PRED, 'x'), null);
  assert.equal(dayOrigin(PRED, '2026-11-30').past, false);
  assert.equal(dayOrigin(PRED, '2026-11-30', null).past, false);
  assert.equal(dayOrigin(PRED, '2026-11-27').past, true);
});

test('予測基準日の書き方', () => {
  assert.equal(fmtJaDate('2026-12-01'), '2026年12月1日');
  assert.equal(fmtJaDate('2026-12-01T11:00:00+00:00'), '2026年12月1日');
  assert.equal(fmtJaDate(null), '不明');
});
