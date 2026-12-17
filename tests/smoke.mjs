/**
 * ブラウザ・スモークテスト。
 * ビルド済み dist を静的配信し、Chromium で3つの View を実際に描画して検証する。
 * データは tests/fixtures/synthetic-stocks.json (合成データ) を使用する。
 *
 *   node tests/smoke.mjs
 */
import { chromium } from 'playwright';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const DIST = path.join(ROOT, 'dist');
const FIXTURE = path.join(ROOT, 'tests', 'fixtures', 'synthetic-stocks.json');
// 予測タブも合成データで描く。実データを使うと、その日の候補数や
// モデルの有無で結果が変わり、失敗したときに再現できない
const PRED_FIXTURE = path.join(ROOT, 'tests', 'fixtures', 'synthetic-predictions.json');
const FILINGS_FIXTURE = path.join(ROOT, 'tests', 'fixtures', 'synthetic-filings.json');
const SAMPLES_FIXTURE = path.join(ROOT, 'tests', 'fixtures', 'synthetic-new-samples.json');
// スコアと収益の分布。tests/test_score_dist.py の合成データを research/score_dist.py に通して作った
const SCORE_DIST_FIXTURE = path.join(ROOT, 'tests', 'fixtures', 'synthetic-score-dist.json');
// 候補銘柄のニュースのリンクを確かめた結果。research/news_links.py の書き出しで作った（偽の取得。9324 の掲示板は開けない）
const NEWS_FIXTURE = path.join(ROOT, 'tests', 'fixtures', 'synthetic-news-links.json');
// 予測の状態（research/prediction_status.py が書く）。既定は候補がある日（success。合成の予測データの 2026-09-11・5件）。
// 実データの状態ファイルは日によって0件・失敗になるので、ほかの確かめが日によって変わらないよう合成のものに差し替える
const STATUS_FIXTURE = path.join(ROOT, 'tests', 'fixtures', 'synthetic-prediction-status.json');
// 2026-12-01 の実際の状態（高値更新 25 → クールダウン後 0 → 予測対象なし）。research/prediction_status.py が作った形そのまま
const DEC1_STATUS_FIXTURE = path.join(ROOT, 'tests', 'fixtures', 'prediction-status-2026-12-01.json');
const SHOTS = process.env.SMOKE_ARTIFACT_DIR || path.join(ROOT, 'docs');
fs.mkdirSync(SHOTS, { recursive: true });

const MIME = {
  '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.svg': 'image/svg+xml',
};

const server = http.createServer((req, res) => {
  let rel = decodeURIComponent(req.url.split('?')[0]);
  if (rel === '/') rel = '/index.html';
  // データファイルだけは合成フィクスチャに差し替える
  const fixtures = {
    '/data/valuations.json': path.join(ROOT, 'tests', 'fixtures', 'synthetic-valuations.json'),
    '/data/stocks.json': FIXTURE,
    '/data/predictions.json': PRED_FIXTURE,
    '/data/filings.json': FILINGS_FIXTURE,
    '/data/new_samples.json': SAMPLES_FIXTURE,
    '/data/score_dist.json': SCORE_DIST_FIXTURE,
    '/data/news_links.json': NEWS_FIXTURE,
    '/data/prediction_status.json': STATUS_FIXTURE,
  };
  const file = fixtures[rel] || path.join(DIST, rel);
  if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404).end('not found');
    return;
  }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});

const failures = [];
const check = (cond, label) => {
  console.log(`${cond ? '  ok  ' : ' FAIL '} ${label}`);
  if (!cond) failures.push(label);
};

await new Promise((r) => server.listen(0, r));
const base = `http://127.0.0.1:${server.address().port}/`;

// 環境ごとの Chromium の場所を解決する。
// - このリポジトリの CI: playwright が ~/.cache/ms-playwright に自前で用意する
// - 一部のサンドボックス: /opt/pw-browsers/chromium にプリインストールされている
// 存在するときだけ executablePath を渡し、無ければ playwright の解決に任せる。
const PREINSTALLED = process.env.PLAYWRIGHT_CHROMIUM_PATH || '/opt/pw-browsers/chromium';
const launchOptions = fs.existsSync(PREINSTALLED) ? { executablePath: PREINSTALLED } : {};
console.log(launchOptions.executablePath
  ? `Chromium: ${PREINSTALLED} (プリインストール)`
  : 'Chromium: playwright 管理のブラウザを使用');
const browser = await chromium.launch(launchOptions);
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });

await page.route('**/data/active_models.json*', (route) => route.fulfill({
  json: { kind: 'fixed_return', models: [{ dataThrough: '2026-11-02', trainTo: '2026-10-02' }] },
}));
const consoleErrors = [];
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
page.on('pageerror', (e) => consoleErrors.push(`pageerror: ${e.message}`));
// リカレンス・ネットワークのデータ（隠している間はどのタブも読まない。下の「隠したタブ」）
const recurrenceRequests = [];
page.on('request', (r) => { if (r.url().includes('/data/recurrence/')) recurrenceRequests.push(r.url()); });
// 価格帯別出来高の集計（2026-11-21 からタブを隠し、公開もやめた。隠している間はどのタブも読まない）
const volumeProfileRequests = [];
page.on('request', (r) => { if (r.url().includes('/data/volume-profile')) volumeProfileRequests.push(r.url()); });

console.log('\n== ブレイク予測 View ==');
await page.goto(base, { waitUntil: 'networkidle' });
await page.waitForSelector('.pred-row', { timeout: 15000 });

const predBody = await page.textContent('body');
const nRows = await page.locator('.pred-row').count();
check(nRows === 5, `候補が5件描画される (実際: ${nRows})`);

// モデル別の百分位の表（運用者の指示 2026-10-12「12個全てを載せてほしい。棒グラフ形式でなくてよい。大小が分かればよい」）。
// 行 = ラベル（1.2σ / 1.5σ）、列 = 学習器。合成データは 1.8σ とロジスティック回帰を含む12本（外す前の日の予測ファイルの形）で、
// 5件目だけ logit_k15 と 1.5σ の cat が欠ける（欠けたマスの「—」を見るため。logit_k15 は外したモデルなので表に出ない。
// 2026-10-30 に規則が 基準ラベルの3本に戻ったので、欠けるマスを規則の外の 1.5σ の行に移した）。
// ロジスティック回帰（LR / LR15）は運用者の指示（2026-10-29）で 2026-11-02 の予測から外し、前の日の値も出さない。1.8σ の4本は運用者の依頼（2026-10-24「1.8σの週次学習はなくしたはずです」→「採点・表示からも外す」）で、
// 予測ファイルに値があっても出さない（src/lib/predictions.js の RETIRED_VARIANTS）
const gridCells = page.locator('.pred-list .pred-row .pred-main .pred-mg .c');
check((await gridCells.count()) === nRows * 6, `行ごとに6マス（1.8σ の4本とロジスティック回帰は出さない） (実際: ${await gridCells.count()})`);
const firstGrid = page.locator('.pred-row').first().locator('.pred-main .pred-mg');
const heads = await firstGrid.locator('.h').allTextContents();
check(heads.join(',') === ',LGB,XGB,CAT', `列は LGB / XGB / CAT（LR は出さない） (実際: ${heads.join(',')})`);
const labels = await firstGrid.locator('.r').allTextContents();
check(labels.join(',') === '1.2σ,1.5σ', `行は 1.2σ / 1.5σ（1.8σ の行は出さない） (実際: ${labels.join(',')})`);
const vals = await firstGrid.locator('.c').allTextContents();
check(vals.join(',') === '85,96,98,84,97,97', `1件目の6本の値 (実際: ${vals.join(',')})`);
check(((await firstGrid.locator('.c').first().getAttribute('title')) || '').includes('過去スコア分布の下から 85.0%'),
      'マスの title に小数1桁の百分位が出る');
const look = (loc) => loc.evaluate((el) => {
  const st = getComputedStyle(el);
  return `${st.backgroundColor}|${st.color}`;
});
check((await look(firstGrid.locator('.c').nth(2))) === 'rgb(219, 234, 254)|rgb(10, 14, 23)',
      '98 のマスは最上位（95以上）の色に暗い字');
// 行は並び順で探さず、銘柄名で探す（並び順は下で別に確かめる）
const rowOf = (name) => page.locator('.pred-row', { hasText: name });
const lowCell = rowOf('野村アセットマネジメント').locator('.pred-main .pred-mg .c').first();   // 37.3
check((await look(lowCell)) === 'rgb(29, 78, 216)|rgb(232, 237, 246)', '37 のマスは 30 の区分の色に明るい字');
const naCells = rowOf('大和自動車交通').locator('.pred-main .pred-mg .c.na');
check((await naCells.count()) === 1 && ((await naCells.textContent()) || '').includes('—'),
      '欠けたモデルのマスは「—」');
check((await page.locator('.pred-ms-i').count()) === 0, 'モデル別の縦棒は出さない');
check(!predBody.includes('12本の合意'), '12本の合意（平均）は出さない');
check(predBody.includes('決定木系') && predBody.includes('厳しい到達条件') && !predBody.includes('ラベル1.8σ'),
      '塊の名前が一覧パネルに出る（外した 1.8σ の塊は出さない）');

// 同じ表でスコアそのものに切り替えられる（運用者の依頼 2026-10-16「目的変数横断での比較ができないので、モデルのスコア自体も
// 表示してほしい。同じ形式で、青白の濃淡でモデル×目的変数横断で色付け」）。色の物差しはその表の6本の中の最小〜最大
await page.locator('.pred-metric button', { hasText: 'スコア' }).click();
const scoreVals = await firstGrid.locator('.c').allTextContents();
check(scoreVals.length === 6 && scoreVals.every((v) => /^\d\.\d{2}$/.test(v)),
      `スコアに切り替えると1件目の6マスが小数2桁のスコアになる (実際: ${scoreVals.slice(0, 3).join(',')}…)`);
check((await page.locator('.pred-row').first().locator('.pred-ms .lab').textContent()).includes('モデル別のスコア'),
      '見出しが「モデル別のスコア」になる');
check((await page.locator('.pred-row').first().locator('.pred-ms-grad i').count()) === 1, 'スコアの色の物差し（最小〜最大の帯）が見出しに出る');
await page.locator('.pred-metric button', { hasText: '百分位' }).click();
check((await firstGrid.locator('.c').allTextContents()).join(',') === '85,96,98,84,97,97',
      '百分位に戻すと元の値');
check(predBody.includes('並べているモデル'), 'モデル一覧パネルが表示される');
check(predBody.includes('LightGBM（1.5σ）') && predBody.includes('CatBoost（1.5σ）') && !predBody.includes('（1.8σ）')
        && !predBody.includes('ロジスティック回帰（1.5σ）'),
  '6本の日本語名が出る（1.8σ の4本とロジスティック回帰は並べているモデルにも出さない）');
// 今日の戦略パネル（docs/PLAYBOOK.md の手順）。
// 合成データは候補5件。2026-10-12 から発火の数では見送らないので「発火が少ない日」。
// 基準ラベルの3本（2026-10-30 からの規則）がすべて95以上の候補は無いので、買う銘柄は出ない
const strat = await page.textContent('.strat');
check(strat.includes('今日の戦略'), '戦略パネルが表示される');
check(strat.includes('発火が少ない日'), '発火5件の日は「発火が少ない日」と出る（見送りではない）');
check(strat.includes('発火の数では見送らない'), 'パネルの見出しに「発火の数では見送らない」と出る');
check(strat.includes('基準ラベルの3本がすべて95以上の銘柄はありません'), '買わない理由（基準を満たす銘柄なし）が出る');
check(strat.includes('基準ラベルの3本（LGB・XGB・CAT）がすべて95以上の銘柄を2件まで'), 'パネルの見出しに規則（基準ラベルの3本）が出る');
check((await page.locator('.strat-pick').count()) === 0,
      '基準を満たす銘柄が無い日は買う銘柄を出さない');
check(strat.includes('発火数'), '発火数が表示される');
check(!strat.includes('NaN') && !strat.includes('undefined'),
      '戦略パネルに NaN / undefined が出ていない');

// ランキング学習（参考。買いの規則は変えない。運用者の選択「まず並べて見る」2026-10-24）。合成データの5件に
// その日の中の順位を付けてある（ソフトバンク 1位・大和自動車交通 2位・安田倉庫 3位（50。上半分）・シンプレクス 4位・野村 5位）。
// 規則を満たす銘柄が無いので「両方使う形」は 0件 / 0件、印はどれも灰（紫の「両方使う形」は出ない）
check(strat.includes('両方使う形（参考）'), '今日の戦略に「両方使う形（参考）」が出る');
check(strat.includes('0件 / 0件（ランキング学習がその日の中で上半分）'), '規則を満たす銘柄が無い日は 0件 / 0件');
const ltrBadges = page.locator('.pred-list .pred-ltr');
check((await ltrBadges.count()) === 5, `ランキング学習の印が5件すべてに出る (実際: ${await ltrBadges.count()})`);
check(((await rowOf('ソフトバンク').locator('.pred-ltr').textContent()) || '') === 'ランキング上半分',
      'ソフトバンク（1位）は「ランキング上半分」');
check(((await rowOf('安田倉庫').locator('.pred-ltr').textContent()) || '') === 'ランキング上半分',
      '安田倉庫（3位 / 5件。百分位 50）は上半分');
check(((await rowOf('シンプレクス').locator('.pred-ltr').textContent()) || '') === 'ランキング下半分',
      'シンプレクス（4位）は「ランキング下半分」');
check(((await rowOf('ソフトバンク').locator('.pred-ltr').getAttribute('class')) || '').includes('slate'),
      '規則を満たさない候補の印は灰（両方使う形ではない）');
check(((await rowOf('ソフトバンク').locator('.pred-ltr').getAttribute('title')) || '').includes('買いの規則には使いません'),
      '印の title に「買いの規則には使いません」と出る');

// ランキング学習の順位表（運用者の依頼 2026-10-29「ランキング学習モデルによるランキングをわかりやくどこかに表示してください」
// →「予測タブに順位表」）。今日の戦略の下に、対象日の候補をランキング学習の順位の順に並べる。上位3件（百分位 50 以上）が上半分で、
// その下に区切り。規則を満たす候補は無いので「満たす」「両方使う形」は出ない。銘柄名を押すと下の一覧でその候補が開く
const ltrCard = page.locator('.card.ltr-rank');
check((await ltrCard.count()) === 1 && ((await ltrCard.locator('h2').textContent()) || '').includes('ランキング学習の順位'),
      '予測タブにランキング学習の順位表が出る');
const ltrOrderOk = await page.evaluate(() => {
  const cards = [...document.querySelectorAll('.pred > section.card')];
  const i = cards.findIndex((c) => c.classList.contains('ltr-rank'));
  return i > 0 && cards[i - 1].classList.contains('strat') && (cards[i + 1]?.textContent || '').includes('ブレイク予測');
});
check(ltrOrderOk, '順位表は今日の戦略のすぐ下・一覧（ブレイク予測）の上');
const ltrRows = ltrCard.locator('tbody tr');
const ltrNames = await ltrCard.locator('tbody .ltr-rank-nm').allTextContents();
const wantLtr = ['ソフトバンク', '大和自動車交通', '安田倉庫', 'シンプレクス', '野村アセットマネジメント'];
check(ltrNames.length === 5 && wantLtr.every((w, i) => (ltrNames[i] || '').includes(w)),
      `順位表はランキング学習の順位の順 (実際: ${ltrNames.map((t) => t.slice(0, 6)).join(' / ')})`);
const ltrRanks = await ltrCard.locator('tbody td.ltr-rank-n').allTextContents();
check(ltrRanks.join(',') === '1 / 5,2 / 5,3 / 5,4 / 5,5 / 5', `順位の列は「N / 件数」 (実際: ${ltrRanks.join(',')})`);
const ltrPcts = await ltrRows.evaluateAll((trs) => trs.map((tr) => tr.children[2].textContent));
check(ltrPcts.join(',') === '100.0,75.0,50.0,25.0,0.0', `その日の中の百分位 (実際: ${ltrPcts.join(',')})`);
const ltrClasses = await ltrRows.evaluateAll((trs) => trs.map((tr) => tr.className));
check(ltrClasses.join(',') === 'upper,upper,upper cut,lower,lower', `上半分（3件）の下に区切りの線 (実際: ${ltrClasses.join(',')})`);
check((await ltrCard.locator('.badge').count()) === 0, '規則を満たす候補が無い日は「満たす」「両方使う形」の印が出ない');
check(((await ltrCard.locator('.ltr-rank-note').textContent()) || '').includes('上の 3 件がその日の中で上半分'),
      '順位表の注記に上半分の件数が出る');
// 直近5営業日の組のランキング学習（2026-11-02 から。§82-6）の「5日の順位」と「3条件・4条件」の列。合成データでは
// ソフトバンクが日次の1位・大和自動車交通が5日の1位で、両方を満たす候補は無いので3条件・4条件の印は出ない（3条件 = 日次の
// 1位・5日の1位・基準ラベルの3本 95以上、4条件 = それに 1.5σ の3本 95以上。§87）
const ltrHeads = await ltrCard.locator('thead th').allTextContents();
check(ltrHeads.some((t) => t.includes('5日の順位')) && ltrHeads.some((t) => t.includes('3条件・4条件')),
      `順位表に「5日の順位」と「3条件・4条件」の列がある (実際: ${ltrHeads.join(' / ')})`);
const ltr5s = await ltrRows.evaluateAll((trs) => trs.map((tr) => tr.children[5].textContent));
check(ltr5s.join(',') === '3 / 9,1 / 9,5 / 9,2 / 9,7 / 9', `5日の順位の列は「N / 組の件数」 (実際: ${ltr5s.join(',')})`);
const condCells = await ltrRows.evaluateAll((trs) => trs.map((tr) => tr.children[6].textContent));
check(condCells.every((t) => t === '—'), `3条件・4条件を満たす候補が無い日は「—」 (実際: ${condCells.join(',')})`);
check(((await rowOf('ソフトバンク').locator('.pred-ltr').getAttribute('title')) || '').includes('直近5営業日の組の中で 3位 / 9件'),
      'ランキング学習の印の title に直近5営業日の組の中の順位が出る');
check((await page.locator('.pred-list .pred-cond').count()) === 0, '3条件・4条件を満たす候補が無い日は一覧に印が出ない');
check((await page.locator('.pred-list .pred-main .pred-ltr5').count()) === 5,
      '条件を満たす候補がゼロでも、主一覧の全5銘柄に5営業日順位が出る');
check((await rowOf('シンプレクス').locator('.pred-main .pred-ltr5').allTextContents()).join('').includes('2位 / 9銘柄'),
      '条件未達銘柄にも5営業日の組全体の順位を表示し、当日5件で順位を付け直さない');

const ltrHead = (await ltrCard.locator('.card-head .sub').textContent()) || '';
check(ltrHead.includes('参考に並べるだけで、買う銘柄は今日の戦略の規則のまま') && ltrHead.includes('2026/09/10 学習'),
      '順位表の見出しに「参考」とモデルの学習日が出る');
await ltrCard.locator('.ltr-rank-name', { hasText: 'シンプレクス' }).click();
await page.waitForSelector('.pred-row.open .pred-detail', { timeout: 5000 });
check(((await page.locator('.pred-row.open .pred-id').textContent()) || '').includes('シンプレクス'),
      '順位表の銘柄名を押すと、下の一覧でその候補が開く');
// 開いた行を閉じて、下の確かめを何も開いていない状態から始める
await page.locator('.pred-row.open .pred-main').click();

check(!predBody.includes('NaN'), '予測タブに NaN が出ていない');
check(!predBody.includes('undefined'), '予測タブに undefined が出ていない');

// 際どい候補の印（今の規則の線「基準ラベルの3本とも95以上」の下。2026-10-30 から）。合成データの1件目は 基準ラベルの3本で
// lgbm 85・xgb 96・cat 98（2本95以上で LightGBM が最下位。今の数字では赤の組が無いので黄）。
// 5件目の大和自動車交通も 基準ラベルの3本では際どい形（96・100・78.1。2本95以上で CatBoost が最下位）→ 印が出る
// （1.5σ の3本（92.9・100・欠け）が規則だった 2026-10-29〜10-30 は際どくなかった）
const borders = page.locator('.pred-list .pred-border');
check((await borders.count()) === 2, `際どい候補の印が2件に出る (実際: ${await borders.count()})`);
const firstBorder = page.locator('.pred-row').first().locator('.pred-border');
check(((await firstBorder.textContent()) || '').includes('基準ラベルで際どい・最下位 LightGBM'),
      '1件目は「基準ラベルで際どい・最下位 LightGBM」と出る');
check(((await firstBorder.getAttribute('class')) || '').includes('amber'), '1件目の印は黄（赤の組は無い）');
check(((await firstBorder.getAttribute('title')) || '').includes('LightGBM が一番低いときは、過去 +2.3%（200件）'),
      '印の title にその形の過去の数字が出る');
check(((await rowOf('大和自動車交通').locator('.pred-border').textContent()) || '').includes('基準ラベルで際どい・最下位 CatBoost'),
      '大和自動車交通（基準ラベルの3本で 2本95以上・残り 85未満）にも印が出る');

// 一覧の並び順（運用者の決定 2026-10-13「1.5σ の3本のうち一番低い百分位でいきましょう」を、規則の3本で続ける。2026-10-30 から
// 規則と一緒に 基準ラベルの3本。2026-10-29〜10-30 は 1.5σ の3本）。
// 合成データの 基準ラベルの3本の最小: 安田倉庫 85.0・大和自動車交通 78.1・ソフトバンク 68.4・シンプレクス 58.1・
// 野村 37.3（1.2σ の LightGBM のスコア順なら 安田倉庫・野村・シンプレクス・ソフトバンク・大和自動車交通）
const names = await page.locator('.pred-list .pred-row .pred-id strong').allTextContents();
const want = ['安田倉庫', '大和自動車交通', 'ソフトバンク', 'シンプレクス', '野村アセットマネジメント'];
check(names.length === 5 && want.every((w, i) => (names[i] || '').includes(w)),
      `一覧は 基準ラベルの3本の最小が高い順 (実際: ${names.map((t) => t.slice(0, 6)).join(' / ')})`);
const ranks = await page.locator('.pred-list .pred-rank').allTextContents();
check(ranks.join(',') === '185.0,278.1,368.4,458.1,537.3', `順位の数字は並び順で、下に最小を添える (実際: ${ranks.join(',')})`);
const rank2 = page.locator('.pred-list .pred-rank').nth(1);
check(((await rank2.getAttribute('title')) || '').includes('基準モデル（1.2σ の LightGBM）の順位 5 / 5'),
      '順位の title に基準モデルの順位を添える');
check((await rank2.evaluate((el) => getComputedStyle(el).color)) === 'rgb(151, 163, 184)',
      '最小が 85 未満の順位は控えめの字');
check(((await page.textContent('.card-head:has(h2:text-is("ブレイク予測")) .sub')) || '')
        .includes('基準ラベルの3本のうち一番低い百分位が高い順'),
      '見出しに並び順の物差しが出る');
check((await page.locator('.pred-order-note').count()) === 0, '規則の3本の値がそろった日は並び順の注記を出さない');

// 1件目を開いて、モデル別の見立てを確かめる
await page.locator('.pred-row').first().locator('.pred-main').click();
await page.waitForSelector('.pred-detail', { timeout: 5000 });
const detail = await page.textContent('.pred-detail');
check(detail.includes('モデル別の見立て'), '詳細にモデル別の見立てが出る');
check(detail.includes('タイムマシーンで見る') && !detail.includes('8軸オクタゴン'),
      '詳細の送るボタンはタイムマシーン行き（8軸オクタゴン比較のタブは隠した）');
check(detail.includes('混ぜていません'), 'アンサンブルではないと明示される');
const bigGrids = page.locator('.pred-detail .pred-mg.lg');
check((await bigGrids.count()) === 2, `詳細には百分位とスコアの2つの表が出る (実際: ${await bigGrids.count()})`);
const bigCells = await bigGrids.nth(0).locator('.c').allTextContents();
check(bigCells.length === 6 && bigCells[0] === '85.0', `詳細に6本の表（小数1桁）が出る (実際: ${bigCells.slice(0, 3).join(',')}…)`);
const bigScores = await bigGrids.nth(1).locator('.c').allTextContents();
check(bigScores.length === 6 && bigScores.every((v) => /^\d\.\d{3}$/.test(v)),
      `詳細のスコアの表は6本・小数3桁 (実際: ${bigScores.slice(0, 3).join(',')}…)`);
check(detail.includes('スコアそのもの') && detail.includes('この表の6本の中の最小〜最大'),
      '詳細にスコアの表の読み方（色はこの表の6本の中の最小〜最大）が出る');
const bigLabels = await bigGrids.nth(0).locator('.r').allTextContents();
check(bigLabels.length === 2 && !bigLabels.some((l) => l.includes('1.8σ')), `詳細の表に 1.8σ の行は無い (実際: ${bigLabels.join(' / ')})`);
// 百分位の表とスコアの表は上下に並べたとき列がそろう（列の最小幅を数字の幅に依らない値にした。2026-10-16）
const gridWidths = await bigGrids.evaluateAll((els) => els.map((e) => Math.round(e.getBoundingClientRect().width)));
check(gridWidths.length === 2 && gridWidths[0] === gridWidths[1], `詳細の2つの表は同じ幅 (実際: ${gridWidths.join(' / ')})`);
// どれも本番で使うので、1.2σ を「本番」と呼ばない（運用者の指示 2026-10-17）。規則の 1.2σ の行に「規則」と添える（2026-10-30 から）
check(detail.includes('1.2σ（規則）') && !detail.includes('1.5σ（規則）') && !detail.includes('本番'),
      '詳細の表は 1.2σ の行に「規則」と出て、どこにも「本番」と出ない');
check(/並び順\s*基準ラベルの3本の最小\s*（85\.0）/.test(detail) && /帯の基準\s*LightGBM（基準ラベル）\s*（1 \/ 5 位）/.test(detail),
      '詳細に並び順の物差し（基準ラベルの3本の最小）と帯の基準（1.2σ の LightGBM の順位）が分けて出る');
check(detail.includes('基準モデルの見立ての内訳') && detail.includes('基準モデル（上段のLightGBM）の出力を')
        && detail.includes('一覧の並び順（基準ラベルの3本の最小）の内訳ではありません'),
      '寄与の欄は 1.2σ の LightGBM のものと明示される');
// 上位10%と見たモデルの数は、画面で表に出すモデル（1.2σ・1.5σ の木3本ずつ）の百分位から数え直す（予測ファイルの agree90 /
// agreeK90 は外す前の日はロジスティック回帰・1.8σ を含む数）。1件目の 1.2σ は 85・96・98、1.5σ は 83.6・97.1・97.4 なので
// どちらも 2/3（ファイルの値は 2/4・4/8）
check(detail.includes('上位10%と見たモデル') && /1\.2σ\s*2\/3/.test(detail) && detail.includes('（1.5σ 2/3）')
        && !detail.includes('4/8') && !detail.includes('2/4'),
      '詳細に上位10%と見たモデルの数（1.2σ の木3本と、1.5σ の木3本）が出る');
check(detail.includes('旧σモデルでの過去成績は固定%モデルの運用成績を示すものではありません'), '詳細に「1.5σ・1.8σ も95以上」を足しても安定しない（実験82）と出る');
check(!detail.includes('12本の合意'), '詳細にも12本の合意（平均）は出さない');
// 次の決算発表（予測日までに公表済みの予定）。合成データの1件目は7営業日後（持つ20営業日の中 → 黄）、
// 4件目は36営業日後（灰）、ほかは未公表（灰）。帯に「20営業日以内に決算 1 / 5」
const earnBadges = page.locator('.pred-list .pred-earn');
check((await earnBadges.count()) === 5, `次の決算の印が全件に出る (実際: ${await earnBadges.count()})`);
const firstEarn = page.locator('.pred-row').first().locator('.pred-earn');
check(((await firstEarn.textContent()) || '').includes('決算 7営業日後')
      && ((await firstEarn.getAttribute('class')) || '').includes('amber'), '1件目は「決算 7営業日後」で黄');
const strip = (await page.textContent('.pred-strip')) || '';
check(strip.includes('20営業日以内に決算') && /1\s*\/\s*5/.test(strip), '帯に「20営業日以内に決算 1 / 5」が出る');
check(((await page.textContent('.pred-detail')) || '').includes('次の決算発表 2026/09/25（第2四半期）'),
      '詳細に次の決算発表の日付と四半期が出る');

// 効いた特徴量は日本語名で出す（public/data/feature_names.json。元の列名はホバーの説明に添える）
const featNames = await page.locator('.pred-detail .pred-feats .pred-b .k').allTextContents();
check(featNames.length > 0 && featNames[0] === '20日ボラティリティ' && !featNames.some((t) => /_/.test(t)),
      `効いた特徴量が日本語名で出る (実際: ${featNames.slice(0, 3).join(' / ')})`);
const featTitle = await page.locator('.pred-detail .pred-feats .pred-b').first().getAttribute('title');
check((featTitle || '').includes('（vol_20d）'), 'ホバーの説明に元の列名が添えてある');
const borderNote = await page.textContent('.pred-detail .pred-border-note');
check((borderNote || '').includes('基準ラベルの3本で見た際どい候補') && (borderNote || '').includes('+2.3%（200件）'),
      '詳細の先頭に際どい候補の注意（基準ラベルの3本）が出る');
await page.screenshot({ path: path.join(SHOTS, 'screenshot-prediction.png') });
await page.locator('.pred-row').first().locator('.pred-main').click();

console.log('\n== タイムマシーン View ==');
await page.getByRole('tab', { name: 'タイムマシーン' }).click();
await page.waitForSelector('#tm-stock', { timeout: 10000 });
// 過去スナップショットを持つ銘柄を明示的に選択する
await page.selectOption('#tm-stock', { label: '0001 テスト銘柄A' });
await page.waitForTimeout(300);
const tmBody = await page.textContent('body');
check(tmBody.includes('6ヶ月前') && tmBody.includes('3ヶ月前'), '過去スナップショットが表示される');
check(tmBody.includes('78週高値を更新'), 'ストーリータイムラインのイベントが表示される');
check(await page.locator('.recharts-line').count() >= 1, '株価推移チャートが描画される');
await page.screenshot({ path: path.join(SHOTS, 'screenshot-timemachine.png') });

console.log('\n== 理論株価ランキング ==');
await page.getByRole('tab', { name: '理論株価', exact: true }).click();
await page.locator('.valuation-table tbody tr').first().waitFor();
check(await page.locator('.valuation-table tbody tr').count() === 3, '算出不可を含む全銘柄を表示する');
check((await page.locator('.valuation-table tbody tr').first().textContent()).includes('TEST1'), 'RIMは理論株価に対する現在株価の割合が低い順');
check((await page.locator('.valuation-table').textContent()).includes('提供EPS・BPSを使用'), 'RIMの提供EPS・BPSによる補完元を表示する');
check((await page.locator('.valuation-table tbody tr').first().textContent()).includes('赤字・回復仮定あり'), '赤字RIMの回復仮定を評価額の行に表示する');
check((await page.locator('.valuation-view').textContent()).includes('回復が実現するという予測ではありません'), '回復ケースを業績予想と区別する');
check(await page.locator('.valuation-view .recharts-wrapper').count() === 0, '20営業日の株価比較は表示しない');
await page.getByRole('combobox', { name: '算出方法' }).selectOption('ddm');
check((await page.locator('.valuation-table tbody tr').first().textContent()).includes('TEST0'), '配当割引法へ切り替えると順位も切り替わる');
check(await page.getByRole('combobox', { name: '算出方法' }).locator('option').count() === 2, '算出方法はRIMと配当割引法の2種類');
check((await page.locator('.valuation-table').textContent()).includes('前営業日'), '前営業日の終値を使った場合は日付に明示する');
check((await page.locator('.valuation-table').textContent()).includes('自己株式数が欠損'), '算出不可の具体的な原因を表示する');
await page.setViewportSize({ width: 390, height: 844 });
check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), '理論株価はスマホで横にはみ出さない');
await page.setViewportSize({ width: 1440, height: 1000 });
await page.getByRole('tab', { name: 'タイムマシーン' }).click();

console.log('\n== 信用取引 ==');
// 運用者の依頼 2026-12-17「日次の信用取引に関するデータはもはや、ダッシュボードに表示させたほうがよいデータだと思ってます」→
// 選択「新しいタブを足す」「ブレイク予測の右」「9/25 からだけ」。同じ日の続き「日次の株価自体も載せて欲しい」「直近2ヶ月のみで良い」→
// 選択「ローソク足」「平均建値の線を重ねる」。合成データ（tests/fixtures/synthetic-stocks.json の credit。scripts/credit_view.py で
// 作った作り物。9/25〜12/11 の日足と 12/10 までの信用残から、2か月の窓で 10/12 より後だけ）: A は信用残の最新の日（12/10）に
// 買い方 +10.0%・売り方 +4.3%・信用倍率 4.00倍・買い残 200,000株・2.00億円、株価の最新の日（12/11）の終値 1,110円。日足は45日
// （陽線・陰線が交互）、信用残は44日。B は最後の5日が売り残 0株（売り方の損益率と信用倍率は出さない）。C はデータなし（予測の
// 候補でないので、このタブには出ない）
// 銘柄の並び（運用者の依頼 2026-12-17「推論対象銘柄かつブレイク予測タブのランキング順のほうが実用的です。（上のほうが最近に
// 予測された銘柄）」→ 選択「予測日ごとに順位を添える」）: ブレイク予測の候補だけを、予測日の新しい順・その日の一覧の順に出す。
// 合成の予測データ（2026-09-11 の5件）に、画面の銘柄 A・B を候補にした前の日（09-10）を足したものに、このタブの間だけ差し替える。
// 09-10 の一覧の順は A（3本とも95）・B（最小90）。B は 09-11 にも候補（最小20。その日の6位）なので 09-11 に1回だけ出る。
// 画面の銘柄 C は候補でないので出さない
const crPredFixture = JSON.parse(fs.readFileSync(PRED_FIXTURE, 'utf-8'));
const crCand = (code, date, pcts, score) => ({
  code, jqCode: `${code}0`, name: `テスト銘柄${{ '0001': 'A', '0002': 'B' }[code]}`, date, score, rankInDay: 1, nInDay: 1,
  byModel: Object.fromEntries(Object.entries(pcts).map(([m, p]) => [m, { score: 0.1, pctHistorical: p }])),
});
crPredFixture.dates = ['2026-09-10', ...crPredFixture.dates];
crPredFixture.candidates = [
  ...crPredFixture.candidates,
  crCand('0002', '2026-09-11', { lgbm: 20, xgb: 20, cat: 20 }, 0.2),
  crCand('0002', '2026-09-10', { lgbm: 90, xgb: 99, cat: 99 }, 0.5),
  crCand('0001', '2026-09-10', { lgbm: 95, xgb: 95, cat: 95 }, 0.4),
];
const crExpected = (await import('../src/lib/strategy.js')).orderRows(crPredFixture.candidates.filter((c) => c.date === '2026-09-11'));
const crLabel = (c) => `${c.order}位 ${c.code} ${c.name}${c.code === '0002' ? '' : '（信用残のデータなし）'}`;
await page.route('**/data/predictions.json*', (route) => route.fulfill({ json: crPredFixture }));
await page.reload({ waitUntil: 'networkidle' });
await page.getByRole('tab', { name: '信用取引', exact: true }).click();
await page.waitForSelector('.credit-view', { timeout: 10000 });
const crSelect = page.getByLabel('信用取引の銘柄', { exact: true });
const crGroups = await crSelect.locator('optgroup').evaluateAll((gs) => gs.map((g) => ({
  label: g.label, options: [...g.querySelectorAll('option')].map((o) => o.textContent),
})));
check(crGroups.length === 2 && crGroups[0].label === '2026/09/11 の予測（候補 6銘柄）' && crGroups[1].label === '2026/09/10 の予測（候補 2銘柄）',
      `信用取引: 予測日ごとの見出しで新しい日が上 (実際: ${crGroups.map((g) => g.label).join(' / ')})`);
check(crExpected.find((c) => c.code === '0002')?.order === 6 && crGroups[0]?.options.join('|') === crExpected.map(crLabel).join('|'),
      `信用取引: 09-11 はブレイク予測の一覧と同じ順・順位を添える（B は 6位。データの無い候補にはそう書く） (実際: ${crGroups[0]?.options.join(' / ')})`);
check(crGroups[1]?.options.join('|') === '1位 0001 テスト銘柄A',
      `信用取引: 09-10 は A（1位）だけ（2位の B は新しい日に出したので出さない） (実際: ${crGroups[1]?.options.join(' / ')})`);
const crAllOptions = await crSelect.locator('option').allTextContents();
check(crAllOptions.length === 7 && !crAllOptions.some((t) => t.includes('テスト銘柄C')),
      `信用取引: 候補でない画面の銘柄（C）は出さない（7件） (実際: ${crAllOptions.length}件)`);
// 開いたときは並びの一番上のデータのある候補（09-11 の B）。アプリ全体で選んでいる銘柄（読み込み直後は総合スコアが一番高い A）
// には合わせない（運用者の選択 2026-12-17「並びの一番上」）
const crValueB = await crSelect.locator('option', { hasText: '0002 テスト銘柄B' }).getAttribute('value');
check((await crSelect.inputValue()) === crValueB, '信用取引: 開いたときは並びの一番上のデータのある候補（09-11 の B）');
await crSelect.selectOption({ label: '1位 0001 テスト銘柄A' });
await page.waitForSelector('.cr-tiles');
const crTiles = await page.locator('.cr-tiles').innerText();
check(crTiles.includes('+10.0%') && crTiles.includes('+4.3%') && crTiles.includes('4.00倍'),
      `信用取引: 最新の買い方・売り方の評価損益率と信用倍率 (実際: ${crTiles.replace(/\s+/g, ' ').slice(0, 160)})`);
check(crTiles.includes('200,000株') && crTiles.includes('2.00億円') && crTiles.includes('平均建値 1,000円'),
      '信用取引: 買い残の株数・金額・平均建値');
check(crTiles.includes('1,110円') && crTiles.includes('2026-12-11 の終値'), '信用取引: 株価は日足の最新の日の終値');
check(crTiles.includes('売り残の前日比') && crTiles.includes('+0.7%') && crTiles.includes('前の基準日 2026-12-09 から'),
      `信用取引: 売り残の前日比（前の基準日からの増減率。実験155） (実際: ${crTiles.replace(/\s+/g, ' ').slice(0, 200)})`);
// 運用者の依頼 2026-12-18「信用取引タブの2,3,5番目のグラフは不要なので消してください」: 評価損益率・株数・金額の図を外した
// （値はタイル・読み取りの行・表に残す）
const crCaptions = await page.locator('.cr-chart figcaption').allTextContents();
check((await page.locator('.cr-chart svg').count()) === 3, `信用取引: 図は3枚（株価と平均建値・売り残の前日比・信用倍率） (実際: ${crCaptions.join(' / ')})`);
check(!crCaptions.some((t) => /^評価損益率|^信用残の株数|^信用残の金額/.test(t)), '信用取引: 評価損益率・株数・金額の図は出さない');
check(crTiles.includes('買い方の評価損益率') && crTiles.includes('買い残') && crTiles.includes('2.00億円'),
      '信用取引: 外した図の値（評価損益率・株数・金額）はタイルに残す');
// 運用者の依頼 2026-12-17「有意差ありと出た2つの変数の推移のグラフを載せて」「推移のグラフは全部、株価と重ねて」→ 選択「右に株価の目盛り」「棒」
check((await page.locator('.cr-price-line').count()) === 2 && (await page.locator('.cr-price .cr-tick-price').count()) >= 4,
      `信用取引: 2枚目からの2枚に株価の線と右の目盛り (実際: 線 ${await page.locator('.cr-price-line').count()})`);
check((await page.locator('.cr-bar').count()) === 43 && (await page.locator('.cr-bar-cut').count()) === 0,
      `信用取引: 売り残の前日比は棒（最初の日は前が無いので43本。目盛りの外は無い） (実際: ${await page.locator('.cr-bar').count()})`);
const crFlags = await page.locator('.cr-chart figcaption .cr-flag').allTextContents();
check(crFlags.length === 2 && crFlags.every((t) => t === '実験155で差あり'), `信用取引: 差の出た2項目の図に印 (実際: ${crFlags.join(',')})`);
check(((await page.locator('.credit-view .cr-legend').innerText()) || '').includes('株価（2枚目からの灰色の線。右の目盛り・円）'),
      '信用取引: 凡例に重ねた株価の線を書く');
check((await page.locator('.cr-chart').first().locator('figcaption').innerText()).includes('株価（日足）と平均建値'),
      '信用取引: 一番上は株価（日足）と平均建値の図');
check((await page.locator('.cr-candle').count()) === 45 && (await page.locator('.cr-candle-up').count()) > 0
        && (await page.locator('.cr-candle-down').count()) > 0,
      `信用取引: ローソク足は45本（陽線・陰線の両方） (実際: ${await page.locator('.cr-candle').count()})`);
check((await page.locator('.cr-chart polyline:not(.cr-price-line)').count()) === 3, '信用取引: 株価のほかの線は3本（平均建値2・信用倍率1）');
check((await page.locator('.cr-chart figcaption').allTextContents()).join('|').includes('倍・対数目盛り'),
      '信用取引: 信用倍率の図は対数目盛りと書く');
const crReadout0 = await page.locator('.cr-readout').innerText();
check(crReadout0.includes('2026-12-10') && crReadout0.includes('最新の信用残') && crReadout0.includes('始'),
      '信用取引: 何もしないときは最新の信用残の日の値（その日の株価も）を出す');
check(crReadout0.includes('前日比 +0.7%'), '信用取引: 読み取りの行にも売り残の前日比を出す');
await page.locator('.cr-charts').focus();
await page.keyboard.press('ArrowLeft');
const crReadout1 = await page.locator('.cr-readout').innerText();
check(crReadout1.includes('2026-12-09') && !crReadout1.includes('最新の信用残'), '信用取引: 左の矢印キーで前の日に動く');
await page.keyboard.press('End');
const crReadoutEnd = await page.locator('.cr-readout').innerText();
check(crReadoutEnd.includes('2026-12-11') && crReadoutEnd.includes('まだ公表されていません'),
      '信用取引: 株価の最新の日は信用残が未公表と出す');
await page.keyboard.press('Home');
check((await page.locator('.cr-readout').innerText()).includes('2026-10-12'), '信用取引: Home で直近2か月の最初の日（2026-10-12）');
check((await page.locator('.cr-cross').count()) === 3, '信用取引: 選んだ日の縦線が3枚の図すべてに出る');
const box = await page.locator('.cr-chart svg').first().boundingBox();
await page.mouse.move(box.x + box.width - 100, box.y + box.height / 2);
check(/2026-1[12]-\d\d/.test(await page.locator('.cr-readout').innerText()), '信用取引: マウスを当てた位置の日の値を出す');
await page.locator('.credit-view details summary').click();
check((await page.locator('.cr-table tbody tr').count()) === 45, '信用取引: 表は日ごとに45行（直近2か月）');
const crTop = (await page.locator('.cr-table tbody tr').first().textContent()) || '';
check(crTop.includes('2026-12-11') && crTop.includes('未公表') && crTop.includes('1,110円'), '信用取引: 表は新しい日が上で、最新の日は株価だけ');
const crHead = await page.locator('.cr-table thead th').allTextContents();
const chgCol = crHead.indexOf('売り残の前日比');
const chgCells = await page.locator('.cr-table tbody tr').evaluateAll((trs, i) => trs.map((tr) => tr.cells[i]?.textContent || ''), chgCol);
check(chgCol > 0 && chgCells[0] === '—' && chgCells[1] === '+0.7%' && chgCells[chgCells.length - 1] === '—',
      `信用取引: 表に売り残の前日比の列（最新の日は未公表・最初の日は前が無いので —） (実際: ${chgCol} / ${chgCells.slice(0, 2).join(',')}…${chgCells[chgCells.length - 1]})`);
await crSelect.selectOption({ label: `${crExpected.find((c) => c.code === '0002').order}位 0002 テスト銘柄B` });
const crTilesB = await page.locator('.cr-tiles').innerText();
check(crTilesB.includes('前の基準日 2026-12-09 の売り残が 0株'), '信用取引: B は前の基準日の売り残が 0株なので前日比を出さない');
check(crTilesB.includes('-14.3%') && crTilesB.includes('売り残 0株'), `信用取引: B は買い方 -14.3%、売り残 0株は信用倍率を出さない (実際: ${crTilesB.replace(/\s+/g, ' ').slice(0, 160)})`);
await crSelect.selectOption({ label: crLabel(crExpected[0]) });              // 09-11 の1位（合成の予測データの候補。詳細なし）
check(((await page.locator('.credit-view').textContent()) || '').includes('信用残のデータはまだありません'),
      '信用取引: データの無い銘柄は理由を出す（0 で埋めない）');
await page.getByLabel('信用取引の銘柄検索', { exact: true }).fill('テスト銘柄A');
const crSearched = await crSelect.locator('option').allTextContents();
check(crSearched.join('|') === `${crLabel(crExpected[0])}|1位 0001 テスト銘柄A`,
      `信用取引: 検索しても、選んでいる銘柄はその位置（09-11 の1位）に残す (実際: ${crSearched.join(' / ')})`);
await page.getByLabel('信用取引の銘柄検索', { exact: true }).fill('');
await crSelect.selectOption({ label: '1位 0001 テスト銘柄A' });
await page.waitForSelector('.cr-tiles');
await page.screenshot({ path: path.join(SHOTS, 'screenshot-credit.png'), fullPage: true });
await page.setViewportSize({ width: 390, height: 844 });
await page.waitForTimeout(200);
check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), '信用取引: スマホで横にはみ出さない');
const crMobileW = await page.locator('.cr-chart svg').first().evaluate((el) => el.getBoundingClientRect().width);
check(crMobileW <= 390 && crMobileW > 200, `信用取引: スマホでは図を画面の幅で描く (実際: ${Math.round(crMobileW)}px)`);
await page.screenshot({ path: path.join(SHOTS, 'screenshot-credit-mobile.png'), fullPage: true });
await page.setViewportSize({ width: 1440, height: 1000 });
// A を選んだままほかのタブへ行って戻ると、また並びの一番上（B）から
await page.getByRole('tab', { name: 'タイムマシーン' }).click();
await page.getByRole('tab', { name: '信用取引', exact: true }).click();
await page.waitForSelector('.cr-tiles');
check((await page.getByLabel('信用取引の銘柄', { exact: true }).inputValue()) === crValueB,
      '信用取引: ほかのタブから戻ると、また並びの一番上（B）を出す');
// 予測データを合成のもの（2026-09-11 の5件）に戻す（後の確かめは5件の前提）
await page.unroute('**/data/predictions.json*');
await page.reload({ waitUntil: 'networkidle' });
await page.waitForSelector('.pred-row', { timeout: 15000 });
check((await page.locator('.pred-row').count()) === 5, '信用取引の後: 予測データを合成の5件に戻した');
await page.getByRole('tab', { name: 'タイムマシーン' }).click();

console.log('\n== 隠したタブ ==');
// 運用者の指示（2026-10-13）「決算サンキーとWhat-Ifシミュレーターのタブは消してください。表示から消してくれるだけで
// 良いです」、同日夜「8軸オクタゴン比較のタブも消してください」。画面のコードは残し、タブの一覧から外しただけ
// （src/App.jsx の TABS の hidden）。8軸オクタゴン比較の画面（と、そこにあった銘柄追加のボタン・直近決算のサンキー図）の
// 確かめはタブと一緒に外した
const tabNames = (await page.getByRole('tab').allTextContents()).map((t) => t.trim());
// 候補の比較（2026-10-15 に左から2番目に足した）は、運用者の指示 2026-10-16「候補の比較タブはいったん、なくしてください」で
// 隠している（src/App.jsx の hidden。画面のコードと日次予測の knn の計算は残す）。
// 再学習で加わったサンプルは一番右（運用者の指示 2026-10-14「一番右側に持ってきてください」）
// 候補銘柄のニュースは左から2番目だった（運用者の依頼 2026-10-17「候補銘柄のニュース として新たにタブを追加してほしいです。
// 左から2番目で」）が、2026-12-18「候補銘柄のニュースタブを一番右側に持ってきてください。」で一番右
// リカレンス・ネットワーク（2026-10-19 に候補銘柄のニュースの右に足した）は、運用者の依頼 2026-10-24「現状、参考にできる
// レベルでもないので非表示にしてください。なくて良いです」で隠している（src/App.jsx の hidden。画面のコードと日次予測の網の
// 作成は残す）
// スコアと収益の分布（2026-11-08 に足した）と再学習で加わったサンプル（2026-10-13 に足した）は、運用者の依頼 2026-11-15
// 「再学習で加わったサンプル、スコアと収益の分布タグを消してください。」→「隠して自動更新も止める」で隠している（src/App.jsx の
// hidden。画面のコードとデータの作り方は残す）
// 価格帯別需給も 2026-11-15「推定は本番運用レベルではないので非表示に」で隠している。
// 価格帯別出来高（2026-11-19 に足した）は、運用者の依頼 2026-11-21「分足のデータは使わない方針になったので価格帯別出来高の
// 分布タグも消してください」→「隠して集計も止める」「公開をやめる」で隠している（src/App.jsx の hidden。画面のコードと集計の
// 作り方は残す。分足・ティックの取得と保存は続ける）
// サマリー（2026-11-21 に一番左に足した）は、同じ日の運用者の依頼「サマリーのタグはなしで良いです。消してください。」→
// 「タブを隠す」で隠している（src/App.jsx の hidden。画面のコードと計算は残す）
// 信用取引（2026-12-17 に足した）はブレイク予測の右（運用者の選択「ブレイク予測の右」）
check(tabNames.join(',') === 'ブレイク予測,信用取引,理論株価,タイムマシーン,候補銘柄のニュース',
      'タブは ブレイク予測 / 信用取引 / 理論株価 / タイムマシーン / 候補銘柄のニュース'
      + ` の5つ (実際: ${tabNames.join(',')})`);
check(!tabNames.includes('決算サンキー') && !tabNames.includes('What-If シミュレーター')
        && !tabNames.includes('8軸オクタゴン比較') && !tabNames.includes('候補の比較')
        && !tabNames.includes('リカレンス・ネットワーク') && !tabNames.includes('スコアと収益の分布')
        && !tabNames.includes('再学習で加わったサンプル') && !tabNames.includes('価格帯別需給')
        && !tabNames.includes('価格帯別出来高') && !tabNames.includes('サマリー'),
      '決算サンキー・What-If シミュレーター・8軸オクタゴン比較・候補の比較・リカレンス・ネットワーク・スコアと収益の分布・'
      + '再学習で加わったサンプル・価格帯別需給・価格帯別出来高・サマリーのタブは出ない');
check((await page.locator('.volume-view').count()) === 0, '価格帯別出来高の画面はどのタブにも出ない（隠している間）');
check((await page.locator('.sdist').count()) === 0 && (await page.locator('.samples').count()) === 0,
      'スコアと収益の分布・再学習で加わったサンプルの画面はどのタブにも出ない（隠している間）');
check((await page.locator('.knn').count()) === 0, '候補の比較の画面はどのタブにも出ない（隠している間）');
check((await page.locator('.net').count()) === 0 && (await page.locator('.net-canvas').count()) === 0,
      'リカレンス・ネットワークの画面はどのタブにも出ない（隠している間）');
check((await page.locator('.sankey').count()) === 0 && (await page.locator('.stock-card').count()) === 0,
      '8軸オクタゴン比較の画面（銘柄カード・サンキー図）はどのタブにも出ない');
check(!((await page.textContent('.footer')) || '').includes('EDINET'),
      '決算サンキーを隠している間は EDINET の出典を出さない');

// 候補の比較の画面の確かめ（3枚の図・Q / M・母集団の件数・ホバー）は、タブを隠している間は外してある。純粋な計算の
// テストは tests/knn.test.js に残っている。タブを戻すときは git の履歴（2026-10-16 より前の smoke.mjs）から戻す

// スコアと収益の分布・再学習で加わったサンプルの画面の確かめ（3つの欄・件数・グラフの枚数、正例・負例のカード・78週の横軸）は、
// タブを隠している間は外してある（2026-11-15）。集計・表示の純粋な計算のテストは tests/scoredist.test.js・tests/samples.test.js・
// tests/test_score_dist.py・tests/test_new_samples.py に残っている。タブを戻すときは git の履歴（2026-11-15 より前の smoke.mjs）から戻す

console.log('\n== サマリー ==');
// 運用者の依頼 2026-11-21「パット見で、すべての良し悪しを測りたいので、レーダーチャートで…六角形で表示してほしいです」。
// 6つの頂点（6本の分類モデルの平均・最低値・偏差、ランキング学習の日次・5日、割安度）を 0〜1 で（外側ほど良い）。
// 合成の予測データの 9324 は 6本の百分位が 85.0・96.0・98.0・83.6・97.1・97.4（平均 92.9・最小 83.6・標準偏差 6.1）、
// 日次 3位/5件、5日 5位/9件。9082 は cat_k15 が無いので分類の3つは「なし」。理論株価は合成のものを配る
// （9434=84%・9324=162%・1671=274%・1699=算出できない → 9434 が 1、9324 が 0.5、1671 が 0）
// 同じ日に運用者の依頼「サマリーのタグはなしで良いです。消してください。」→「タブを隠す」で隠した。隠している間は
// タブも画面も出ないことだけを確かめる（下の画面の確かめは、タブを戻すと動く）
if (await page.getByRole('tab', { name: 'サマリー', exact: true }).count() === 0) {
  check((await page.locator('.summary').count()) === 0 && (await page.locator('.summary-card').count()) === 0,
        'サマリーのタブも画面も出ない（隠している間）');
} else {
  const summaryVals = { schemaVersion: 1, asOf: '2026-09-11', inferenceDates: ['2026-09-11'], stocks: [
    { code: '93240', name: '合成', price: 1620, methods: [{ id: 'ri', available: true, median: 1000 }] },
    { code: '94340', name: '合成', price: 840, methods: [{ id: 'ri', available: true, median: 1000 }] },
    { code: '16710', name: '合成', price: 2740, methods: [{ id: 'ri', available: true, median: 1000 }] },
    { code: '16990', name: '合成', price: 1000, methods: [{ id: 'ri', available: false, median: null }] },
  ] };
  await page.route('**/data/valuations.json*',
    (route) => route.fulfill({ contentType: 'application/json', body: JSON.stringify(summaryVals) }));
  await page.reload();
  await page.waitForSelector('.pred-row', { timeout: 15000 });
  check((await page.getByRole('tab').first().textContent()) === 'サマリー'
          && (await page.locator('[role="tab"][aria-selected="true"]').textContent()) === 'ブレイク予測',
        'サマリーは一番左のタブ。開いたときのタブはブレイク予測のまま');
  await page.getByRole('tab', { name: 'サマリー' }).click();
  await page.waitForSelector('.summary-card', { timeout: 10000 });
  const sCards = page.locator('.summary-card');
  check((await sCards.count()) === 5 && (await page.locator('.summary-card .summary-radar svg.recharts-surface').count()) === 5,
        `候補5件それぞれに六角形の図とカード (実際: ${await sCards.count()})`);
  const sVals = (i) => sCards.nth(i).locator('.summary-values tr').evaluateAll(
    (trs) => trs.map((tr) => [tr.querySelector('th').textContent, tr.querySelector('td.num').textContent]));
  const s9324 = await sVals(0);
  check(JSON.stringify(s9324) === JSON.stringify([['平均（6本）', '0.93'], ['最低値（6本）', '0.84'],
    ['偏差（6本のそろい）', '0.70'], ['ランキング（日次）', '0.50'], ['ランキング（5日）', '0.50'], ['割安度（RIM）', '0.50']]),
        `9324 の6つの値（平均・最小÷100、1−標準偏差÷20、日次・5日の順位、割安度の順位） (実際: ${JSON.stringify(s9324)})`);
  const t9324 = (await sCards.nth(0).textContent()) || '';
  check(t9324.includes('最小 83.6') && t9324.includes('標準偏差 6.1') && t9324.includes('3位 / 5件')
          && t9324.includes('5位 / 9件') && t9324.includes('162%・3銘柄中 2位'),
        '表の右に元の値（最小と最小のモデル・標準偏差・順位 / 件数・使用終値÷理論株価と順位）');
  const svg9324 = (await sCards.nth(0).locator('svg.recharts-surface').textContent()) || '';
  check(['平均', '最低値', '偏差', '日次', '5日', '割安度'].every((w) => svg9324.includes(w)) && !svg9324.includes('なし'),
        '六角形の6つの頂点の名前（値の無い頂点は無い）');
  const s9082 = await sVals(1);
  const svg9082 = (await sCards.nth(1).locator('svg.recharts-surface').textContent()) || '';
  check(JSON.stringify(s9082.map((x) => x[1])) === JSON.stringify(['なし', 'なし', 'なし', '0.75', '1.00', 'なし'])
          && svg9082.includes('平均（なし）') && svg9082.includes('割安度（なし）'),
        `6本がそろわない・理論株価が無い頂点は「なし」（0 とは描かない） (実際: ${JSON.stringify(s9082.map((x) => x[1]))})`);
  const s9434 = (await sVals(2)).map((x) => x[1]);
  check(JSON.stringify(s9434) === JSON.stringify(['0.83', '0.68', '0.40', '1.00', '0.75', '1.00']),
        `9434（日次1位・いちばん割安）の値 (実際: ${JSON.stringify(s9434)})`);
  const sumText = (await page.textContent('.summary')) || '';
  check(sumText.includes('1 − 標準偏差 ÷ 20') && sumText.includes('理論株価を出せる 3 銘柄') && !sumText.includes('NaN')
          && !sumText.includes('undefined'),
        'そろえ方の説明（偏差の目盛り・割安度の母集団の数）が出て、NaN / undefined が出ていない');
  await page.setViewportSize({ width: 390, height: 844 });
  const sumFit = await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth);
  check(sumFit, 'スマホの幅（390px）でサマリーが横にはみ出さない');
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.unroute('**/data/valuations.json*');
}

console.log('\n== 候補銘柄のニュース ==');
// 2026-11-21 から、規則を通らなくてもランキング学習（日次）がその日の3位以内の候補も並べる（運用者の依頼「候補銘柄のニュースの
// 探索条件を緩くしてほしいです…」→ 選択「日次ランキングの3位以内」。理由の印は付けない「付けない」）。合成の予測データは
// 規則を通る候補が無く、日次の順位は 9434=1・9082=2・9324=3・1671=4・1699=5
const newsCodes = () => page.locator('.news-card .news-id .num').allTextContents();
await page.reload();
await page.getByRole('tab', { name: '候補銘柄のニュース' }).click();
await page.waitForSelector('.news-card', { timeout: 10000 });
const onlyLtr = await newsCodes();
check(JSON.stringify(onlyLtr) === JSON.stringify(['9434', '9082', '9324']),
      `規則を通る候補が無い日は、ランキング学習（日次）の3位以内を順位の順に並べる（4位・5位は出さない） (実際: ${onlyLtr})`);
const newsLtrBadges = await page.locator('.news-badges .badge').allTextContents();
check(newsLtrBadges.every((t) => !/買う候補|95以上|最小/.test(t)),
      `順位で足した候補には「買う候補」「95以上」「最小」の印を出さない（理由の印も付けない。決算の印はそのまま） (実際: ${newsLtrBadges})`);
check(((await page.locator('.news-card').nth(1).textContent()) || '').includes('この銘柄のリンクはまだありません'),
      'リンクの記録が無い銘柄（9082）は「まだありません」');
// 規則を通る候補（1671。順位は4位）がある日は、その後ろに3位以内を足す。買う候補は規則のまま
const predMix = JSON.parse(fs.readFileSync(PRED_FIXTURE, 'utf8'));
for (const c of predMix.candidates) {
  if (c.code === '1671') ['lgbm', 'xgb', 'cat'].forEach((a) => { c.byModel[a].pctHistorical = 97.0; });
}
await page.route('**/data/predictions.json*',
  (route) => route.fulfill({ contentType: 'application/json', body: JSON.stringify(predMix) }));
await page.reload();
await page.getByRole('tab', { name: '候補銘柄のニュース' }).click();
await page.waitForSelector('.news-card', { timeout: 10000 });
const mixed = await newsCodes();
check(JSON.stringify(mixed) === JSON.stringify(['1671', '9434', '9082', '9324']),
      `規則を通った候補を先に、その後ろにランキング学習（日次）の3位以内 (実際: ${mixed})`);
check(((await page.locator('.news-card').nth(0).textContent()) || '').includes('買う候補')
        && (await page.locator('.news-badges .badge.green').count()) === 1
        && (await page.locator('.news-badges .badge.blue').count()) === 0,
      '「買う候補」は規則を通った 1671 だけ。順位で足した3件には印が無い');
await page.unroute('**/data/predictions.json*');
// 出すのは今日の戦略の候補（規則の3本すべて95以上。2026-10-30 から 基準ラベルの3本）だけ（運用者の指示 2026-10-17「取得対象は、
// 候補銘柄のみで良いです」）。合成の予測データには規則を通る候補が無いので、9324・9434・9082 の規則の3本の百分位を上書きして配り直す
// （tests/fixtures/synthetic-news-links.json は同じ値から research/news_links.py の書き出しで作った。9082 はリンクの記録が無い）
const PASS = { 9324: [98.1, 97.1, 97.4], 9434: [97.1, 96.5, 95.2], 9082: [96.0, 100.0, 95.0] };
const predPass = JSON.parse(fs.readFileSync(PRED_FIXTURE, 'utf8'));
for (const c of predPass.candidates) {
  const p = PASS[c.code];
  if (p) ['lgbm', 'xgb', 'cat'].forEach((a, i) => { c.byModel[a].pctHistorical = p[i]; });
}
await page.route('**/data/predictions.json*',
  (route) => route.fulfill({ contentType: 'application/json', body: JSON.stringify(predPass) }));
await page.reload();
await page.getByRole('tab', { name: '候補銘柄のニュース' }).click();
await page.waitForSelector('.news-card', { timeout: 10000 });
const newsText = (await page.textContent('.news')) || '';
const cards = page.locator('.news-card');
check((await cards.count()) === 3, `規則を通った3件だけのカード（高値更新の5件のうち）(実際: ${await cards.count()})`);
const c1 = (await cards.nth(0).textContent()) || '';
const c3 = (await cards.nth(2).textContent()) || '';
check(c1.includes('9324') && c1.includes('買う候補') && c3.includes('9082') && c3.includes('95以上'),
      '並びは最小の百分位が高い順で、上位2件に「買う候補」、枠の外に「95以上」');
// 確かめは裏でやり、画面には印や状態を出さない（運用者の指示 2026-10-17「確かめた、未確認などの表示はいらないです」）。
// 9324 は掲示板が確かめを通らなかったので、Yahoo!ファイナンスの3本と自動では開かないサイトの6本で9本。9434 は10本
check((await cards.nth(0).locator('a.news-link').count()) === 9 && (await cards.nth(1).locator('a.news-link').count()) === 10,
      '確かめを通らなかったリンクだけを出さない（9324 は9本、9434 は10本）');
check((await cards.nth(0).locator('a[href="https://finance.yahoo.co.jp/quote/9324.T/forum"]').count()) === 0
        && (await cards.nth(0).locator('a[href="https://finance.yahoo.co.jp/quote/9324.T/news"]').count()) === 1
        && (await cards.nth(0).locator('a[href="https://kabutan.jp/stock/news?code=9324"]').count()) === 1
        && (await cards.nth(0).locator('a[href="https://www.nikkei.com/nkd/company/news/?scode=9324"]').count()) === 1,
      'リンクの URL は確かめた結果のファイルのまま（通らなかった掲示板は出ず、株探・日経は同じ塊に並ぶ）');
const groups1 = await cards.nth(0).locator('.news-group').evaluateAll((gs) => gs.map((g) => [
  g.querySelector('.lab').textContent, g.querySelectorAll('a').length]));
check(JSON.stringify(groups1) === JSON.stringify([['ニュース', 3], ['適時開示', 1], ['アナリスト予想・業績', 4], ['個人投資家の声', 1]]),
      `リンクは見出しの塊ごとに、自動では開かないサイトのものも同じ塊に並ぶ (実際: ${JSON.stringify(groups1)})`);
check(c3.includes('まだありません') && (await cards.nth(2).locator('a').count()) === 0,
      'リンクの記録の無い銘柄はリンクを1本も出さない');
check(['確かめた', '未確認', '出していないリンク', '判定し直し', '市場全体'].every((w) => !newsText.includes(w))
        && (await page.locator('.news .mark, .news .is-checked, .news .is-unchecked').count()) === 0,
      '確かめた・未確認の印、確かめの状態、市場全体のカードは出さない');
check((await page.locator('.news a.news-link').count()) === 19, '画面のリンクは候補の2銘柄ぶんの19本だけ');
const newsAttrs = await page.locator('.news a.news-link').evaluateAll((as) => as.map((a) => [a.target, a.rel, a.href]));
check(newsAttrs.length > 0 && newsAttrs.every(([t, r, h]) => t === '_blank' && r.includes('noopener') && r.includes('noreferrer')
        && h.startsWith('https://')), 'リンクはすべて新しいタブで開き（noopener noreferrer）、https');
check(newsText.includes('有料の記事やログインが要るページがあります'), '下に有料の記事の注意が出る');
check(!newsText.includes('NaN') && !newsText.includes('undefined'), '候補銘柄のニュースに NaN / undefined が出ていない');
await page.setViewportSize({ width: 390, height: 844 });
await page.waitForTimeout(200);
const newsFit = await page.evaluate(() => {
  const r = document.querySelector('.news-card').getBoundingClientRect();
  return { right: r.right, vw: document.documentElement.clientWidth,
           scroll: document.documentElement.scrollWidth > document.documentElement.clientWidth };
});
check(newsFit.right <= newsFit.vw + 0.5 && !newsFit.scroll,
      `スマホの幅（390px）でカードが画面に収まり、横に崩れない (右端 ${newsFit.right.toFixed(1)} / 幅 ${newsFit.vw})`);
await page.setViewportSize({ width: 1440, height: 1000 });
await page.unroute('**/data/predictions.json*');

console.log('\n== リカレンス・ネットワーク（隠している） ==');
// リカレンス・ネットワークの画面の確かめ（購入条件を満たした銘柄の一覧・k の切り替え・似た日・色・軌跡・点の大きさ・回す・
// 拡大縮小）は、タブを隠している間は外してある（運用者の依頼 2026-10-24）。純粋な計算のテストは tests/recurrence.test.js・
// tests/forcegraph.test.js・tests/test_recurrence_net.py に残っている。タブを戻すときは git の履歴（2026-10-24 より前の
// smoke.mjs）から戻す
check(recurrenceRequests.length === 0,
      `リカレンス・ネットワークのデータ（/data/recurrence/）はどのタブを開いても読まない (実際: ${recurrenceRequests.length}件)`);
check(volumeProfileRequests.length === 0,
      `価格帯別出来高の集計（/data/volume-profile.json）はどのタブを開いても読まない (実際: ${volumeProfileRequests.length}件)`);

console.log('\n== 固定リターンのモデルと履歴の区別 ==');
await page.goto(base, { waitUntil: 'networkidle' });
await page.waitForSelector('.pred-row');
const activeModelsText = await page.getByTestId('active-models').textContent();
check(activeModelsText.includes('使っているモデル：固定+10%・+15%'),
      '使っている固定リターンのモデルを表示する');
check(!activeModelsText.includes('本番モデル'),
      '見出しに「本番モデル」と書かない（運用者の指示「本番モデルって名前やめてください」）');
check((await page.locator('.pred-row').first().locator('.pred-main .pred-mg .r').allTextContents()).join(',').includes('1.2σ'),
      '固定%のモデルに切り替えても過去のσ予測を固定%と表示しない');
const fixedPrediction = JSON.parse(fs.readFileSync(PRED_FIXTURE, 'utf8'));
for (const row of fixedPrediction.candidates) {
  for (const [algo, score] of Object.entries(row.byModel || {})) {
    score.labelSpec = {kind: 'fixed_return', threshold: algo.endsWith('_k15') ? .15 : .10};
  }
}
await page.route('**/data/predictions.json*', (route) => route.fulfill({json: fixedPrediction}));
await page.goto(base, { waitUntil: 'networkidle' });
await page.waitForSelector('.pred-row');
const fixedHeads = await page.locator('.pred-row').first().locator('.pred-main .pred-mg .r').allTextContents();
check(fixedHeads.join(',') === '+10%,+15%', '切替後の予測では到達条件+10%・+15%を表示する');

// 順位が欠ける過去の行でも全銘柄を残し、他の銘柄の順位を隠さない。
delete fixedPrediction.candidates[0].ltr5;
await page.goto(base, { waitUntil: 'networkidle' });
await page.waitForSelector('.pred-row');
check((await page.locator('.pred-list .pred-main .pred-ltr5').count()) === 5,
      '5営業日順位の未記録行を含めて全銘柄の欄を出す');
check((await rowOf(fixedPrediction.candidates[0].name).locator('.pred-main .pred-ltr5').allTextContents()).join('').includes('未記録'),
      '未記録の順位を推測せず、明示する');
check((await page.locator('.pred-list .pred-ltr5:not(.unavailable)').count()) === 4,
      '一部の順位が欠けても他4銘柄の記録済み順位は表示する');
await page.setViewportSize({ width: 390, height: 844 });
const rank5Fits = await page.locator('.pred-list .pred-ltr5').evaluateAll(nodes => nodes.every(n => n.getBoundingClientRect().right <= innerWidth));
check(rank5Fits, '全銘柄の5営業日順位がスマホ幅に収まる');
await page.setViewportSize({ width: 1440, height: 1000 });

console.log('\n== 予測の状態（予測対象なし・失敗） ==');
// 運用者の依頼 2026-12-03「ダッシュボードの予測対象なし表示の改善」。候補がある日（既定の合成の状態は success）は枠を出さない
// （運用者の選択「出さない」）。2026-12-01 の状態を配ると、予測タブの一番上に「本日の予測対象銘柄はありません」と理由・
// 各段の件数・予測基準日を出し、下の候補は過去の予測と明示する（運用者の選択「過去の予測として区別」）。失敗は別の表示
await page.unroute('**/data/predictions.json*');
await page.goto(base, { waitUntil: 'networkidle' });
await page.waitForSelector('.pred-row');
check((await page.getByTestId('prediction-status').count()) === 0, '候補がある日（success）は予測の状態の枠を出さない');
check(((await page.getByTestId('strategy-heading').textContent()) || '').trim() === '今日の戦略',
      '候補がある日の戦略の見出しは「今日の戦略」のまま');
const dec1Status = JSON.parse(fs.readFileSync(DEC1_STATUS_FIXTURE, 'utf8'));
await page.route('**/data/prediction_status.json*', (route) => route.fulfill({ json: dec1Status }));
await page.goto(base, { waitUntil: 'networkidle' });
await page.waitForSelector('[data-testid="prediction-status"]', { timeout: 15000 });
const psText = (await page.getByTestId('prediction-status').textContent()) || '';
check(psText.includes('本日の予測対象銘柄はありません') && psText.includes('予測対象なし'),
      '0件の日は「本日の予測対象銘柄はありません」（印は「予測対象なし」）');
check(psText.includes('高値更新銘柄は25銘柄ありましたが、20営業日以内の高値更新履歴による'
                      + 'クールダウン条件に該当したため、すべて除外されました。'),
      '理由（2026-12-01: 高値更新 25 → クールダウンで全部除外）');
check(/高値更新銘柄数\s*25銘柄/.test(psText) && /クールダウン適用後\s*0銘柄/.test(psText)
        && /予測対象銘柄\s*0銘柄/.test(psText) && /予測基準日\s*2026年12月1日/.test(psText),
      '高値更新銘柄数・クールダウン適用後・予測対象銘柄・予測基準日（2026年12月1日）');
check(psText.includes('4,449') && psText.includes('約78週の高値更新') && psText.includes('最終予測候補'),
      '絞り込みの各段の件数（当日の日足データ 4,449 から最終予測候補まで）');
check(!psText.includes('時価総額の帯') && !psText.includes('財務の条件'), '掛けていない段（時価総額の帯・財務の条件）は出さない');
const zeroRows = await page.locator('[data-testid="prediction-status"] tr.zero').allTextContents();
check(zeroRows.length === 1 && zeroRows[0].includes('20営業日クールダウン適用後'),
      `表で目立たせるのは最初に0件になった段（クールダウン）だけ (実際: ${zeroRows.length}行)`);
const psPast = (await page.getByTestId('prediction-status-past').textContent()) || '';
check(psPast.includes('2026年9月11日の予測（過去の予測）') && psPast.includes('2026年12月1日の予測ではありません'),
      '下に出している候補は過去の予測で、予測基準日の予測ではないと明示する');
check(((await page.getByTestId('strategy-heading').textContent()) || '').includes('（過去の予測）'),
      '戦略の見出しに「（過去の予測）」と出す（今日の戦略と書かない）');
check((await page.locator('.pred-row').count()) === 5, '過去の予測の候補は消さずに出す（空の画面にしない）');
const statusFirst = await page.evaluate(() => {
  const a = document.querySelector('[data-testid="prediction-status"]');
  const b = document.querySelector('.strat');
  return Boolean(a && b && (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING));
});
check(statusFirst, '予測の状態の枠は戦略パネルより上');
check(!psText.includes('NaN') && !psText.includes('undefined'), '予測の状態の枠に NaN / undefined が出ていない');
await page.setViewportSize({ width: 390, height: 844 });
const psFit = await page.evaluate(() => {
  const r = document.querySelector('[data-testid="prediction-status"]').getBoundingClientRect();
  const de = document.documentElement;
  return r.right <= de.clientWidth + 0.5 && de.scrollWidth <= de.clientWidth;
});
check(psFit, 'スマホの幅（390px）で予測の状態の枠が横にはみ出さない');
await page.setViewportSize({ width: 1440, height: 1000 });
const failedStatus = {
  ...dec1Status, prediction_status: 'failed', no_candidate_reason: null, raw_bar_count: null, new_high_count: null,
  cooldown_pass_count: null, liquidity_pass_count: null, market_filter_pass_count: null, common_stock_pass_count: null,
  final_candidate_count: null, stages: [], conditions: null,
  detail: { failed_step: 'build', failed_step_label: '予測用データの作成', message: null },
};
await page.unroute('**/data/prediction_status.json*');
await page.route('**/data/prediction_status.json*', (route) => route.fulfill({ json: failedStatus }));
await page.goto(base, { waitUntil: 'networkidle' });
await page.waitForSelector('[data-testid="prediction-status"]', { timeout: 15000 });
const psFailed = (await page.getByTestId('prediction-status').textContent()) || '';
check(psFailed.includes('予測処理が失敗しました') && psFailed.includes('エラー') && psFailed.includes('予測用データの作成')
        && !psFailed.includes('本日の予測対象銘柄はありません'),
      '失敗した日は「予測処理が失敗しました」（予測対象なしと取り違えない）');
await page.unroute('**/data/prediction_status.json*');

console.log('\n== コンソールエラー ==');
check(consoleErrors.length === 0, `JS エラーなし (${consoleErrors.length}件)`);
consoleErrors.slice(0, 5).forEach((e) => console.log('   ', e.slice(0, 200)));

await browser.close();
server.close();

console.log(`\n${failures.length === 0 ? '✅ すべて成功' : `❌ ${failures.length}件失敗`}`);
failures.forEach((f) => console.log('  -', f));
process.exit(failures.length === 0 ? 0 : 1);
