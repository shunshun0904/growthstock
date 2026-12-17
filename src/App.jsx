import React, { useEffect, useMemo, useState, useCallback } from 'react';
import ValuationView from './views/ValuationView.jsx';
import SupplyDemandView from './views/SupplyDemandView.jsx';
import CreditView from './views/CreditView.jsx';
import VolumeProfileView from './views/VolumeProfileView.jsx';
import SummaryView from './views/SummaryView.jsx';
import CompareView from './views/CompareView.jsx';
import TimeMachineView from './views/TimeMachineView.jsx';
import SimulatorView from './views/SimulatorView.jsx';
import PredictionView from './views/PredictionView.jsx';
import KnnCompareView from './views/KnnCompareView.jsx';
import FilingsView from './views/FilingsView.jsx';
import SamplesView from './views/SamplesView.jsx';
import ScoreDistView from './views/ScoreDistView.jsx';
import NewsView from './views/NewsView.jsx';
import NetworkView from './views/NetworkView.jsx';
import AddStockModal from './components/AddStockModal.jsx';
import { computeScores } from './lib/scoring.js';
import { SERIES_COLORS, fmtDateTime } from './lib/format.js';
import {
  loadDataset, loadManualStocks, saveManualStocks, loadVisibility, saveVisibility,
  manualStockFromForm, mergeStocks, resetSavedState,
} from './lib/store.js';
import {
  loadPredictions, loadHistory, loadFilings, loadFeatureNames, loadNewSamples, loadNewsLinks, loadScoreDist,
  loadPredictionStatus,
} from './lib/predictions.js';

/*
 * hidden のタブは画面に出さない（運用者の指示 2026-10-13「決算サンキーとWhat-Ifシミュレーターのタブは消してください。
 * 表示から消してくれるだけで良いです」、同日夜「8軸オクタゴン比較のタブも消してください」）。画面のコード
 * （FilingsView / SimulatorView / CompareView）とデータの取り込み（Fetch Filings）は残してあるので、hidden を外せば戻る。
 */
const TABS = [
  // サマリー（候補ごとの六角形。6本の分類モデルの平均・最低値・偏差、ランキング学習の日次・5日、割安度を 0〜1 で）。
  // 運用者の依頼 2026-11-21「パット見で、すべての良し悪しを測りたいので、レーダーチャートで…六角形で表示してほしいです…
  // サマリーという名のタグで一番左に追加してほしいです」。開いたときのタブはブレイク予測のまま。
  // 同じ日に「サマリーのタグはなしで良いです。消してください。」→「タブを隠す」で hidden に。画面（SummaryView・SummaryRadar）と
  // 計算（src/lib/summary.js）・テストは残してあり、hidden を外せば戻る
  { id: 'summary', label: 'サマリー', hidden: true },
  { id: 'prediction', label: 'ブレイク予測' },
  // 信用取引（候補ごとの 2026-09-25 からの日々の信用残・評価損益率・信用倍率）。運用者の依頼 2026-12-17「日次の信用取引に関する
  // データはもはや、ダッシュボードに表示させたほうがよいデータだと思ってます。信用評価損益率の推移しかり」→ 選択「新しいタブを足す」
  // 「ブレイク予測の右」「9/25 からだけ」。データは stocks[].credit（scripts/credit_view.py）
  { id: 'credit', label: '信用取引' },
  { id: 'valuation', label: '理論株価' },
  // 2026-11-15「推定は本番運用レベルではないので非表示に」で hidden に。画面・推計処理・データは残す。
  { id: 'supplydemand', label: '価格帯別需給', hidden: true },
  // 2026-11-21「分足のデータは使わない方針になったので価格帯別出来高の分布タグも消してください」→「隠して集計も止める」
  // 「公開をやめる」で hidden に。画面（VolumeProfileView）と集計の作り方（research/build_volume_profile.py。ワークフローは手で
  // 起動するときだけ）は残してあり、hidden を外し、デプロイに集計を置く段を戻して手で作り直せば戻る。分足・ティックの取得と保存は続ける
  { id: 'volumeprofile', label: '価格帯別出来高', hidden: true },
  // 候補ごとのリカレンス・ネットワーク（点 = その銘柄の1営業日、線 = テクニカル指標9列の状態が似た日どうし。参考で、選定には
  // 使わない）。運用者の依頼 2026-10-19「Obsidian の球状のプロットのようなことを、ノードを1営業日として…その日の各候補銘柄単体で」。
  // データは Release の recurrence.tar.gz（research/recurrence_net.py）をデプロイで dist/data/recurrence/ に置く。
  // 2026-10-24「現状、参考にできるレベルでもないので非表示にしてください。なくて良いです」で hidden に。画面のコード
  // （NetworkView）と日次予測の網の作成は残してあり、hidden を外せば戻る
  { id: 'network', label: 'リカレンス・ネットワーク', hidden: true },
  // 候補の比較（似た過去の事例の収益の分布。参考で、選定には使わない）。運用者の指示 2026-10-15
  // 「別タブとして、左から2番目の位置に追加して下さい。3枚で良いです」。2026-10-16「候補の比較タブはいったん、
  // なくしてください」で hidden に。画面のコード（KnnCompareView）と日次予測の knn の計算は残してあり、hidden を外せば戻る
  { id: 'knn', label: '候補の比較', hidden: true },
  { id: 'filings', label: '決算サンキー', hidden: true },
  { id: 'compare', label: '8軸オクタゴン比較', hidden: true },
  { id: 'timemachine', label: 'タイムマシーン' },
  { id: 'simulator', label: 'What-If シミュレーター', hidden: true },
  // 週次の再学習で加わったサンプルのチャート（運用者の依頼 2026-10-13。名前は同日夜「「例」ではなく「サンプル」」）。
  // 一番右（運用者の指示 2026-10-14「一番右側に持ってきてください」）
  // +10% の LightGBM と直近5営業日の組のランキング学習のスコア・収益の分布と、2つの上位の重なり（運用者の依頼 2026-11-08
  // 「なんなら、ダッシュボードにほしいくらいです」→ AskUserQuestion「3つとも載せる」）。サンプルのタブを一番右に保つため、その左
  // 2026-11-15「再学習で加わったサンプル、スコアと収益の分布タグを消してください。」→ AskUserQuestion「隠して自動更新も止める」で
  // 2つとも hidden に。画面のコード（ScoreDistView / SamplesView）とデータの作り方（research/score_dist.py・new_samples.py。
  // ワークフローは手で起動するときだけ）は残してあり、hidden を外して手で作り直せば戻る
  { id: 'scoredist', label: 'スコアと収益の分布', hidden: true },
  { id: 'samples', label: '再学習で加わったサンプル', hidden: true },
  // 候補銘柄のニュース（候補ごとのニュース・適時開示・アナリスト予想・個人投資家の声へのリンク）。運用者の依頼 2026-10-17
  // 「候補銘柄のニュース として新たにタブを追加してほしいです。左から2番目で」。2026-12-18「候補銘柄のニュースタブを一番右側に
  // 持ってきてください。」で一番右（見えるタブは ブレイク予測・信用取引・理論株価・タイムマシーン・候補銘柄のニュース）
  { id: 'news', label: '候補銘柄のニュース' },
];
const VISIBLE_TABS = TABS.filter((t) => !t.hidden);
const isVisible = (id) => VISIBLE_TABS.some((t) => t.id === id);

/**
 * ビルド識別子。vite.config.js が define で埋める。
 * 素の node（単体テスト）では define が効かないので既定値を置く。
 */
const BUILD_ID = typeof __BUILD_ID__ === 'string' ? __BUILD_ID__ : 'dev';
const BUILT_AT = typeof __BUILT_AT__ === 'string' ? __BUILT_AT__ : '';

export default function App() {
  const [dataset, setDataset] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [loading, setLoading] = useState(true);
  const [manual, setManual] = useState(() => loadManualStocks());
  const [pred, setPred] = useState(null);
  const [predError, setPredError] = useState(null);
  // 予測の状態（public/data/prediction_status.json）。無ければ null で、状態の枠は出さない（運用者の依頼 2026-12-03）
  const [predStatus, setPredStatus] = useState(null);
  const [history, setHistory] = useState({ entries: [] });
  const [filings, setFilings] = useState(null);
  const [featureNames, setFeatureNames] = useState({});
  // 再学習で加わったサンプル。undefined = 読み込み中、null = まだ無い
  const [newSamples, setNewSamples] = useState(undefined);
  const [scoreDist, setScoreDist] = useState(undefined);
  // 候補銘柄のニュースのリンクを確かめた結果。undefined = 読み込み中、null = まだ無い
  const [newsLinks, setNewsLinks] = useState(undefined);
  const [tab, setTab] = useState('prediction');
  const [visibleIds, setVisibleIds] = useState(() => new Set());
  const [selectedId, setSelectedId] = useState(null);
  const [showAdd, setShowAdd] = useState(false);

  useEffect(() => {
    let cancelled = false;
    loadDataset()
      .then((d) => { if (!cancelled) setDataset(d); })
      .catch((e) => { if (!cancelled) setLoadError(e.message); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, []);

  // 予測データは別ファイル。読めなくても他のタブは動かす
  useEffect(() => {
    let cancelled = false;
    loadPredictions()
      .then((d) => { if (!cancelled) setPred(d); })
      .catch((e) => { if (!cancelled) setPredError(e.message); });
    loadHistory().then((h) => { if (!cancelled) setHistory(h); });
    loadPredictionStatus().then((st) => { if (!cancelled) setPredStatus(st); });
    // 有報・半期報告書（EDINET）。無ければ null のまま（タブは「取り込み待ち」と出す）。タブを隠している間は読まない
    if (isVisible('filings')) loadFilings().then((f) => { if (!cancelled) setFilings(f); });
    // 特徴量の日本語名（効いた特徴量の表示）。読めなければ元の列名のまま
    loadFeatureNames().then((n) => { if (!cancelled) setFeatureNames(n); });
    // 再学習で加わったサンプル・スコアと収益の分布。タブを隠している間は読まない
    if (isVisible('samples')) loadNewSamples().then((d) => { if (!cancelled) setNewSamples(d); });
    if (isVisible('scoredist')) loadScoreDist().then((d) => { if (!cancelled) setScoreDist(d); });
    loadNewsLinks().then((d) => { if (!cancelled) setNewsLinks(d); });
    return () => { cancelled = true; };
  }, []);

  const stocks = useMemo(() => mergeStocks(dataset, manual), [dataset, manual]);

  const rows = useMemo(
    () => stocks.map((stock, i) => ({
      stock,
      result: computeScores(stock.metrics || {}),
      color: SERIES_COLORS[i % SERIES_COLORS.length],
    })),
    [stocks]
  );

  // 初回ロード時の可視状態: 保存済みがあれば復元、無ければ上位4銘柄を表示
  useEffect(() => {
    if (!rows.length || visibleIds.size > 0) return;
    const saved = loadVisibility();
    const ids = rows.map((r) => r.stock.id);
    const restored = Array.isArray(saved) ? saved.filter((id) => ids.includes(id)) : [];
    const initial = restored.length
      ? restored
      : [...rows].sort((a, b) => (b.result.totalScore ?? -1) - (a.result.totalScore ?? -1))
          .slice(0, 4).map((r) => r.stock.id);
    setVisibleIds(new Set(initial));
    setSelectedId((cur) => cur ?? initial[0] ?? ids[0]);
  }, [rows]);   // eslint-disable-line react-hooks/exhaustive-deps

  const toggleVisible = useCallback((id) => {
    setVisibleIds((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      saveVisibility([...next]);
      return next;
    });
  }, []);

  const addManual = useCallback((form) => {
    const stock = manualStockFromForm(form);
    setManual((prev) => {
      const next = [...prev, stock];
      saveManualStocks(next);
      return next;
    });
    setVisibleIds((prev) => {
      const next = new Set(prev).add(stock.id);
      saveVisibility([...next]);
      return next;
    });
    setSelectedId(stock.id);
    setShowAdd(false);
  }, []);

  /**
   * 予測タブで見つけた候補を、タイムマシーン（と、隠している8軸オクタゴン比較）で見られるように手入力銘柄として足す。
   *
   * 予測パイプラインが持っている実測値をそのまま渡す。
   * ここで値を作らないこと（作ると画面の数字の出どころが分からなくなる）。
   */
  const sendToOctagon = useCallback((stock) => {
    setManual((prev) => {
      if (prev.some((s) => s.id === stock.id)) return prev;
      const next = [...prev, stock];
      saveManualStocks(next);
      return next;
    });
    setVisibleIds((prev) => {
      const next = new Set(prev).add(stock.id);
      saveVisibility([...next]);
      return next;
    });
    setSelectedId(stock.id);
  }, []);

  /** 保存済みの手入力銘柄と表示状態を消して初期状態に戻す。 */
  const resetAll = useCallback(() => {
    resetSavedState();
    setManual([]);
    setVisibleIds(new Set());
    setSelectedId(null);
  }, []);

  const deleteManual = useCallback((id) => {
    setManual((prev) => {
      const next = prev.filter((s) => s.id !== id);
      saveManualStocks(next);
      return next;
    });
    setVisibleIds((prev) => {
      const next = new Set(prev);
      next.delete(id);
      saveVisibility([...next]);
      return next;
    });
    setSelectedId((cur) => (cur === id ? null : cur));
  }, []);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="dot" />
          <strong>GrowthStockAnalyzer — Focus</strong>
          <span>8軸モメンタム・スコアリング</span>
        </div>
        <nav className="tabs" role="tablist">
          {VISIBLE_TABS.map((t) => (
            <button
              key={t.id} role="tab" aria-selected={tab === t.id}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>
        <div style={{ fontSize: 11.5, color: 'var(--text-faint)', textAlign: 'right' }}>
          {dataset?.generatedAt ? (
            <>データ取得: <span className="num">{fmtDateTime(dataset.generatedAt)}</span></>
          ) : '—'}
          {/* どの版を見ているかを画面から確かめられるようにする。
              これが無いと「更新されていない」ときに、配信が古いのか
              手元のブラウザが古いのかを切り分けられない */}
          <div title={`ビルド ${BUILD_ID}（${BUILT_AT}）`}>
            <span className="num">build {BUILD_ID}</span>
          </div>
          {manual.length > 0 && (
            <div>
              <button
                className="btn btn-ghost" style={{ fontSize: 11 }}
                title="手入力・予測から追加した銘柄と、表示状態の保存を消します"
                onClick={() => {
                  if (window.confirm(
                    `追加した${manual.length}銘柄と表示状態の保存を消します。よろしいですか？`
                  )) resetAll();
                }}
              >
                追加した{manual.length}銘柄をリセット
              </button>
            </div>
          )}
        </div>
      </header>

      <main className="main">
        {loading && <div className="empty">データを読み込んでいます…</div>}

        {!loading && loadError && (
          <div className="banner warn" style={{ marginBottom: 'var(--s4)' }}>
            <span>⚠</span>
            <div>
              <strong>J-Quants データを読み込めませんでした。</strong>
              <div style={{ marginTop: 4 }}>{loadError}</div>
              <div style={{ marginTop: 8 }}>
                <code>public/data/stocks.json</code> は日次の
                <code>Predict Breakouts</code> が、その日の予測上位を取得して書き出します。
                それまでは「ブレイク予測」タブと、手入力した銘柄のみ利用できます。
              </div>
            </div>
          </div>
        )}

        {!loading && dataset && <DataNotices dataset={dataset} />}

        {!loading && rows.length === 0 && tab !== 'summary' && tab !== 'prediction' && tab !== 'news' && tab !== 'knn' && tab !== 'samples' && tab !== 'scoredist'
          && tab !== 'network' && tab !== 'valuation' && tab !== 'supplydemand' && tab !== 'volumeprofile'
          && tab !== 'credit' && (
          <div className="card empty">
            分析対象の銘柄がありません。
            <div style={{ marginTop: 'var(--s4)' }}>
              「ブレイク予測」タブで候補を選び、
              <b>「タイムマシーンで見る」</b>から送ると、ここで分析できます。
            </div>
            <div style={{ marginTop: 'var(--s4)' }}>
              <button className="btn btn-primary" onClick={() => setTab('prediction')}>
                ブレイク予測を見る
              </button>
              <button className="btn" style={{ marginLeft: 8 }} onClick={() => setShowAdd(true)}>
                + 銘柄を手入力
              </button>
            </div>
          </div>
        )}

        {tab === 'summary' && <SummaryView pred={pred} predError={predError} status={predStatus} />}
        {tab === 'valuation' && <ValuationView />}
        {tab === 'volumeprofile' && <VolumeProfileView predictions={pred} predictionError={predError} />}
        {tab === 'prediction' && (
          predError ? (
            <div className="banner warn">
              <span>⚠</span>
              <div>
                <strong>ブレイク予測データを読み込めませんでした。</strong>
                <div style={{ marginTop: 4 }}>{predError}</div>
                <div style={{ marginTop: 8 }}>
                  <code>Predict Breakouts</code> ワークフローを実行すると
                  <code>public/data/predictions.json</code> が生成されます。
                </div>
              </div>
            </div>
          ) : !pred ? (
            <div className="empty">予測データを読み込んでいます…</div>
          ) : (
            <PredictionView
              data={pred} history={history} featureNames={featureNames} status={predStatus}
              onSendToOctagon={sendToOctagon}
              sentIds={new Set(manual.map((s) => s.id))}
            />
          )
        )}

        {tab === 'knn' && (
          predError ? (
            <div className="banner warn">
              <span>⚠</span>
              <div>
                <strong>ブレイク予測データを読み込めませんでした。</strong>
                <div style={{ marginTop: 4 }}>{predError}</div>
              </div>
            </div>
          ) : !pred ? (
            <div className="empty">予測データを読み込んでいます…</div>
          ) : (
            <KnnCompareView data={pred} />
          )
        )}

        {tab === 'news' && (
          predError ? (
            <div className="banner warn">
              <span>⚠</span>
              <div>
                <strong>ブレイク予測データを読み込めませんでした。</strong>
                <div style={{ marginTop: 4 }}>{predError}</div>
              </div>
            </div>
          ) : !pred ? (
            <div className="empty">予測データを読み込んでいます…</div>
          ) : (
            <NewsView data={pred} links={newsLinks} />
          )
        )}

        {/* 予測ファイルは候補の並び（今日の戦略の順）にだけ使う。読めなくてもネットワークの目次の順で出す */}
        {tab === 'network' && isVisible('network') && <NetworkView data={pred} />}

        {tab === 'scoredist' && isVisible('scoredist') && <ScoreDistView data={scoreDist} pred={pred} />}
        {tab === 'samples' && isVisible('samples') && <SamplesView data={newSamples} />}
        {tab === 'supplydemand' && !loading && <SupplyDemandView stocks={stocks} candidates={pred?.candidates}
          selectedId={selectedId} onSelect={setSelectedId} />}
        {tab === 'credit' && !loading && <CreditView stocks={stocks} candidates={pred?.candidates}
          selectedId={selectedId} onSelect={setSelectedId} />}

        {tab === 'filings' && isVisible('filings') && (
          <FilingsView pred={pred} rows={rows} filings={filings} />
        )}

        {!loading && rows.length > 0 && (
          <>
            {tab === 'compare' && isVisible('compare') && (
              <CompareView
                rows={rows} visibleIds={visibleIds} onToggle={toggleVisible}
                selectedId={selectedId} onSelect={setSelectedId}
                onAdd={() => setShowAdd(true)} onDeleteManual={deleteManual}
              />
            )}
            {tab === 'timemachine' && (
              <TimeMachineView rows={rows} selectedId={selectedId} onSelect={setSelectedId} />
            )}
            {tab === 'simulator' && isVisible('simulator') && (
              <SimulatorView rows={rows} selectedId={selectedId} onSelect={setSelectedId} />
            )}
          </>
        )}
      </main>

      <footer className="footer">
        データ提供: <a href="https://jpx-jquants.com/" target="_blank" rel="noreferrer">J-Quants API</a>（日本取引所グループ）
        {/* EDINET の書類を使うのは決算サンキーのタブだけ。タブを隠している間は出典も出さない */}
        {isVisible('filings') && (
          <>
            ／ 有価証券報告書・半期報告書: <a href="https://disclosure2dl.edinet-fsa.go.jp/" target="_blank" rel="noreferrer">EDINET</a>（金融庁）の書類をもとに作成
          </>
        )}
        ／ 本ツールは分析支援を目的としたものであり、投資判断・投資勧誘を行うものではありません。
      </footer>

      {showAdd && <AddStockModal onClose={() => setShowAdd(false)} onSubmit={addManual} />}
    </div>
  );
}

/** 取得できなかったエンドポイントや銘柄を必ず画面に出す (欠測を黙って隠さない) */
function DataNotices({ dataset }) {
  const unavailable = Object.entries(dataset.unavailableEndpoints || {});
  const failures = dataset.failures || [];
  if (!unavailable.length && !failures.length) return null;

  return (
    <div className="banner warn" style={{ marginBottom: 'var(--s4)' }}>
      <span>⚠</span>
      <div>
        <strong>一部のデータを取得できませんでした。</strong>
        {unavailable.length > 0 && (
          <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>
            {unavailable.map(([ep, reason]) => (
              <li key={ep}>
                <code>{ep}</code> — 契約プランで利用できない可能性があります
                <div style={{ color: 'var(--text-faint)', fontSize: 11 }}>{String(reason).slice(0, 180)}</div>
              </li>
            ))}
          </ul>
        )}
        {failures.length > 0 && (
          <div style={{ marginTop: 6 }}>
            取得に失敗した銘柄: {failures.map((f) => f.code).join(', ')}
          </div>
        )}
        <div style={{ marginTop: 6, color: 'var(--text-faint)' }}>
          該当する軸は「—」と表示され、総合スコアの平均から除外されます（0点として扱いません）。
        </div>
      </div>
    </div>
  );
}
