import React, { useEffect, useMemo, useState } from 'react';
import { fmt, fmtInt, fmtSigned, fmtOku, fmtDate, fmtDateTime, fmtWithForecast, DASH } from '../lib/format.js';
import { bandColor, bandLabel, pctColor, pctInk, PCT_LEGEND, scoreRange, scoreColor, scoreInk, modelRows, modelGrid, MODEL_SHORT, MODEL_FAMILY,
  FAMILY_JA, activeModels, marketTone, candidateToStock, dayOrigin, featureLabel, earningsNote, earningsSummary,
  predictionStatusView,
} from '../lib/predictions.js';
import PredictionStatusCard from '../components/PredictionStatus.jsx';
import { STRATEGY, RULE_MODELS, RULE_JA, RULE_SHORT, RULE_ROW, BORDER, strategySignal, exitPlan, nearMisses,
         MODEL_JA, fundContrib, frozenNote, borderNote, orderRows, ruleMinTier,
         ltrDayPct, ltrUpper, passesBoth, bothSummary, ltrRanking, ltr5Rank, ltr5Pool, condLevel,
} from '../lib/strategy.js';

/**
 * ブレイク予測タブ。
 *
 * その日に78週高値を更新した銘柄を並べ替えたもの。
 * 候補をタイムマシーン（過去の8軸の推移）へ送る導線を置く。送り先だった「8軸オクタゴン比較」のタブは
 * 2026-10-13 から画面に出していない（運用者の指示「8軸オクタゴン比較のタブも消してください」。src/App.jsx の TABS）。
 *
 * スコアはモデルごとに並べる。混ぜて1つにはしない（アンサンブルにしない）。
 * 学習器が違えばスコアのスケールも意味も違うので、各モデル自身の過去スコア
 * 分布での位置に揃えて並べ、買うかどうかは人間が統合して決める。
 * 6本（1.2σ・1.5σ のラベルで木の各3本。どれも毎日の予測に使う）は、ラベル × 学習器の表に数字と色で出す
 * （運用者の指示 2026-10-12「12本の平均ではなく、12個全てを載せてほしい。棒グラフ形式でなくてよい。
 * 大小が分かればよい」。同じ日に出した「12本の合意の百分位」の欄はこの指示で外した）。1.8σ の4本は 2026-10-24 に外した
 * （運用者の依頼「1.8σの週次学習はなくしたはずです」→「採点・表示からも外す」。それより前の日の値も出さない。activeModels）。
 * ロジスティック回帰（1.2σ・1.5σ）も 2026-11-02 の予測から外した（運用者の指示 2026-10-29。同じく前の日の値も出さない）。
 * 一覧の並び順は、今日の戦略の規則の3本（2026-10-30 から 1.2σ の3本。2026-10-23〜10-29 も同じ。2026-10-29〜10-30 は 1.5σ の3本）の百分位の最小が高い順（運用者の決定 2026-10-13
 * 「1.5σ の3本のうち一番低い百分位でいきましょう」を、規則の3本に合わせて続けている。strategy.js の orderRows）。帯・較正・追跡と
 * rankInDay（予測ログの「順位」）は基準モデル（1.2σ の LightGBM）のまま。
 * byModel が無い予測ファイル（5モデルを学習する前のもの）でも壊れないよう、
 * 基準モデル1本の表示に落ちる作りにしてある。
 */
export default function PredictionView({ data, history, featureNames, onSendToOctagon, sentIds, status = null }) {
  const [registry, setRegistry] = useState(null);
  useEffect(() => {
    let live = true;
    fetch(`${import.meta.env.BASE_URL}data/active_models.json`, { cache: 'no-store' }).then((r) => {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    }).then((value) => { if (live) setRegistry(value); }).catch(() => {});
    return () => { live = false; };
  }, []);
  const dates = data?.dates || [];
  const [day, setDay] = useState(() => data?.asOf || dates[dates.length - 1]);
  const [openId, setOpenId] = useState(null);
  // モデル別の表に出す値: 百分位（各モデル自身の分布での位置）か、スコアそのもの（運用者の依頼 2026-10-16）。
  // スコアの色の物差しはその表の6本の中の最小〜最大（scoreRange）
  const [metric, setMetric] = useState('pct');
  // 画面に出すモデル（外した 1.8σ の4本とロジスティック回帰を除く。それより前の日の予測ファイルに値が残っていても出さない）
  const models = useMemo(() => activeModels(data?.models), [data]);

  // 規則の3本の最小が高い順（orderRows）。各行に order（並び順）と ruleMin（最小）が付く
  const rows = useMemo(
    () => orderRows((data?.candidates || []).filter((c) => c.date === day)),
    [data, day]
  );
  // 規則の3本のどれかが欠けて最小が出せない行（そのモデルの値が無い日）。後ろに基準モデルの順で並ぶ
  const nNoRule = rows.filter((c) => c.ruleMin === null).length;
  const tone = useMemo(() => marketTone(rows), [rows]);
  const signal = useMemo(() => strategySignal(rows), [rows]);
  // 両方使う形（参考。今の規則 かつ その日の中でランキング学習が上半分）。買う銘柄は signal.picks のまま（§78-9）
  const both = useMemo(() => bothSummary(rows, signal), [rows, signal]);
  // ランキング学習の順位表（参考。運用者の依頼 2026-10-29「ランキング学習モデルによるランキングをわかりやくどこかに表示
  // してください」→「予測タブに順位表」）。行を押すと下の一覧のその候補を開く
  const ranking = useMemo(() => ltrRanking(rows), [rows]);
  const openInList = (c) => {
    setOpenId(c.jqCode);
    const reduce = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    requestAnimationFrame(() => document.getElementById(`pred-row-${c.jqCode}`)
      ?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' }));
  };
  const near = useMemo(() => nearMisses(rows), [rows]);
  const m = data?.model || {};
  // 予測の状態（public/data/prediction_status.json）。0件・失敗・データ不足の日は一番上に枠を出し、下の候補を過去の予測と区別する
  // （運用者の依頼 2026-12-03・選択「過去の予測として区別」。候補がある日は出さない）
  const statusView = useMemo(() => predictionStatusView(data, status), [data, status]);
  // 過去の日は、その日に出した値のまま（research/predict_daily.py の freeze_past_days。dayInfo にその日のモデルの学習日）
  const origin = useMemo(() => dayOrigin(data, day, status), [data, day, status]);
  // 次の決算が持つ間（売りのルールの営業日）に来る候補の数。予測が実質的に決算の予測になっていないかを見る
  const earn = useMemo(() => earningsSummary(rows, STRATEGY.holdDays), [rows]);

  return (
    <div className="pred">
      <PredictionStatusCard view={statusView} />
      {registry?.kind === 'fixed_return' && <section className="card" data-testid="active-models">
        <b>使っているモデル：固定+10%・+15%（各3本）</b>
        <p className="sub">終盤5日平均はそれぞれ+5%・+7.5%以上、20日目にMA5≧MA20。翌営業日の寄りから20営業日以内。
          株価データ：{registry.models[0]?.dataThrough}まで／学習サンプル：{registry.models[0]?.trainTo}まで。</p>
        <p className="sub">過去の予測は当時の値を保持しています。σと表示される日の値は旧モデルです。新しい市場データの予測から固定%モデルを使います。旧σモデルの過去成績は、固定%モデルの運用成績ではありません。</p>
      </section>}
      <StrategyPanel signal={signal} near={near} day={day} models={models} both={both} past={origin.past}
                     onSend={(c) => onSendToOctagon(candidateToStock(c))}
                     sentIds={sentIds} />

      <LtrRankPanel day={day} ranking={ranking} info={data?.ltr} onPick={openInList} />

      <section className="card">
        <div className="card-head">
          <h2>ブレイク予測</h2>
          <span className="sub">
            {`78週高値を更新した日の銘柄を、${RULE_JA}のうち一番低い百分位が高い順に並べます（今日の戦略の規則と同じ物差し）`}
          </span>
        </div>

        <div className="pred-strip">
          <div>
            <span className="lab">対象日</span>
            <div className="pred-days">
              {dates.map((d) => (
                <button key={d} className={`btn btn-ghost${d === day ? ' on' : ''}`}
                        onClick={() => { setDay(d); setOpenId(null); }}>
                  {fmtDate(d)}
                </button>
              ))}
            </div>
          </div>
          <div>
            <span className="lab">候補</span>
            <strong className="num">{rows.length}</strong> 銘柄
          </div>
          <div title="一覧の行の表に出す値。百分位 = 各モデル自身の過去スコア分布での位置（ラベルをまたいで水準は比べられない）。スコア = モデルが出した確率そのもの（色はその表の6本の中の最小〜最大）。今日の戦略の札と行を開いた詳しい欄は両方を出す">
            <span className="lab">モデル別の表</span>
            <div className="pred-days pred-metric">
              <button className={`btn btn-ghost${metric === 'pct' ? ' on' : ''}`} onClick={() => setMetric('pct')}>百分位</button>
              <button className={`btn btn-ghost${metric === 'score' ? ' on' : ''}`} onClick={() => setMetric('score')}>スコア</button>
            </div>
          </div>
          <div>
            <span className="lab">その日の地合い</span>
            {tone ? (
              <span className={`badge ${tone.tone}`}>{tone.label}</span>
            ) : DASH}
          </div>
          {earn && (
            <div title={`次の決算発表の予定（予測日までに公表済みのもの）が、予測日から${STRATEGY.holdDays}営業日以内の候補の数。`
                        + '多いほど、予測が次の決算の結果に左右されやすい'}>
              <span className="lab">{STRATEGY.holdDays}営業日以内に決算</span>
              <strong className="num">{earn.soon}</strong> / {earn.total} 銘柄
              <span className="sub">（予定が未公表 {earn.total - earn.known}）</span>
            </div>
          )}
          <div>
            <span className="lab">モデル</span>
            <span className="num">{fmtDate(origin.trainedAt)}</span> 学習
            {origin.sameModel && (
              <>
                <span className="sep">/</span>
                訓練 <span className="num">{fmtInt(m.nTrain)}</span>件
              </>
            )}
          </div>
        </div>

        {origin.past && (
          <div className="banner info pred-note pred-frozen">
            <span>ℹ</span>
            <div>
              {`この日の値は、${origin.generatedAt ? fmtDateTime(origin.generatedAt) : 'その日'}に出したまま固定しています`
                + `（${fmtDate(origin.trainedAt)} 学習のモデル）。後の再学習や、後から入ったデータで採点し直していません。`}
            </div>
          </div>
        )}

        {nNoRule > 0 && (
          <div className="banner info pred-note pred-order-note">
            <span>ℹ</span>
            <div>
              {nNoRule === rows.length
                ? `この日は${RULE_JA}の百分位が無いので、`
                  + '基準モデル（1.2σ の LightGBM）のスコア順に並べています。'
                : `${RULE_JA}の百分位が欠けた ${nNoRule} 件は、最後に基準モデル（1.2σ の LightGBM）のスコア順で並べています。`}
            </div>
          </div>
        )}

        {tone?.tone === 'red' && (
          <div className="banner warn pred-note">
            <span>⚠</span>
            <div>
              この日は候補全体で地合いの寄与がマイナスです。順位は「候補の中での
              相対」なので、1位でも水準そのものが低いことがあります。
              下の<b>スコア帯の実績</b>で絶対水準を確かめてください。
            </div>
          </div>
        )}

        {rows.length === 0 && (
          <div className="empty">この日は新規の高値更新がありません。</div>
        )}

        <div className="pred-list">
          {rows.map((c) => (
            <Row key={c.jqCode} c={c} models={models} metric={metric} featureNames={featureNames} open={openId === c.jqCode}
                 onToggle={() => setOpenId(openId === c.jqCode ? null : c.jqCode)}
                 onSend={() => onSendToOctagon(candidateToStock(c))}
                 sent={sentIds?.has(`pred:${c.jqCode}`)} />
          ))}
        </div>
      </section>

      <BandTable bands={data?.scoreBands} />
      <ModelLineup models={models} />
      <HistoryPanel history={history} horizon={m.riseHorizon} />
      <ModelCard model={m} notes={data?.notes} generatedAt={data?.generatedAt} />
    </div>
  );
}

/* ------------------------------------------------------ 今日の戦略シグナル */

/**
 * docs/PLAYBOOK.md の手順を、その日のデータでそのまま実行して見せる。
 *
 * 判断の材料（発火数・規則の3モデル（2026-10-30 から 1.2σ の3本）の百分位）は下の一覧にも出ているが、
 * 「今日は買うのか、買うなら何を、いくらで手仕舞うのか」を1か所で
 * 言い切る場所が要る。迷いどころを毎日つくらないための画面。
 */
function StrategyPanel({ signal, near, day, models, both, onSend, sentIds, past = false }) {
  const { nBreak, verdict, picks, passed, buyable } = signal;
  return (
    <section className="card strat">
      <div className="card-head">
        {/* 過去の日（新しい日が0件・失敗のときの最新の候補の日を含む）は「今日の」と書かない（運用者の依頼 2026-12-03） */}
        <h2 data-testid="strategy-heading">{past ? `${fmtDate(day)} の戦略（過去の予測）` : '今日の戦略'}</h2>
        <span className="sub">
          {RULE_JA}（{RULE_SHORT}）がすべて{STRATEGY.agreePct}以上の銘柄を{STRATEGY.topK}件まで。
          翌営業日の寄りで買い、+{STRATEGY.takeProfit}% の指値か
          {STRATEGY.holdDays}営業日目の終値で降りる（同時保有は{STRATEGY.maxSlots}銘柄まで。
          発火の数では見送らない）
        </span>
      </div>

      <div className="strat-head">
        <span className={`badge ${verdict.tone} strat-verdict`}>{verdict.label}</span>
        <div className="strat-facts">
          <div>
            <span className="lab">発火数</span>
            <strong className="num">{nBreak}</strong>
            <span className="sub">
              件（{STRATEGY.strongBreaks}件以上が本命 /
              {STRATEGY.quietBreaks - 1}件以下は発火が少ない日）
            </span>
          </div>
          <div>
            <span className="lab">{RULE_JA}がすべて{STRATEGY.agreePct}以上</span>
            <strong className="num">{passed.length}</strong>
            <span className="sub">件 / {nBreak}件</span>
          </div>
          <div title={'今の規則を満たし、かつその日の候補の中でランキング学習の順位が上半分のもの（実験114b で過去の成績を'
                      + '確かめた形。docs/MODEL_ADOPTION_RULES.md §78）。参考に並べるだけで、買う銘柄は今の規則のまま'}>
            <span className="lab">両方使う形（参考）</span>
            {both?.available ? (
              <>
                <strong className="num">{both.both.length}</strong>
                <span className="sub">件 / {passed.length}件（ランキング学習がその日の中で上半分）</span>
              </>
            ) : (
              <span className="sub">この日の予測にはランキング学習の順位がありません</span>
            )}
          </div>
        </div>
        <p className="sub strat-note">{verdict.note}</p>
      </div>

      {picks.length > 0 ? (
        <>
          <div className="strat-picks">
            {picks.map((c, i) => (
              <PickCard key={c.jqCode} c={c} n={i + 1} models={models}
                        onSend={() => onSend(c)}
                        sent={sentIds?.has(`pred:${c.jqCode}`)} />
            ))}
          </div>
          <ol className="strat-steps">
            <li><b>翌営業日の寄り</b>で成行。終値では買えない（候補が分かるのが終値後）</li>
            <li>買えたら <b>+{STRATEGY.takeProfit}% の指値</b>を置く
                （過去の予測でこの手順のとおりに買った取引のうち、届いたのは約40%、届くときの中央値は7営業日）</li>
            <li>届かなければ <b>{STRATEGY.holdDays}営業日目の終値</b>で売る</li>
            <li><b>枠は{STRATEGY.maxSlots}つまで</b>。埋まっていたら見送る。
                保有中の銘柄は、ここに良い候補が出ても<b>切らない</b>
                （実測で乗り換え37回のうち24回は切らないほうが良かった）</li>
          </ol>
        </>
      ) : (
        <div className="empty strat-empty">
          {nBreak === 0 ? 'この日は新規の高値更新がありません。'
            : signal.missing > 0
              ? `この日の予測には${RULE_JA}の百分位が無い候補が ${signal.missing}件あるため、判定できません`
                + `（${RULE_JA}を予測に入れる前に出した値など）。`
            : passed.length === 0
              ? `${RULE_JA}がすべて${STRATEGY.agreePct}以上の銘柄はありません。買いません。`
              : `発火が ${nBreak} 件しかありません。基準を満たした銘柄はありますが、`
                + 'この日は見送ります。'}
        </div>
      )}

      {!buyable && !signal.missing && passed.length > 0 && (
        <div className="strat-held">
          <span className="lab">参考（基準は満たしたが見送る）</span>
          {passed.slice(0, 3).map((c) => (
            <span key={c.jqCode} className="strat-chip">
              {c.name || c.code}
              <em className="num">{fmt(c.minPct, 0)}</em>
            </span>
          ))}
        </div>
      )}

      {near.length > 0 && <NearMiss near={near} />}

      <p className="strat-src sub">
        実測（画面と同じ百分位、2021-05〜2026-09 の out-of-fold、{RULE_JA}がすべて95以上の328件。
        +10% の指値・届かなければ20営業日目の終値）: 発火20件以上は199件で +3.72%・勝率72%、
        8〜19件は109件で +1.90%・勝率64%、7件以下は20件と少なく +3.00%。その時点の百分位で測ると、
        7件以下の日（23件 +0.61%・−10%割れ 30%）は8件以上の日（406件 +2.99%）より低い（発火の数では見送らない線は
        2026-10-12 の決定のまま）。この手順のとおり3枠で回すと、その時点の百分位で98取引・1取引 +0.90%
        （発火8件以上の日だけなら87取引・+1.38%）。2026-10-29〜10-30 の規則（1.5σ の3本が95以上）は同じ物差しで
        115取引・+1.84%（発火8件以上の日だけなら102取引・+0.86%）。候補全体の平均は 基準ラベルの3本がわずかに上（429件 +2.86% 対
        561件 +2.70%）で、どちらが上とは言い切れない。それを見た上で、運用者の依頼で 2026-10-30 に 1.2σ の3本に戻した
        （docs/MODEL_ADOPTION_RULES.md §81・§86）。
      </p>
    </section>
  );
}

/* ------------------------------------------------------ ランキング学習の順位 */

/**
 * ランキング学習の順位表（運用者の依頼 2026-10-29「ランキング学習モデルによるランキングをわかりやくどこかに表示して
 * ください」→「予測タブに順位表」）。対象日の候補を、ランキング学習のその日の中の順位の順に並べ、上半分（両方使う形に
 * 入れる範囲）の下に区切りを引く。行の銘柄名を押すと、下の一覧でその候補を開く。参考に並べるだけで、買う銘柄は今日の戦略の
 * 規則のまま（docs/MODEL_ADOPTION_RULES.md §78-9）。順位が無い日（ランキング学習を予測に入れる前の日）は注記だけ。
 */
function LtrRankPanel({ day, ranking, info, onPick }) {
  const { available, items, nUpper } = ranking;
  return (
    <section className="card ltr-rank">
      <div className="card-head">
        <h2>ランキング学習の順位</h2>
        <span className="sub">
          {`${fmtDate(day)} の候補を、ランキング学習（同じ日の候補の中で、20営業日目の終値で売った収益の順番を学んだモデル）の`
            + '順に並べたもの。「5日の順位」は直近5営業日の候補を1つの組にして並べたときの順位。参考に並べるだけで、買う銘柄は'
            + '今日の戦略の規則のまま'
            + (info?.trainedAt ? `（モデルは ${fmtDate(info.trainedAt)} 学習）` : '')}
        </span>
      </div>
      {!available ? (
        <div className="empty">この日の予測にはランキング学習の順位がありません（ランキング学習を予測に入れる前の日）。</div>
      ) : (
        <>
          <div className="ltr-rank-wrap">
            <table className="ltr-rank-table">
              <thead>
                <tr>
                  <th scope="col">順位</th>
                  <th scope="col">銘柄</th>
                  <th scope="col" className="num" title="その日の候補の中での位置（100 = 最上位、0 = 最下位）">その日の中の百分位</th>
                  <th scope="col">{RULE_JA}が{STRATEGY.agreePct}以上</th>
                  <th scope="col" title="今の規則を満たし、かつランキング学習がその日の中で上半分">両方使う形</th>
                  <th scope="col" className="num"
                      title="直近5営業日の候補を1つの組にして並べたランキング学習（実験117 の W5）の、組の中の順位 / 組の件数（2026-11-02 の予測から）">
                    5日の順位
                  </th>
                  <th scope="col" title={COND_TITLE}>3条件・4条件</th>
                </tr>
              </thead>
              <tbody>
                {items.map((x, i) => (
                  <tr key={x.c.jqCode}
                      className={`${x.upper ? 'upper' : 'lower'}${i === nUpper - 1 && nUpper < items.length ? ' cut' : ''}`}>
                    <td className="num ltr-rank-n">{x.rank}<span className="sub"> / {x.nDay}</span></td>
                    <td>
                      <button type="button" className="ltr-rank-name" onClick={() => onPick(x.c)}
                              title="下の一覧でこの候補を開く">
                        <span className="ltr-rank-nm">{x.c.name || x.c.code}</span>
                        <span className="sub num">{x.c.code}</span>
                      </button>
                    </td>
                    <td className="num">{fmt(x.dayPct, 1)}</td>
                    <td>{x.rule ? <span className="badge green">満たす</span> : <span className="sub">—</span>}</td>
                    <td>{x.both ? <span className="badge violet">両方使う形</span> : <span className="sub">—</span>}</td>
                    <td className="num ltr-rank-5">
                      {x.rank5 !== null ? <>{x.rank5}<span className="sub"> / {x.pool5 ?? DASH}</span></> : <span className="sub">—</span>}
                    </td>
                    <td>{x.cond ? <CondBadge c={x.c} /> : <span className="sub">—</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="sub ltr-rank-note">
            {`上の ${nUpper} 件がその日の中で上半分（百分位 ${fmt(info?.dayUpper ?? 50, 0)} 以上。両方使う形に入れる範囲）。`
              + '銘柄名を押すと、下の一覧でその候補を開きます。'}
          </p>
        </>
      )}
    </section>
  );
}

/**
 * 惜しい候補（規則の3モデル（2026-10-30 から 1.2σ の3本）の最小が 85〜95）。**買わない**ことの根拠を添えて出す。
 *
 * 毎日「あと少しなのに」と迷い直さないための欄。数字は今の規則で測ったもの（research/exp/probe_k15_panel.py。
 * 画面と同じ百分位、発火8件以上の日、360列の OOF）。以前の規則（1.2σ の3本、最小 85〜90、153列のころ）で「1つだけ5pt
 * 以上低い形は空き枠と変わらない」とした実験36 は、今のモデルでは成り立たない（幅5以上のほうが少し上）。
 */
function NearMiss({ near }) {
  return (
    <div className="strat-near">
      <span className="lab">
        惜しい候補（最小 {STRATEGY.nearLo}〜{STRATEGY.agreePct}）— 買わない
      </span>
      <div className="strat-near-list">
        {near.map((c) => (
          <div key={c.jqCode} className="strat-near-row">
            <span className="strat-near-name">
              {c.name || c.code}
              <BorderBadge c={c} />
            </span>
            <span className="num strat-near-pct">最小 {fmt(c.minPct, 1)}</span>
            <span className="sub">
              {c.weak
                ? `${MODEL_JA[c.laggard] || c.laggard} だけ `
                  + `${fmt(c.spread, 1)}pt 低い形。最小 85〜95・幅5以上の形は過去 593件で +1.75%・勝率61.4%`
                  + `（3本とも95以上は328件で +3.07%）`
                : `3本がほぼ揃っている（幅 ${fmt(c.spread, 1)}pt）。最小 85〜95・幅5未満の形は過去 320件で `
                  + '+1.49%・勝率60.0%（3本とも95以上は328件で +3.07%）'}
              <FundNote c={c} />
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

/**
 * 決算がスコアを押しているか引いているか。
 *
 * 「決算は悪くないのに」と思ったときに見る欄。決算は153列中118列（77%）を
 * 占めるので、スコアは既に決算を読んだ結果になっている。
 */
function FundNote({ c }) {
  const f = fundContrib(c);
  if (f === null) return null;
  return (
    <>
      {' '}
      <span className={f < 0 ? 'strat-fund-down' : 'strat-fund-up'}>
        {/* 寄与は対数オッズ。% ではないので単位は付けない */}
        決算の寄与 {fmtSigned(f, 2, '')}
        {f < 0 ? '（決算が引いている）' : '（決算が押している）'}
      </span>
    </>
  );
}

function PickCard({ c, n, models, onSend, sent }) {
  const plan = exitPlan(c.close);
  return (
    <div className="strat-pick">
      <div className="strat-pick-head">
        <span className="strat-pick-n num">{n}</span>
        <span className="pred-id">
          <strong>{c.name || c.code}</strong>
          <span className="sub num">{c.code}</span>
          {c.sector && <span className="sub">{c.sector}</span>}
          <BorderBadge c={c} />
          <EarnBadge c={c} />
          <LtrBadge c={c} />
          <CondBadge c={c} />
        </span>
        <button className="btn btn-primary" onClick={onSend} disabled={sent}>
          {sent ? '送信済み' : 'タイムマシーンで見る'}
        </button>
      </div>
      <div className="strat-pick-body">
        <div className="strat-metric">
          <span className="lab">{RULE_JA}の最小</span>
          <strong className="num">
            <i className="pct-sw" style={{ background: pctColor(c.minPct) }} aria-hidden="true" />
            {fmt(c.minPct, 0)}
          </strong>
          <span className="sub">百分位</span>
        </div>
        {modelRows(c, models).length > 0 ? (
          <>
            <div className="strat-metric strat-mg">
              <span className="lab">モデル別の百分位</span>
              <ModelGrid c={c} models={models} />
            </div>
            <div className="strat-metric strat-mg"
                 title="各モデルが出した確率そのもの（混ぜていない）。色はこの表の6本の中の最小〜最大の線形。ラベルをまたいで水準を比べられる（運用者の依頼 2026-10-16）">
              <span className="lab">モデル別のスコア<ScoreLegend range={scoreRange([c])} /></span>
              <ModelGrid c={c} models={models} metric="score" />
            </div>
          </>
        ) : RULE_MODELS.map((a) => (
          <div key={a} className="strat-metric">
            <span className="lab">{MODEL_SHORT[a]}</span>
            <span className="num">{fmt(c.byModel?.[a]?.pctHistorical, 0)}</span>
          </div>
        ))}
        {ltrDayPct(c) !== null && (
          <div className="strat-metric"
               title={'ランキング学習（同じ日の候補の中で、20営業日目の終値で売った収益の順番を学んだもの）の、その日の中の順位。'
                      + '参考に並べるだけで、買いの規則には使いません'}>
            <span className="lab">ランキング学習（その日の中）</span>
            <span className="num">{c.ltr?.dayRank ?? DASH}位 / {c.ltr?.nDay ?? DASH}件</span>
            <span className="sub">{ltrUpper(c) ? '上半分（両方使う形に入る）' : '下半分（両方使う形からは外れる）'}</span>
          </div>
        )}
        {ltr5Rank(c) !== null && (
          <div className="strat-metric strat-ltr5"
               title={'直近5営業日の候補を1つの組にして並べたランキング学習（実験117 の W5）の、組の中の順位。'
                      + '参考に並べるだけで、買いの規則には使いません'}>
            <span className="lab">直近5営業日の中の順位</span>
            <span className="num">{ltr5Rank(c)}位 / {ltr5Pool(c) ?? DASH}件</span>
            <span className="sub">
              {condLevel(c) === 'c4' ? '4条件を満たす' : condLevel(c) === 'c3' ? '3条件を満たす（4条件ではない）'
                : '3条件・4条件は満たさない'}
            </span>
          </div>
        )}
        <div className="strat-metric">
          <span className="lab">終値</span>
          <span className="num">{fmtInt(c.close)}</span>
        </div>
        {plan && (
          <div className="strat-metric">
            <span className="lab">+{plan.takeProfit}% の目安</span>
            <span className="num">{fmtInt(plan.target)}</span>
            <span className="sub">終値基準。実際は寄り値から</span>
          </div>
        )}
      </div>
    </div>
  );
}

/**
 * 際どい候補の印（規則の3本（2026-10-30 から 1.2σ の3本）で見た今の規則の線「3本とも95以上」の下。strategy.js の borderNote）。
 * その形でそのモデルが一番低い組の過去の平均が 0% 以下（20件以上）なら赤、それ以外は黄（先に決めた線。BORDER_WARN）。
 * 詳しい文言は title と、行を開いたときの本文に出す。選定の規則は変えない。
 */
function BorderBadge({ c }) {
  const n = borderNote(c);
  if (!n) return null;
  return (
    <span className={`badge ${n.warn ? 'red' : 'amber'} pred-warn pred-border`} title={n.text}>
      {n.badge}
    </span>
  );
}

/** 直近5営業日順位を主一覧の全銘柄に表示。条件判定や日次順位とは独立する。 */
function Ltr5Badge({ c }) {
  const rank = ltr5Rank(c), pool = ltr5Pool(c);
  const available = rank !== null && pool !== null && rank >= 1 && rank <= pool;
  return (
    <span className={`badge slate pred-warn pred-ltr5${available ? '' : ' unavailable'}`}
          title={available
            ? 'この予測日までの直近5営業日の推論対象全体の中の順位です。条件未達の銘柄も含めて計算しています。'
            : 'この予測日の5営業日順位は未記録です。過去の順位は後から採点し直していません。'}>
      <span>直近5営業日順位：</span>
      <span className="num">{available ? `${rank}位 / ${pool}銘柄` : '未記録'}</span>
    </span>
  );
}

/**
 * ランキング学習の、その日の候補の中の順位の印（予測の ltr。参考に並べるだけで、買いの規則には使わない。§78-9）。
 * 今の規則を満たし、かつ上半分なら「両方使う形」（紫）。それ以外は上半分 / 下半分を灰で。値の無い日（2026-10-24 より前）は出さない。
 */
function LtrBadge({ c }) {
  const p = ltrDayPct(c);
  if (p === null) return null;
  const both = passesBoth(c);
  const title = `ランキング学習: その日の候補 ${c.ltr?.nDay ?? DASH}件の中で ${c.ltr?.dayRank ?? DASH}位（百分位 ${fmt(p, 1)}。`
    + '50以上が上半分）。'
    + (ltr5Rank(c) !== null ? `直近5営業日の組の中で ${ltr5Rank(c)}位 / ${ltr5Pool(c) ?? DASH}件。` : '')
    + (both ? '今の規則も満たすので「両方使う形」に入ります。' : '')
    + '参考に並べるだけで、買いの規則には使いません';
  return (
    <span className={`badge ${both ? 'violet' : 'slate'} pred-warn pred-ltr`} title={title}>
      {both ? '両方使う形' : `ランキング${ltrUpper(c) ? '上半分' : '下半分'}`}
    </span>
  );
}

/** 3条件・4条件の説明（印と順位表の見出しの title） */
const COND_TITLE = `3条件: その日の候補の中で日次のランキング学習が1位・直近5営業日の組の中で1位・基準ラベルの木3本が`
  + `${STRATEGY.agreePct}以上（この組み合わせの過去の成績は測っていない）。4条件: それに加えて上段より厳しいラベルの木3本も`
  + `${STRATEGY.agreePct}以上（実験117 は旧σモデルでの参考値）。どちらも参考に並べるだけで、買いの規則には使わない`
  + '（2026-11-02 の予測から）';

/**
 * 3条件・4条件の印（予測の conds。research/ltr5.py。§82-6・§87）。4条件は緑、3条件は紫。どちらでもなければ出さない。
 * 参考に並べるだけで、買いの規則には使わない。2026-11-02 より前の日には値が無い。
 */
function CondBadge({ c }) {
  const lv = condLevel(c);
  if (!lv) return null;
  return (
    <span className={`badge ${lv === 'c4' ? 'green' : 'violet'} pred-warn pred-cond`} title={COND_TITLE}>
      {lv === 'c4' ? '4条件' : '3条件'}
    </span>
  );
}

/**
 * 次の決算発表の印（research/predict_daily.py の next_earnings。予測日までに公表済みの予定）。
 * 買ってから持つ間（売りのルールの営業日）に発表が来るなら黄、それより先・未公表なら灰。詳しい文言は title。
 */
function EarnBadge({ c }) {
  const n = earningsNote(c, STRATEGY.holdDays);
  if (!n) return null;
  return (
    <span className={`badge ${n.tone} pred-warn pred-earn`} title={n.text}>
      {n.label}
    </span>
  );
}

/* ------------------------------------------------------------------ 候補1件 */

/** 順位の数字の色。規則の線以上は緑、惜しい・際どい範囲は黄、それ未満は薄い字。最小が出せない行は基準モデルの帯の色。 */
const RANK_INK = { pass: 'var(--green)', near: 'var(--amber)', below: 'var(--text-dim)' };

function Row({ c, models, metric = 'pct', featureNames, open, onToggle, onSend, sent }) {
  const color = bandColor(c.band);
  const mr = modelRows(c, models);
  const tier = ruleMinTier(c.ruleMin);
  const base = `基準モデル（1.2σ の LightGBM）の順位 ${c.rankInDay} / ${c.nInDay}`;
  const rankTitle = tier
    ? `${RULE_JA}のうち一番低い百分位 ${fmt(c.ruleMin, 1)}（この順に並べています）。${base}`
    : `${RULE_JA}の百分位が無いので、基準モデルのスコア順。${base}`;
  return (
    <div id={`pred-row-${c.jqCode}`} className={`pred-row${open ? ' open' : ''}`}>
      <button className="pred-main" onClick={onToggle} aria-expanded={open}>
        <span className="pred-rank num" style={{ color: tier ? RANK_INK[tier] : color }} title={rankTitle}>
          {c.order ?? c.rankInDay}
          {tier && <small className="pred-rank-min">{fmt(c.ruleMin, 1)}</small>}
        </span>
        <span className="pred-id">
          <strong>{c.name || c.code}</strong>
          <span className="sub num">{c.code}</span>
          {c.sector && <span className="sub">{c.sector}</span>}
          {frozenNote(c) && (
            <span className="badge red pred-warn"
                  title={`${frozenNote(c)}。直近20日の日々の値動きがほぼ無い銘柄は、TOB 等で価格が固定されている可能性があります。`
                         + '実験63では該当した2件がどちらも外れました（上がりようがない）'}>
              値動きなし
            </span>
          )}
          <BorderBadge c={c} />
          <EarnBadge c={c} />
          <LtrBadge c={c} />
          <Ltr5Badge c={c} />
          <CondBadge c={c} />
        </span>
        {mr.length > 0 ? (
          <span className="pred-ms">
            <span className="lab">
              {metric === 'score' ? 'モデル別のスコア' : 'モデル別の百分位'}
              {metric === 'score' ? <ScoreLegend range={scoreRange([c])} /> : <PctLegend />}
            </span>
            <ModelGrid c={c} models={models} metric={metric} />
          </span>
        ) : (
          <span className="pred-bar" title={`スコア ${fmt(c.score, 4)}`}>
            <i style={{ width: `${Math.max(2, (c.pctHistorical ?? 0))}%`, background: color }} />
            <em className="num">{fmt(c.pctHistorical, 0)}</em>
          </span>
        )}
        <span className="pred-cell">
          <span className="lab">帯の正例率</span>
          <span className="num">{fmt(c.bandPositiveRate, 1, '%')}</span>
        </span>
        <span className="pred-cell">
          <span className="lab">帯の実収益</span>
          <span className="num" style={{ color: (c.bandOutcome ?? 0) >= 0 ? 'var(--green)' : 'var(--red)' }}>
            {fmtSigned(c.bandOutcome, 2)}
          </span>
        </span>
        <span className="pred-cell">
          <span className="lab">必要上昇率</span>
          <span className="num">{fmt(c.needPct, 1, '%')}</span>
        </span>
        <span className={`badge ${c.band >= 9 ? 'violet' : c.band >= 7 ? 'green' : c.band >= 4 ? 'amber' : 'red'}`}
              title={`基準モデル（LightGBM）のスコア帯 ${c.band}/10。`
                     + '左のモデル別の百分位とは別の物差しです'}>
          {bandLabel(c.band)}
        </span>
      </button>

      {open && <Detail c={c} models={models} featureNames={featureNames} onSend={onSend} sent={sent} />}
    </div>
  );
}

/** 百分位の色の区分（明るいほど上）。表の見出しに添える。 */
function PctLegend() {
  return (
    <span className="pred-ms-legend"
          title="色の区分（明るいほど上）: 95以上（上位5%。運用の選定の線）/ 90以上 / 80以上 / 60以上 / 30以上 / それ未満">
      {PCT_LEGEND.map((t) => (
        <i key={t} style={{ background: pctColor(t) }} aria-hidden="true" />
      ))}
      95+
    </span>
  );
}

/**
 * スコアの色の物差し（その表の6本の中の最小〜最大の線形）。表の見出しに添える。
 * 運用者の依頼（2026-10-16）: 百分位では目的変数をまたいで比べられないので、スコアそのものも同じ形式で出す。
 * 物差しは最初は予測ファイルの全候補で1つにしたが、同日の指示「この表の中での最大最小で色付けしてほしい」で表ごとに変えた。
 */
function ScoreLegend({ range }) {
  if (!range) return null;
  return (
    <span className="pred-ms-legend pred-ms-grad"
          title={`スコアの色はこの表の6本（学習器 × ラベル）の中の最小 ${fmt(range.lo, 3)} 〜 最大 ${fmt(range.hi, 3)} の線形（明るいほど高い）。表をまたいでは比べない`}>
      <em className="num">{fmt(range.lo, 2)}</em>
      <i style={{ background: `linear-gradient(90deg, ${scoreColor(range.lo, range)}, ${scoreColor(range.hi, range)})` }}
         aria-hidden="true" />
      <em className="num">{fmt(range.hi, 2)}</em>
    </span>
  );
}

/**
 * モデル別の百分位の表（運用者の指示 2026-10-12「12個全てを載せてほしい。棒グラフ形式でなくてよい。
 * 大小が分かればよい」）。metric='score' ならマスにスコアそのものを出し、色はこの表の6本の中の最小〜最大の線形
 * （scoreColor。運用者の依頼 2026-10-16。ラベルをまたいだ水準の比較ができるように）。
 *
 * 行 = 学習に使ったラベル（1.2σ / 1.5σ。1.8σ は 2026-10-24 に外した）、列 = 学習器（LGB / XGB / CAT。LR は 2026-11-02 の
 * 予測から外した）。マスの数字は
 * **そのモデル自身の**過去スコア分布での位置（百分位）、地の色は区分（明るいほど上。pctColor）。
 * モデルをまたいで生スコアを比べられないので、位置に揃えてある。並び順は行をまたいで固定
 * （payload の models 順）。予測ファイルに無いモデルのマスは「—」。
 * large は行を開いた詳しい欄（小数1桁・規則の行（2026-10-30 から 1.2σ）の見出しに「規則」）。
 * どれも本番で使うモデルなので、1.2σ を「本番」とは呼ばない（運用者の指示 2026-10-17）。
 */
function ModelGrid({ c, models, large = false, metric = 'pct' }) {
  const g = modelGrid(c, models);
  if (!g.rows.length) return null;
  const score = metric === 'score';
  const range = score ? scoreRange([c]) : null;   // 色の物差しはこの表の6本の中の最小〜最大
  return (
    <span className={`pred-mg${large ? ' lg' : ''}`} style={{ '--mg-cols': g.cols.length }}
          aria-label={score ? 'モデル別のスコア（行はラベル、列は学習器。色はこの表の6本の中の最小〜最大）'
            : 'モデル別の百分位（行はラベル、列は学習器）'}>
      <span className="h" aria-hidden="true" />
      {g.cols.map((k) => <span key={k.learner} className="h">{k.short}</span>)}
      {g.rows.map((r) => (
        <React.Fragment key={r.label}>
          <span className="r"
                title={`到達しきい値 ${r.labelJa} のラベルで学習したモデル`
                  + (r.label === 'base' ? '。スコア帯・較正・追跡の基準はこの行の LightGBM' : '')
                  + (r.label === RULE_ROW ? `。今日の戦略の規則はこの行の木の3本（${RULE_SHORT}）がすべて${STRATEGY.agreePct}以上`
                    : '')}>
            {r.labelJa}{large && r.label === RULE_ROW ? '（規則）' : ''}
          </span>
          {r.cells.map((x, i) => (x && Number.isFinite(score ? x.score : x.pct) ? (
            <span key={g.cols[i].learner} className="c num"
                  style={score ? { background: scoreColor(x.score, range), color: scoreInk(x.score, range) }
                    : { background: pctColor(x.pct), color: pctInk(x.pct) }}
                  title={`${x.name}: 過去スコア分布の下から ${fmt(x.pct, 1, '%')}／生スコア ${fmt(x.score, 4)}`}>
              {score ? fmt(x.score, large ? 3 : 2) : fmt(x.pct, large ? 1 : 0)}
            </span>
          ) : (
            <span key={g.cols[i].learner} className="c na">{DASH}</span>
          )))}
        </React.Fragment>
      ))}
    </span>
  );
}

const NUMS = [
  ['次の決算発表', (c) => earningsNote(c, STRATEGY.holdDays)?.text ?? DASH],
  ['前回の決算開示から', (c) => fmtInt(c.daysSinceDisc, '日')],
  ['株価', (c) => fmtInt(c.close, '円')],
  ['時価総額', (c) => fmtOku(c.marketCap)],
  ['売買代金(20日平均)', (c) => fmt(c.tradingValue, 2, '億円/日')],
  ['日次ボラ', (c) => fmt(c.vol20d, 2, '%')],
  ['必要上昇率', (c) => fmt(c.needPct, 1, '%')],
  ['20日リターン', (c) => fmtSigned(c.ret20d, 1)],
  ['高値からの位置', (c) => fmt(c.rHigh, 1, '%')],
  ['抜けた幅', (c) => fmtSigned(c.breakMargin, 2)],
  ['ベース日数', (c) => fmtInt(c.baseLength, '日')],
  ['信用倍率', (c) => fmt(c.creditRatio, 2, '倍')],
  // PER・ROE は実績（直近12か月の利益）。一時的な損益で大きく振れるので、予想（J-Quants の予想PER・予想ROE）を添える
  // （運用者の選択 2026-11-25「実績と予想を並べる」。証券会社の画面の多くは予想PER）。古い予測ファイルには予想が無く、実績だけ出る
  ['PER（実績）', (c) => fmtWithForecast(c.per, c.fwdPer, 1, '倍')],
  ['PBR', (c) => fmt(c.pbr, 2, '倍')],
  ['ROE（実績）', (c) => fmtWithForecast(c.roe, c.fwdRoe, 1, '%')],
  ['配当利回り', (c) => fmt(c.divYield, 2, '%')],
  ['EPS成長', (c) => fmtSigned(c.epsGrowth, 1)],
  ['売上成長', (c) => fmtSigned(c.salesGrowth, 1)],
];

function Detail({ c, models, featureNames, onSend, sent }) {
  const g = c.contrib?.groups || {};
  const maxAbs = Math.max(...Object.values(g).map(Math.abs), 0.001);
  const top = (c.contrib?.top || []).slice(0, 10);
  const maxTop = Math.max(...top.map((t) => Math.abs(t.contrib)), 0.001);

  const mr = modelRows(c, models);
  // 1.5σ の木3本（2026-11-02 の予測から。それまでは LR15 を含む4本）のうち上位10%と見た数。予測ファイルの agreeK90 / nK は
  // 2026-10-24 より前の日は 1.8σ を含む8本、2026-10-30 までは LR15 を含む4本で数えているので、画面では表に出すモデル
  // （modelRows。外したモデルを除く）の百分位から数え直す（predict_daily.agreement と同じ 90 以上）
  const k15 = mr.filter((r) => r.family === 'k15' && Number.isFinite(r.pct));
  // 1.2σ も同じく表に出すモデル（木3本）の百分位から数え直す。予測ファイルの agree90 / nModels は 2026-10-30 までは
  // ロジスティック回帰を含む4本の数（表から LR を外したので、そのまま出すと表と合わない）
  const base = mr.filter((r) => r.family === 'tree' && Number.isFinite(r.pct));
  const bn = borderNote(c);

  return (
    <div className="pred-detail">
      {bn && (
        <div className={`banner ${bn.warn ? 'warn' : 'info'} pred-border-note`}>
          <span>{bn.warn ? '⚠' : 'ℹ'}</span>
          <div>
            <b>{RULE_JA}で見た際どい候補（3本とも{BORDER.line}以上の線の下）。</b>{bn.text}
          </div>
        </div>
      )}
      <div className="pred-detail-grid">
        {mr.length > 0 && (
          <div>
            <h4>モデル別の見立て</h4>
            <p className="sub">
              {mr.length}本のモデルが、それぞれ独立に採点したもの。
              <b>混ぜていません</b>（アンサンブルではない）。生スコアはモデル間で
              比べられないので、<b>各モデル自身の過去スコア分布での位置</b>（百分位）に
              揃えてあります。地の色が明るいほど上です<PctLegend />
            </p>
            <ModelGrid c={c} models={models} large />
            <p className="sub" style={{ margin: '10px 0 4px' }}>
              同じ表で<b>スコアそのもの</b>（各モデルが出した確率。混ぜていない）。色は
              この表の6本の中の最小〜最大の線形で、ラベルをまたいで水準を比べられます。
              目的変数が違うため、行をまたぐスコアの水準は直接比較できません。各モデル自身の百分位で確認してください<ScoreLegend range={scoreRange([c])} />
            </p>
            <ModelGrid c={c} models={models} large metric="score" />
            <div className="pred-split" style={{ marginTop: 10 }}>
              <span>
                <span className="lab">上位10%と見たモデル</span>
                <span className="sub">{modelGrid(c, models).rows.find((r) => r.label === 'base')?.labelJa} </span><b className="num">{base.filter((r) => r.pct >= 90).length}/{base.length}</b>
                {k15.length > 0 && (
                  <span className="sub">（{modelGrid(c, models).rows.find((r) => r.label === 'k15')?.labelJa} {k15.filter((r) => r.pct >= 90).length}/{k15.length}）</span>
                )}
              </span>
              <span>
                <span className="lab">並び順</span>
                <b>{RULE_JA}の最小</b>
                {Number.isFinite(c.ruleMin) && <span className="sub num">（{fmt(c.ruleMin, 1)}）</span>}
              </span>
              <span>
                <span className="lab">帯の基準</span>
                <b>LightGBM（基準ラベル）</b>
                <span className="sub num">（{c.rankInDay} / {c.nInDay} 位）</span>
              </span>
            </div>
            <p className="sub" style={{ margin: '8px 0 0' }}>
              行は学習に使った到達条件です。固定%への切替後は+10%と+15%を各3本使います。
              スコア帯とSHAPの基準は上段のLightGBMです。今日の戦略は基準ラベルの木3本
              （{RULE_SHORT}）がすべて{STRATEGY.agreePct}以上の候補を、3本の最小値が高い順に並べます。
              旧σモデルでの過去成績は固定%モデルの運用成績を示すものではありません。
            </p>
          </div>
        )}
        <div>
          {/* h4 は大文字に変換される（σ が Σ になる）ので、見出しにはラテン・ギリシャ文字を入れない */}
          <h4>基準モデルの見立ての内訳</h4>
          <p className="sub">
            基準モデル（上段のLightGBM）の出力を特徴量ごとに分解したもの（TreeSHAP）。
            {`一覧の並び順（${RULE_JA}の最小）の内訳ではありません。`}
            対数オッズ空間の寄与なので、確率の差ではなく
            <b>押し上げ／押し下げの相対の大きさ</b>として読みます。
          </p>
          <div className="pred-split">
            <span>
              <span className="lab">地合い</span>
              <b className="num" style={{ color: c.contrib.marketContrib >= 0 ? 'var(--green)' : 'var(--red)' }}>
                {fmtSigned(c.contrib.marketContrib, 3, '')}
              </b>
              <span className="sub">（寄与の {fmt(c.contrib.marketShare, 0, '%')}）</span>
            </span>
            <span>
              <span className="lab">銘柄固有</span>
              <b className="num" style={{ color: c.contrib.stockContrib >= 0 ? 'var(--green)' : 'var(--red)' }}>
                {fmtSigned(c.contrib.stockContrib, 3, '')}
              </b>
            </span>
          </div>
          <div className="pred-bars">
            {Object.entries(g).map(([k, v]) => (
              <div key={k} className="pred-b">
                <span className="k">{k}</span>
                <span className="t">
                  <i className={v >= 0 ? 'pos' : 'neg'}
                     style={{ width: `${(Math.abs(v) / maxAbs) * 100}%` }} />
                </span>
                <span className="v num">{fmtSigned(v, 3, '')}</span>
              </div>
            ))}
          </div>
        </div>

        <div>
          <h4>効いた特徴量</h4>
          <div className="pred-bars pred-feats">
            {top.map((t) => {
              const lb = featureLabel(t, featureNames);
              return (
              <div key={t.col} className="pred-b" title={lb.title}>
                <span className={`k${lb.translated ? '' : ' mono'}`}>{lb.name}</span>
                <span className="t">
                  <i className={t.contrib >= 0 ? 'pos' : 'neg'}
                     style={{ width: `${(Math.abs(t.contrib) / maxTop) * 100}%` }} />
                </span>
                <span className="v num">{fmtSigned(t.contrib, 3, '')}</span>
              </div>
              );
            })}
          </div>
        </div>

        <div>
          <h4>エントリー判断に使う値</h4>
          <dl className="pred-dl">
            {NUMS.map(([k, f]) => (
              <React.Fragment key={k}>
                <dt>{k}</dt><dd className="num">{f(c)}</dd>
              </React.Fragment>
            ))}
          </dl>
          <button className={`btn ${sent ? '' : 'btn-primary'}`} onClick={onSend} disabled={sent}>
            {sent ? 'タイムマシーンに追加済み' : 'タイムマシーンで見る →'}
          </button>
          <p className="sub" style={{ marginTop: 8 }}>
            予測パイプラインが持っている実測値をそのまま渡します。
            取れていない指標は「—」のままで、0 では埋めません。
          </p>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ 補助パネル */

// 物差しを変える前に学習したモデルは end_median のまま。週次の再学習が
// 一巡するまで両方を見る（一巡したら outcome_median だけでよい）。
const bandOutcome = (r) => r?.outcome_median ?? r?.end_median;

function BandTable({ bands }) {
  if (!bands?.bands?.length) return null;
  return (
    <section className="card">
      <div className="card-head">
        <h2>スコア帯の実績（基準モデル）</h2>
        <span className="sub">
          out-of-fold 予測（その行より前のデータだけで学習したモデルの採点）で数えた実測値。
          帯は基準モデル（LightGBM）のスコアで切っています
        </span>
      </div>
      <div className="tbl-wrap">
        <table className="tbl">
          <thead>
            <tr><th>帯</th><th>件数</th><th>スコア下限</th><th>正例率</th>
              <th>実収益の中央値</th><th>勝率</th></tr>
          </thead>
          <tbody>
            {bands.bands.map((r) => (
              <tr key={r.band}>
                <td><span className="badge" style={{ color: bandColor(r.band) }}>{r.band}</span></td>
                <td className="num">{fmtInt(r.n)}</td>
                <td className="num">{fmt(r.score_lo, 4)}</td>
                <td className="num">{fmt(r.positive_rate * 100, 1, '%')}</td>
                <td className="num" style={{ color: bandOutcome(r) >= 0 ? 'var(--green)' : 'var(--red)' }}>
                  {fmtSigned(bandOutcome(r), 2)}
                </td>
                <td className="num">{fmt(r.win_rate * 100, 1, '%')}</td>
              </tr>
            ))}
            <tr className="tot">
              <td>全体</td><td className="num">{fmtInt(bands.n)}</td><td>{DASH}</td>
              <td className="num">{fmt(bands.base_positive_rate * 100, 1, '%')}</td>
              <td className="num">
                {fmtSigned(bands.base_outcome_median ?? bands.base_end_median, 2)}
              </td>
              <td className="num">{fmt(bands.base_win_rate * 100, 1, '%')}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="sub">
        {bands.outcome?.label ? (
          <>
            「実収益」は{bands.outcome.label}。
            ブレイク当日の終値では買えない（候補が判明するのは終値が出た後）ので、
            買いは翌営業日の寄りで測っています。
          </>
        ) : (
          <>
            「実収益」は基準日の終値で買い、60営業日後の5日平均終値で売ったときの
            上昇率。<b>これは物差しを変える前のモデルの数字</b>で、次の週次再学習から
            「翌営業日の寄り買い・20営業日」に変わります。
          </>
        )}
        いずれも正例・負例の判定条件とは無関係に測った実測値です。
      </p>
    </section>
  );
}

/**
 * 画面に並んでいるモデルの素性。
 *
 * 週次の学習は5モデルを別々に回し、1つ失敗しても他を止めない作りなので、
 * どのモデルがいつ学習されたのかを画面から追えるようにしておく。
 * 探索時の PR-AUC も出すが、これは内側検証の値で運用成績ではない。
 */
function ModelLineup({ models }) {
  if (!models?.length) return null;
  return (
    <section className="card">
      <div className="card-head">
        <h2>並べているモデル</h2>
        <span className="sub">
          {models.length}モデルがそれぞれ独立に採点しています（混ぜていません）
        </span>
      </div>
      <div className="tbl-wrap">
        <table className="tbl tbl-lineup">
          <thead>
            <tr><th>記号</th><th>塊</th><th>モデル</th><th>何を見ているか</th>
              <th>学習日</th><th>OOF件数</th><th>探索PR-AUC</th></tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.algo}>
                <td className="num">{m.short || MODEL_SHORT[m.algo] || m.algo}</td>
                <td className="sub">{FAMILY_JA[MODEL_FAMILY[m.algo]] || DASH}</td>
                <td>{m.name}{m.variant && Number.isFinite(m.positiveRate)
                  ? <span className="sub">（正例率 {fmt(m.positiveRate * 100, 1, '%')}）</span> : null}</td>
                <td className="sub">{m.note || DASH}</td>
                <td className="num">{fmtDate(m.trainedAt)}</td>
                <td className="num">{fmtInt(m.nOof)}</td>
                <td className="num">{fmt(m.cv?.mean_pr_auc, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="sub">
        探索PR-AUC は探索時の内側検証（5分割・50試行・木200本固定）の値です。
        記号の末尾が15のモデルは目的変数が違うため、この値を基準ラベルのモデルと直接比較できません。
        運用は上位だけを買うので、この順位がそのまま運用の優劣にはなりません。
        どのモデルを重く見るかは、上の「スコア帯の実績」と
        「過去に出した銘柄のその後」で確かめてください。
      </p>
    </section>
  );
}

function HistoryPanel({ history, horizon }) {
  const entries = history?.entries || [];
  return (
    <section className="card">
      <div className="card-head">
        <h2>過去に出した銘柄のその後</h2>
        <span className="sub">
          毎営業日の上位5銘柄を記録し、現在値と比べ直しています
        </span>
      </div>
      {entries.length === 0 ? (
        <div className="empty">
          まだ記録がありません。日次の予測を回すごとに1日ぶんずつ増えます。
        </div>
      ) : (
        <div className="tbl-wrap">
          <table className="tbl">
            <thead>
              <tr><th>予測日</th><th>順位</th><th>銘柄</th><th>帯</th>
                <th>予測時</th><th>現在</th><th>騰落</th><th>経過</th></tr>
            </thead>
            <tbody>
              {entries.slice(0, 40).map((e) => (
                <tr key={`${e.date}-${e.jqCode}`}>
                  <td className="num">{fmtDate(e.date)}</td>
                  <td className="num">{e.rank}/{e.nInDay}</td>
                  <td>{e.name || e.code} <span className="sub num">{e.code}</span></td>
                  <td><span className="badge" style={{ color: bandColor(e.band) }}>{e.band}</span></td>
                  <td className="num">{fmtInt(e.closeAtPick)}</td>
                  <td className="num">{fmtInt(e.closeNow)}</td>
                  <td className="num" style={{ color: (e.returnPct ?? 0) >= 0 ? 'var(--green)' : 'var(--red)' }}>
                    {fmtSigned(e.returnPct, 2)}
                  </td>
                  <td className="num sub">
                    {fmtInt(e.daysElapsed)}/{fmtInt(horizon)}営業日
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="sub">
        経過が参照ホライズンに届いていないものは途中経過です。
        判断材料にするのは十分な件数がたまってからにしてください。
      </p>
    </section>
  );
}

function ModelCard({ model, notes, generatedAt }) {
  const cv = model?.cv || {};
  return (
    <section className="card">
      <div className="card-head">
        <h2>モデルの素性</h2>
        <span className="sub">数字の出どころ</span>
      </div>
      <dl className="pred-dl wide">
        <dt>正例の定義</dt><dd>{model?.label || DASH}</dd>
        <dt>到達しきい値</dt>
        <dd>
          銘柄自身の{fmtInt(model?.riseHorizon)}営業日σの{fmt(model?.volNormK, 1)}倍
          <span className="sub">（固定%ではないので、銘柄ごとに必要上昇率が違います）</span>
        </dd>
        <dt>母集団</dt>
        <dd>
          {fmtInt(Math.round((model?.highWindow ?? 0) / 245 * 52))}週高値の更新日
          <span className="sep">/</span>
          20日平均売買代金 {fmt(model?.minTradingValue, 1)}億円以上
        </dd>
        <dt>学習</dt>
        <dd className="num">
          {fmtDateTime(model?.trainedAt)}<span className="sep">/</span>
          {fmtInt(model?.nTrain)}件（{fmtDate(model?.trainFrom)}〜{fmtDate(model?.trainTo)}）
          <span className="sep">/</span>正例率 {fmt((model?.positiveRate ?? 0) * 100, 2, '%')}
        </dd>
        <dt>特徴量</dt><dd className="num">{fmtInt(model?.nFeatures)}列（{model?.preset}）</dd>
        {cv.mean_pr_auc != null && (
          <>
            <dt>探索時のCV</dt>
            <dd className="num">
              PR-AUC {fmt(cv.mean_pr_auc, 4)}<span className="sep">/</span>
              ROC-AUC {fmt(cv.mean_roc_auc, 4)}
              <span className="sub">（{cv.n_splits}分割・{cv.n_trials}試行）</span>
            </dd>
          </>
        )}
        <dt>データ生成</dt><dd className="num">{fmtDateTime(generatedAt)}</dd>
      </dl>
      {notes?.length > 0 && (
        <ul className="pred-notes">{notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
      )}
    </section>
  );
}
