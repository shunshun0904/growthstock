import React from 'react';
import { fmtDateTime } from '../lib/format.js';

/**
 * 予測の状態の枠（予測タブとサマリーの一番上。運用者の依頼 2026-12-03「ダッシュボードの予測対象なし表示の改善」）。
 *
 * 予測対象が0件の日・予測処理が失敗した日・日足が揃わなかった日に、前の日の予測を最新の予測のように見せないために出す。
 * 中身は src/lib/predictions.js の predictionStatusView が作る（view.show が false なら何も出さない。候補がある日は出さない）。
 * compact はサマリー用（各段の件数の表を折りたたむ）。
 */
export default function PredictionStatusCard({ view, compact = false }) {
  if (!view?.show) return null;
  return (
    <section className={`card pstatus pstatus-${view.kind}`} data-testid="prediction-status" role="status">
      <div className="card-head">
        <h2>予測の状態</h2>
        <span className={`badge ${view.tone}`}>{view.badge}</span>
      </div>
      <p className="pstatus-title">{view.title}</p>
      <p className="pstatus-reason"><span className="pstatus-lab">理由：</span>{view.reason}</p>
      {view.note && <p className="pstatus-note">{view.note}</p>}
      <dl className="pstatus-facts">
        {view.facts.map((f) => (
          <div key={f.label}>
            <dt>{f.label}</dt>
            <dd className="num">{f.value}</dd>
          </div>
        ))}
      </dl>
      {view.stages.length > 0 && (
        <details className="pstatus-stages" open={!compact}>
          <summary>絞り込みの各段の件数（予測基準日）</summary>
          <table>
            <thead><tr><th>段</th><th className="num">銘柄数</th></tr></thead>
            <tbody>
              {view.stages.map((s) => (
                <tr key={s.key}
                    className={s.key === view.zeroKey ? 'zero' : (s.count === 0 ? 'after' : undefined)}>
                  <td>{s.label}</td>
                  <td className="num">{s.count === null ? '—' : s.count.toLocaleString('ja-JP')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      {view.pastNote && (
        <div className="banner info pred-note pstatus-past" data-testid="prediction-status-past">
          <span>ℹ</span>
          <div>{view.pastNote}</div>
        </div>
      )}
      <p className="pstatus-meta">
        {view.generatedAt && <>記録 {fmtDateTime(view.generatedAt)}</>}
        {view.runUrl && (
          <>
            {view.generatedAt && <span className="sep">/</span>}
            <a href={view.runUrl} target="_blank" rel="noreferrer">実行の記録</a>
          </>
        )}
      </p>
    </section>
  );
}
