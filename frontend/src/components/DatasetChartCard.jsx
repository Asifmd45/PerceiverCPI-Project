import { NOISE_THRESHOLD } from "../lib/constants";

export function DatasetChartCard({ row }) {
  const mseDelta = row.oursMse - row.paperMse;
  const ciDelta = row.oursCi - row.paperCi;
  const mseWithinNoise = Math.abs(mseDelta) < NOISE_THRESHOLD;
  const mseMax = Math.max(row.oursMse, row.paperMse, 0.001);
  const ciMax = Math.max(row.oursCi, row.paperCi, 1);
  const ciBelowRandom = row.oursCi < 0.5;
  const isCrossDomain = row.dataset.includes("PDBbind");
  const title = isCrossDomain ? "Davis → PDBbind" : row.dataset;
  const setting = isCrossDomain ? "Cross-Domain" : "Novel Pair · Fold 0";

  function formatDelta(d) {
    return `${d >= 0 ? "+" : ""}${d.toFixed(3)} vs paper`;
  }

  return (
    <article className="chart-card">
      <div className="chart-header">
        <div>
          <h3 className="chart-title">{title}</h3>
          <span className="chart-setting">{setting}</span>
        </div>
        {ciBelowRandom && (
          <span className="flag-pill">CI &lt; 0.5 (random)</span>
        )}
      </div>

      <div className="metric-block">
        <div className="metric-head">
          <span className="metric-name">MSE · lower is better</span>
          <span className="delta-row">
            <span className="delta-chip">{formatDelta(mseDelta)}</span>
            {mseWithinNoise && (
              <span className="noise-note">within noise</span>
            )}
          </span>
        </div>
        <div className="bar-row">
          <span className="bar-label">Ours</span>
          <div className="bar-track" aria-hidden="true">
            <div
              className="bar-fill bar-ours"
              style={{ width: `${(row.oursMse / mseMax) * 100}%` }}
            />
          </div>
          <span className="bar-val">{row.oursMse.toFixed(3)}</span>
        </div>
        <div className="bar-row">
          <span className="bar-label">Paper</span>
          <div className="bar-track" aria-hidden="true">
            <div
              className="bar-fill bar-paper"
              style={{ width: `${(row.paperMse / mseMax) * 100}%` }}
            />
          </div>
          <span className="bar-val">{row.paperMse.toFixed(3)}</span>
        </div>
      </div>

      <div className="metric-block">
        <div className="metric-head">
          <span className="metric-name">CI · higher is better</span>
          <span className="delta-chip">{formatDelta(ciDelta)}</span>
        </div>
        <div className="bar-row">
          <span className="bar-label">Ours</span>
          <div className="bar-track" aria-hidden="true">
            <div
              className="bar-fill bar-ours"
              style={{ width: `${(row.oursCi / ciMax) * 100}%` }}
            />
          </div>
          <span className="bar-val">{row.oursCi.toFixed(3)}</span>
        </div>
        <div className="bar-row">
          <span className="bar-label">Paper</span>
          <div className="bar-track" aria-hidden="true">
            <div
              className="bar-fill bar-paper"
              style={{ width: `${(row.paperCi / ciMax) * 100}%` }}
            />
          </div>
          <span className="bar-val">{row.paperCi.toFixed(3)}</span>
        </div>
      </div>
    </article>
  );
}
