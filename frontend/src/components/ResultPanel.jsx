import DATASETS from "../datasets.json";
import { getAffinityInterpretation } from "../lib/constants";
import { CompoundPreview } from "./CompoundPreview";
import { PipelineProgress } from "./PipelineProgress";
import { RadialGauge } from "./RadialGauge";

export function ResultPanel({
  loading,
  status,
  activeStage,
  failedStage,
  elapsedMs,
  runMeta,
  onCancel,
  result,
  animatedPrediction,
  dsMeta,
  debouncedSmiles,
  theme,
  serverReady,
}) {
  const showPipeline = loading || status === "error";
  const interpretation = result
    ? getAffinityInterpretation(result.dataset, result.prediction)
    : null;

  return (
    <section
      className={`predict-section result-section${result ? " result-active-clean" : ""}`}
      aria-labelledby="result-heading"
    >
      <div className="section-heading-row">
        <h2 id="result-heading" className="section-heading">
          <span className="section-num">02 —</span> Prediction
        </h2>
      </div>

      <div className="result-surface">
      {showPipeline ? (
        <PipelineProgress
          status={status}
          activeStage={activeStage}
          failedStage={failedStage}
          elapsedMs={elapsedMs}
          runMeta={runMeta}
          dsMeta={dsMeta}
          onCancel={onCancel}
        />
      ) : result ? (
        <div className="result-reveal result-clean-grid">
          <div className="result-clean-main">
            <PipelineProgress
              status="done"
              activeStage={5}
              failedStage={null}
              elapsedMs={elapsedMs}
              runMeta={runMeta}
              dsMeta={dsMeta}
              compact
            />

            <div className="result-value-row">
              <span className="result-number">
                {(animatedPrediction ?? result.prediction).toFixed(2)}
              </span>
              <span className="result-meta">
                {DATASETS[result.dataset]?.label || result.dataset} · {dsMeta.scaleLabel} ·{" "}
                {result.version === "baseline"
                  ? "Baseline · 1D-CNN protein encoder"
                  : result.version}
              </span>
            </div>

            {interpretation && (
              <div className="relative-box">
                <span className={`relative-pill affinity-tier-${interpretation.level}`}>
                  {interpretation.tier}
                </span>
                <p className="relative-caption">{interpretation.summary}</p>
              </div>
            )}

            <div className="scale-section">
              <div className="scale-labels">
                <span>{dsMeta.min.toFixed(1)}</span>
                <span>{dsMeta.scaleLabel}</span>
                <span>{dsMeta.max.toFixed(1)}</span>
              </div>
              <p className="scale-desc">{dsMeta.description}</p>
              <p className="scale-disclaimer">
                Values are on each dataset&apos;s own scale and are not comparable across datasets.
              </p>
            </div>
          </div>

          <div className="gauge-wrap">
            <RadialGauge
              value={result.prediction}
              min={dsMeta.min}
              max={dsMeta.max}
              measuredValue={null}
            />
          </div>
        </div>
      ) : (
        <div className="result-idle-grid">
          <div className="result-preview-col">
            <CompoundPreview smiles={debouncedSmiles} theme={theme} />
          </div>
          <div className="result-guide-col">
            <ol className="steps-hint">
              <li className="step-item">
                <span className="step-badge">1</span>
                <span>Choose a benchmark dataset.</span>
              </li>
              <li className="step-item">
                <span className="step-badge">2</span>
                <span>Enter a compound SMILES string and protein sequence.</span>
              </li>
              <li className="step-item">
                <span className="step-badge">3</span>
                <span>
                  Click <strong>{!serverReady ? "Server is starting" : "Predict affinity"}</strong> to score the pair.
                </span>
              </li>
            </ol>
          </div>
        </div>
      )}
      </div>
    </section>
  );
}
