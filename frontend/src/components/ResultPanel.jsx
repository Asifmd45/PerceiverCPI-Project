import DATASETS from "../datasets.json";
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
  showMeasured,
  measuredLabel,
  relativeLabel,
  debouncedSmiles,
  theme,
  serverReady,
}) {
  const showPipeline = loading || status === "error";

  return (
    <section
      className={`card card-bordered result-sticky${result ? " result-active" : ""}`}
      aria-labelledby="result-heading"
    >
      <p className="card-eyebrow">02 · PREDICTION</p>
      <h2 id="result-heading" className="card-title">
        Prediction
      </h2>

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
        <div className="result-reveal">
          <PipelineProgress
            status="done"
            activeStage={5}
            failedStage={null}
            elapsedMs={elapsedMs}
            runMeta={runMeta}
            dsMeta={dsMeta}
            compact
          />

          <div className="gauge-wrap">
            <RadialGauge
              value={result.prediction}
              min={dsMeta.min}
              max={dsMeta.max}
              measuredValue={showMeasured ? measuredLabel : null}
            />
          </div>

          <div className="result-value-row">
            <span className="result-number">
              {(animatedPrediction ?? result.prediction).toFixed(2)}
            </span>
            <span className="result-meta">
              {DATASETS[result.dataset]?.label || result.dataset} · {result.version}
            </span>
          </div>

          {showMeasured && (
            <span className="measured-pill">
              Measured value: {measuredLabel.toFixed(2)}
            </span>
          )}

          <div className="relative-box">
            <span className="relative-pill">{relativeLabel}</span>
            <p className="relative-caption">
              relative to this dataset&apos;s test range, not a clinical threshold
            </p>
          </div>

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
      ) : (
        <div>
          <CompoundPreview smiles={debouncedSmiles} theme={theme} />
          <ol className="steps-hint">
            <li className="step-item">
              <span className="step-badge">1</span>
              <span>Choose Davis, KIBA, or Metz (or pick an example pair).</span>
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
      )}
    </section>
  );
}
