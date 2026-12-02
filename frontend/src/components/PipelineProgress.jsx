import { useState } from 'react';
import { PIPELINE_STAGES, formatElapsed } from '../hooks/usePredictionRun';

function HexNode({ state, isFinal }) {
  return (
    <span
      className={`pipe-node pipe-node-${state}${isFinal ? ' pipe-node-final' : ''}`}
      aria-hidden="true"
    >
      <svg className="pipe-hex" viewBox="0 0 24 24" fill="none">
        <polygon
          points="12 2 20.66 7 20.66 17 12 22 3.34 17 3.34 7"
          strokeWidth="1.75"
        />
      </svg>
      {state === 'done' && (
        <svg className="pipe-icon" viewBox="0 0 16 16" fill="none">
          <path
            d="M4 8.2L6.8 11L12 5.2"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      )}
      {state === 'failed' && (
        <svg className="pipe-icon" viewBox="0 0 16 16" fill="none">
          <path
            d="M5 5L11 11M11 5L5 11"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
          />
        </svg>
      )}
      {state === 'active' && <span className="pipe-dot" />}
    </span>
  );
}

export function PipelineProgress({
  status,
  activeStage,
  failedStage,
  elapsedMs,
  runMeta,
  dsMeta,
  onCancel,
  compact = false,
}) {
  const [expanded, setExpanded] = useState(false);

  if (status === 'idle') return null;

  const isRunning = status === 'validating' || status === 'waking' || status === 'running';
  const isDone = status === 'done';
  const isError = status === 'error';

  const smilesLen = runMeta?.smilesLen ?? 0;
  const seqLen = runMeta?.seqLen ?? 0;
  const version = runMeta?.version ?? 'cnn';
  const scaleLabel = dsMeta?.scaleLabel ?? 'dataset scale';

  const captions = [
    `${smilesLen} chars · ${seqLen} aa`,
    'ECFP + D-MPNN',
    version === 'esm2' ? 'ESM-2 · mean-pooled' : '1D-CNN · padded to 500',
    status === 'waking' ? 'Waking server · cross-attention' : 'Nested cross-attention',
    `Scaled to ${scaleLabel}`,
  ];

  const getStageState = (idx) => {
    if (isDone) return 'done';
    if (isError) {
      if (idx < (failedStage ?? 0)) return 'done';
      if (idx === (failedStage ?? 0)) return 'failed';
      return 'pending';
    }
    if (idx < activeStage) return 'done';
    if (idx === activeStage) return 'active';
    return 'pending';
  };

  const liveMessage = isDone
    ? `Pipeline complete in ${(elapsedMs / 1000).toFixed(1)} seconds.`
    : isError
      ? `Pipeline failed at ${PIPELINE_STAGES[failedStage ?? 0]?.label ?? 'step'}.`
      : `${PIPELINE_STAGES[Math.max(0, activeStage)]?.label ?? 'Running'}…`;

  const showList = !compact || expanded;

  return (
    <div className={`pipe-wrap${compact ? ' pipe-compact' : ''}`}>
      <span className="sr-only" aria-live="polite" aria-atomic="true">
        {liveMessage}
      </span>

      {compact ? (
        <button
          type="button"
          className="pipe-summary-btn"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
        >
          <span className="pipe-summary-left">
            <span className="pipe-summary-check" aria-hidden="true">
              <svg width="12" height="12" viewBox="0 0 16 16" fill="none">
                <path
                  d="M4 8.2L6.8 11L12 5.2"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
            <span className="mono">
              Pipeline complete · {(elapsedMs / 1000).toFixed(1)}s
            </span>
          </span>
          <span className="pipe-summary-toggle mono">
            {expanded ? 'Hide trace' : 'Show trace'}
          </span>
        </button>
      ) : (
        <div className="pipe-header">
          <div className="pipe-header-left">
            <span className={`pipe-status-dot${isError ? ' is-error' : ''}`} aria-hidden="true" />
            <span className="pipe-header-title mono">
              {status === 'waking'
                ? 'WAKING SERVER'
                : isError
                  ? 'PIPELINE HALTED'
                  : 'INFERENCE PIPELINE'}
            </span>
          </div>
          <div className="pipe-header-right">
            <span className="pipe-timer mono">{formatElapsed(elapsedMs)}</span>
            {isRunning && onCancel && (
              <button type="button" className="pipe-cancel-btn" onClick={onCancel}>
                Cancel
              </button>
            )}
          </div>
        </div>
      )}

      {showList && (
        <ol className="pipe-list" aria-label="Prediction pipeline stages">
          {PIPELINE_STAGES.map((stage, idx) => {
            const state = getStageState(idx);
            const isFinal = idx === PIPELINE_STAGES.length - 1;
            const connectorDone =
              isDone || (isError ? idx < (failedStage ?? 0) : idx < activeStage);

            return (
              <li key={stage.id} className={`pipe-item pipe-item-${state}`}>
                <div className="pipe-rail">
                  <HexNode state={state} isFinal={isFinal} />
                  {!isFinal && (
                    <span
                      className={`pipe-line${connectorDone ? ' is-filled' : ''}`}
                      aria-hidden="true"
                    />
                  )}
                </div>
                <div className="pipe-body">
                  <div className="pipe-row">
                    <span className="pipe-label">{stage.label}</span>
                    <span className="pipe-state-tag mono">
                      {state === 'done'
                        ? 'DONE'
                        : state === 'active'
                          ? 'ACTIVE'
                          : state === 'failed'
                            ? 'FAILED'
                            : 'QUEUED'}
                    </span>
                  </div>
                  <div className="pipe-caption mono">{captions[idx]}</div>
                </div>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}
