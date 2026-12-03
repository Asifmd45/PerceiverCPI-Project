import { useEffect, useState } from "react";
import { ArchitectureDiagram } from "./components/ArchitectureDiagram";
import { DatasetChartCard } from "./components/DatasetChartCard";
import { Header } from "./components/Header";
import { ResultPanel } from "./components/ResultPanel";
import { SequenceEditor } from "./components/SequenceEditor";
import { SmilesEditor } from "./components/SmilesEditor";
import {
  API_URL,
  APP_NAME,
  ORIGINAL_PAPER_URL,
  ORIGINAL_REPO_URL,
  TAGLINE,
} from "./config";
import DATASETS from "./datasets.json";
import EXAMPLES from "./examples.json";
import { useCountUp } from "./hooks/useCountUp";
import { PIPELINE_STAGES, usePredictionRun } from "./hooks/usePredictionRun";
import { fetchWithTimeout } from "./lib/api";
import {
  BENCHMARK_ROWS,
  cleanSequenceInput,
  getRelativeLabel,
  VALID_AA_RE,
} from "./lib/constants";
import { applyTheme, getStoredTheme, saveTheme } from "./lib/theme";

export default function App() {
  const [activeTab, setActiveTab] = useState("predict");
  const [theme, setTheme] = useState(getStoredTheme);

  useEffect(() => {
    applyTheme(theme);
    saveTheme(theme);
  }, [theme]);

  // Server wake-up & models registry
  const [serverReady, setServerReady] = useState(false);
  const [modelsMap, setModelsMap] = useState({
    davis: ["baseline"],
    kiba: ["baseline"],
    metz: ["baseline"],
  });

  // Predict form state
  const [dataset, setDataset] = useState("davis");
  const [version, setVersion] = useState("baseline");
  const [smiles, setSmiles] = useState("");
  const [debouncedSmiles, setDebouncedSmiles] = useState("");
  const [sequence, setSequence] = useState("");
  const [activeExampleId, setActiveExampleId] = useState(null);
  const [exampleDataset, setExampleDataset] = useState(null);
  const [measuredLabel, setMeasuredLabel] = useState(null);
  const [editorFlash, setEditorFlash] = useState(false);
  const [examplesOpen, setExamplesOpen] = useState(() =>
    typeof window === "undefined" ? true : window.innerWidth >= 768
  );

  const {
    status,
    loading,
    activeStage,
    failedStage,
    elapsedMs,
    errorMsg,
    setErrorMsg,
    result,
    runMeta,
    runPrediction,
    cancelRun,
    clearRun,
  } = usePredictionRun();

  const animatedPrediction = useCountUp(result ? result.prediction : null, 600);

  // Debounce SMILES for 2D compound preview (~400ms)
  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSmiles(smiles);
    }, 400);
    return () => clearTimeout(timer);
  }, [smiles]);

  // Wake up backend on load with backoff
  useEffect(() => {
    let cancelled = false;
    let attempt = 0;

    async function wakeAndLoadModels() {
      while (!cancelled) {
        try {
          const res = await fetchWithTimeout(`${API_URL}/health`, {}, 15_000);
          if (res.ok) {
            if (!cancelled) setServerReady(true);
            try {
              const mRes = await fetchWithTimeout(`${API_URL}/models`, {}, 15_000);
              if (mRes.ok) {
                const data = await mRes.json();
                if (!cancelled && data?.models) {
                  setModelsMap(data.models);
                  const dsKeys = Object.keys(data.models);
                  if (dsKeys.length > 0 && !data.models[dataset]) {
                    setDataset(dsKeys[0]);
                    setVersion(data.models[dsKeys[0]][0] || "baseline");
                  }
                }
              }
            } catch {
              // Keep fallback modelsMap if /models fails transiently
            }
            return;
          }
        } catch {
          // Server is waking up; retry with backoff
        }
        attempt += 1;
        const delayMs = Math.min(2000 * Math.pow(1.4, attempt - 1), 10_000);
        await new Promise((r) => setTimeout(r, delayMs));
      }
    }

    wakeAndLoadModels();
    return () => {
      cancelled = true;
    };
  }, []);

  const datasetKeys = Object.keys(modelsMap);
  const availableVersions = modelsMap[dataset] || ["baseline"];

  function handleSelectDataset(dsKey) {
    setDataset(dsKey);
    const vers = modelsMap[dsKey] || ["baseline"];
    setVersion(vers[0] || "baseline");
    clearRun();
  }

  function handleExampleClick(ex) {
    setDataset("davis");
    setVersion((modelsMap.davis && modelsMap.davis[0]) || "baseline");
    setSmiles(ex.smiles);
    setDebouncedSmiles(ex.smiles);
    setSequence(ex.sequence);
    setActiveExampleId(ex.id);
    setExampleDataset("davis");
    setMeasuredLabel(ex.measured);
    setEditorFlash(true);
    clearRun();
  }

  useEffect(() => {
    if (!editorFlash) return undefined;
    const id = setTimeout(() => setEditorFlash(false), 650);
    return () => clearTimeout(id);
  }, [editorFlash]);

  function handleSmilesChange(e) {
    setSmiles(e.target.value);
    setActiveExampleId(null);
    setExampleDataset(null);
    setMeasuredLabel(null);
  }

  function handleSequenceChange(e) {
    setSequence(e.target.value);
    setActiveExampleId(null);
    setExampleDataset(null);
    setMeasuredLabel(null);
  }

  function handleClear() {
    setSmiles("");
    setDebouncedSmiles("");
    setSequence("");
    setActiveExampleId(null);
    setExampleDataset(null);
    setMeasuredLabel(null);
    clearRun();
  }

  async function handlePredict(e) {
    e.preventDefault();
    setErrorMsg("");

    const cleanSmiles = smiles.replace(/\s+/g, "").trim();
    if (!cleanSmiles) {
      setErrorMsg("Please enter a compound SMILES string.");
      return;
    }

    const cleanSeq = cleanSequenceInput(sequence);
    if (!cleanSeq) {
      setErrorMsg("Please enter a protein amino-acid sequence.");
      return;
    }

    if (!VALID_AA_RE.test(cleanSeq)) {
      const badChars = [...new Set(cleanSeq.split("").filter((c) => !/[ACDEFGHIKLMNPQRSTVWYX]/.test(c)))];
      setErrorMsg(
        `Protein sequence must contain only standard amino-acid letters (ACDEFGHIKLMNPQRSTVWYX). Found: ${badChars.join(", ")}`
      );
      return;
    }

    await runPrediction({
      dataset,
      version,
      cleanSmiles,
      cleanSeq,
      serverReady,
      onServerReady: () => setServerReady(true),
    });
  }

  const dsMeta = DATASETS[dataset] || {
    label: dataset.toUpperCase(),
    min: 0,
    max: 15,
    scaleLabel: "",
    description: "",
  };

  const showMeasured = measuredLabel !== null && dataset === exampleDataset;
  const showSwitchedExampleNote = measuredLabel !== null && dataset !== exampleDataset;
  const relativeLabel = result ? getRelativeLabel(result.prediction, dsMeta.min, dsMeta.max) : null;

  return (
    <div className="app-shell">
      <Header
        serverReady={serverReady}
        theme={theme}
        onChangeTheme={setTheme}
        activeTab={activeTab}
        onChangeTab={setActiveTab}
      />

      <main className="container main-content">
        {activeTab === "predict" && (
          <div className="tab-panel predict-page">
            <section className="hero" aria-label="Overview">
              <p className="eyebrow">COMPOUND-PROTEIN AFFINITY</p>
              <h2 className="hero-headline">
                Predict how tightly a compound <span className="hero-accent">binds</span> a protein
              </h2>
              <p className="hero-subline">
                Score small-molecule and amino-acid pairs across benchmark kinase affinity scales.
              </p>
              <div className="hero-chips">
                <span className="hero-chip"><span className="hex-bullet" aria-hidden="true" />Davis · KIBA · Metz</span>
                <span className="hero-chip"><span className="hex-bullet" aria-hidden="true" />Novel-pair evaluation</span>
                <span className="hero-chip"><span className="hex-bullet" aria-hidden="true" />Research prototype</span>
              </div>

              <div className="hero-dataset-bar">
                <div
                  className="segmented"
                  role="group"
                  aria-label="Dataset selection"
                  style={{
                    "--seg-idx": Math.max(0, datasetKeys.indexOf(dataset)),
                    "--seg-count": Math.max(1, datasetKeys.length),
                  }}
                >
                  <span className="seg-indicator" aria-hidden="true" />
                  {datasetKeys.map((dsKey, idx) => {
                    const label = DATASETS[dsKey]?.label || dsKey;
                    return (
                      <button
                        key={dsKey}
                        type="button"
                        className="seg-btn"
                        aria-pressed={dataset === dsKey}
                        onClick={() => handleSelectDataset(dsKey)}
                        onKeyDown={(e) => {
                          if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
                            e.preventDefault();
                            const nextIdx =
                              e.key === "ArrowRight"
                                ? (idx + 1) % datasetKeys.length
                                : (idx - 1 + datasetKeys.length) % datasetKeys.length;
                            handleSelectDataset(datasetKeys[nextIdx]);
                            e.currentTarget.parentElement?.querySelectorAll(".seg-btn")?.[nextIdx]?.focus();
                          }
                        }}
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>

                {dsMeta.scaleLabel && (
                  <span className="dataset-scale-caption">{dsMeta.scaleLabel}</span>
                )}

                {availableVersions.length > 1 && (
                  <div className="select-wrap">
                    <label htmlFor="version-select" className="sr-only">
                      Model version
                    </label>
                    <select
                      id="version-select"
                      className="select-control"
                      value={version}
                      onChange={(e) => setVersion(e.target.value)}
                    >
                      {availableVersions.map((v) => (
                        <option key={v} value={v}>
                          {v === "baseline" ? "Baseline · 1D-CNN protein encoder" : v}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>
            </section>

            <section className="predict-section" aria-labelledby="predict-heading">
              <div className="section-heading-row">
                <h2 id="predict-heading" className="section-heading">
                  <span className="section-num">01 —</span> Input molecules
                </h2>
              </div>

              <form onSubmit={handlePredict} noValidate>
                <div className="inputs-split">
                  <div className="input-col">
                    <SmilesEditor
                      value={smiles}
                      onChange={handleSmilesChange}
                      onClear={() => {
                        setSmiles("");
                        setDebouncedSmiles("");
                        setActiveExampleId(null);
                        setExampleDataset(null);
                        setMeasuredLabel(null);
                      }}
                      theme={theme}
                      flash={editorFlash}
                    />
                  </div>

                  <div className="input-col">
                    <SequenceEditor
                      value={sequence}
                      onChange={handleSequenceChange}
                      onClear={() => {
                        setSequence("");
                        setActiveExampleId(null);
                        setExampleDataset(null);
                        setMeasuredLabel(null);
                      }}
                      flash={editorFlash}
                    />
                  </div>
                </div>

                <div className="examples-disclosure">
                  <button
                    type="button"
                    className="examples-toggle"
                    aria-expanded={examplesOpen}
                    onClick={() => setExamplesOpen((prev) => !prev)}
                  >
                    <span>Try an example</span>
                    <span className="examples-toggle-state">
                      {examplesOpen ? "Hide" : "Show"}
                    </span>
                  </button>

                  {examplesOpen && (
                    <div className="examples-drawer">
                      <div className="example-grid">
                        {EXAMPLES.map((ex) => (
                          <button
                            key={ex.id}
                            type="button"
                            className={`example-card${activeExampleId === ex.id ? " active" : ""}`}
                            onClick={() => handleExampleClick(ex)}
                          >
                            <span className="ex-protein-row">
                              {activeExampleId === ex.id && (
                                <span className="hex-bullet" aria-hidden="true" />
                              )}
                              <span className="ex-protein">{ex.protein_name}</span>
                            </span>
                            <span className="ex-meta-row">
                              <span>{ex.label_tag.replace(/\s*\([^)]*\)/, "")}</span>
                            </span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                <div className="actions-row actions-row-predict">
                  <button
                    type="submit"
                    className="btn-primary"
                    disabled={loading}
                  >
                    {loading && <span className="spinner" aria-hidden="true" />}
                    {loading
                      ? PIPELINE_STAGES[Math.max(0, activeStage)]?.buttonLabel || "Predicting..."
                      : !serverReady
                        ? "Server is starting"
                        : "Predict affinity"}
                  </button>

                  {(smiles || sequence || result || status === "error") && (
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={handleClear}
                      disabled={loading}
                    >
                      Clear
                    </button>
                  )}
                </div>

                {dataset === "kiba" && (
                  <div className="alert alert-warning" role="note">
                    <strong>Lower confidence on KIBA:</strong> The KIBA baseline was trained with a reduced budget (35 epochs). Test MSE 0.887 is higher than the original paper.
                  </div>
                )}

                {errorMsg && (
                  <div className="alert alert-error" role="alert">
                    {errorMsg}
                  </div>
                )}
              </form>
            </section>

            <ResultPanel
              loading={loading}
              status={status}
              activeStage={activeStage}
              failedStage={failedStage}
              elapsedMs={elapsedMs}
              runMeta={runMeta}
              onCancel={cancelRun}
              result={result}
              animatedPrediction={animatedPrediction}
              dsMeta={dsMeta}
              showMeasured={showMeasured}
              measuredLabel={measuredLabel}
              relativeLabel={relativeLabel}
              debouncedSmiles={debouncedSmiles}
              theme={theme}
              serverReady={serverReady}
            />
          </div>
        )}

        {activeTab === "results" && (
          <div className="tab-panel">
            <header className="page-header">
              <p className="eyebrow">EVALUATION</p>
              <h2 id="results-heading" className="page-title">
                Benchmark Results (Novel Pair, Fold 0)
              </h2>
              <p className="section-lead">
                Comparison of our reproduced single-fold checkpoints against the original paper&apos;s reported metrics (lower MSE is better; higher CI and Spearman are better).
              </p>
            </header>

            <section className="predict-section" aria-labelledby="results-datasets-heading">
              <div className="section-heading-row">
                <h3 id="results-datasets-heading" className="section-heading">
                  <span className="section-num">01 —</span> Benchmark datasets
                </h3>
              </div>
              <div className="charts-grid">
                {BENCHMARK_ROWS.map((row) => (
                  <DatasetChartCard key={row.dataset} row={row} />
                ))}
              </div>
            </section>

            <section className="predict-section" aria-labelledby="results-table-heading">
              <div className="section-heading-row">
                <h3 id="results-table-heading" className="section-heading">
                  <span className="section-num">02 —</span> Baseline vs. original paper
                </h3>
              </div>
              <div className="table-wrap">
                <table className="results-table">
                  <thead>
                    <tr>
                      <th scope="col">Dataset</th>
                      <th scope="col">Our Baseline MSE ↓</th>
                      <th scope="col">Paper MSE ↓</th>
                      <th scope="col">Our Baseline CI ↑</th>
                      <th scope="col">Paper CI ↑</th>
                    </tr>
                  </thead>
                  <tbody>
                    {BENCHMARK_ROWS.map((row) => (
                      <tr key={row.dataset}>
                        <td>{row.dataset}</td>
                        <td>{row.oursMse.toFixed(3)}</td>
                        <td>{row.paperMse.toFixed(3)}</td>
                        <td className={row.oursCi < 0.5 ? "ci-flagged" : undefined}>
                          {row.oursCi.toFixed(3)}
                          {row.oursCi < 0.5 ? " (below 0.5)" : ""}
                        </td>
                        <td>{row.paperCi.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="predict-section" aria-labelledby="results-esm2-heading">
              <div className="section-heading-row">
                <h3 id="results-esm2-heading" className="section-heading">
                  <span className="section-num">03 —</span> ESM-2 extension (offline ablation)
                </h3>
              </div>
              <p className="section-lead results-subcopy">
                Offline extension of the original Perceiver CPI protein encoder (frozen ESM-2 35M, mean-pooled + adapter) evaluated on Davis novel-pair fold 0 (single seed). Not deployed in the live app.
              </p>

              <div className="table-wrap">
                <table className="results-table">
                  <thead>
                    <tr>
                      <th scope="col">Metric</th>
                      <th scope="col">Direction</th>
                      <th scope="col">Baseline (1D-CNN)</th>
                      <th scope="col">ESM-2 (35M)</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Best Validation MSE</td>
                      <td className="metric-dir">Lower is better</td>
                      <td>0.551</td>
                      <td>0.486</td>
                    </tr>
                    <tr>
                      <td>Test MSE</td>
                      <td className="metric-dir">Lower is better</td>
                      <td>0.437</td>
                      <td>0.498</td>
                    </tr>
                    <tr>
                      <td>Test CI</td>
                      <td className="metric-dir">Higher is better</td>
                      <td>0.612</td>
                      <td>0.641</td>
                    </tr>
                    <tr>
                      <td>Test Spearman</td>
                      <td className="metric-dir">Higher is better</td>
                      <td>0.172</td>
                      <td>0.216</td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <div className="esm2-takeaway">
                <p>
                  <strong>Honest summary:</strong> ESM-2 improves Test CI (0.612 → 0.641) and Test Spearman (0.172 → 0.216), but has higher Test MSE (0.437 → 0.498). Neither model shows an overall win at this single-seed budget.
                </p>
                <p className="scale-disclaimer">
                  Two-way cluster bootstrap (82 proteins × 14 compounds, ESM-2 minus baseline): MSE +0.061 [-0.020, +0.173], CI +0.029 [-0.053, +0.163] — no reliable difference at this budget.
                </p>
              </div>
            </section>

            <section className="predict-section" aria-labelledby="results-notes-heading">
              <details className="notes-disclosure" open>
                <summary id="results-notes-heading" className="notes-summary">
                  <span><span className="section-num">04 —</span> Methodology &amp; limitations</span>
                  <span className="examples-toggle-state">Toggle</span>
                </summary>
                <ul className="footnotes">
                  <li>
                    Trained under a reduced budget (1 fold, ensemble of 1, 35–50 epochs) compared to the original paper (5 folds, ensemble of 3, 150 epochs).
                  </li>
                  <li>
                    Differences under ~0.06 MSE are within expected run-to-run variance for this training setup.
                  </li>
                  <li>
                    The cross-domain Davis → PDBbind CI (0.477) is below 0.5, meaning ranking is no better than random.
                  </li>
                  <li>
                    The KIBA baseline MSE (0.887) is worse than always predicting the training mean.
                  </li>
                </ul>
              </details>
            </section>
          </div>
        )}

        {activeTab === "about" && (
          <div className="tab-panel">
            <header className="page-header">
              <p className="eyebrow">DOCUMENTATION</p>
              <h2 id="about-heading" className="page-title">
                About {APP_NAME}
              </h2>
              <p className="section-lead">
                Model architecture, benchmark attribution, and offline protein-encoder extension study.
              </p>
            </header>

            <section className="predict-section" aria-labelledby="about-overview-heading">
              <div className="section-heading-row">
                <h3 id="about-overview-heading" className="section-heading">
                  <span className="section-num">01 —</span> Project overview
                </h3>
              </div>
              <div className="about-two-col">
                <div className="about-surface">
                  <h4>Objective &amp; motivation</h4>
                  <p>
                    {APP_NAME} takes a compound SMILES string and a protein amino-acid sequence and predicts their binding affinity. It supports the Davis, KIBA, and Metz kinase benchmarks, returning predictions on each dataset&apos;s native affinity scale.
                  </p>
                </div>
                <div className="about-surface">
                  <h4>Team &amp; stack</h4>
                  <p className="team-line">Team G1497, KMCE.</p>
                  <div className="stack-list">
                    <span className="stack-tag">React + Vite</span>
                    <span className="stack-tag">FastAPI</span>
                    <span className="stack-tag">PyTorch CPU</span>
                    <span className="stack-tag">D-MPNN + ECFP + 1D-CNN</span>
                  </div>
                </div>
              </div>
            </section>

            <section className="predict-section" aria-labelledby="about-arch-heading">
              <div className="section-heading-row">
                <h3 id="about-arch-heading" className="section-heading">
                  <span className="section-num">02 —</span> Model architecture
                </h3>
              </div>
              <div className="about-surface">
                <p>
                  Compounds are encoded using Extended-Connectivity Fingerprints (ECFP) and a Directed Message Passing Neural Network (D-MPNN), followed by compound cross-attention and self-attention. Protein sequences are encoded with a 1D-CNN, and both pathways meet in compound–protein cross-attention and an MLP head to predict scalar binding affinity.
                </p>
                <ArchitectureDiagram variant="baseline" />
              </div>
            </section>

            <section className="predict-section" aria-labelledby="about-esm2-heading">
              <div className="section-heading-row">
                <h3 id="about-esm2-heading" className="section-heading">
                  <span className="section-num">03 —</span> Original Perceiver CPI vs. ESM-2 extension
                </h3>
              </div>
              <div className="about-two-col">
                <div className="about-surface">
                  <span className="status-tag status-live">Live Baseline</span>
                  <h4>Original Perceiver CPI</h4>
                  <p className="pipeline-formula">
                    ECFP + D-MPNN + 1D-CNN + Nested Cross-Attention + MLP
                  </p>
                  <p>
                    Serves the reproduced single-fold checkpoints across Davis, KIBA, and Metz in this live application.
                  </p>
                </div>
                <div className="about-surface about-surface-ext">
                  <span className="status-tag status-offline">Offline Extension</span>
                  <h4>BindScope ESM-2 extension</h4>
                  <p className="pipeline-formula">
                    ECFP + D-MPNN + ESM-2 (35M) + Nested Cross-Attention + MLP
                  </p>
                  <p>
                    Replaces the CNN protein encoder with frozen ESM-2 protein language model representations (mean-pooled + adapter). Evaluated offline on Davis fold 0; not part of the original paper and not deployed live.
                  </p>
                </div>
              </div>
              <div className="about-surface" style={{ marginTop: "var(--sp-4)" }}>
                <ArchitectureDiagram variant="esm2" />
              </div>
            </section>

            <section className="predict-section" aria-labelledby="about-attr-heading">
              <div className="section-heading-row">
                <h3 id="about-attr-heading" className="section-heading">
                  <span className="section-num">04 —</span> Attribution &amp; future work
                </h3>
              </div>
              <div className="about-two-col">
                <div className="about-surface">
                  <h4>Model attribution</h4>
                  <p>
                    This application serves reproduced checkpoints of the Perceiver CPI model, originally proposed by Ngoc-Quang Nguyen, Gwanghoon Jang, Hajung Kim, and Jaewoo Kang (Bioinformatics, 2022). Our ESM-2 ablation is an independent extension evaluated offline.
                  </p>
                  {(ORIGINAL_REPO_URL || ORIGINAL_PAPER_URL) && (
                    <div className="about-links">
                      {ORIGINAL_REPO_URL && (
                        <a
                          className="about-link"
                          href={ORIGINAL_REPO_URL}
                          target="_blank"
                          rel="noreferrer"
                        >
                          Original Repository
                        </a>
                      )}
                      {ORIGINAL_PAPER_URL && (
                        <a
                          className="about-link"
                          href={ORIGINAL_PAPER_URL}
                          target="_blank"
                          rel="noreferrer"
                        >
                          Original Paper
                        </a>
                      )}
                    </div>
                  )}
                </div>

                <div className="about-surface">
                  <span className="status-tag status-planned">Planned · Not implemented</span>
                  <h4>Possible future work</h4>
                  <p>
                    Exploring a pretrained compound encoder (such as a ChemBERTa-style model), multi-seed training runs, additional benchmark datasets, and alternative protein pooling strategies beyond mean pooling.
                  </p>
                </div>
              </div>
            </section>
          </div>
        )}
      </main>

      <footer className="site-footer">
        <div className="container footer-inner">
          <span>
            {APP_NAME} — {TAGLINE}
          </span>
          <span>Research prototype. Not for clinical or drug-discovery decisions.</span>
        </div>
      </footer>
    </div>
  );
}
