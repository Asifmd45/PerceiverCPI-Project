import { useEffect, useRef, useState } from "react";
import SmilesDrawer from "smiles-drawer";
import {
  API_URL,
  APP_NAME,
  ORIGINAL_PAPER_URL,
  ORIGINAL_REPO_URL,
  TAGLINE,
} from "./config";
import DATASETS from "./datasets.json";
import EXAMPLES from "./examples.json";

const BENCHMARK_ROWS = [
  {
    dataset: "Davis",
    oursMse: 0.437,
    oursCi: 0.612,
    paperMse: 0.463,
    paperCi: 0.638,
  },
  {
    dataset: "KIBA",
    oursMse: 0.887,
    oursCi: 0.625,
    paperMse: 0.522,
    paperCi: 0.638,
  },
  {
    dataset: "Metz",
    oursMse: 0.788,
    oursCi: 0.668,
    paperMse: 0.658,
    paperCi: 0.675,
  },
  {
    dataset: "Davis -> PDBbind (cross-domain)",
    oursMse: 4.623,
    oursCi: 0.477,
    paperMse: 4.612,
    paperCi: 0.532,
  },
];

const NOISE_THRESHOLD = 0.06;

function DatasetChartCard({ row }) {
  const mseDelta = row.oursMse - row.paperMse;
  const ciDelta = row.oursCi - row.paperCi;
  const mseWithinNoise = Math.abs(mseDelta) < NOISE_THRESHOLD;
  const mseMax = Math.max(row.oursMse, row.paperMse, 0.001);
  const ciMax = Math.max(row.oursCi, row.paperCi, 1);
  const ciBelowRandom = row.oursCi < 0.5;

  function formatDelta(d) {
    return `${d >= 0 ? "+" : ""}${d.toFixed(3)} vs paper`;
  }

  return (
    <article className="chart-card">
      <div className="chart-header">
        <h3 className="chart-title">{row.dataset}</h3>
        {ciBelowRandom && (
          <span className="flag-pill">CI below 0.5 (random ranking)</span>
        )}
      </div>

      <div className="metric-block">
        <div className="metric-head">
          <span className="metric-name">MSE (lower is better)</span>
          <span className="delta-row">
            <span className="delta-chip">{formatDelta(mseDelta)}</span>
            {mseWithinNoise && (
              <span className="noise-note">within run-to-run noise</span>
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
          <span className="metric-name">CI (higher is better)</span>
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

function ArchitectureDiagram() {
  return (
    <div className="arch-wrap">
      <svg
        viewBox="0 0 640 190"
        className="arch-svg"
        role="img"
        aria-label="Model architecture: compound feeds into ECFP and D-MPNN, protein feeds into 1D-CNN, both feed into nested cross-attention to produce predicted affinity"
      >
        <defs>
          <marker id="archArrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
            <polygon points="0 0, 7 3.5, 0 7" fill="var(--muted)" />
          </marker>
        </defs>

        {/* Compound input */}
        <rect x="12" y="24" width="110" height="44" rx="10" fill="var(--tint)" stroke="var(--primary)" strokeWidth="1.5" />
        <text x="67" y="44" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--text)">Compound</text>
        <text x="67" y="58" textAnchor="middle" fontSize="10" fill="var(--muted)">SMILES graph</text>

        <line x1="122" y1="46" x2="162" y2="46" stroke="var(--muted)" strokeWidth="1.5" markerEnd="url(#archArrow)" />

        {/* ECFP + D-MPNN */}
        <rect x="166" y="18" width="132" height="56" rx="10" fill="var(--surface-2)" stroke="var(--border)" strokeWidth="1.5" />
        <text x="232" y="42" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--text)">ECFP + D-MPNN</text>
        <text x="232" y="58" textAnchor="middle" fontSize="10" fill="var(--muted)">Fingerprint &amp; graph</text>

        {/* Protein input */}
        <rect x="12" y="118" width="110" height="44" rx="10" fill="var(--tint)" stroke="var(--primary)" strokeWidth="1.5" />
        <text x="67" y="138" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--text)">Protein</text>
        <text x="67" y="152" textAnchor="middle" fontSize="10" fill="var(--muted)">Amino-acid seq</text>

        <line x1="122" y1="140" x2="162" y2="140" stroke="var(--muted)" strokeWidth="1.5" markerEnd="url(#archArrow)" />

        {/* 1D-CNN */}
        <rect x="166" y="112" width="132" height="56" rx="10" fill="var(--surface-2)" stroke="var(--border)" strokeWidth="1.5" />
        <text x="232" y="136" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--text)">1D-CNN</text>
        <text x="232" y="152" textAnchor="middle" fontSize="10" fill="var(--muted)">Sequence features</text>

        {/* Arrows to Nested Cross-Attention */}
        <line x1="298" y1="46" x2="342" y2="82" stroke="var(--muted)" strokeWidth="1.5" markerEnd="url(#archArrow)" />
        <line x1="298" y1="140" x2="342" y2="104" stroke="var(--muted)" strokeWidth="1.5" markerEnd="url(#archArrow)" />

        {/* Nested Cross-Attention */}
        <rect x="346" y="64" width="136" height="58" rx="12" fill="var(--primary)" />
        <text x="414" y="89" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--on-primary)">Nested</text>
        <text x="414" y="105" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--on-primary)">Cross-Attention</text>

        <line x1="482" y1="93" x2="516" y2="93" stroke="var(--muted)" strokeWidth="1.5" markerEnd="url(#archArrow)" />

        {/* Predicted Affinity */}
        <rect x="520" y="66" width="108" height="54" rx="12" fill="var(--accent)" />
        <text x="574" y="89" textAnchor="middle" fontSize="12" fontWeight="700" fill="#FFFFFF">Predicted</text>
        <text x="574" y="105" textAnchor="middle" fontSize="12" fontWeight="700" fill="#FFFFFF">Affinity</text>
      </svg>
    </div>
  );
}

const VALID_AA_RE = /^[ACDEFGHIKLMNPQRSTVWYX]+$/;
const FETCH_TIMEOUT_MS = 90_000;

function cleanSequenceInput(raw) {
  const lines = raw.trim().split(/\r?\n/);
  const body =
    lines.length > 0 && lines[0].trim().startsWith(">")
      ? lines.slice(1).join("")
      : lines.join("");
  return body.replace(/\s+/g, "").toUpperCase();
}

async function fetchWithTimeout(url, options = {}, timeoutMs = FETCH_TIMEOUT_MS) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(id);
  }
}

function getStoredTheme() {
  try {
    return localStorage.getItem("bindscope-theme") || "system";
  } catch {
    return "system";
  }
}

function saveTheme(theme) {
  try {
    localStorage.setItem("bindscope-theme", theme);
  } catch {
    // Ignore storage failures
  }
}

function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "system") {
    root.removeAttribute("data-theme");
  } else {
    root.setAttribute("data-theme", theme);
  }
}

function useCountUp(target, duration = 600) {
  const [display, setDisplay] = useState(target);
  const rafRef = useRef(null);

  useEffect(() => {
    if (target === null || target === undefined) {
      setDisplay(null);
      return;
    }
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      setDisplay(target);
      return;
    }
    const start = performance.now();
    function tick(now) {
      const p = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - p, 3);
      setDisplay(target * eased);
      if (p < 1) {
        rafRef.current = requestAnimationFrame(tick);
      }
    }
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [target, duration]);

  return display;
}

function getRelativeLabel(value, min, max) {
  if (max <= min) return "Moderate";
  const pct = (value - min) / (max - min);
  if (pct < 1 / 3) return "Lower";
  if (pct < 2 / 3) return "Moderate";
  return "Higher";
}

function RadialGauge({ value, min, max, measuredValue }) {
  const cx = 110;
  const cy = 100;
  const r = 78;
  const startDeg = -175;
  const endDeg = -5;
  const span = endDeg - startDeg;

  function polar(deg, radius) {
    const rad = (deg * Math.PI) / 180;
    return { x: cx + radius * Math.cos(rad), y: cy + radius * Math.sin(rad) };
  }

  function arcPath(a0, a1) {
    const p0 = polar(a0, r);
    const p1 = polar(a1, r);
    const large = a1 - a0 > 180 ? 1 : 0;
    return `M ${p0.x} ${p0.y} A ${r} ${r} 0 ${large} 1 ${p1.x} ${p1.y}`;
  }

  function valToDeg(v) {
    const clamped = Math.max(0, Math.min(1, (v - min) / (max - min)));
    return startDeg + clamped * span;
  }

  const predDeg = valToDeg(value);
  const predPt = polar(predDeg, r);
  const measPt = measuredValue !== null ? polar(valToDeg(measuredValue), r) : null;

  return (
    <svg viewBox="0 0 220 118" className="gauge-svg" aria-hidden="true">
      <defs>
        <linearGradient id="bsGaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="var(--primary)" />
          <stop offset="100%" stopColor="var(--accent)" />
        </linearGradient>
      </defs>
      <path
        d={arcPath(startDeg, endDeg)}
        fill="none"
        stroke="var(--surface-2)"
        strokeWidth="12"
        strokeLinecap="round"
      />
      <path
        d={arcPath(startDeg, predDeg)}
        fill="none"
        stroke="url(#bsGaugeGrad)"
        strokeWidth="12"
        strokeLinecap="round"
      />
      <text x={polar(startDeg, r + 16).x} y={polar(startDeg, r + 16).y} fontSize="10" fill="var(--muted)" textAnchor="middle">
        {min.toFixed(1)}
      </text>
      <text x={polar(endDeg, r + 16).x} y={polar(endDeg, r + 16).y} fontSize="10" fill="var(--muted)" textAnchor="middle">
        {max.toFixed(1)}
      </text>
      {measPt && (
        <circle cx={measPt.x} cy={measPt.y} r="5" fill="var(--accent)" stroke="var(--surface)" strokeWidth="2" />
      )}
      <circle cx={predPt.x} cy={predPt.y} r="7" fill="var(--primary)" stroke="var(--surface)" strokeWidth="2.5" />
    </svg>
  );
}

function CompoundPreview({ smiles, theme }) {
  const canvasRef = useRef(null);
  const [drawError, setDrawError] = useState(false);

  useEffect(() => {
    const clean = smiles.trim();
    if (!clean || !canvasRef.current) return;
    setDrawError(false);

    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);

    const isDark =
      theme === "dark" ||
      (theme === "system" &&
        typeof window !== "undefined" &&
        window.matchMedia("(prefers-color-scheme: dark)").matches);

    try {
      const drawer = new SmilesDrawer.Drawer({
        width: canvas.width,
        height: canvas.height,
        themes: {
          custom: isDark
            ? {
              C: "#E6F2F0",
              N: "#60A5FA",
              O: "#F87171",
              S: "#FBBF24",
              P: "#A78BFA",
              F: "#6EE7B7",
              CL: "#6EE7B7",
              BR: "#FB923C",
              I: "#C4B5FD",
              H: "#8FA9A7",
              BACKGROUND: "#172928",
            }
            : {
              C: "#0E2A2B",
              N: "#2563EB",
              O: "#DC2626",
              S: "#D97706",
              P: "#7C3AED",
              F: "#059669",
              CL: "#059669",
              BR: "#EA580C",
              I: "#7C3AED",
              H: "#5B7475",
              BACKGROUND: "#EEF5F4",
            },
        },
      });
      SmilesDrawer.parse(
        clean,
        (tree) => {
          drawer.draw(tree, canvas, "custom", false);
        },
        () => {
          setDrawError(true);
        }
      );
    } catch {
      setDrawError(true);
    }
  }, [smiles, theme]);

  if (!smiles.trim()) {
    return (
      <div className="preview-box">
        <span className="preview-placeholder">2D compound structure preview appears here</span>
      </div>
    );
  }

  if (drawError) {
    return (
      <div className="preview-box">
        <span className="preview-placeholder">Can&apos;t draw this SMILES</span>
      </div>
    );
  }

  return (
    <div className="preview-box">
      <canvas ref={canvasRef} width={280} height={168} aria-label="2D chemical structure preview" />
    </div>
  );
}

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

  // Request state
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [result, setResult] = useState(null);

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
    setErrorMsg("");
    setResult(null);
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
    setErrorMsg("");
    setResult(null);
  }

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
    setErrorMsg("");
    setResult(null);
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

    setLoading(true);
    try {
      const res = await fetchWithTimeout(
        `${API_URL}/predict`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset,
            version,
            smiles: cleanSmiles,
            sequence: cleanSeq,
          }),
        },
        FETCH_TIMEOUT_MS
      );

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setErrorMsg(data.detail || `Prediction request failed (HTTP ${res.status}).`);
        return;
      }

      setServerReady(true);
      setResult(data);
    } catch (err) {
      if (err?.name === "AbortError") {
        setErrorMsg("Request timed out after 90 seconds. Please try again.");
      } else {
        setErrorMsg("Could not reach the prediction server. Please try again in a moment.");
      }
    } finally {
      setLoading(false);
    }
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
      <header className="site-header">
        <div className="container header-inner">
          <div className="brand">
            <svg
              className="brand-mark"
              viewBox="0 0 32 32"
              fill="none"
              aria-hidden="true"
            >
              <polygon
                points="16,3 27,9.5 27,22.5 16,29 5,22.5 5,9.5"
                stroke="currentColor"
                strokeWidth="2.5"
                strokeLinejoin="round"
              />
              <circle cx="16" cy="16" r="4.5" fill="currentColor" />
              <line x1="16" y1="3" x2="16" y2="11.5" stroke="currentColor" strokeWidth="2" />
            </svg>
            <div>
              <h1 className="brand-name">{APP_NAME}</h1>
              <p className="brand-tagline">{TAGLINE}</p>
            </div>
          </div>

          <div className="header-controls">
            {!serverReady && (
              <div className="wake-pill" role="status" aria-live="polite">
                <span className="wake-dot" aria-hidden="true" />
                <span>Starting server (up to 1 min)</span>
              </div>
            )}

            <div className="theme-toggle" role="group" aria-label="Color theme">
              {[
                { id: "light", label: "Light" },
                { id: "system", label: "System" },
                { id: "dark", label: "Dark" },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`theme-btn${theme === opt.id ? " active" : ""}`}
                  aria-pressed={theme === opt.id}
                  onClick={() => setTheme(opt.id)}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <nav className="tab-nav" role="tablist" aria-label="Main navigation">
              {[
                { id: "predict", label: "Predict" },
                { id: "results", label: "Results" },
                { id: "about", label: "About" },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  className="tab-btn"
                  aria-selected={activeTab === tab.id}
                  onClick={() => setActiveTab(tab.id)}
                >
                  {tab.label}
                </button>
              ))}
            </nav>
          </div>
        </div>
      </header>

      <main className="container main-content">
        {activeTab === "predict" && (
          <div className="tab-panel">
            <section className="hero" aria-label="Overview">
              <h2 className="hero-headline">
                Predict how tightly a compound binds a protein
              </h2>
              <p className="hero-subline">
                Score small-molecule and amino-acid pairs across benchmark kinase affinity scales.
              </p>
              <div className="hero-chips">
                <span className="hero-chip">Davis · KIBA · Metz</span>
                <span className="hero-chip">Novel-pair evaluation</span>
                <span className="hero-chip">Research prototype</span>
              </div>
            </section>

            <div className="predict-grid">
              <section className="card" aria-labelledby="predict-heading">
                <h2 id="predict-heading" className="card-title">
                  Input Pair
                </h2>

                <form onSubmit={handlePredict} noValidate>
                  <div className="field">
                    <div className="field-header">
                      <span className="field-label">Dataset</span>
                    </div>
                    <div className="segmented" role="group" aria-label="Dataset selection">
                      {datasetKeys.map((dsKey) => {
                        const label = DATASETS[dsKey]?.label || dsKey;
                        return (
                          <button
                            key={dsKey}
                            type="button"
                            className="seg-btn"
                            aria-pressed={dataset === dsKey}
                            onClick={() => handleSelectDataset(dsKey)}
                          >
                            {label}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {availableVersions.length > 1 && (
                    <div className="field">
                      <div className="field-header">
                        <label htmlFor="version-select" className="field-label">
                          Model version
                        </label>
                      </div>
                      <select
                        id="version-select"
                        className="select-control"
                        value={version}
                        onChange={(e) => setVersion(e.target.value)}
                      >
                        {availableVersions.map((v) => (
                          <option key={v} value={v}>
                            {v}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}

                  <div className="field">
                    <div className="field-header">
                      <span className="field-label">Try an example (Davis)</span>
                    </div>
                    <div className="example-grid">
                      {EXAMPLES.map((ex) => (
                        <button
                          key={ex.id}
                          type="button"
                          className={`example-card${activeExampleId === ex.id ? " active" : ""}`}
                          onClick={() => handleExampleClick(ex)}
                        >
                          <span className="ex-protein">{ex.protein_name}</span>
                          <span className="ex-meta-row">
                            <span>{ex.label_tag.replace(/\s*\([^)]*\)/, "")}</span>
                            <span className="ex-measured">{ex.measured.toFixed(2)}</span>
                          </span>
                        </button>
                      ))}
                    </div>
                    {showSwitchedExampleNote && (
                      <p className="example-note">Example measured on Davis</p>
                    )}
                  </div>

                  <div className="field">
                    <div className="field-header">
                      <label htmlFor="smiles-input" className="field-label">
                        Compound SMILES
                      </label>
                      <span className="char-count">{smiles.trim().length} chars</span>
                    </div>
                    <textarea
                      id="smiles-input"
                      className="input-control"
                      rows={2}
                      placeholder="e.g. CC1=CC2=C(C=C1)N=C(N2)NC(=O)C3=CC=C(C=C3)CN4CCN(CC4)C"
                      value={smiles}
                      onChange={handleSmilesChange}
                    />
                  </div>

                  <div className="field">
                    <div className="field-header">
                      <label htmlFor="sequence-input" className="field-label">
                        Protein Sequence (FASTA or raw amino acids)
                      </label>
                      <span className="char-count">
                        {cleanSequenceInput(sequence).length} aa
                      </span>
                    </div>
                    <textarea
                      id="sequence-input"
                      className="input-control"
                      rows={5}
                      placeholder="Paste raw amino-acid sequence or FASTA (>header optional)"
                      value={sequence}
                      onChange={handleSequenceChange}
                    />
                  </div>

                  <div className="actions-row">
                    <button
                      type="submit"
                      className="btn-primary"
                      disabled={loading}
                    >
                      {loading && <span className="spinner" aria-hidden="true" />}
                      {loading
                        ? "Predicting..."
                        : !serverReady
                          ? "Server is starting"
                          : "Predict affinity"}
                    </button>

                    {(smiles || sequence || result) && (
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

              <section
                className="card result-sticky"
                aria-labelledby="result-heading"
                aria-live="polite"
              >
                <h2 id="result-heading" className="card-title">
                  Prediction
                </h2>

                {loading ? (
                  <div>
                    <div className="skeleton skeleton-lg" />
                    <div className="skeleton skeleton-sm" />
                    <div className="skeleton skeleton-sm" />
                  </div>
                ) : result ? (
                  <div>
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
            </div>
          </div>
        )}

        {activeTab === "results" && (
          <section className="card tab-panel" aria-labelledby="results-heading">
            <h2 id="results-heading" className="card-title">
              Benchmark Results (Novel Pair, Fold 0)
            </h2>
            <p className="section-lead">
              Comparison of our reproduced single-fold checkpoints against the original paper&apos;s reported metrics (lower MSE is better; higher CI is better).
            </p>

            <div className="charts-grid">
              {BENCHMARK_ROWS.map((row) => (
                <DatasetChartCard key={row.dataset} row={row} />
              ))}
            </div>

            <h3 className="table-heading">Full Benchmark Table</h3>
            <div className="table-wrap">
              <table className="results-table">
                <thead>
                  <tr>
                    <th scope="col">Dataset</th>
                    <th scope="col">Ours MSE</th>
                    <th scope="col">Ours CI</th>
                    <th scope="col">Paper MSE</th>
                    <th scope="col">Paper CI</th>
                  </tr>
                </thead>
                <tbody>
                  {BENCHMARK_ROWS.map((row) => (
                    <tr key={row.dataset}>
                      <td>{row.dataset}</td>
                      <td>{row.oursMse.toFixed(3)}</td>
                      <td className={row.oursCi < 0.5 ? "ci-flagged" : undefined}>
                        {row.oursCi.toFixed(3)}
                        {row.oursCi < 0.5 ? " (below 0.5)" : ""}
                      </td>
                      <td>{row.paperMse.toFixed(3)}</td>
                      <td>{row.paperCi.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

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
          </section>
        )}

        {activeTab === "about" && (
          <section className="tab-panel" aria-labelledby="about-heading">
            <div className="about-grid">
              <article className="about-card">
                <h2 id="about-heading" className="card-title">
                  About {APP_NAME}
                </h2>
                <p>
                  {APP_NAME} takes a compound SMILES string and a protein amino-acid sequence and predicts their binding affinity. It supports the Davis, KIBA, and Metz kinase benchmarks, returning predictions on each dataset&apos;s native affinity scale.
                </p>
              </article>

              <article className="about-card">
                <h3>Team</h3>
                <p>Team G1497, KMCE.</p>
              </article>

              <article className="about-card about-card-full">
                <h3>How it works</h3>
                <p>
                  Compounds are encoded using both Extended-Connectivity Fingerprints (ECFP) and a Directed Message Passing Neural Network (D-MPNN) over the molecular graph. Protein sequences are encoded with a 1D Convolutional Neural Network (1D-CNN), and drug-target interactions are modeled via nested cross-attention before predicting the scalar affinity.
                </p>
                <ArchitectureDiagram />
              </article>

              <article className="about-card about-card-attribution">
                <h3>Model attribution</h3>
                <p>
                  This application serves reproduced checkpoints of the Perceiver CPI model, originally proposed by Ngoc-Quang Nguyen, Gwanghoon Jang, Hajung Kim, and Jaewoo Kang (Bioinformatics, 2022).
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
              </article>

              <article className="about-card">
                <h3>Roadmap</h3>
                <ol className="roadmap-timeline">
                  <li className="roadmap-item">
                    <span className="roadmap-pill">Planned</span>
                    <span className="roadmap-title">ESM-2 protein encoder</span>
                    <p className="roadmap-desc">NOT implemented in this app.</p>
                  </li>
                  <li className="roadmap-item">
                    <span className="roadmap-pill">Planned</span>
                    <span className="roadmap-title">Pretrained compound encoder</span>
                    <p className="roadmap-desc">NOT implemented in this app.</p>
                  </li>
                </ol>
              </article>
            </div>
          </section>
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
