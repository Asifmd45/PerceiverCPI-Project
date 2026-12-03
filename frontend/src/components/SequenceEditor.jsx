import { useEffect, useMemo, useRef, useState } from "react";
import { cleanSequenceInput, getAaClass } from "../lib/constants";
import { lookupProteinSequence } from "../lib/lookup";

function buildOverlaySegments(raw, colorEnabled) {
  if (!raw) return [];
  const lines = raw.split(/(\r?\n)/);
  const segments = [];
  let isFirstLine = true;

  for (let li = 0; li < lines.length; li += 1) {
    const part = lines[li];
    if (part === "\n" || part === "\r\n") {
      segments.push({ text: part, cls: "" });
      isFirstLine = false;
      continue;
    }
    if (isFirstLine && part.trimStart().startsWith(">")) {
      segments.push({ text: part, cls: "seq-fasta-header" });
      continue;
    }
    // Run-length group consecutive chars of the same class for fast rendering on 5000+ aa
    let runText = "";
    let runCls = null;
    for (let i = 0; i < part.length; i += 1) {
      const ch = part[i];
      let cls = "";
      if (!/\s/.test(ch)) {
        const aaCls = getAaClass(ch);
        if (aaCls === "aa-invalid") {
          cls = "aa-invalid";
        } else if (colorEnabled) {
          cls = aaCls;
        }
      }
      if (cls === runCls) {
        runText += ch;
      } else {
        if (runText) segments.push({ text: runText, cls: runCls || "" });
        runText = ch;
        runCls = cls;
      }
    }
    if (runText) segments.push({ text: runText, cls: runCls || "" });
  }
  return segments;
}

function buildNumberedRows(cleanSeq) {
  if (!cleanSeq) return [];
  const rows = [];
  for (let rowStart = 0; rowStart < cleanSeq.length; rowStart += 50) {
    const groups = [];
    for (let g = 0; g < 5; g += 1) {
      const gStart = rowStart + g * 10;
      if (gStart >= cleanSeq.length) break;
      groups.push(cleanSeq.slice(gStart, gStart + 10));
    }
    rows.push({ index: rowStart + 1, groups });
  }
  return rows;
}

export function SequenceEditor({ value, onChange, onClear, flash }) {
  const preRef = useRef(null);
  const textareaRef = useRef(null);
  const lookupAbortRef = useRef(null);
  const [colorsOn, setColorsOn] = useState(true);
  const [showBlocks, setShowBlocks] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [lookupFeedback, setLookupFeedback] = useState(null);

  useEffect(() => {
    return () => {
      lookupAbortRef.current?.abort();
    };
  }, []);

  const analysis = useMemo(() => {
    const lines = value.trim().split(/\r?\n/);
    const hasFasta = lines.length > 0 && lines[0].trim().startsWith(">");
    const fastaHeader = hasFasta ? lines[0].trim().slice(1).trim() : "";
    const clean = cleanSequenceInput(value);
    const invalidChars = clean
      ? [...new Set(clean.split("").filter((c) => !/[ACDEFGHIKLMNPQRSTVWYX]/.test(c)))]
      : [];
    const invalidCount = clean
      ? clean.split("").filter((c) => !/[ACDEFGHIKLMNPQRSTVWYX]/.test(c)).length
      : 0;
    return { hasFasta, fastaHeader, clean, invalidChars, invalidCount };
  }, [value]);

  const segments = useMemo(
    () => buildOverlaySegments(value, colorsOn),
    [value, colorsOn]
  );

  const blockRows = useMemo(
    () => (showBlocks ? buildNumberedRows(analysis.clean) : []),
    [showBlocks, analysis.clean]
  );

  function handleScroll() {
    if (!preRef.current || !textareaRef.current) return;
    preRef.current.scrollTop = textareaRef.current.scrollTop;
    preRef.current.scrollLeft = textareaRef.current.scrollLeft;
  }

  async function handlePaste() {
    try {
      const text = await navigator.clipboard.readText();
      if (text) {
        setLookupFeedback(null);
        onChange({ target: { value: text } });
      }
    } catch {
      textareaRef.current?.focus();
    }
  }

  async function handleLookup() {
    const q = searchQuery.trim();
    if (!q) {
      setLookupFeedback({ type: "error", text: "Enter a protein/gene name or UniProt ID." });
      return;
    }
    lookupAbortRef.current?.abort();
    const controller = new AbortController();
    lookupAbortRef.current = controller;

    setSearching(true);
    setLookupFeedback(null);
    try {
      const res = await lookupProteinSequence(q, controller.signal);
      if (controller.signal.aborted) return;
      onChange({ target: { value: res.sequence } });
      const label = res.geneName || res.proteinName;
      setLookupFeedback({
        type: "ok",
        text: `Picked ${label} (${res.accession} · ${res.length.toLocaleString()} aa)`,
      });
    } catch (err) {
      if (err?.name === "UserCancelledError" || controller.signal.aborted) return;
      setLookupFeedback({ type: "error", text: err?.message || "Lookup failed." });
    } finally {
      if (lookupAbortRef.current === controller) {
        setSearching(false);
      }
    }
  }

  function handleClearAll() {
    lookupAbortRef.current?.abort();
    setSearching(false);
    setLookupFeedback(null);
    onClear();
  }

  return (
    <div className={`field editor-panel${flash ? " editor-flash" : ""}`}>
      <div className="editor-header">
        <div className="editor-title-group">
          <label htmlFor="sequence-input" className="mono-label">
            Protein · Sequence
          </label>
          <span className="char-count">{analysis.clean.length} aa</span>
        </div>
        <div className="editor-actions">
          <button
            type="button"
            className={`btn-ghost editor-action-btn${colorsOn ? " toggle-on" : ""}`}
            aria-pressed={colorsOn}
            onClick={() => setColorsOn((v) => !v)}
            title="Toggle residue class colors"
          >
            Colors
          </button>
          <button
            type="button"
            className={`btn-ghost editor-action-btn${showBlocks ? " toggle-on" : ""}`}
            aria-pressed={showBlocks}
            onClick={() => setShowBlocks((v) => !v)}
            title="Toggle numbered 10-residue block view"
          >
            Blocks
          </button>
          <button
            type="button"
            className="btn-ghost editor-action-btn"
            onClick={handlePaste}
            title="Paste protein sequence from clipboard"
            aria-label="Paste protein sequence from clipboard"
          >
            Paste
          </button>
          {value && (
            <button
              type="button"
              className="btn-ghost editor-action-btn"
              onClick={handleClearAll}
              title="Clear protein sequence"
              aria-label="Clear protein sequence"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      <div className="editor-search-bar">
        <input
          type="text"
          className="editor-search-input"
          placeholder="Search protein / gene / UniProt ID (e.g. EGFR, P00533) — or paste sequence below"
          aria-label="Search protein by gene name or UniProt ID"
          value={searchQuery}
          onChange={(e) => {
            setSearchQuery(e.target.value);
            if (lookupFeedback?.type === "error") setLookupFeedback(null);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              handleLookup();
            }
          }}
        />
        <button
          type="button"
          className="editor-search-btn"
          onClick={handleLookup}
          disabled={searching || !searchQuery.trim()}
        >
          {searching ? "Searching…" : "Lookup"}
        </button>
      </div>
      {lookupFeedback && (
        <div className={`editor-lookup-msg is-${lookupFeedback.type}`} role="status">
          {lookupFeedback.text}
        </div>
      )}

      <div className="overlay-wrap overlay-sequence">
        <pre ref={preRef} className="overlay-pre" aria-hidden="true">
          {segments.map((seg, idx) =>
            seg.cls ? (
              <span key={idx} className={seg.cls}>
                {seg.text}
              </span>
            ) : (
              seg.text
            )
          )}
          {value.endsWith("\n") ? " " : ""}
        </pre>
        <textarea
          ref={textareaRef}
          id="sequence-input"
          className="overlay-textarea"
          rows={5}
          spellCheck={false}
          autoCapitalize="off"
          autoCorrect="off"
          placeholder="Paste raw amino-acid sequence or FASTA (>header optional)"
          value={value}
          onChange={(e) => {
            setLookupFeedback(null);
            onChange(e);
          }}
          onScroll={handleScroll}
        />
      </div>

      {showBlocks && analysis.clean && (
        <div className="seq-blocks-wrap" aria-label="Numbered 10-residue blocks">
          {blockRows.map((row) => (
            <div key={row.index} className="seq-block-row">
              <span className="seq-gutter">{row.index}</span>
              <span className="seq-groups">
                {row.groups.map((grp, gi) => (
                  <span key={gi} className="seq-group">
                    {grp}
                  </span>
                ))}
              </span>
            </div>
          ))}
        </div>
      )}

      <div className="editor-footer">
        {analysis.hasFasta && (
          <span className="status-chip status-info" title={analysis.fastaHeader}>
            FASTA{analysis.fastaHeader ? `: ${analysis.fastaHeader.slice(0, 28)}${analysis.fastaHeader.length > 28 ? "…" : ""}` : ""}
          </span>
        )}
        {analysis.invalidCount > 0 && (
          <span className="status-chip status-invalid">
            {analysis.invalidCount} invalid {analysis.invalidCount === 1 ? "character" : "characters"}
          </span>
        )}
        {analysis.clean.length > 500 && (
          <span className="status-chip status-warning">
            Truncated to 500 by the model
          </span>
        )}
        {colorsOn && (
          <span className="aa-legend" aria-label="Residue class color legend">
            <span className="aa-leg-item aa-hydrophobic">Hydrophobic</span>
            <span className="aa-leg-item aa-polar">Polar</span>
            <span className="aa-leg-item aa-positive">+Pos</span>
            <span className="aa-leg-item aa-negative">-Neg</span>
            <span className="aa-leg-item aa-special">G/P/C</span>
          </span>
        )}
      </div>
    </div>
  );
}
