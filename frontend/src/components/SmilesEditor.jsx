import { useEffect, useMemo, useRef, useState } from "react";
import SmilesDrawer from "smiles-drawer";
import { SMILES_THEME_DARK, SMILES_THEME_LIGHT } from "../lib/constants";
import { lookupCompoundSmiles } from "../lib/lookup";

function getAtomColor(sym, palette) {
  const up = sym.toUpperCase();
  if (up === "CL") return palette.CL;
  if (up === "BR") return palette.BR;
  return palette[up] || null;
}

function tokenizeSmiles(text, palette) {
  const tokens = [];
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    const two = text.slice(i, i + 2);
    if (two === "Cl" || two === "Br") {
      tokens.push({ text: two, color: getAtomColor(two, palette), cls: "tok-atom" });
      i += 2;
      continue;
    }
    if ("CNOSPFIcnosp".includes(ch)) {
      tokens.push({ text: ch, color: getAtomColor(ch, palette), cls: "tok-atom" });
      i += 1;
      continue;
    }
    if ("[]+@".includes(ch)) {
      tokens.push({ text: ch, color: null, cls: "tok-bracket" });
      i += 1;
      continue;
    }
    if ("=#()/\\%0123456789.-:".includes(ch)) {
      tokens.push({ text: ch, color: null, cls: "tok-bond" });
      i += 1;
      continue;
    }
    tokens.push({ text: ch, color: null, cls: "tok-plain" });
    i += 1;
  }
  return tokens;
}

export function SmilesEditor({ value, onChange, onClear, theme, flash }) {
  const preRef = useRef(null);
  const textareaRef = useRef(null);
  const lookupAbortRef = useRef(null);
  const [parseState, setParseState] = useState("empty"); // empty | checking | valid | invalid
  const [searchQuery, setSearchQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [lookupFeedback, setLookupFeedback] = useState(null); // { type: 'ok' | 'error', text }

  useEffect(() => {
    return () => {
      lookupAbortRef.current?.abort();
    };
  }, []);

  const isDark =
    theme === "dark" ||
    (theme === "system" &&
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);

  const palette = isDark ? SMILES_THEME_DARK : SMILES_THEME_LIGHT;

  useEffect(() => {
    const clean = value.replace(/\s+/g, "").trim();
    if (!clean) {
      setParseState("empty");
      return;
    }
    setParseState("checking");
    const timer = setTimeout(() => {
      try {
        SmilesDrawer.parse(
          clean,
          () => setParseState("valid"),
          () => setParseState("invalid")
        );
      } catch {
        setParseState("invalid");
      }
    }, 300);
    return () => clearTimeout(timer);
  }, [value]);

  const highlighted = useMemo(() => tokenizeSmiles(value, palette), [value, palette]);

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
      setLookupFeedback({ type: "error", text: "Enter a compound name or PubChem CID." });
      return;
    }
    lookupAbortRef.current?.abort();
    const controller = new AbortController();
    lookupAbortRef.current = controller;

    setSearching(true);
    setLookupFeedback(null);
    try {
      const res = await lookupCompoundSmiles(q, controller.signal);
      if (controller.signal.aborted) return;
      onChange({ target: { value: res.smiles } });
      setLookupFeedback({
        type: "ok",
        text: res.cid ? `Filled from PubChem (CID ${res.cid})` : "Filled from PubChem",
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
          <label htmlFor="smiles-input" className="mono-label">
            Compound · SMILES
          </label>
          <span className="char-count">{value.trim().length} chars</span>
        </div>
        <div className="editor-actions">
          <button
            type="button"
            className="btn-ghost editor-action-btn"
            onClick={handlePaste}
            title="Paste SMILES from clipboard"
            aria-label="Paste SMILES from clipboard"
          >
            Paste
          </button>
          {value && (
            <button
              type="button"
              className="btn-ghost editor-action-btn"
              onClick={handleClearAll}
              title="Clear SMILES"
              aria-label="Clear SMILES"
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
          placeholder="Search compound name or CID (e.g. Imatinib) — or paste SMILES below"
          aria-label="Search compound by name or PubChem CID"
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

      <div className="overlay-wrap overlay-smiles">
        <pre ref={preRef} className="overlay-pre" aria-hidden="true">
          {highlighted.map((tok, idx) => (
            <span
              key={idx}
              className={tok.cls}
              style={tok.color ? { color: tok.color } : undefined}
            >
              {tok.text}
            </span>
          ))}
          {value.endsWith("\n") ? " " : ""}
        </pre>
        <textarea
          ref={textareaRef}
          id="smiles-input"
          className="overlay-textarea"
          rows={2}
          spellCheck={false}
          autoCapitalize="off"
          autoCorrect="off"
          placeholder="e.g. CC1=CC2=C(C=C1)N=C(N2)NC(=O)C3=CC=C(C=C3)CN4CCN(CC4)C"
          value={value}
          onChange={(e) => {
            setLookupFeedback(null);
            onChange(e);
          }}
          onScroll={handleScroll}
        />
      </div>

      <div className="editor-footer">
        <span className={`status-chip status-${parseState}`}>
          {parseState === "empty" && "Empty"}
          {parseState === "checking" && "Checking…"}
          {parseState === "valid" && "✓ Parses"}
          {parseState === "invalid" && "✕ Can't parse"}
        </span>
      </div>
    </div>
  );
}
