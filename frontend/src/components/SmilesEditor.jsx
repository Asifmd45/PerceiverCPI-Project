import { useEffect, useMemo, useRef, useState } from "react";
import SmilesDrawer from "smiles-drawer";
import { SMILES_THEME_DARK, SMILES_THEME_LIGHT } from "../lib/constants";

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
  const [parseState, setParseState] = useState("empty"); // empty | checking | valid | invalid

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
        onChange({ target: { value: text } });
      }
    } catch {
      textareaRef.current?.focus();
    }
  }

  return (
    <div className={`field editor-panel${flash ? " editor-flash" : ""}`}>
      <div className="editor-header">
        <div className="editor-title-group">
          <label htmlFor="smiles-input" className="mono-label">
            SMILES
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
              onClick={onClear}
              title="Clear SMILES"
              aria-label="Clear SMILES"
            >
              Clear
            </button>
          )}
        </div>
      </div>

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
          onChange={onChange}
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
