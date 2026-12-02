import { APP_NAME, TAGLINE } from "../config";
import { ThemeToggle } from "./ThemeToggle";

const TABS = [
  { id: "predict", label: "Predict" },
  { id: "results", label: "Results" },
  { id: "about", label: "About" },
];

export function Header({ serverReady, theme, onChangeTheme, activeTab, onChangeTab }) {
  const activeIdx = Math.max(0, TABS.findIndex((t) => t.id === activeTab));

  return (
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

          <ThemeToggle theme={theme} onChangeTheme={onChangeTheme} />

          <nav
            className="tab-nav"
            role="tablist"
            aria-label="Main navigation"
            style={{ "--tab-idx": activeIdx, "--tab-count": TABS.length }}
          >
            <span className="tab-indicator" aria-hidden="true" />
            {TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={activeTab === tab.id}
                onClick={() => onChangeTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </div>
    </header>
  );
}
