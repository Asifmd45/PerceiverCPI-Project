export function getStoredTheme() {
  try {
    return localStorage.getItem("bindscope-theme") || "system";
  } catch {
    return "system";
  }
}

export function saveTheme(theme) {
  try {
    localStorage.setItem("bindscope-theme", theme);
  } catch {
    // Ignore storage failures
  }
}

export function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "system") {
    root.removeAttribute("data-theme");
  } else {
    root.setAttribute("data-theme", theme);
  }
}
