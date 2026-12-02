import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const tokensPath = path.resolve(__dirname, "../src/tokens.css");
const css = fs.readFileSync(tokensPath, "utf8");

function extractBlock(selectorRegex) {
  const match = css.match(selectorRegex);
  if (!match) {
    throw new Error(`Could not find token block matching ${selectorRegex}`);
  }
  const vars = {};
  const re = /--([a-z0-9-]+)\s*:\s*([^;]+);/gi;
  let m;
  while ((m = re.exec(match[1])) !== null) {
    vars[m[1]] = m[2].trim();
  }
  return vars;
}

const light = extractBlock(/\[data-theme="light"\]\s*\{([\s\S]*?)\n\}/);
const dark = extractBlock(/\[data-theme="dark"\]\s*\{([\s\S]*?)\n\}/);

function parseColor(str) {
  const hex = str.match(/^#([0-9a-f]{6})$/i);
  if (hex) {
    const n = parseInt(hex[1], 16);
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255, a: 1 };
  }
  const rgba = str.match(/^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$/i);
  if (rgba) {
    return {
      r: Number(rgba[1]),
      g: Number(rgba[2]),
      b: Number(rgba[3]),
      a: rgba[4] !== undefined ? Number(rgba[4]) : 1,
    };
  }
  throw new Error(`Unsupported color format: ${str}`);
}

function compositeOver(fg, bg) {
  if (fg.a >= 1) return fg;
  return {
    r: fg.r * fg.a + bg.r * (1 - fg.a),
    g: fg.g * fg.a + bg.g * (1 - fg.a),
    b: fg.b * fg.a + bg.b * (1 - fg.a),
    a: 1,
  };
}

function relLuminance({ r, g, b }) {
  const toLin = (c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * toLin(r) + 0.7152 * toLin(g) + 0.0722 * toLin(b);
}

function contrastRatio(fgStr, bgStr, surfaceStr = null) {
  const base = surfaceStr ? parseColor(surfaceStr) : null;
  let bg = parseColor(bgStr);
  if (bg.a < 1 && base) bg = compositeOver(bg, base);
  let fg = parseColor(fgStr);
  if (fg.a < 1) fg = compositeOver(fg, bg);
  const l1 = relLuminance(fg);
  const l2 = relLuminance(bg);
  const hi = Math.max(l1, l2);
  const lo = Math.min(l1, l2);
  return (hi + 0.05) / (lo + 0.05);
}

function auditTheme(name, t) {
  const pairs = [
    { label: "text / bg", fg: t.text, bg: t.bg, kind: "body" },
    { label: "text / surface", fg: t.text, bg: t.surface, kind: "body" },
    { label: "text / surface-2", fg: t.text, bg: t["surface-2"], kind: "body" },
    { label: "muted / bg", fg: t.muted, bg: t.bg, kind: "text" },
    { label: "muted / surface", fg: t.muted, bg: t.surface, kind: "text" },
    { label: "muted / surface-2", fg: t.muted, bg: t["surface-2"], kind: "text" },
    { label: "primary / surface", fg: t.primary, bg: t.surface, kind: "text" },
    { label: "accent / surface", fg: t.accent, bg: t.surface, kind: "text" },
    { label: "on-primary / primary", fg: t["on-primary"], bg: t.primary, kind: "text" },
    { label: "success / success-bg", fg: t.success, bg: t["success-bg"], kind: "text", base: t.surface },
    { label: "warning / warning-bg", fg: t.warning, bg: t["warning-bg"], kind: "text", base: t.surface },
    { label: "error / error-bg", fg: t.error, bg: t["error-bg"], kind: "text", base: t.surface },
    { label: "border / surface", fg: t.border, bg: t.surface, kind: "border" },
  ];

  console.log(`\n=== ${name.toUpperCase()} THEME ===`);
  console.log("Pair".padEnd(24) + "Ratio".padEnd(10) + "Status");
  console.log("-".repeat(48));

  let failed = false;
  for (const p of pairs) {
    const ratio = contrastRatio(p.fg, p.bg, p.base || null);
    let ok = true;
    let note = "PASS";
    if (p.kind === "body") {
      if (ratio < 4.5) {
        ok = false;
        note = "FAIL (< 4.5:1)";
      } else if (ratio > 13.0) {
        ok = false;
        note = "FAIL (> 13:1 too harsh)";
      }
    } else if (p.kind === "text") {
      if (ratio < 4.5) {
        ok = false;
        note = "FAIL (< 4.5:1)";
      }
    } else if (p.kind === "border") {
      if (ratio < 1.2) {
        note = "WARN (low border)";
      }
    }
    if (!ok) failed = true;
    console.log(p.label.padEnd(24) + `${ratio.toFixed(2)}:1`.padEnd(10) + note);
  }

  console.log("\nRelative luminance (surface hierarchy):");
  for (const key of ["bg", "surface", "surface-2"]) {
    const lum = relLuminance(parseColor(t[key]));
    console.log(`  --${key.padEnd(10)} ${t[key]}  L=${lum.toFixed(4)}`);
  }

  return failed;
}

const lightFailed = auditTheme("light", light);
const darkFailed = auditTheme("dark", dark);

if (lightFailed || darkFailed) {
  console.error("\nContrast audit FAILED.");
  process.exit(1);
}
console.log("\nContrast audit PASSED.");
