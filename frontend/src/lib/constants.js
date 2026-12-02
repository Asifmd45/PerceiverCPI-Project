export const BENCHMARK_ROWS = [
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

export const NOISE_THRESHOLD = 0.06;
export const VALID_AA_RE = /^[ACDEFGHIKLMNPQRSTVWYX]+$/;
export const FETCH_TIMEOUT_MS = 90_000;

export function cleanSequenceInput(raw) {
  const lines = raw.trim().split(/\r?\n/);
  const body =
    lines.length > 0 && lines[0].trim().startsWith(">")
      ? lines.slice(1).join("")
      : lines.join("");
  return body.replace(/\s+/g, "").toUpperCase();
}

export function getRelativeLabel(value, min, max) {
  if (max <= min) return "Moderate";
  const pct = (value - min) / (max - min);
  if (pct < 1 / 3) return "Lower";
  if (pct < 2 / 3) return "Moderate";
  return "Higher";
}

export function getAffinityInterpretation(dataset, value) {
  const x = Number(value);
  if (!Number.isFinite(x)) {
    return { tier: "Unknown", level: "neutral", summary: "" };
  }

  if (dataset === "kiba") {
    if (x < 10.5) {
      return {
        tier: "Weak / Negligible binding",
        level: "low",
        summary: `A KIBA score of ${x.toFixed(2)} is at the low end of the scale (9.1–15.3), meaning this pair is unlikely to bind meaningfully.`,
      };
    }
    if (x < 12.1) {
      return {
        tier: "Moderate binding",
        level: "moderate",
        summary: `A KIBA score of ${x.toFixed(2)} sits in the middle range (10.5–12.1), indicating moderate binding activity.`,
      };
    }
    if (x < 13.5) {
      return {
        tier: "Strong binding",
        level: "high",
        summary: `A KIBA score of ${x.toFixed(2)} is above the 12.1 activity threshold (12.1–13.5), indicating strong binding affinity.`,
      };
    }
    return {
      tier: "Very strong binding",
      level: "high",
      summary: `A KIBA score of ${x.toFixed(2)} is near the top of the KIBA scale (≥ 13.5), indicating very tight binding.`,
    };
  }

  if (dataset === "metz") {
    if (x < 5.5) {
      return {
        tier: "Non-binder / Negligible",
        level: "low",
        summary: `A pKi of ${x.toFixed(2)} (< 5.5, Ki > ~3 µM) indicates little to no meaningful inhibition.`,
      };
    }
    if (x < 6.5) {
      return {
        tier: "Weak binding",
        level: "moderate",
        summary: `A pKi of ${x.toFixed(2)} (5.5–6.5, Ki ~0.3–3 µM) suggests a weak interaction with low inhibition.`,
      };
    }
    if (x < 8.0) {
      return {
        tier: "Moderate binding",
        level: "moderate",
        summary: `A pKi of ${x.toFixed(2)} (6.5–8.0, Ki ~10–300 nM) suggests moderate binding and inhibition.`,
      };
    }
    return {
      tier: "Strong binding",
      level: "high",
      summary: `A pKi of ${x.toFixed(2)} (≥ 8.0, Ki ≤ 10 nM) indicates tight, potent inhibition.`,
    };
  }

  // Default: Davis (pKd, 5.0 - 9.7)
  if (x < 5.5) {
    return {
      tier: "Non-binder / Negligible",
      level: "low",
      summary: `A pKd of ${x.toFixed(2)} (< 5.5, Kd > ~3 µM) means this compound and protein are unlikely to bind meaningfully.`,
    };
  }
  if (x < 6.5) {
    return {
      tier: "Weak binding",
      level: "moderate",
      summary: `A pKd of ${x.toFixed(2)} (5.5–6.5, Kd ~0.3–3 µM) suggests a weak binding interaction.`,
    };
  }
  if (x < 8.0) {
    return {
      tier: "Moderate binding",
      level: "moderate",
      summary: `A pKd of ${x.toFixed(2)} (6.5–8.0, Kd ~10–300 nM) suggests a moderate binding affinity.`,
    };
  }
  return {
    tier: "Strong binding",
    level: "high",
    summary: `A pKd of ${x.toFixed(2)} (≥ 8.0, Kd ≤ 10 nM) indicates tight, high-affinity binding.`,
  };
}

export const SMILES_THEME_DARK = {
  C: "#C8DAD8",
  N: "#7BB4F8",
  O: "#F38B8B",
  S: "#EDC05C",
  P: "#A9ADF5",
  F: "#52D18A",
  CL: "#52D18A",
  BR: "#F09B59",
  I: "#C4B5FD",
  H: "#8EA7A5",
  BACKGROUND: "#213334",
};

export const SMILES_THEME_LIGHT = {
  C: "#1C3638",
  N: "#1E40AF",
  O: "#991B1B",
  S: "#854D0E",
  P: "#4F46E5",
  F: "#137336",
  CL: "#137336",
  BR: "#9A3412",
  I: "#4338CA",
  H: "#4E686A",
  BACKGROUND: "#E2EAE8",
};

export const AA_HYDROPHOBIC = new Set(["A", "V", "I", "L", "M", "F", "Y", "W"]);
export const AA_POLAR = new Set(["S", "T", "N", "Q", "H"]);
export const AA_POSITIVE = new Set(["K", "R"]);
export const AA_NEGATIVE = new Set(["D", "E"]);
export const AA_SPECIAL = new Set(["G", "P", "C"]);

export function getAaClass(ch) {
  const u = ch.toUpperCase();
  if (AA_HYDROPHOBIC.has(u)) return "aa-hydrophobic";
  if (AA_POLAR.has(u)) return "aa-polar";
  if (AA_POSITIVE.has(u)) return "aa-positive";
  if (AA_NEGATIVE.has(u)) return "aa-negative";
  if (AA_SPECIAL.has(u)) return "aa-special";
  if (u === "X") return "aa-unknown";
  return "aa-invalid";
}
