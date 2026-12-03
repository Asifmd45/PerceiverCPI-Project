import { fetchWithTimeout } from "./api.js";

const LOOKUP_TIMEOUT_MS = 12_000;
const UNIPROT_ACC_RE =
  /^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$/i;

export async function lookupCompoundSmiles(rawQuery, externalSignal) {
  const q = rawQuery.trim();
  if (!q) {
    throw new Error("Enter a compound name or PubChem CID.");
  }

  const isCid = /^\d+$/.test(q);
  const path = isCid
    ? `cid/${q}`
    : `name/${encodeURIComponent(q)}`;
  const url = `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/${path}/property/CanonicalSMILES,IsomericSMILES,ConnectivitySMILES/JSON`;

  let res;
  try {
    res = await fetchWithTimeout(url, { method: "GET" }, LOOKUP_TIMEOUT_MS, externalSignal);
  } catch (err) {
    if (err?.name === "UserCancelledError") throw err;
    if (err?.name === "AbortError") {
      throw new Error("PubChem lookup timed out. Try again or paste SMILES directly.");
    }
    throw new Error("Could not reach PubChem. Check your connection or paste SMILES directly.");
  }

  if (res.status === 404) {
    throw new Error(`No compound found for "${q}". Try a generic name or PubChem CID.`);
  }
  if (!res.ok) {
    throw new Error(`PubChem returned status ${res.status}.`);
  }

  const data = await res.json();
  const props = data?.PropertyTable?.Properties?.[0];
  const smiles = (
    props?.CanonicalSMILES ||
    props?.IsomericSMILES ||
    props?.ConnectivitySMILES ||
    props?.SMILES ||
    ""
  ).trim();

  if (!smiles) {
    throw new Error(`No SMILES returned for "${q}".`);
  }

  return {
    smiles,
    cid: props?.CID ?? null,
    query: q,
  };
}

function extractEntryMeta(entry) {
  const accession = entry?.primaryAccession || "";
  const geneName = entry?.genes?.[0]?.geneName?.value || "";
  const allGenes = [];
  for (const g of entry?.genes || []) {
    if (g?.geneName?.value) allGenes.push(g.geneName.value.toUpperCase());
    for (const s of g?.synonyms || []) {
      if (s?.value) allGenes.push(s.value.toUpperCase());
    }
  }
  const proteinName =
    entry?.proteinDescription?.recommendedName?.fullName?.value ||
    entry?.proteinDescription?.submissionNames?.[0]?.fullName?.value ||
    entry?.uniProtkbId ||
    accession;
  const organism = entry?.organism?.scientificName || "";
  const taxonId = entry?.organism?.taxonId || null;
  const sequence = (entry?.sequence?.value || "").replace(/\s+/g, "").toUpperCase();
  const reviewed = String(entry?.entryType || "").toLowerCase().includes("reviewed") &&
    !String(entry?.entryType || "").toLowerCase().includes("unreviewed");

  return {
    accession,
    uniProtkbId: entry?.uniProtkbId || "",
    geneName,
    allGenes,
    proteinName,
    organism,
    taxonId,
    reviewed,
    sequence,
    length: sequence.length,
  };
}

function pickBestUniprotEntry(entries, rawQuery) {
  const qUp = rawQuery.trim().toUpperCase();
  let best = null;
  let bestScore = -1;

  entries.forEach((entry, idx) => {
    const meta = extractEntryMeta(entry);
    if (!meta.sequence) return;

    let score = Math.max(0, 10 - idx);
    if (meta.allGenes.includes(qUp)) score += 100;
    if (meta.uniProtkbId.toUpperCase().startsWith(`${qUp}_`)) score += 50;
    const pUp = meta.proteinName.toUpperCase();
    if (pUp === qUp) score += 40;
    else if (pUp.startsWith(qUp)) score += 20;
    if (meta.taxonId === 9606) score += 20;
    if (meta.reviewed) score += 10;

    if (score > bestScore) {
      bestScore = score;
      best = meta;
    }
  });

  return best;
}

async function fetchUniprotJson(url, externalSignal) {
  let res;
  try {
    res = await fetchWithTimeout(url, { method: "GET" }, LOOKUP_TIMEOUT_MS, externalSignal);
  } catch (err) {
    if (err?.name === "UserCancelledError") throw err;
    if (err?.name === "AbortError") {
      throw new Error("UniProt lookup timed out. Try again or paste sequence directly.");
    }
    throw new Error("Could not reach UniProt. Check your connection or paste sequence directly.");
  }
  return res;
}

export async function lookupProteinSequence(rawQuery, externalSignal) {
  const q = rawQuery.trim();
  if (!q) {
    throw new Error("Enter a protein/gene name or UniProt accession.");
  }

  // Direct lookup if query looks like a UniProt accession (e.g. P00533)
  if (UNIPROT_ACC_RE.test(q)) {
    const accUrl = `https://rest.uniprot.org/uniprotkb/${encodeURIComponent(q.toUpperCase())}.json`;
    const res = await fetchUniprotJson(accUrl, externalSignal);
    if (res.ok) {
      const entry = await res.json();
      const meta = extractEntryMeta(entry);
      if (meta.sequence) return meta;
    }
  }

  const fields = "accession,id,protein_name,gene_names,organism_name,organism_id,sequence,reviewed";
  const queries = [
    `(${q}) AND (organism_id:9606) AND (reviewed:true)`,
    `(${q}) AND (reviewed:true)`,
    `(${q})`,
  ];

  for (const queryStr of queries) {
    const url =
      `https://rest.uniprot.org/uniprotkb/search?query=${encodeURIComponent(queryStr)}` +
      `&fields=${encodeURIComponent(fields)}&format=json&size=8`;
    const res = await fetchUniprotJson(url, externalSignal);
    if (!res.ok) {
      if (res.status === 400 || res.status === 404) continue;
      throw new Error(`UniProt returned status ${res.status}.`);
    }
    const data = await res.json();
    const results = data?.results || [];
    const best = pickBestUniprotEntry(results, q);
    if (best) return best;
  }

  throw new Error(`No protein found for "${q}". Try a gene symbol (e.g. EGFR) or UniProt ID (e.g. P00533).`);
}
