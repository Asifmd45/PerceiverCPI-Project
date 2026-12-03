export function ArchitectureDiagram({ variant = "baseline" }) {
  const isEsm2 = variant === "esm2";
  const markerId = isEsm2 ? "archArrowEsm2" : "archArrowBase";
  const proteinTitle = isEsm2 ? "ESM-2 (35M)" : "1D-CNN Encoder";
  const proteinSub = isEsm2 ? "Mean-pooled + Adapter" : "Sequence features";

  return (
    <div className="arch-wrap arch-wrap-lg">
      <svg
        viewBox="0 0 820 260"
        className="arch-svg arch-svg-lg"
        role="img"
        aria-label={
          isEsm2
            ? "ESM-2 extension architecture: Compound pathway (SMILES to ECFP and D-MPNN, then compound cross-attention and self-attention) and Protein pathway (ESM-2 35M mean-pooled with adapter) merge into compound-protein cross-attention, MLP head, and binding affinity output"
            : "Perceiver CPI architecture: Compound pathway (SMILES to ECFP and D-MPNN, then compound cross-attention and self-attention) and Protein pathway (1D-CNN encoder) merge into compound-protein cross-attention, MLP head, and binding affinity output"
        }
      >
        <defs>
          <marker id={markerId} markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
            <polygon points="0 0, 7 3.5, 0 7" fill="var(--muted)" />
          </marker>
        </defs>

        {/* Compound Pathway Band */}
        <rect
          x="8"
          y="10"
          width="486"
          height="136"
          rx="12"
          fill="var(--surface-2)"
          stroke="var(--border)"
          strokeWidth="1"
        />
        <text x="20" y="27" fontSize="10" fontWeight="700" letterSpacing="0.06em" fill="var(--primary)">
          COMPOUND PATHWAY
        </text>

        <g className="arch-node">
          <rect x="20" y="54" width="90" height="54" rx="9" fill="var(--tint)" stroke="var(--primary)" strokeWidth="1.5" />
          <text x="65" y="77" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--text)">Compound</text>
          <text x="65" y="93" textAnchor="middle" fontSize="9.5" fill="var(--muted)">SMILES</text>
        </g>

        <line className="arch-flow" x1="110" y1="68" x2="142" y2="54" stroke="var(--muted)" strokeWidth="1.4" markerEnd={`url(#${markerId})`} />
        <line className="arch-flow" x1="110" y1="94" x2="142" y2="108" stroke="var(--muted)" strokeWidth="1.4" markerEnd={`url(#${markerId})`} />

        <g className="arch-node">
          <rect x="146" y="34" width="142" height="40" rx="8" fill="var(--surface)" stroke="var(--border)" strokeWidth="1.3" />
          <text x="217" y="52" textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--text)">ECFP Fingerprint</text>
          <text x="217" y="66" textAnchor="middle" fontSize="9.5" fill="var(--muted)">2048-bit vector</text>
        </g>

        <g className="arch-node">
          <rect x="146" y="88" width="142" height="44" rx="8" fill="var(--surface)" stroke="var(--border)" strokeWidth="1.3" />
          <text x="217" y="107" textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--text)">D-MPNN</text>
          <text x="217" y="121" textAnchor="middle" fontSize="9.5" fill="var(--muted)">Molecular graph</text>
        </g>

        <line className="arch-flow" x1="288" y1="54" x2="322" y2="70" stroke="var(--muted)" strokeWidth="1.4" markerEnd={`url(#${markerId})`} />
        <line className="arch-flow" x1="288" y1="110" x2="322" y2="92" stroke="var(--muted)" strokeWidth="1.4" markerEnd={`url(#${markerId})`} />

        <g className="arch-node">
          <rect x="326" y="42" width="154" height="78" rx="9" fill="var(--surface)" stroke="var(--primary)" strokeWidth="1.4" />
          <text x="403" y="66" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--text)">Compound</text>
          <text x="403" y="81" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--text)">Cross-Attention</text>
          <text x="403" y="100" textAnchor="middle" fontSize="9.5" fill="var(--muted)">+ Self-Attention</text>
        </g>

        {/* Protein Pathway Band */}
        <rect
          x="8"
          y="160"
          width="486"
          height="90"
          rx="12"
          fill="var(--surface-2)"
          stroke="var(--border)"
          strokeWidth="1"
        />
        <text x="20" y="177" fontSize="10" fontWeight="700" letterSpacing="0.06em" fill="var(--muted)">
          PROTEIN PATHWAY
        </text>

        <g className="arch-node">
          <rect x="20" y="188" width="136" height="48" rx="9" fill="var(--surface)" stroke="var(--border)" strokeWidth="1.4" />
          <text x="88" y="210" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--text)">Protein</text>
          <text x="88" y="225" textAnchor="middle" fontSize="9.5" fill="var(--muted)">Amino-acid seq (≤500)</text>
        </g>

        <line className="arch-flow" x1="156" y1="212" x2="210" y2="212" stroke="var(--muted)" strokeWidth="1.4" markerEnd={`url(#${markerId})`} />

        <g className="arch-node">
          <rect
            x="214"
            y="186"
            width="266"
            height="52"
            rx="9"
            fill={isEsm2 ? "var(--accent-bg)" : "var(--surface)"}
            stroke={isEsm2 ? "var(--accent)" : "var(--border)"}
            strokeWidth="1.4"
          />
          <text x="347" y="209" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--text)">
            {proteinTitle}
          </text>
          <text x="347" y="225" textAnchor="middle" fontSize="9.5" fill="var(--muted)">
            {proteinSub}
          </text>
        </g>

        {/* Interaction Pathway */}
        <line className="arch-flow" x1="480" y1="81" x2="530" y2="118" stroke="var(--muted)" strokeWidth="1.5" markerEnd={`url(#${markerId})`} />
        <line className="arch-flow" x1="480" y1="212" x2="530" y2="152" stroke="var(--muted)" strokeWidth="1.5" markerEnd={`url(#${markerId})`} />

        <g className="arch-node">
          <rect x="534" y="96" width="144" height="72" rx="11" fill="var(--primary)" />
          <text x="606" y="121" textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--on-primary)">
            Compound–Protein
          </text>
          <text x="606" y="137" textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--on-primary)">
            Cross-Attention
          </text>
          <text x="606" y="154" textAnchor="middle" fontSize="9.5" fill="var(--on-primary)" opacity="0.88">
            MLP Prediction Head
          </text>
        </g>

        <line className="arch-flow" x1="678" y1="132" x2="704" y2="132" stroke="var(--muted)" strokeWidth="1.5" markerEnd={`url(#${markerId})`} />

        <g className="arch-node">
          <rect x="708" y="102" width="104" height="60" rx="11" fill="var(--accent)" />
          <text x="760" y="128" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--on-accent)">
            Binding
          </text>
          <text x="760" y="144" textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--on-accent)">
            Affinity
          </text>
        </g>
      </svg>
    </div>
  );
}
