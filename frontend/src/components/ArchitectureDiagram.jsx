export function ArchitectureDiagram({ variant = "baseline" }) {
  const isEsm2 = variant === "esm2";
  const markerId = isEsm2 ? "archArrowEsm2" : "archArrowBase";
  const proteinEncoderTitle = isEsm2 ? "ESM-2 + Adapter" : "1D-CNN";
  const proteinEncoderSub = isEsm2 ? "Mean-pooled 480d" : "Sequence features";

  return (
    <div className="arch-wrap">
      <svg
        viewBox="0 0 640 190"
        className="arch-svg"
        role="img"
        aria-label={
          isEsm2
            ? "ESM-2 ablation architecture: compound feeds into ECFP and D-MPNN, protein feeds into frozen ESM-2 with mean pooling and adapter, both feed into nested cross-attention to produce predicted affinity"
            : "Model architecture: compound feeds into ECFP and D-MPNN, protein feeds into 1D-CNN, both feed into nested cross-attention to produce predicted affinity"
        }
      >
        <defs>
          <marker id={markerId} markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
            <polygon points="0 0, 7 3.5, 0 7" fill="var(--muted)" />
          </marker>
        </defs>

        <g className="arch-node">
          <rect x="12" y="24" width="110" height="44" rx="10" fill="var(--tint)" stroke="var(--primary)" strokeWidth="1.5" />
          <text x="67" y="44" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--text)">Compound</text>
          <text x="67" y="58" textAnchor="middle" fontSize="10" fill="var(--muted)">SMILES graph</text>
        </g>

        <line className="arch-flow" x1="122" y1="46" x2="162" y2="46" stroke="var(--muted)" strokeWidth="1.5" markerEnd={`url(#${markerId})`} />

        <g className="arch-node">
          <rect x="166" y="18" width="132" height="56" rx="10" fill="var(--surface-2)" stroke="var(--border)" strokeWidth="1.5" />
          <text x="232" y="42" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--text)">ECFP + D-MPNN</text>
          <text x="232" y="58" textAnchor="middle" fontSize="10" fill="var(--muted)">Fingerprint &amp; graph</text>
        </g>

        <g className="arch-node">
          <rect x="12" y="118" width="110" height="44" rx="10" fill="var(--tint)" stroke="var(--primary)" strokeWidth="1.5" />
          <text x="67" y="138" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--text)">Protein</text>
          <text x="67" y="152" textAnchor="middle" fontSize="10" fill="var(--muted)">Amino-acid seq</text>
        </g>

        <line className="arch-flow" x1="122" y1="140" x2="162" y2="140" stroke="var(--muted)" strokeWidth="1.5" markerEnd={`url(#${markerId})`} />

        <g className="arch-node">
          <rect x="166" y="112" width="132" height="56" rx="10" fill="var(--surface-2)" stroke="var(--border)" strokeWidth="1.5" />
          <text x="232" y="136" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--text)">{proteinEncoderTitle}</text>
          <text x="232" y="152" textAnchor="middle" fontSize="10" fill="var(--muted)">{proteinEncoderSub}</text>
        </g>

        <line className="arch-flow" x1="298" y1="46" x2="342" y2="82" stroke="var(--muted)" strokeWidth="1.5" markerEnd={`url(#${markerId})`} />
        <line className="arch-flow" x1="298" y1="140" x2="342" y2="104" stroke="var(--muted)" strokeWidth="1.5" markerEnd={`url(#${markerId})`} />

        <g className="arch-node">
          <rect x="346" y="64" width="136" height="58" rx="12" fill="var(--primary)" />
          <text x="414" y="89" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--on-primary)">Nested</text>
          <text x="414" y="105" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--on-primary)">Cross-Attention</text>
        </g>

        <line className="arch-flow" x1="482" y1="93" x2="516" y2="93" stroke="var(--muted)" strokeWidth="1.5" markerEnd={`url(#${markerId})`} />

        <g className="arch-node">
          <rect x="520" y="66" width="108" height="54" rx="12" fill="var(--accent)" />
          <text x="574" y="89" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--on-accent)">Predicted</text>
          <text x="574" y="105" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--on-accent)">Affinity</text>
        </g>
      </svg>
    </div>
  );
}
