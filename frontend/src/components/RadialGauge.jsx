export function RadialGauge({ value, min, max, measuredValue }) {
  const cx = 110;
  const cy = 100;
  const r = 78;
  const startDeg = -175;
  const endDeg = -5;
  const span = endDeg - startDeg;

  function polar(deg, radius) {
    const rad = (deg * Math.PI) / 180;
    return { x: cx + radius * Math.cos(rad), y: cy + radius * Math.sin(rad) };
  }

  function arcPath(a0, a1) {
    const p0 = polar(a0, r);
    const p1 = polar(a1, r);
    const large = a1 - a0 > 180 ? 1 : 0;
    return `M ${p0.x} ${p0.y} A ${r} ${r} 0 ${large} 1 ${p1.x} ${p1.y}`;
  }

  function valToDeg(v) {
    const clamped = Math.max(0, Math.min(1, (v - min) / (max - min)));
    return startDeg + clamped * span;
  }

  const predDeg = valToDeg(value);
  const predPt = polar(predDeg, r);
  const measPt = measuredValue !== null ? polar(valToDeg(measuredValue), r) : null;

  return (
    <svg viewBox="0 0 220 118" className="gauge-svg" aria-hidden="true">
      <defs>
        <linearGradient id="bsGaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="var(--primary)" />
          <stop offset="100%" stopColor="var(--accent)" />
        </linearGradient>
      </defs>
      <path
        d={arcPath(startDeg, endDeg)}
        fill="none"
        stroke="var(--surface-2)"
        strokeWidth="12"
        strokeLinecap="round"
      />
      <path
        d={arcPath(startDeg, predDeg)}
        fill="none"
        stroke="url(#bsGaugeGrad)"
        strokeWidth="12"
        strokeLinecap="round"
      />
      <text x={polar(startDeg, r + 16).x} y={polar(startDeg, r + 16).y} fontSize="10" fill="var(--muted)" textAnchor="middle">
        {min.toFixed(1)}
      </text>
      <text x={polar(endDeg, r + 16).x} y={polar(endDeg, r + 16).y} fontSize="10" fill="var(--muted)" textAnchor="middle">
        {max.toFixed(1)}
      </text>
      {measPt && (
        <circle cx={measPt.x} cy={measPt.y} r="5" fill="var(--accent)" stroke="var(--surface)" strokeWidth="2" />
      )}
      <circle cx={predPt.x} cy={predPt.y} r="7" fill="var(--primary)" stroke="var(--surface)" strokeWidth="2.5" />
    </svg>
  );
}
