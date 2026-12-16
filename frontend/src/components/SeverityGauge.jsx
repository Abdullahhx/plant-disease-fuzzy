import { SEVERITY_COLORS, SEVERITY_TEXT } from "../severity";

// Zone edges are where neighbouring output sets cross (Mild/Moderate at 3.5, Moderate/Severe at 6.5).
const ZONES = [
  { name: "Mild", from: 0, to: 3.5 },
  { name: "Moderate", from: 3.5, to: 6.5 },
  { name: "Severe", from: 6.5, to: 10 },
];

export default function SeverityGauge({ result }) {
  const label = result.severity_label;
  const score = result.severity_score;
  const color = SEVERITY_COLORS[label];
  const graded = label !== "Unsure" && label !== "None";

  return (
    <section className="card">
      <div className="label">Severity · fuzzy logic</div>
      <div className="severity-head">
        <span className="badge" style={{ background: color }}>{SEVERITY_TEXT[label]}</span>
        {graded && <span className="severity-score">{score.toFixed(1)}<span className="muted"> / 10</span></span>}
      </div>

      {graded ? (
        <div className="gauge">
          <div className="gauge-track">
            {ZONES.map((z) => (
              <div
                key={z.name}
                className={`gauge-zone ${z.name === label ? "active" : ""}`}
                style={{ left: `${z.from * 10}%`, width: `${(z.to - z.from) * 10}%`, background: SEVERITY_COLORS[z.name] }}
              >
                {z.name}
              </div>
            ))}
            <div className="gauge-marker" style={{ left: `${score * 10}%` }} />
          </div>
          <div className="gauge-scale">
            {[0, 2, 4, 6, 8, 10].map((t) => <span key={t} style={{ left: `${t * 10}%` }}>{t}</span>)}
          </div>
        </div>
      ) : (
        <p className="muted">
          {label === "None"
            ? "The leaf was classified as healthy with high confidence, so no severity grading is needed."
            : "Severity was not graded because the result for this image is not reliable (see the note under \u201cWhat to do\u201d)."}
        </p>
      )}
    </section>
  );
}
