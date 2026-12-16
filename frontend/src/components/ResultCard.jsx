import { pct } from "../severity";

export default function ResultCard({ result }) {
  const [crop, condition] = result.disease_display.split(" - ");
  const unsure = result.severity_label === "Unsure";
  return (
    <section className={`card ${unsure ? "unsure" : ""}`}>
      <div className="label">{unsure ? "Best guess · not reliable" : "Diagnosis · MobileNetV2"}</div>
      <div className="diagnosis">
        <div>
          <div className="crop">{crop}</div>
          <div className="condition">{condition || result.disease_display}</div>
        </div>
        <div className="confidence">
          <div className="confidence-value">{pct(result.confidence)}</div>
          <div className="muted small">confidence</div>
        </div>
      </div>

      <div className="label spaced">Top 3 predictions</div>
      <ul className="top3">
        {result.top3.map((t, i) => (
          <li key={t.label}>
            <span className={`top3-name ${i === 0 ? "first" : ""}`}>{t.label_display}</span>
            <span className="bar"><span style={{ width: `${Math.max(t.prob * 100, 0.5)}%` }} /></span>
            <span className="top3-prob">{pct(t.prob)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
