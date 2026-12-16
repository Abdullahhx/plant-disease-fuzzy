import { SEVERITY_COLORS } from "../severity";

export default function AdviceBanner({ result }) {
  const color = SEVERITY_COLORS[result.severity_label];
  return (
    <section className="card advice" style={{ borderLeftColor: color }}>
      <div className="label">What to do</div>
      <p className="advice-text">{result.advice}</p>
      {result.note && <p className="note">⚠ {result.note}</p>}
      <p className="disclaimer">{result.disclaimer || "Educational project, not professional agronomy advice."}</p>
    </section>
  );
}
