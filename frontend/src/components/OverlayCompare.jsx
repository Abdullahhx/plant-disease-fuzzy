export default function OverlayCompare({ previewUrl, result }) {
  const overlay = result?.overlay_png_base64;
  const graded = result && result.infected_pct !== null && result.infected_pct !== undefined;
  return (
    <section className="card">
      <div className="label">Infected area · OpenCV segmentation</div>
      <div className="compare">
        <figure>
          <img src={previewUrl} alt="Uploaded leaf" />
          <figcaption>Original</figcaption>
        </figure>
        <figure>
          {overlay ? <img src={overlay} alt="Infected area overlay" /> : <div className="placeholder">Overlay appears here</div>}
          <figcaption>
            <span className="swatch red" /> infected <span className="swatch yellow" /> leaf outline
          </figcaption>
        </figure>
      </div>
      {graded ? (
        <div className="infected">
          <span className="infected-value">{result.infected_pct.toFixed(1)}%</span>
          <span className="muted"> of the leaf looks infected</span>
        </div>
      ) : result ? (
        <div className="muted small">Infected area not measured (the model is unsure what this is).</div>
      ) : null}
    </section>
  );
}
