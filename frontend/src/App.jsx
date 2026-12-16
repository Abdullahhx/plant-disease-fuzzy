import { useEffect, useState } from "react";
import { checkHealth, getFuzzyConfig, predict, API_URL } from "./api";
import UploadBox from "./components/UploadBox";
import ResultCard from "./components/ResultCard";
import OverlayCompare from "./components/OverlayCompare";
import SeverityGauge from "./components/SeverityGauge";
import FuzzyPanel from "./components/FuzzyPanel";
import AdviceBanner from "./components/AdviceBanner";

const STATUS_TEXT = { online: "API online", offline: "API offline", mock: "Mock mode", checking: "Checking API…" };

export default function App() {
  const [status, setStatus] = useState("checking");
  const [fuzzyConfig, setFuzzyConfig] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [fileName, setFileName] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    checkHealth().then(setStatus);
    getFuzzyConfig().then(setFuzzyConfig).catch(() => setFuzzyConfig(null));
    // ?sample=tomato_early_blight.jpg loads a bundled sample on start (handy for demos and screenshots).
    const sample = new URLSearchParams(window.location.search).get("sample");
    if (sample && /^[\w.-]+$/.test(sample)) {
      fetch(`/samples/${sample}`)
        .then((r) => (r.ok ? r.blob() : Promise.reject()))
        .then((b) => handleFile(new File([b], sample, { type: b.type || "image/jpeg" })))
        .catch(() => setError(`Sample "${sample}" not found.`));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Free the old object URL when the preview changes.
  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl]);

  async function handleFile(file) {
    setError("");
    setResult(null);
    setFileName(file.name);
    setPreviewUrl(URL.createObjectURL(file));
    setLoading(true);
    try {
      const r = await predict(file);
      setResult(r);
      setStatus((s) => (s === "mock" ? s : "online"));
      if (!fuzzyConfig) getFuzzyConfig().then(setFuzzyConfig).catch(() => {});
    } catch (e) {
      setError(e.message);
      if (e.message.startsWith("Cannot reach")) setStatus("offline");
    } finally {
      setLoading(false);
    }
  }

  function reset() {
    setResult(null);
    setPreviewUrl(null);
    setFileName("");
    setError("");
  }

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>🍃 Leaf Disease Detector</h1>
          <p className="muted">
            MobileNetV2 classifies the disease · OpenCV measures the infected area · fuzzy logic grades the severity
          </p>
        </div>
        <span className={`status ${status}`} title={API_URL}>● {STATUS_TEXT[status]}</span>
      </header>

      {status === "offline" && (
        <div className="alert">
          The backend is not reachable at <code>{API_URL}</code>. Start it with{" "}
          <code>.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000</code> or set{" "}
          <code>VITE_USE_MOCK=true</code> in <code>frontend/.env</code>.
        </div>
      )}

      {!previewUrl ? (
        <>
          <UploadBox onFile={handleFile} onError={setError} disabled={loading} />
          {error && <div className="alert">{error}</div>}
          <section className="card empty">
            <h2>How it works</h2>
            <ol>
              <li><b>Classify:</b> a MobileNetV2 network fine-tuned on PlantVillage (38 classes, 14 crops) names the disease.</li>
              <li><b>Measure:</b> OpenCV separates the leaf from the background and marks non-green tissue as infected.</li>
              <li><b>Grade:</b> a fuzzy system combines infected area and confidence into a Mild / Moderate / Severe grade.</li>
            </ol>
            <p className="muted small">Supported crops: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato.</p>
          </section>
        </>
      ) : (
        <>
          <div className="toolbar">
            <span className="muted small">{fileName}</span>
            <button className="secondary" onClick={reset} disabled={loading}>Analyse another leaf</button>
          </div>

          {error && <div className="alert">{error}</div>}

          <div className="grid">
            <div className="col">
              <OverlayCompare previewUrl={previewUrl} result={result} />
              {result && <AdviceBanner result={result} />}
            </div>
            <div className="col">
              {loading && (
                <section className="card loading">
                  <div className="spinner" />
                  <div>Analysing leaf…</div>
                </section>
              )}
              {result && <ResultCard result={result} />}
              {result && <SeverityGauge result={result} />}
            </div>
          </div>

          {result && <FuzzyPanel config={fuzzyConfig} result={result} />}
        </>
      )}

      <footer className="footer muted small">
        CSC-449 Neural Networks &amp; Fuzzy Logic · Bahria University Islamabad · Educational project, not professional agronomy advice.
      </footer>
    </div>
  );
}
