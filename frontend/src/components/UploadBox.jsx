import { useEffect, useRef, useState } from "react";
import { validateFile, MAX_UPLOAD_MB } from "../api";

export default function UploadBox({ onFile, onError, disabled }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [samples, setSamples] = useState([]);

  useEffect(() => {
    fetch("/samples/samples.json")
      .then((r) => (r.ok ? r.json() : []))
      .then(setSamples)
      .catch(() => setSamples([]));
  }, []);

  function accept(file) {
    const problem = validateFile(file);
    if (problem) onError(problem);
    else onFile(file);
  }

  async function pickSample(sample) {
    try {
      const blob = await (await fetch(`/samples/${sample.file}`)).blob();
      accept(new File([blob], sample.file, { type: blob.type || "image/jpeg" }));
    } catch {
      onError("Could not load the sample image.");
    }
  }

  return (
    <section className="card upload">
      <div
        className={`dropzone ${dragging ? "dragging" : ""} ${disabled ? "disabled" : ""}`}
        onClick={() => !disabled && inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (!disabled && e.dataTransfer.files[0]) accept(e.dataTransfer.files[0]);
        }}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
      >
        <div className="dropzone-icon">⬆</div>
        <div className="dropzone-title">Drop a leaf photo here or click to choose</div>
        <div className="muted small">JPG or PNG, up to {MAX_UPLOAD_MB} MB · one leaf on a plain background works best</div>
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png"
          hidden
          onChange={(e) => {
            if (e.target.files[0]) accept(e.target.files[0]);
            e.target.value = "";
          }}
        />
      </div>

      {samples.length > 0 && (
        <div className="samples">
          <div className="label">Or try a sample leaf</div>
          <div className="sample-row">
            {samples.map((s) => (
              <button key={s.file} className="sample" disabled={disabled} onClick={() => pickSample(s)} title={s.label}>
                <img src={`/samples/${s.file}`} alt={s.label} />
                <span>{s.label}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
