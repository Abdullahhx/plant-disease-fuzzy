// All communication with the FastAPI backend lives here.
// VITE_USE_MOCK=true returns canned data so the UI works without the backend.
import mockPredict from "./mock/predictResponse.json";
import mockFuzzyConfig from "./mock/fuzzyConfig.json";

export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");
export const USE_MOCK = import.meta.env.VITE_USE_MOCK === "true";

export const MAX_UPLOAD_MB = 5;
export const ALLOWED_TYPES = ["image/jpeg", "image/png"];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function request(path, options) {
  let res;
  try {
    res = await fetch(`${API_URL}${path}`, options);
  } catch {
    throw new Error(`Cannot reach the API at ${API_URL}. Is the backend running?`);
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof body.detail === "string" ? body.detail : `Server error (${res.status}).`;
    throw new Error(detail);
  }
  return body;
}

/** Send one leaf image; returns the PredictResponse JSON (see ARCHITECTURE.md §6). */
export async function predict(file) {
  if (USE_MOCK) {
    await sleep(700);
    return structuredClone(mockPredict);
  }
  const form = new FormData();
  form.append("file", file);
  return request("/predict", { method: "POST", body: form });
}

/** Membership functions + rules, used to draw the fuzzy charts. */
export async function getFuzzyConfig() {
  if (USE_MOCK) return mockFuzzyConfig;
  return request("/fuzzy/config");
}

/** "online" | "offline" | "mock" */
export async function checkHealth() {
  if (USE_MOCK) return "mock";
  try {
    const body = await request("/health");
    return body.model_loaded ? "online" : "offline";
  } catch {
    return "offline";
  }
}

/** Client-side check before uploading; returns an error message or null. */
export function validateFile(file) {
  if (!file) return "No file selected.";
  if (!ALLOWED_TYPES.includes(file.type)) return "Please choose a JPG or PNG image.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `File is larger than ${MAX_UPLOAD_MB} MB.`;
  return null;
}
