// Colours and wording shared by several components.
export const SEVERITY_COLORS = {
  None: "#2f7d5b",
  Mild: "#5a9a4c",
  Moderate: "#d6921e",
  Severe: "#c0392b",
  Unsure: "#6b7280",
};

export const SET_COLORS = {
  Low: "#5a9a4c", Medium: "#d6921e", High: "#c0392b",
  Mild: "#5a9a4c", Moderate: "#d6921e", Severe: "#c0392b",
};

export const SEVERITY_TEXT = {
  None: "Healthy",
  Mild: "Mild",
  Moderate: "Moderate",
  Severe: "Severe",
  Unsure: "Unsure",
};

export const pct = (x, digits = 1) => `${(x * 100).toFixed(digits)}%`;
