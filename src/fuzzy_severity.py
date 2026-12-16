"""Fuzzy severity grading with scikit-fuzzy (Mamdani inference, centroid defuzzification).

Why fuzzy logic here: "how bad is this leaf?" is a vague human judgement.
A hard rule says 19.9% infected = Mild but 20.1% = Moderate. Fuzzy sets let
a leaf be partly Low and partly Medium at the same time, so the severity score
changes smoothly. A second input, the classifier's confidence, lets us warn
more strongly when the network is unsure (do not under-warn).

Inputs : infected_area (0..100 %), confidence (0..1)
Output : severity (0..10) -> label Mild / Moderate / Severe
All membership functions and rules come from config.py.

Run:  python -m src.fuzzy_severity   (saves plots + fuzzy-vs-crisp table in results/)
"""
from __future__ import annotations

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

import config


# ---------------------------------------------------------------------------
# Membership functions
# ---------------------------------------------------------------------------
def _universe(spec) -> np.ndarray:
    start, stop, step = spec
    return np.round(np.arange(start, stop + step / 2, step), 6)


def _mf(universe: np.ndarray, kind: str, params: list) -> np.ndarray:
    return fuzz.trapmf(universe, params) if kind == "trap" else fuzz.trimf(universe, params)


UNIVERSES = {
    "infected_area": _universe(config.AREA_UNIVERSE),
    "confidence": _universe(config.CONF_UNIVERSE),
    "severity": _universe(config.SEVERITY_UNIVERSE),
}
MF_SPECS = {
    "infected_area": config.AREA_MF,
    "confidence": config.CONF_MF,
    "severity": config.SEVERITY_MF,
}


def membership(variable: str, value: float) -> dict[str, float]:
    """Degree (0..1) to which `value` belongs to each fuzzy set of `variable`.

    Example: membership("infected_area", 20) -> {"Low": 0.33, "Medium": 0.2, "High": 0.0}
    """
    u = UNIVERSES[variable]
    return {name: round(float(fuzz.interp_membership(u, _mf(u, kind, p), value)), 4)
            for name, (kind, p) in MF_SPECS[variable].items()}


# ---------------------------------------------------------------------------
# Rules + control system (built once)
# ---------------------------------------------------------------------------
def rule_text(area_set, conf_set, sev_set) -> str:
    cond = f"area is {area_set}" + (f" AND confidence is {conf_set}" if conf_set else "")
    return f"IF {cond} THEN severity is {sev_set}"


def build_system() -> ctrl.ControlSystem:
    """Create the skfuzzy control system from config (call once, reuse)."""
    area = ctrl.Antecedent(UNIVERSES["infected_area"], "infected_area")
    conf = ctrl.Antecedent(UNIVERSES["confidence"], "confidence")
    sev = ctrl.Consequent(UNIVERSES["severity"], "severity", defuzzify_method="centroid")
    for var, name in ((area, "infected_area"), (conf, "confidence"), (sev, "severity")):
        for set_name, (kind, p) in MF_SPECS[name].items():
            var[set_name] = _mf(var.universe, kind, p)

    rules = []
    for area_set, conf_set, sev_set, _flag in config.FUZZY_RULES:
        antecedent = area[area_set] if conf_set is None else (area[area_set] & conf[conf_set])
        rules.append(ctrl.Rule(antecedent, sev[sev_set], label=rule_text(area_set, conf_set, sev_set)))
    return ctrl.ControlSystem(rules)


_SYSTEM: ctrl.ControlSystem | None = None


def _system() -> ctrl.ControlSystem:
    global _SYSTEM
    if _SYSTEM is None:
        _SYSTEM = build_system()
    return _SYSTEM


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def grade(infected_pct: float, confidence: float) -> dict:
    """Fuzzy severity for one leaf.

    Returns:
        severity_score   crisp 0..10 (centroid)
        severity_label   Mild / Moderate / Severe (set with highest membership at the score)
        area_memberships, confidence_memberships, severity_memberships
        rules_fired      [{"rule": text, "strength": 0..1}] for rules with strength > 0
        note             flag text from a fired rule (e.g. "recheck"), else None
    """
    area_v = float(np.clip(infected_pct, 0, 100))
    conf_v = float(np.clip(confidence, 0, 1))

    sim = ctrl.ControlSystemSimulation(_system())   # new simulation per call: thread-safe
    sim.input["infected_area"] = area_v
    sim.input["confidence"] = conf_v
    sim.compute()
    score = float(sim.output["severity"])

    area_m = membership("infected_area", area_v)
    conf_m = membership("confidence", conf_v)
    sev_m = membership("severity", score)

    # Rule firing strength (Mamdani AND = min), computed for display in the UI.
    fired, note = [], None
    for area_set, conf_set, sev_set, flag in config.FUZZY_RULES:
        strength = area_m[area_set] if conf_set is None else min(area_m[area_set], conf_m[conf_set])
        if strength > 0:
            fired.append({"rule": rule_text(area_set, conf_set, sev_set), "strength": round(strength, 3)})
            if flag and strength >= 0.2:
                note = flag
    fired.sort(key=lambda r: -r["strength"])

    return {
        "severity_score": round(score, 2),
        "severity_label": max(sev_m, key=sev_m.get),
        "area_memberships": area_m,
        "confidence_memberships": conf_m,
        "severity_memberships": sev_m,
        "rules_fired": fired,
        "note": note,
    }


def advice(label: str) -> str:
    return config.ADVICE.get(label, "")


def crisp_label(infected_pct: float) -> str:
    """Hard-threshold rule used only for comparison in the report."""
    for label, (lo, hi) in config.CRISP_THRESHOLDS.items():
        if lo <= infected_pct < hi or (label == "Severe" and infected_pct >= lo):
            return label
    return "Mild"


def fuzzy_config(points: int = 101) -> dict:
    """Membership function parameters + sampled curves + rules (for GET /fuzzy/config)."""
    out = {"variables": {}, "rules": []}
    for var, sets in MF_SPECS.items():
        u = UNIVERSES[var]
        xs = np.linspace(u[0], u[-1], points)
        out["variables"][var] = {
            "range": [float(u[0]), float(u[-1])],
            "x": [round(float(x), 4) for x in xs],
            "sets": {name: {"type": kind, "params": list(p),
                            "y": [round(float(y), 4) for y in _mf(xs, kind, p)]}
                     for name, (kind, p) in sets.items()},
        }
    for area_set, conf_set, sev_set, flag in config.FUZZY_RULES:
        out["rules"].append({"rule": rule_text(area_set, conf_set, sev_set), "flag": flag})
    return out


# ---------------------------------------------------------------------------
# Report figures
# ---------------------------------------------------------------------------
def save_report_figures(out_dir=config.RESULTS_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    colours = {"Low": "#4a7c59", "Medium": "#e0a030", "High": "#c0392b",
               "Mild": "#4a7c59", "Moderate": "#e0a030", "Severe": "#c0392b"}
    titles = {"infected_area": "Input: infected area (%)", "confidence": "Input: classifier confidence",
              "severity": "Output: severity (0-10)"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, (var, sets) in zip(axes, MF_SPECS.items()):
        u = UNIVERSES[var]
        for name, (kind, p) in sets.items():
            ax.plot(u, _mf(u, kind, p), lw=2, label=name, color=colours[name])
        ax.set_title(titles[var])
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("membership")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fuzzy_membership_functions.png", dpi=130)
    plt.close(fig)

    # Control surface: severity score for every (area, confidence) pair
    areas = np.linspace(0, 100, 51)
    confs = np.linspace(0.3, 1.0, 36)
    z = np.array([[grade(a, c)["severity_score"] for a in areas] for c in confs])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.contourf(areas, confs, z, levels=20, cmap="RdYlGn_r")
    fig.colorbar(im, label="severity score")
    ax.set_xlabel("infected area (%)")
    ax.set_ylabel("classifier confidence")
    ax.set_title("Fuzzy control surface")
    fig.tight_layout()
    fig.savefig(out_dir / "fuzzy_control_surface.png", dpi=130)
    plt.close(fig)

    # Fuzzy vs hard threshold near the category boundaries
    rows = []
    for a in (5, 15, 19, 21, 30, 45, 49, 51, 60, 80):
        for c in (0.95, 0.6):
            g = grade(a, c)
            rows.append({"infected_pct": a, "confidence": c, "crisp_label": crisp_label(a),
                         "fuzzy_score": g["severity_score"], "fuzzy_label": g["severity_label"],
                         "note": g["note"] or ""})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "fuzzy_vs_crisp.csv", index=False)
    return table


if __name__ == "__main__":
    print(save_report_figures().to_string(index=False))
    print("\nSaved results/fuzzy_membership_functions.png, fuzzy_control_surface.png, fuzzy_vs_crisp.csv")
