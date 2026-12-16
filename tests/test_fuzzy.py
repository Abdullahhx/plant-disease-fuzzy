"""Tests for the fuzzy severity system."""
import pytest

from src import fuzzy_severity as fz


@pytest.mark.parametrize("area,label", [(2, "Mild"), (8, "Mild"), (35, "Moderate"),
                                        (45, "Moderate"), (75, "Severe"), (95, "Severe")])
def test_clear_cases(area, label):
    assert fz.grade(area, 0.95)["severity_label"] == label


def test_score_increases_with_area():
    scores = [fz.grade(a, 0.95)["severity_score"] for a in range(0, 101, 5)]
    assert all(b >= a - 1e-6 for a, b in zip(scores, scores[1:]))


def test_score_in_range():
    for a in (0, 50, 100):
        for c in (0.6, 0.8, 1.0):
            assert 0 <= fz.grade(a, c)["severity_score"] <= 10


def test_low_confidence_does_not_under_warn():
    # Small lesion + shaky classifier -> pushed towards Moderate, never lower
    assert fz.grade(10, 0.62)["severity_score"] > fz.grade(10, 0.95)["severity_score"]


def test_recheck_note_for_medium_area_low_conf():
    assert fz.grade(35, 0.6)["note"]
    assert fz.grade(35, 0.95)["note"] is None


def test_rules_fired_listed():
    g = fz.grade(20, 0.95)
    texts = [r["rule"] for r in g["rules_fired"]]
    assert "IF area is Low THEN severity is Mild" in texts
    assert "IF area is Medium THEN severity is Moderate" in texts
    assert all(0 < r["strength"] <= 1 for r in g["rules_fired"])


def test_memberships_partial_overlap():
    m = fz.membership("infected_area", 20)
    assert 0 < m["Low"] < 1 and 0 < m["Medium"] < 1 and m["High"] == 0


def test_inputs_clipped():
    assert fz.grade(150, 1.5)["severity_label"] == "Severe"
    assert fz.grade(-5, -1)["severity_score"] >= 0


def test_crisp_label():
    assert [fz.crisp_label(x) for x in (0, 19.9, 20, 49.9, 50, 100)] == \
        ["Mild", "Mild", "Moderate", "Moderate", "Severe", "Severe"]


def test_config_export():
    cfg = fz.fuzzy_config()
    assert set(cfg["variables"]) == {"infected_area", "confidence", "severity"}
    assert len(cfg["rules"]) == 6
    area = cfg["variables"]["infected_area"]
    assert len(area["x"]) == len(area["sets"]["Low"]["y"])
