"""Pydantic response models: the frozen API contract (ARCHITECTURE.md §6)."""
from typing import Literal, Optional

from pydantic import BaseModel


class TopPrediction(BaseModel):
    label: str
    label_display: str
    prob: float


class RuleFired(BaseModel):
    rule: str
    strength: float


class FuzzyDetails(BaseModel):
    area_memberships: dict[str, float]
    confidence_memberships: dict[str, float]
    severity_memberships: dict[str, float]
    rules_fired: list[RuleFired]


class PredictResponse(BaseModel):
    disease: str
    disease_display: str
    confidence: float
    top3: list[TopPrediction]
    infected_pct: Optional[float]
    severity_score: Optional[float]
    severity_label: Literal["None", "Mild", "Moderate", "Severe", "Unsure"]
    advice: str
    note: Optional[str]
    fuzzy: Optional[FuzzyDetails]
    overlay_png_base64: Optional[str]
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_classes: int
