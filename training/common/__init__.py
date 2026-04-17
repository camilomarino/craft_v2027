"""Shared contracts and utilities for detector families that live under training/."""

from .interfaces import (
    CharacterBoxPrediction,
    DetectionTarget,
    DetectorModel,
    EvalImageInfo,
    Evaluator,
    ModelBatch,
    ModelOutputs,
    WordBoxPrediction,
)
from .evaluation import EvalAnnotation, EvalSample, PolygonIoUEvaluator, evaluate_samples
from .postprocessing import HeatmapWordPostprocessConfig

__all__ = [
    "CharacterBoxPrediction",
    "DetectionTarget",
    "DetectorModel",
    "EvalAnnotation",
    "EvalImageInfo",
    "EvalSample",
    "Evaluator",
    "HeatmapWordPostprocessConfig",
    "ModelBatch",
    "ModelOutputs",
    "PolygonIoUEvaluator",
    "WordBoxPrediction",
    "evaluate_samples",
]
