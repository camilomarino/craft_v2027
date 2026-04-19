"""Shared contracts and utilities for detector families that live under training/."""

from .eval_datasets import (
    load_ctw1500_eval_samples,
    load_eval_samples,
    load_icdar2013_eval_samples,
    load_icdar2015_eval_samples,
    load_icdar2017_mlt_eval_samples,
    load_msra_td500_eval_samples,
    load_totaltext_eval_samples,
)
from .evaluation import (
    EvalAnnotation,
    EvalSample,
    PolygonIoUEvaluator,
    evaluate_samples,
)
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
from .model_loader import build_model_from_family, load_model_for_eval
from .postprocessing import HeatmapWordPostprocessConfig
from .training import (
    ExponentialMovingAverage,
    build_warmup_cosine_scheduler,
    environment_run_metadata,
    git_run_metadata,
    infer_run_artifact_dir,
    move_batch_to_device,
    set_global_seed,
    timestamp_utc,
    to_builtin_data,
    write_json_artifact,
)

__all__ = [
    "build_model_from_family",
    "CharacterBoxPrediction",
    "DetectionTarget",
    "DetectorModel",
    "load_ctw1500_eval_samples",
    "load_eval_samples",
    "load_icdar2013_eval_samples",
    "load_icdar2015_eval_samples",
    "load_icdar2017_mlt_eval_samples",
    "load_model_for_eval",
    "load_msra_td500_eval_samples",
    "load_totaltext_eval_samples",
    "EvalAnnotation",
    "EvalImageInfo",
    "EvalSample",
    "Evaluator",
    "HeatmapWordPostprocessConfig",
    "ModelBatch",
    "ModelOutputs",
    "PolygonIoUEvaluator",
    "WordBoxPrediction",
    "ExponentialMovingAverage",
    "build_warmup_cosine_scheduler",
    "environment_run_metadata",
    "git_run_metadata",
    "infer_run_artifact_dir",
    "move_batch_to_device",
    "set_global_seed",
    "timestamp_utc",
    "to_builtin_data",
    "write_json_artifact",
    "evaluate_samples",
]
