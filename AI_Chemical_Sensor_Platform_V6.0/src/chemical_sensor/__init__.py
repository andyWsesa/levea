"""AI Chemical Sensor Platform V6.0 core package."""

from .config import ProjectConfig, ProjectRegistry
from .data_manager import DataQualityReport, load_dataset, validate_dataset
from .models import ModelArtifact, TrainingResult, train_and_compare
from .open_set import OpenSetPrediction

__all__ = [
    "DataQualityReport",
    "ModelArtifact",
    "OpenSetPrediction",
    "ProjectConfig",
    "ProjectRegistry",
    "TrainingResult",
    "load_dataset",
    "train_and_compare",
    "validate_dataset",
]

__version__ = "6.0.0"
