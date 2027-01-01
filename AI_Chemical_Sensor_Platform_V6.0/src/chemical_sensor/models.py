from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import ProjectConfig
from .feature_engineering import ChemicalFeatureTransformer
from .open_set import OpenSetCalibrator, OpenSetPrediction

RANDOM_STATE = 42


def _version(project_id: str, model_name: str) -> str:
    return f"{project_id}-{model_name.lower()}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"


@dataclass
class ModelArtifact:
    project_config: ProjectConfig
    model_name: str
    version: str
    pipeline: Pipeline
    open_set: OpenSetCalibrator
    metrics: dict[str, Any]
    feature_names: list[str]
    split_assignments: pd.DataFrame
    training_metadata: dict[str, Any] = field(default_factory=dict)

    def predict_open_set(self, samples: pd.DataFrame) -> list[OpenSetPrediction]:
        required = self.project_config.raw_dependencies_for(self.feature_names)
        return self.open_set.predict(
            self.pipeline,
            samples,
            self.project_config,
            self.version,
            required_raw_features=required,
        )

    def save(self, directory: str | Path) -> Path:
        target_dir = Path(directory) / self.project_config.project_id / self.version
        target_dir.mkdir(parents=True, exist_ok=False)
        joblib.dump(self, target_dir / "model.joblib")
        manifest = {
            "project_id": self.project_config.project_id,
            "model_name": self.model_name,
            "version": self.version,
            "feature_names": self.feature_names,
            "metrics": self.metrics,
            "training_metadata": self.training_metadata,
            "config": self.project_config.to_dict(),
            "open_set_validation": self.open_set.validation_summary_,
        }
        (target_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        self.split_assignments.to_csv(
            target_dir / "split_assignments.csv", index=False, encoding="utf-8-sig"
        )
        return target_dir / "model.joblib"

    @staticmethod
    def load(path: str | Path) -> ModelArtifact:
        artifact = joblib.load(path)
        if not isinstance(artifact, ModelArtifact):
            raise TypeError("模型文件不是 V6.0 ModelArtifact。")
        return artifact


@dataclass
class TrainingResult:
    artifacts: dict[str, ModelArtifact]
    comparison: pd.DataFrame
    best_model: str
    split_assignments: pd.DataFrame

    @property
    def best_artifact(self) -> ModelArtifact:
        return self.artifacts[self.best_model]


def _json_default(value: Any):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def build_pipeline(
    config: ProjectConfig,
    model_name: str,
    selected_features: list[str] | None = None,
    parameters: dict[str, Any] | None = None,
    n_train: int | None = None,
) -> Pipeline:
    parameters = dict(parameters or {})
    key = model_name.upper()
    if key == "RF":
        defaults = {
            "n_estimators": 300,
            "max_depth": None,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
        }
        defaults.update(parameters)
        classifier = RandomForestClassifier(**defaults)
    elif key == "SVM":
        defaults = {
            "C": 2.0,
            "kernel": "rbf",
            "gamma": "scale",
            "probability": True,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
        }
        defaults.update(parameters)
        classifier = SVC(**defaults)
    elif key == "KNN":
        safe_neighbors = max(1, min(5, (n_train or 6) - 1))
        defaults = {"n_neighbors": safe_neighbors, "weights": "distance"}
        defaults.update(parameters)
        classifier = KNeighborsClassifier(**defaults)
    else:
        raise ValueError(f"不支持的模型: {model_name}")
    return Pipeline(
        [
            (
                "features",
                ChemicalFeatureTransformer(config, selected_features=selected_features),
            ),
            ("imputer", SimpleImputer(strategy="median", add_indicator=False)),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def make_split_plan(
    df: pd.DataFrame,
    config: ProjectConfig,
    random_state: int = RANDOM_STATE,
    prefer_batch_holdout: bool = True,
) -> pd.Series:
    """Create one reusable group-safe split shared by every model and ablation."""
    target = df[config.target_column].astype(str)
    groups = df[config.group_column].astype(str)
    rng = np.random.default_rng(random_state)
    roles = pd.Series(index=df.index, dtype="object")

    if prefer_batch_holdout and config.batch_column in df.columns:
        batch_table = pd.crosstab(df[config.batch_column].astype(str), target)
        complete = batch_table.index[(batch_table > 0).all(axis=1)].tolist()
        if len(complete) >= 3:
            ordered = sorted(complete)
            validation_batch, test_batch = ordered[-2], ordered[-1]
            roles.loc[df[config.batch_column].astype(str) == validation_batch] = (
                "validation"
            )
            roles.loc[df[config.batch_column].astype(str) == test_batch] = "test"
            roles.loc[roles.isna()] = "train"
            if all(
                (roles[target == label] == role).any()
                for label in target.unique()
                for role in ("train", "validation", "test")
            ):
                return roles
            roles[:] = None

    group_frame = pd.DataFrame({"group": groups, "target": target}).drop_duplicates()
    if group_frame.groupby("group")["target"].nunique().max() > 1:
        raise ValueError("同一 preparation_id 对应多个类别，无法分组拆分。")
    for label, subset in group_frame.groupby("target"):
        class_groups = subset["group"].to_numpy(copy=True)
        rng.shuffle(class_groups)
        count = len(class_groups)
        if count < 3:
            raise ValueError(
                f"类别 {label} 只有 {count} 个独立 preparation_id；至少需要 3 个。"
            )
        n_test = max(1, int(round(count * 0.2)))
        n_validation = max(1, int(round(count * 0.2)))
        while n_test + n_validation >= count:
            if n_test >= n_validation and n_test > 1:
                n_test -= 1
            elif n_validation > 1:
                n_validation -= 1
            else:
                break
        test_groups = set(class_groups[:n_test])
        validation_groups = set(class_groups[n_test : n_test + n_validation])
        class_mask = target == label
        roles.loc[class_mask & groups.isin(test_groups)] = "test"
        roles.loc[class_mask & groups.isin(validation_groups)] = "validation"
        roles.loc[class_mask & roles.isna()] = "train"
    if roles.isna().any():
        raise RuntimeError("拆分计划存在未分配样品。")
    return roles


def _metrics(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray, labels: list[str]
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    result["per_class_recall"] = {
        label: float(value) for label, value in zip(labels, recalls)
    }
    return result


def _cv_summary(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, groups: pd.Series
) -> dict[str, float]:
    min_groups = int(
        pd.DataFrame({"y": y, "g": groups})
        .drop_duplicates()
        .groupby("y")["g"]
        .nunique()
        .min()
    )
    n_splits = min(5, min_groups)
    if n_splits < 2:
        return {"cv_accuracy_mean": np.nan, "cv_macro_f1_mean": np.nan, "cv_splits": 0}
    cv = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
    )
    scores = cross_validate(
        clone(pipeline),
        X,
        y,
        groups=groups,
        cv=cv,
        scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
        error_score="raise",
    )
    return {
        "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
        "cv_accuracy_std": float(np.std(scores["test_accuracy"])),
        "cv_macro_f1_mean": float(np.mean(scores["test_macro_f1"])),
        "cv_macro_f1_std": float(np.std(scores["test_macro_f1"])),
        "cv_splits": int(n_splits),
    }


def train_and_compare(
    df: pd.DataFrame,
    config: ProjectConfig,
    model_names: tuple[str, ...] | list[str] = ("RF", "SVM", "KNN"),
    hyperparameters: dict[str, dict[str, Any]] | None = None,
    selected_features: list[str] | None = None,
    split_plan: pd.Series | None = None,
) -> TrainingResult:
    hyperparameters = hyperparameters or {}
    split_plan = split_plan if split_plan is not None else make_split_plan(df, config)
    masks = {role: split_plan == role for role in ("train", "validation", "test")}
    if any(int(mask.sum()) == 0 for mask in masks.values()):
        raise ValueError("训练、验证、测试拆分均必须至少含一个样品。")
    y = df[config.target_column].astype(str)
    labels = sorted(y.unique().tolist())
    artifacts: dict[str, ModelArtifact] = {}
    rows: list[dict[str, Any]] = []
    split_frame = df[
        [config.id_column, config.group_column, config.target_column]
    ].copy()
    split_frame["split_role"] = split_plan

    for model_name in model_names:
        pipeline = build_pipeline(
            config,
            model_name,
            selected_features=selected_features,
            parameters=hyperparameters.get(model_name.upper()),
            n_train=int(masks["train"].sum()),
        )
        cv_metrics = _cv_summary(
            pipeline,
            df.loc[masks["train"]],
            y.loc[masks["train"]],
            df.loc[masks["train"], config.group_column].astype(str),
        )
        pipeline.fit(df.loc[masks["train"]], y.loc[masks["train"]])
        validation_pred = pipeline.predict(df.loc[masks["validation"]])
        test_pred = pipeline.predict(df.loc[masks["test"]])
        validation_metrics = _metrics(
            y.loc[masks["validation"]], validation_pred, labels
        )
        test_metrics = _metrics(y.loc[masks["test"]], test_pred, labels)
        calibrator = OpenSetCalibrator().fit(
            pipeline,
            df.loc[masks["train"]],
            y.loc[masks["train"]],
            df.loc[masks["validation"]],
            y.loc[masks["validation"]],
        )
        version = _version(config.project_id, model_name)
        metrics = {
            "cross_validation": cv_metrics,
            "validation": validation_metrics,
            "test": test_metrics,
        }
        feature_names = list(selected_features or config.model_features)
        artifact = ModelArtifact(
            project_config=config,
            model_name=model_name.upper(),
            version=version,
            pipeline=pipeline,
            open_set=calibrator,
            metrics=metrics,
            feature_names=feature_names,
            split_assignments=split_frame,
            training_metadata={
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "n_train": int(masks["train"].sum()),
                "n_validation": int(masks["validation"].sum()),
                "n_test": int(masks["test"].sum()),
                "group_column": config.group_column,
                "batch_column": config.batch_column,
            },
        )
        artifacts[model_name.upper()] = artifact
        row = {
            "model": model_name.upper(),
            **cv_metrics,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "test_accuracy": test_metrics["accuracy"],
            "test_precision_macro": test_metrics["precision_macro"],
            "test_recall_macro": test_metrics["recall_macro"],
            "test_macro_f1": test_metrics["macro_f1"],
        }
        rows.append(row)
    comparison = (
        pd.DataFrame(rows)
        .sort_values(
            ["validation_macro_f1", "validation_accuracy", "cv_macro_f1_mean"],
            ascending=False,
        )
        .reset_index(drop=True)
    )
    best_model = str(comparison.iloc[0]["model"])
    return TrainingResult(artifacts, comparison, best_model, split_frame)


def leave_one_class_out_evaluation(
    df: pd.DataFrame,
    config: ProjectConfig,
    model_name: str = "RF",
    selected_features: list[str] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    all_classes = sorted(df[config.target_column].astype(str).unique())
    for held_out in all_classes:
        known = df[df[config.target_column].astype(str) != held_out].copy()
        unknown = df[df[config.target_column].astype(str) == held_out].copy()
        split = make_split_plan(known, config, prefer_batch_holdout=False)
        result = train_and_compare(
            known,
            config,
            model_names=(model_name,),
            selected_features=selected_features,
            split_plan=split,
        )
        artifact = result.best_artifact
        known_test = known.loc[split == "test"]
        known_predictions = artifact.predict_open_set(known_test)
        unknown_predictions = artifact.predict_open_set(unknown)
        known_accepted = (
            np.mean([p.status == "Accepted" for p in known_predictions])
            if known_predictions
            else np.nan
        )
        unknown_rejected = (
            np.mean([p.status == "Rejected" for p in unknown_predictions])
            if unknown_predictions
            else np.nan
        )
        unknown_review = (
            np.mean([p.status == "Review" for p in unknown_predictions])
            if unknown_predictions
            else np.nan
        )
        unknown_non_accepted = (
            np.mean([p.status != "Accepted" for p in unknown_predictions])
            if unknown_predictions
            else np.nan
        )
        false_accept = (
            np.mean([p.status == "Accepted" for p in unknown_predictions])
            if unknown_predictions
            else np.nan
        )
        accepted_pairs = [
            (str(truth), prediction.predicted_class)
            for truth, prediction in zip(
                known_test[config.target_column], known_predictions
            )
            if prediction.status == "Accepted"
        ]
        accepted_accuracy = (
            float(np.mean([truth == predicted for truth, predicted in accepted_pairs]))
            if accepted_pairs
            else np.nan
        )
        known_scores = [_ood_score(p) for p in known_predictions]
        unknown_scores = [_ood_score(p) for p in unknown_predictions]
        auc = (
            roc_auc_score(
                [0] * len(known_scores) + [1] * len(unknown_scores),
                known_scores + unknown_scores,
            )
            if known_scores and unknown_scores
            else np.nan
        )
        rows.append(
            {
                "held_out_unknown_class": held_out,
                "known_test_count": len(known_predictions),
                "unknown_count": len(unknown_predictions),
                "known_classification_accuracy": artifact.metrics["test"]["accuracy"],
                "known_acceptance_rate": float(known_accepted),
                "accepted_known_accuracy": accepted_accuracy,
                "unknown_rejection_rate": float(unknown_rejected),
                "unknown_review_rate": float(unknown_review),
                "unknown_non_acceptance_rate": float(unknown_non_accepted),
                "unknown_false_acceptance_rate": float(false_accept),
                "open_set_auroc": float(auc),
                "balanced_accept_reject_rate": float(
                    (known_accepted + unknown_rejected) / 2
                ),
            }
        )
    return pd.DataFrame(rows)


def _ood_score(prediction: OpenSetPrediction) -> float:
    if prediction.status == "Invalid":
        return 1.0
    confidence_risk = 1.0 - float(prediction.confidence or 0.0)
    if prediction.distance is None or prediction.distance_threshold in {None, 0}:
        distance_risk = 0.0
    else:
        ratio = max(
            0.0, float(prediction.distance) / float(prediction.distance_threshold)
        )
        distance_risk = ratio / (1.0 + ratio)
    return float(max(confidence_risk, distance_risk))
