from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from .config import ProjectConfig
from .models import (
    ModelArtifact,
    TrainingResult,
    leave_one_class_out_evaluation,
    make_split_plan,
    train_and_compare,
)
from .open_set import OpenSetPrediction

PRIMARY_CHANNEL_TYPES = ("colorimetric", "fluorescence", "photothermal")


@dataclass
class AblationResult:
    comparison: pd.DataFrame
    training_results: dict[str, TrainingResult]
    late_fusion: LateFusionArtifact | None = None


@dataclass
class LateFusionArtifact:
    channel_models: dict[str, ModelArtifact]
    classes: list[str]
    version: str

    def available_channels(self, sample: pd.DataFrame) -> list[str]:
        available = []
        for name, artifact in self.channel_models.items():
            if all(
                feature in sample.columns and sample[feature].notna().all()
                for feature in artifact.feature_names
                if feature in artifact.project_config.raw_features
            ):
                available.append(name)
        return available

    def predict(self, sample: pd.DataFrame) -> list[OpenSetPrediction]:
        available = self.available_channels(sample)
        if not available:
            return [
                OpenSetPrediction(
                    "Invalid",
                    None,
                    None,
                    None,
                    None,
                    None,
                    {},
                    ["没有完整的已训练通道可用于决策级融合。"],
                    self.version,
                )
                for _ in range(len(sample))
            ]
        per_channel = {
            name: self.channel_models[name].predict_open_set(sample)
            for name in available
        }
        output: list[OpenSetPrediction] = []
        for index in range(len(sample)):
            predictions = [per_channel[name][index] for name in available]
            probability = {
                label: float(
                    np.mean(
                        [item.probabilities.get(label, 0.0) for item in predictions]
                    )
                )
                for label in self.classes
            }
            winner = max(probability, key=probability.get)
            statuses = [item.status for item in predictions]
            accepted_winners = [
                item.predicted_class
                for item in predictions
                if item.status == "Accepted"
            ]
            if statuses.count("Invalid") == len(statuses):
                status = "Invalid"
            elif statuses.count("Rejected") == len(statuses):
                status = "Rejected"
            elif (
                accepted_winners
                and accepted_winners.count(winner) > len(predictions) / 2
            ):
                status = "Accepted"
            else:
                status = "Review"
            reasons = [
                f"{name}: {prediction.status}/{prediction.predicted_class or '-'}"
                for name, prediction in zip(available, predictions)
            ]
            output.append(
                OpenSetPrediction(
                    status=status,
                    predicted_class=winner,
                    confidence=probability[winner],
                    distance=float(
                        np.mean(
                            [p.distance for p in predictions if p.distance is not None]
                        )
                    )
                    if any(p.distance is not None for p in predictions)
                    else None,
                    confidence_threshold=None,
                    distance_threshold=None,
                    probabilities=probability,
                    reasons=["决策级融合通道状态: " + "；".join(reasons)],
                    model_version=self.version,
                )
            )
        return output


def _primary_channels(config: ProjectConfig) -> list[str]:
    by_type = {channel.type: name for name, channel in config.channels.items()}
    return [by_type[kind] for kind in PRIMARY_CHANNEL_TYPES if kind in by_type]


def ablation_experiment(
    df: pd.DataFrame,
    config: ProjectConfig,
    model_name: str = "RF",
    include_open_set_loco: bool = True,
) -> AblationResult:
    channel_names = _primary_channels(config)
    if not channel_names:
        raise ValueError("项目未配置比色、荧光或光热通道。")
    split = make_split_plan(df, config)
    combos = [
        combo
        for size in range(1, len(channel_names) + 1)
        for combo in combinations(channel_names, size)
    ]
    results: dict[str, TrainingResult] = {}
    rows: list[dict[str, Any]] = []
    for combo in combos:
        label = "+".join(combo)
        selected = config.features_for_channels(list(combo))
        if not selected:
            continue
        result = train_and_compare(
            df,
            config,
            model_names=(model_name,),
            selected_features=selected,
            split_plan=split,
        )
        results[label] = result
        artifact = result.best_artifact
        test_mask = split == "test"
        open_predictions = artifact.predict_open_set(df.loc[test_mask])
        known_acceptance = float(
            np.mean([p.status == "Accepted" for p in open_predictions])
        )
        test_metrics = artifact.metrics["test"]
        row: dict[str, Any] = {
            "fusion_mode": "single" if len(combo) == 1 else "early",
            "channels": label,
            "feature_count": len(selected),
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "known_acceptance_rate": known_acceptance,
        }
        row.update(
            {
                f"recall_{key}": value
                for key, value in test_metrics["per_class_recall"].items()
            }
        )
        if include_open_set_loco and df[config.target_column].nunique() >= 3:
            loco = leave_one_class_out_evaluation(
                df, config, model_name=model_name, selected_features=selected
            )
            row["unknown_rejection_rate"] = float(loco["unknown_rejection_rate"].mean())
            row["unknown_false_acceptance_rate"] = float(
                loco["unknown_false_acceptance_rate"].mean()
            )
        else:
            row["unknown_rejection_rate"] = np.nan
            row["unknown_false_acceptance_rate"] = np.nan
        rows.append(row)

    single_models = {
        name: results[name].best_artifact for name in channel_names if name in results
    }
    late = None
    if len(single_models) >= 2:
        classes = sorted(df[config.target_column].astype(str).unique())
        late = LateFusionArtifact(
            single_models, classes, f"{config.project_id}-late-fusion"
        )
        test_df = df.loc[split == "test"]
        predictions = late.predict(test_df)
        y_true = test_df[config.target_column].astype(str).to_numpy()
        y_pred = np.asarray([p.predicted_class for p in predictions], dtype=object)
        recalls = recall_score(
            y_true, y_pred, labels=classes, average=None, zero_division=0
        )
        late_row: dict[str, Any] = {
            "fusion_mode": "late",
            "channels": "+".join(single_models),
            "feature_count": sum(len(a.feature_names) for a in single_models.values()),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(
                f1_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "known_acceptance_rate": float(
                np.mean([p.status == "Accepted" for p in predictions])
            ),
            "unknown_rejection_rate": np.nan,
            "unknown_false_acceptance_rate": np.nan,
        }
        late_row.update(
            {f"recall_{key}": float(value) for key, value in zip(classes, recalls)}
        )
        rows.append(late_row)
    return AblationResult(pd.DataFrame(rows), results, late)
