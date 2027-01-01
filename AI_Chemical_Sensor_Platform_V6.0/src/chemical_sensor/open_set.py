from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import ProjectConfig


@dataclass
class OpenSetPrediction:
    status: str
    predicted_class: str | None
    confidence: float | None
    distance: float | None
    confidence_threshold: float | None
    distance_threshold: float | None
    probabilities: dict[str, float]
    reasons: list[str]
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = "；".join(self.reasons)
        return data


class OpenSetCalibrator:
    """Validation-derived confidence and class-distance acceptance model.

    Thresholds are calculated from held-out known validation samples. No fixed
    0.8/0.9 acceptance threshold is used.
    """

    def __init__(self, quantile_low: float = 0.05, quantile_high: float = 0.95):
        self.quantile_low = quantile_low
        self.quantile_high = quantile_high

    @staticmethod
    def _embedding(pipeline: Any, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(pipeline[:-1].transform(X), dtype=float)

    def fit(
        self,
        pipeline: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_validation: pd.DataFrame,
        y_validation: pd.Series,
    ) -> OpenSetCalibrator:
        self.classes_ = np.asarray(pipeline.classes_, dtype=object)
        train_z = self._embedding(pipeline, X_train)
        validation_z = self._embedding(pipeline, X_validation)
        y_train_values = np.asarray(y_train, dtype=object)

        self.centroids_: dict[str, np.ndarray] = {}
        self.scales_: dict[str, np.ndarray] = {}
        for label in self.classes_:
            class_z = train_z[y_train_values == label]
            if len(class_z) == 0:
                continue
            centroid = np.nanmedian(class_z, axis=0)
            mad = np.nanmedian(np.abs(class_z - centroid), axis=0) * 1.4826
            std = (
                np.nanstd(class_z, axis=0, ddof=1)
                if len(class_z) > 1
                else np.ones(class_z.shape[1])
            )
            scale = np.where(np.isfinite(mad) & (mad > 1e-8), mad, std)
            scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
            self.centroids_[str(label)] = centroid
            self.scales_[str(label)] = scale

        probabilities = pipeline.predict_proba(X_validation)
        predicted = self.classes_[np.argmax(probabilities, axis=1)]
        confidence = probabilities.max(axis=1)
        distances = np.asarray(
            [
                self.distance_for(z, str(label))
                for z, label in zip(validation_z, predicted)
            ],
            dtype=float,
        )
        correct = predicted == np.asarray(y_validation, dtype=object)
        usable = correct & np.isfinite(confidence) & np.isfinite(distances)
        if usable.sum() < 2:
            usable = np.isfinite(confidence) & np.isfinite(distances)
        if usable.sum() == 0:
            raise ValueError("验证集没有可用于确定拒识阈值的有限值样品。")

        global_thresholds = self._thresholds(confidence[usable], distances[usable])
        self.thresholds_: dict[str, dict[str, float]] = {
            "__global__": global_thresholds
        }
        validation_labels = np.asarray(y_validation, dtype=object)
        for label in self.classes_:
            mask = usable & (validation_labels == label)
            self.thresholds_[str(label)] = (
                self._thresholds(confidence[mask], distances[mask])
                if mask.sum() >= 2
                else dict(global_thresholds)
            )
        self.validation_summary_ = {
            "n_validation": len(y_validation),
            "n_correct_used": int(usable.sum()),
            "known_validation_accuracy": float(correct.mean()),
            **{f"global_{k}": float(v) for k, v in global_thresholds.items()},
        }
        return self

    def _thresholds(
        self, confidence: np.ndarray, distance: np.ndarray
    ) -> dict[str, float]:
        return {
            "accept_confidence": float(np.quantile(confidence, self.quantile_low)),
            "review_confidence": float(
                np.quantile(confidence, max(0.0, self.quantile_low / 4))
            ),
            "accept_distance": float(np.quantile(distance, self.quantile_high)),
            "review_distance": float(
                np.quantile(distance, min(1.0, 1 - (1 - self.quantile_high) / 4))
            ),
        }

    def distance_for(self, embedding: np.ndarray, label: str) -> float:
        centroid = self.centroids_[str(label)]
        scale = self.scales_[str(label)]
        return float(np.sqrt(np.mean(np.square((embedding - centroid) / scale))))

    def predict(
        self,
        pipeline: Any,
        X: pd.DataFrame,
        config: ProjectConfig,
        model_version: str,
        required_raw_features: list[str] | None = None,
    ) -> list[OpenSetPrediction]:
        results: list[OpenSetPrediction] = []
        required = required_raw_features or config.critical_features
        missing_columns = [c for c in required if c not in X.columns]
        for row_index in range(len(X)):
            row = X.iloc[[row_index]]
            row_missing = [
                c for c in required if c in row.columns and pd.isna(row.iloc[0][c])
            ]
            invalid = missing_columns + row_missing
            if invalid:
                results.append(
                    OpenSetPrediction(
                        status="Invalid",
                        predicted_class=None,
                        confidence=None,
                        distance=None,
                        confidence_threshold=None,
                        distance_threshold=None,
                        probabilities={},
                        reasons=["关键特征缺失: " + ", ".join(sorted(set(invalid)))],
                        model_version=model_version,
                    )
                )
                continue
            try:
                probability = pipeline.predict_proba(row)[0]
                class_index = int(np.argmax(probability))
                label = str(self.classes_[class_index])
                confidence = float(probability[class_index])
                embedding = self._embedding(pipeline, row)[0]
                distance = self.distance_for(embedding, label)
                thresholds = self.thresholds_.get(label, self.thresholds_["__global__"])
                reasons: list[str] = []
                confidence_accept = confidence >= thresholds["accept_confidence"]
                distance_accept = distance <= thresholds["accept_distance"]
                confidence_review = confidence >= thresholds["review_confidence"]
                distance_review = distance <= thresholds["review_distance"]
                if confidence_accept and distance_accept:
                    status = "Accepted"
                    reasons.append("分类可靠性与训练分布距离均通过验证集阈值。")
                elif confidence_review and distance_review:
                    status = "Review"
                    if not confidence_accept:
                        reasons.append("分类可靠性低于接受阈值。")
                    if not distance_accept:
                        reasons.append("样品与已知训练分布距离偏远。")
                else:
                    status = "Rejected"
                    if not confidence_review:
                        reasons.append("分类可靠性明显不足。")
                    if not distance_review:
                        reasons.append("样品超出已知训练分布。")
                results.append(
                    OpenSetPrediction(
                        status=status,
                        predicted_class=label,
                        confidence=confidence,
                        distance=distance,
                        confidence_threshold=float(thresholds["accept_confidence"]),
                        distance_threshold=float(thresholds["accept_distance"]),
                        probabilities={
                            str(c): float(p) for c, p in zip(self.classes_, probability)
                        },
                        reasons=reasons,
                        model_version=model_version,
                    )
                )
            except Exception as exc:
                results.append(
                    OpenSetPrediction(
                        status="Invalid",
                        predicted_class=None,
                        confidence=None,
                        distance=None,
                        confidence_threshold=None,
                        distance_threshold=None,
                        probabilities={},
                        reasons=[f"输入无法完成预处理: {exc}"],
                        model_version=model_version,
                    )
                )
        return results
