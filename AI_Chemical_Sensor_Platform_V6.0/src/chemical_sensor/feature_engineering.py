from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.base import BaseEstimator, TransformerMixin

from .config import ProjectConfig

EPSILON = 1e-12


def safe_ratio(
    numerator: pd.Series, denominator: pd.Series, epsilon: float = EPSILON
) -> pd.Series:
    n = pd.to_numeric(numerator, errors="coerce").astype(float)
    d = pd.to_numeric(denominator, errors="coerce").astype(float)
    result = pd.Series(np.nan, index=n.index, dtype=float)
    valid = n.notna() & d.notna() & (d.abs() > epsilon)
    result.loc[valid] = n.loc[valid] / d.loc[valid]
    return result.replace([np.inf, -np.inf], np.nan)


def extract_rgb_from_image(
    path: str | Path,
    roi: tuple[int, int, int, int] | None = None,
    reference_path: str | Path | None = None,
) -> dict[str, float]:
    """Extract mean RGB and optional sample-minus-reference color deltas."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if roi:
            rgb = rgb.crop(roi)
        values = np.asarray(rgb, dtype=float).reshape(-1, 3).mean(axis=0)
    output = {"R": float(values[0]), "G": float(values[1]), "B": float(values[2])}
    if reference_path:
        reference = extract_rgb_from_image(reference_path, roi=roi)
        output.update(
            {f"delta_{key}": output[key] - reference[key] for key in ("R", "G", "B")}
        )
    return output


def _wavelength(column: str) -> float:
    matches = re.findall(r"[-+]?\d*\.?\d+", str(column))
    if not matches:
        raise ValueError(f"无法从光谱列名解析波长: {column}")
    return float(matches[-1])


def derive_features(df: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    output = df.copy()
    for column in config.raw_features:
        if column not in output.columns:
            output[column] = np.nan
        output[column] = pd.to_numeric(output[column], errors="coerce")

    for spec in config.derived_features:
        kind = str(spec.get("type", "")).lower()
        name = str(spec["name"])
        if kind == "ratio":
            output[name] = safe_ratio(
                output[str(spec["numerator"])], output[str(spec["denominator"])]
            )
        elif kind in {"difference", "delta"}:
            output[name] = pd.to_numeric(
                output[str(spec["value"])], errors="coerce"
            ) - pd.to_numeric(output[str(spec["reference"])], errors="coerce")
        elif kind == "slope":
            columns = [str(c) for c in spec["columns"]]
            times = np.asarray(
                spec.get("times", list(range(len(columns)))), dtype=float
            )
            if len(times) != len(columns):
                raise ValueError(f"斜率特征 {name} 的 times 与 columns 长度不一致。")
            values = (
                output.reindex(columns=columns)
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=float)
            )
            output[name] = [_safe_slope(times, row) for row in values]
        elif kind in {"peak", "peak_shift"}:
            columns = [str(c) for c in spec["columns"]]
            wavelengths = np.asarray(
                spec.get("wavelengths", [_wavelength(c) for c in columns]), dtype=float
            )
            values = (
                output.reindex(columns=columns)
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=float)
            )
            indices = np.array(
                [np.nanargmax(row) if np.isfinite(row).any() else -1 for row in values]
            )
            if kind == "peak":
                output[name] = [
                    float(row[idx]) if idx >= 0 else np.nan
                    for row, idx in zip(values, indices)
                ]
            else:
                reference = float(spec.get("reference_wavelength", wavelengths[0]))
                output[name] = [
                    float(wavelengths[idx] - reference) if idx >= 0 else np.nan
                    for idx in indices
                ]
        elif kind == "rgb_delta":
            samples = [str(v) for v in spec["sample_columns"]]
            blanks = [str(v) for v in spec["blank_columns"]]
            delta = output[samples].to_numpy(dtype=float) - output[blanks].to_numpy(
                dtype=float
            )
            output[name] = np.sqrt(np.square(delta).sum(axis=1))
        else:
            raise ValueError(f"不支持的派生特征类型: {kind}")
    return output


def _safe_slope(times: np.ndarray, values: np.ndarray) -> float:
    valid = np.isfinite(times) & np.isfinite(values)
    if valid.sum() < 2 or np.ptp(times[valid]) <= EPSILON:
        return np.nan
    return float(np.polyfit(times[valid], values[valid], 1)[0])


class ChemicalFeatureTransformer(BaseEstimator, TransformerMixin):
    """DataFrame transformer fitted only on training data, including blank correction."""

    def __init__(
        self, config: ProjectConfig, selected_features: Iterable[str] | None = None
    ):
        self.config = config
        # sklearn clone requires constructor parameters to be stored unchanged.
        self.selected_features = selected_features

    def fit(self, X: pd.DataFrame, y: Any = None):
        engineered = derive_features(X, self.config)
        features = (
            list(self.selected_features)
            if self.selected_features is not None
            else list(self.config.model_features)
        )
        self.feature_names_in_model_ = np.asarray(features, dtype=object)
        self.blank_offsets_ = pd.Series(0.0, index=features, dtype=float)
        selector = self.config.blank_selector
        if selector and selector.get("column") in engineered.columns:
            mask = engineered[str(selector["column"])].astype(str) == str(
                selector.get("value", "blank")
            )
            if mask.any():
                self.blank_offsets_ = (
                    engineered.loc[mask, features]
                    .median(numeric_only=True)
                    .reindex(features)
                    .fillna(0.0)
                )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "blank_offsets_"):
            raise RuntimeError("ChemicalFeatureTransformer 必须先 fit。")
        engineered = derive_features(X, self.config)
        matrix = engineered.reindex(columns=self.feature_names_in_model_).apply(
            pd.to_numeric, errors="coerce"
        )
        matrix = matrix - self.blank_offsets_.reindex(matrix.columns).fillna(0.0)
        return matrix.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.feature_names_in_model_, dtype=object)


def feature_diagnostics(
    df: pd.DataFrame, config: ProjectConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    engineered = derive_features(df, config)
    matrix = engineered.reindex(columns=config.model_features)
    diagnostics = []
    for column in matrix.columns:
        numeric = pd.to_numeric(matrix[column], errors="coerce")
        diagnostics.append(
            {
                "feature": column,
                "missing": int(numeric.isna().sum()),
                "finite": int(np.isfinite(numeric.fillna(np.nan)).sum()),
                "mean": float(numeric.mean()) if numeric.notna().any() else np.nan,
                "std": float(numeric.std()) if numeric.notna().sum() > 1 else np.nan,
                "min": float(numeric.min()) if numeric.notna().any() else np.nan,
                "max": float(numeric.max()) if numeric.notna().any() else np.nan,
            }
        )
    return engineered, pd.DataFrame(diagnostics)
