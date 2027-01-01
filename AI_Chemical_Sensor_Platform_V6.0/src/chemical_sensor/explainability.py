from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .models import ModelArtifact


def global_permutation_importance(
    artifact: ModelArtifact,
    df: pd.DataFrame,
    repeats: int = 12,
) -> pd.DataFrame:
    config = artifact.project_config
    if config.target_column not in df.columns:
        raise ValueError("全局置换重要性需要真实 analyte 标签。")
    result = permutation_importance(
        artifact.pipeline,
        df,
        df[config.target_column].astype(str),
        scoring="f1_macro",
        n_repeats=repeats,
        random_state=42,
    )
    # The pipeline receives a DataFrame; permutation_importance therefore also
    # reports metadata columns. Keep only configured model inputs.
    rows = []
    for column, mean, std in zip(
        df.columns, result.importances_mean, result.importances_std
    ):
        if column in config.raw_features:
            rows.append(
                {
                    "feature": column,
                    "importance_mean": float(mean),
                    "importance_std": float(std),
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def local_perturbation_explanation(
    artifact: ModelArtifact, sample: pd.DataFrame, reference: pd.DataFrame
) -> pd.DataFrame:
    """Model-agnostic local contribution by replacing one raw feature with its training median."""
    if len(sample) != 1:
        raise ValueError("局部解释一次只支持一个样品。")
    probability = artifact.pipeline.predict_proba(sample)[0]
    winner_index = int(np.argmax(probability))
    winner = str(artifact.pipeline.classes_[winner_index])
    baseline = float(probability[winner_index])
    rows = []
    for feature in artifact.project_config.raw_features:
        if feature not in sample.columns or feature not in reference.columns:
            continue
        modified = sample.copy()
        modified.loc[:, feature] = pd.to_numeric(
            reference[feature], errors="coerce"
        ).median()
        changed = float(artifact.pipeline.predict_proba(modified)[0, winner_index])
        rows.append(
            {
                "feature": feature,
                "sample_value": sample.iloc[0][feature],
                "reference_median": modified.iloc[0][feature],
                "winner": winner,
                "probability_contribution": baseline - changed,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("probability_contribution", ascending=False)
        .reset_index(drop=True)
    )
