from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from chemical_sensor.config import ProjectConfig, ProjectRegistry
from chemical_sensor.data_manager import load_dataset, validate_dataset
from chemical_sensor.feature_engineering import derive_features, safe_ratio
from chemical_sensor.fusion import ablation_experiment
from chemical_sensor.models import (
    ModelArtifact,
    leave_one_class_out_evaluation,
    make_split_plan,
    train_and_compare,
)
from chemical_sensor.reporting import generate_scientific_report
from chemical_sensor.visualization import projection_figure

ROOT = Path(__file__).resolve().parents[1]


def test_configs_and_quality():
    registry = ProjectRegistry(ROOT / "projects")
    projects = registry.list()
    assert {"tetracycline", "amino-acid"}.issubset(projects)
    config = projects["tetracycline"]
    frame = load_dataset(ROOT / "examples" / "tetracycline_demo.csv")
    report = validate_dataset(frame, config)
    assert report.is_valid, report.issue_frame().to_dict("records")
    assert frame[config.group_column].nunique() < len(frame)


def test_safe_ratio_and_derived_features():
    ratio = safe_ratio(pd.Series([1.0, 2.0]), pd.Series([0.0, 2.0]))
    assert np.isnan(ratio.iloc[0])
    assert ratio.iloc[1] == 1.0
    config = ProjectConfig.load(ROOT / "projects" / "tetracycline.json")
    frame = load_dataset(ROOT / "examples" / "tetracycline_demo.csv").head(4)
    engineered = derive_features(frame, config)
    assert {"I360_I560_ratio", "DeltaTmax", "kT"}.issubset(engineered.columns)
    assert np.isfinite(
        engineered[["I360_I560_ratio", "DeltaTmax", "kT"]].to_numpy()
    ).all()


def test_group_safe_training_save_reload_and_open_set(tmp_path: Path):
    config = ProjectConfig.load(ROOT / "projects" / "tetracycline.json")
    frame = load_dataset(ROOT / "examples" / "tetracycline_demo.csv")
    split = make_split_plan(frame, config)
    group_roles = (
        pd.DataFrame({"group": frame[config.group_column], "role": split})
        .groupby("group")["role"]
        .nunique()
    )
    assert group_roles.max() == 1
    result = train_and_compare(
        frame,
        config,
        model_names=("RF", "SVM", "KNN"),
        hyperparameters={"RF": {"n_estimators": 50}},
        split_plan=split,
    )
    assert set(result.artifacts) == {"RF", "SVM", "KNN"}
    assert result.best_artifact.metrics["test"]["macro_f1"] > 0.7
    threshold = result.best_artifact.open_set.validation_summary_[
        "global_accept_confidence"
    ]
    assert 0 <= threshold <= 1
    known = frame.loc[split == "test"].head(1)
    prediction = result.best_artifact.predict_open_set(known)[0]
    assert prediction.status in {"Accepted", "Review", "Rejected"}
    model_path = result.best_artifact.save(tmp_path)
    loaded = ModelArtifact.load(model_path)
    assert loaded.version == result.best_artifact.version


def test_loco_fusion_visual_and_pdf(tmp_path: Path):
    config = ProjectConfig.load(ROOT / "projects" / "tetracycline.json")
    frame = load_dataset(ROOT / "examples" / "tetracycline_demo.csv")
    loco = leave_one_class_out_evaluation(frame, config, model_name="KNN")
    assert len(loco) == frame[config.target_column].nunique()
    assert loco["unknown_rejection_rate"].between(0, 1).all()
    fusion = ablation_experiment(
        frame, config, model_name="KNN", include_open_set_loco=False
    )
    assert len(fusion.comparison) == 8  # seven channel subsets plus late fusion
    artifact = fusion.training_results[
        "colorimetric+fluorescence+photothermal"
    ].best_artifact
    figure = projection_figure(
        artifact, frame.assign(split_role="test"), method="PCA", dimensions=3
    )
    assert len(figure.data) > 0
    pdf = generate_scientific_report(
        artifact, tmp_path / "report.pdf", ablation_results=fusion.comparison
    )
    assert pdf.exists() and pdf.stat().st_size > 10_000
