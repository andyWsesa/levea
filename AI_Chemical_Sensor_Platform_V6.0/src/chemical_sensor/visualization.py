from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from .models import ModelArtifact


def _embedded_matrix(artifact: ModelArtifact, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(artifact.pipeline[:-1].transform(df), dtype=float)


def projection_figure(
    artifact: ModelArtifact,
    df: pd.DataFrame,
    method: str = "PCA",
    dimensions: int = 2,
    selected_classes: list[str] | None = None,
) -> go.Figure:
    config = artifact.project_config
    working = df.copy()
    if selected_classes:
        working = working[
            working[config.target_column].astype(str).isin(selected_classes)
        ]
    if working.empty:
        raise ValueError("筛选后没有可绘制样品。")
    matrix = _embedded_matrix(artifact, working)
    labels = working[config.target_column].astype(str).to_numpy()
    max_dimensions = min(dimensions, matrix.shape[1], max(1, len(matrix) - 1))
    key = method.upper()
    if key == "PCA":
        if max_dimensions < dimensions:
            raise ValueError(f"PCA {dimensions}D 需要至少 {dimensions} 个有效维度。")
        reducer = PCA(n_components=dimensions, random_state=42)
        points = reducer.fit_transform(matrix)
        axis_names = [
            f"PC{i + 1} ({reducer.explained_variance_ratio_[i] * 100:.1f}%)"
            for i in range(dimensions)
        ]
    elif key == "LDA":
        allowed = min(matrix.shape[1], len(np.unique(labels)) - 1)
        if dimensions > allowed:
            raise ValueError(
                f"当前 {len(np.unique(labels))} 个类别最多支持 LDA {allowed}D。"
            )
        reducer = LinearDiscriminantAnalysis(n_components=dimensions)
        points = reducer.fit_transform(matrix, labels)
        axis_names = [f"LD{i + 1}" for i in range(dimensions)]
    elif key == "UMAP":
        try:
            import umap
        except ImportError as exc:
            raise RuntimeError(
                "UMAP 是可选依赖；请运行 pip install umap-learn。"
            ) from exc
        if len(matrix) < 3:
            raise ValueError("UMAP 至少需要 3 个样品。")
        reducer = umap.UMAP(
            n_components=dimensions,
            random_state=42,
            n_neighbors=min(15, len(matrix) - 1),
        )
        points = reducer.fit_transform(matrix)
        axis_names = [f"UMAP{i + 1}" for i in range(dimensions)]
    else:
        raise ValueError(f"未知降维方法: {method}")

    plot_frame = pd.DataFrame(points, columns=axis_names)
    plot_frame["类别"] = labels
    plot_frame["样品编号"] = (
        working.get(config.id_column, pd.Series(working.index, index=working.index))
        .astype(str)
        .to_numpy()
    )
    plot_frame["数据角色"] = (
        working.get("split_role", pd.Series("未标记", index=working.index))
        .astype(str)
        .to_numpy()
    )
    symbol_map = {
        "train": "circle",
        "validation": "diamond",
        "test": "square",
        "unknown": "x",
        "未标记": "circle-open",
    }
    common: dict[str, Any] = {
        "data_frame": plot_frame,
        "color": "类别",
        "symbol": "数据角色",
        "symbol_map": symbol_map,
        "hover_data": ["样品编号", "类别", "数据角色"],
        "title": f"{key} {dimensions}D — {artifact.project_config.display_name}",
    }
    if dimensions == 3:
        figure = px.scatter_3d(
            x=axis_names[0], y=axis_names[1], z=axis_names[2], **common
        )
    else:
        figure = px.scatter(x=axis_names[0], y=axis_names[1], **common)
    figure.update_layout(template="plotly_white", legend_title_text="类别 / 数据角色")
    return figure


def confusion_matrix_figure(artifact: ModelArtifact, split: str = "test") -> go.Figure:
    metrics = artifact.metrics[split]
    labels = metrics["labels"]
    matrix = np.asarray(metrics["confusion_matrix"])
    figure = px.imshow(
        matrix,
        text_auto=True,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        labels={"x": "预测类别", "y": "真实类别", "color": "样品数"},
        title=f"{artifact.model_name} {split} 混淆矩阵",
    )
    figure.update_layout(template="plotly_white")
    return figure


def correlation_figure(artifact: ModelArtifact, df: pd.DataFrame) -> go.Figure:
    matrix = _embedded_matrix(artifact, df)
    frame = pd.DataFrame(matrix, columns=artifact.feature_names)
    corr = frame.corr(numeric_only=True)
    figure = px.imshow(
        corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", title="特征相关性热图"
    )
    figure.update_layout(template="plotly_white")
    return figure


def model_comparison_figure(comparison: pd.DataFrame) -> go.Figure:
    metrics = [
        column
        for column in ("test_accuracy", "test_macro_f1", "validation_macro_f1")
        if column in comparison
    ]
    long = comparison.melt(
        id_vars="model", value_vars=metrics, var_name="指标", value_name="得分"
    )
    figure = px.bar(
        long,
        x="model",
        y="得分",
        color="指标",
        barmode="group",
        range_y=[0, 1],
        title="模型性能对比",
    )
    figure.update_layout(template="plotly_white")
    return figure


def ablation_figure(comparison: pd.DataFrame) -> go.Figure:
    metrics = [
        c
        for c in (
            "accuracy",
            "macro_f1",
            "known_acceptance_rate",
            "unknown_rejection_rate",
        )
        if c in comparison
    ]
    long = comparison.melt(
        id_vars=["channels", "fusion_mode"],
        value_vars=metrics,
        var_name="指标",
        value_name="得分",
    )
    figure = px.bar(
        long,
        x="channels",
        y="得分",
        color="指标",
        barmode="group",
        facet_row="fusion_mode",
        range_y=[0, 1],
        title="通道消融与融合贡献",
    )
    figure.update_layout(template="plotly_white")
    return figure


def export_figure(figure: go.Figure, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower()
    if suffix == ".html":
        figure.write_html(target, include_plotlyjs=True)
    elif suffix in {".png", ".svg"}:
        try:
            figure.write_image(target)
        except Exception as exc:
            raise RuntimeError(
                "PNG/SVG 导出需要可用的 kaleido；HTML 导出始终可用。"
            ) from exc
    else:
        raise ValueError("图形仅支持导出 PNG、SVG 或 HTML。")
    return target
