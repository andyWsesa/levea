from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

from .config import ProjectConfig


@dataclass
class DataIssue:
    severity: str
    code: str
    message: str
    rows: list[int] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "rows": ", ".join(map(str, self.rows[:20])),
            "columns": ", ".join(self.columns),
        }


@dataclass
class DataQualityReport:
    row_count: int
    column_count: int
    issues: list[DataIssue]
    numeric_summary: pd.DataFrame

    @property
    def is_valid(self) -> bool:
        return not any(item.severity == "error" for item in self.issues)

    def issue_frame(self) -> pd.DataFrame:
        columns = ["severity", "code", "message", "rows", "columns"]
        if not self.issues:
            return pd.DataFrame(
                [
                    {
                        "severity": "ok",
                        "code": "clean",
                        "message": "未发现阻断性数据问题。",
                        "rows": "",
                        "columns": "",
                    }
                ],
                columns=columns,
            )
        return pd.DataFrame([i.to_dict() for i in self.issues], columns=columns)

    def to_markdown(self) -> str:
        state = "可用于训练" if self.is_valid else "存在阻断性错误"
        counts = pd.Series([i.severity for i in self.issues]).value_counts().to_dict()
        return (
            f"### 数据质量：{state}\n\n"
            f"- 行数：{self.row_count}\n"
            f"- 列数：{self.column_count}\n"
            f"- 错误：{counts.get('error', 0)}\n"
            f"- 警告：{counts.get('warning', 0)}\n"
            f"- 提示：{counts.get('info', 0)}"
        )


def load_dataset(
    source: str | Path | BinaryIO, filename: str | None = None
) -> pd.DataFrame:
    """Load CSV/XLSX from a path or a Gradio-style uploaded file."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        filename = filename or path.name
        payload: Any = path
    else:
        payload = source
        suffix = Path(filename or getattr(source, "name", "")).suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(payload, encoding="utf-8-sig")
        except UnicodeDecodeError:
            if hasattr(payload, "seek"):
                payload.seek(0)
            return pd.read_csv(payload, encoding="gb18030")
    if suffix in {".xlsx", ".xlsm"}:
        return pd.read_excel(payload, engine="openpyxl")
    if suffix == ".xls":
        raise ValueError("旧版 .xls 不受支持，请在 Excel 中另存为 .xlsx。")
    raise ValueError(f"不支持的文件类型: {suffix or '未知'}；请上传 CSV 或 XLSX。")


def manual_sample_from_json(text: str, config: ProjectConfig) -> pd.DataFrame:
    try:
        record = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"手工样品 JSON 格式错误: {exc.msg}") from exc
    if not isinstance(record, dict):
        raise ValueError("手工样品必须是一个 JSON 对象。")
    record.setdefault(config.id_column, "manual_unknown")
    record.setdefault(config.group_column, record[config.id_column])
    record.setdefault(config.target_column, "UNKNOWN")
    return pd.DataFrame([record])


def validate_dataset(
    df: pd.DataFrame, config: ProjectConfig, for_training: bool = True
) -> DataQualityReport:
    issues: list[DataIssue] = []
    if df is None or df.empty:
        issues.append(DataIssue("error", "empty", "数据表为空。"))
        return DataQualityReport(0, 0, issues, pd.DataFrame())

    required = set(config.required_raw_features)
    if for_training:
        required.update({config.target_column, config.group_column, config.id_column})
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        issues.append(
            DataIssue(
                "error", "missing_columns", "缺少必需列。", columns=missing_columns
            )
        )

    feature_columns = [c for c in config.raw_features if c in df.columns]
    for column in feature_columns:
        original = df[column]
        converted = pd.to_numeric(original, errors="coerce")
        bad_mask = original.notna() & converted.isna()
        if bad_mask.any():
            issues.append(
                DataIssue(
                    "error",
                    "non_numeric",
                    f"特征列 {column} 含非数字内容。",
                    rows=(np.flatnonzero(bad_mask.to_numpy()) + 2).tolist(),
                    columns=[column],
                )
            )
        missing_mask = converted.isna()
        if missing_mask.any():
            severity = "error" if column in config.critical_features else "warning"
            issues.append(
                DataIssue(
                    severity,
                    "missing_values",
                    f"特征列 {column} 有 {int(missing_mask.sum())} 个缺失值。",
                    rows=(np.flatnonzero(missing_mask.to_numpy()) + 2).tolist(),
                    columns=[column],
                )
            )

    if config.id_column in df.columns:
        duplicate = df[config.id_column].astype(str).duplicated(keep=False)
        if duplicate.any():
            issues.append(
                DataIssue(
                    "warning",
                    "duplicate_sample_id",
                    "sample_id 重复；若这些是技术重复，请使用唯一 measurement_id 并保留相同 preparation_id。",
                    rows=(np.flatnonzero(duplicate.to_numpy()) + 2).tolist(),
                    columns=[config.id_column],
                )
            )

    if (
        for_training
        and config.group_column in df.columns
        and config.target_column in df.columns
    ):
        cross_class = df.groupby(config.group_column, dropna=False)[
            config.target_column
        ].nunique(dropna=False)
        invalid_groups = cross_class[cross_class > 1].index.astype(str).tolist()
        if invalid_groups:
            issues.append(
                DataIssue(
                    "error",
                    "group_label_conflict",
                    "同一 preparation_id 出现在多个类别中，无法进行无泄漏分组拆分。",
                    columns=[config.group_column, config.target_column],
                )
            )
        class_group_counts = df.groupby(config.target_column)[
            config.group_column
        ].nunique()
        too_small = class_group_counts[class_group_counts < 3]
        if not too_small.empty:
            issues.append(
                DataIssue(
                    "warning",
                    "few_independent_groups",
                    "部分类别独立制备样品少于 3 组，独立训练/验证/测试拆分能力有限: "
                    + ", ".join(f"{k}={v}" for k, v in too_small.items()),
                    columns=[config.group_column],
                )
            )

    numeric = (
        df[feature_columns].apply(pd.to_numeric, errors="coerce")
        if feature_columns
        else pd.DataFrame()
    )
    for column in numeric.columns:
        series = numeric[column].dropna()
        if len(series) < 4:
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        mask = (numeric[column] < q1 - 3 * iqr) | (numeric[column] > q3 + 3 * iqr)
        if mask.any():
            issues.append(
                DataIssue(
                    "warning",
                    "extreme_outlier",
                    f"特征列 {column} 检测到 {int(mask.sum())} 个极端 IQR 异常值，请核对实验记录。",
                    rows=(np.flatnonzero(mask.fillna(False).to_numpy()) + 2).tolist(),
                    columns=[column],
                )
            )

    if for_training and config.target_column in df.columns:
        missing_target = df[config.target_column].isna() | (
            df[config.target_column].astype(str).str.strip() == ""
        )
        if missing_target.any():
            issues.append(
                DataIssue("error", "missing_target", "训练数据存在空类别标签。")
            )

    summary = (
        numeric.describe(include="all").T.reset_index(names="feature")
        if not numeric.empty
        else pd.DataFrame()
    )
    return DataQualityReport(len(df), len(df.columns), issues, summary)
