from __future__ import annotations

import io
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .models import ModelArtifact
from .open_set import OpenSetPrediction


def _font_name() -> str:
    for font_path in (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ):
        if font_path.exists():
            try:
                pdfmetrics.registerFont(TTFont("ChemSensorCN", str(font_path)))
                return "ChemSensorCN"
            except Exception:
                continue
    try:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        return "STSong-Light"
    except Exception:
        return "Helvetica"


def _paragraph(text: object, style: ParagraphStyle) -> Paragraph:
    safe = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(safe, style)


def _confusion_png(artifact: ModelArtifact) -> io.BytesIO:
    metrics = artifact.metrics["test"]
    matrix = np.asarray(metrics["confusion_matrix"])
    labels = metrics["labels"]
    figure, axis = plt.subplots(figsize=(5.5, 4.5), dpi=160)
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Independent test confusion matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(figure)
    buffer.seek(0)
    return buffer


def generate_scientific_report(
    artifact: ModelArtifact,
    output_path: str | Path,
    predictions: Iterable[OpenSetPrediction] | None = None,
    quality_issues: pd.DataFrame | None = None,
    open_set_results: pd.DataFrame | None = None,
    ablation_results: pd.DataFrame | None = None,
) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    font = _font_name()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCN",
        parent=styles["Title"],
        fontName=font,
        alignment=TA_CENTER,
        fontSize=18,
    )
    heading = ParagraphStyle(
        "HeadingCN",
        parent=styles["Heading2"],
        fontName=font,
        fontSize=13,
        spaceBefore=8,
    )
    body = ParagraphStyle(
        "BodyCN", parent=styles["BodyText"], fontName=font, fontSize=9, leading=13
    )
    doc = SimpleDocTemplate(
        str(target),
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )
    story = [
        _paragraph("AI Chemical Sensor Platform V6.0 科研分析报告", title_style),
        Spacer(1, 4 * mm),
        _paragraph(f"项目：{artifact.project_config.display_name}", body),
        _paragraph(f"模型版本：{artifact.version}", body),
        _paragraph(f"生成时间：{datetime.now().isoformat(timespec='seconds')}", body),
        _paragraph(
            "说明：未知样本拒识仅表示样品不符合当前已知训练分布，不等同于确定其化学身份。",
            body,
        ),
    ]

    story.extend([_paragraph("1. 数据与无泄漏拆分", heading)])
    metadata = artifact.training_metadata
    metadata_rows = [
        ["独立分组字段", metadata.get("group_column", "")],
        ["训练样品", metadata.get("n_train", "")],
        ["验证样品", metadata.get("n_validation", "")],
        ["测试样品", metadata.get("n_test", "")],
        ["特征", ", ".join(artifact.feature_names)],
    ]
    story.append(_table(metadata_rows, font))
    if quality_issues is not None and not quality_issues.empty:
        story.append(Spacer(1, 2 * mm))
        story.append(_paragraph("数据质量检查", body))
        story.append(_dataframe_table(quality_issues.head(20), font))

    story.extend([_paragraph("2. 模型验证与独立测试", heading)])
    rows = [["数据集", "Accuracy", "Precision", "Recall", "Macro-F1"]]
    for split in ("validation", "test"):
        metrics = artifact.metrics[split]
        rows.append(
            [
                split,
                f"{metrics['accuracy']:.4f}",
                f"{metrics['precision_macro']:.4f}",
                f"{metrics['recall_macro']:.4f}",
                f"{metrics['macro_f1']:.4f}",
            ]
        )
    story.append(_table(rows, font, header=True))
    confusion_buffer = _confusion_png(artifact)
    story.extend(
        [Spacer(1, 3 * mm), Image(confusion_buffer, width=135 * mm, height=105 * mm)]
    )

    story.extend([PageBreak(), _paragraph("3. 开放集拒识", heading)])
    threshold_rows = [["阈值来源", "数值"]] + [
        [key, f"{value:.6g}"]
        for key, value in artifact.open_set.validation_summary_.items()
    ]
    story.append(_table(threshold_rows, font, header=True))
    if open_set_results is not None and not open_set_results.empty:
        open_columns = [
            "held_out_unknown_class",
            "known_classification_accuracy",
            "known_acceptance_rate",
            "unknown_rejection_rate",
            "unknown_false_acceptance_rate",
            "open_set_auroc",
        ]
        compact_open = open_set_results[
            [column for column in open_columns if column in open_set_results]
        ].copy()
        compact_open.columns = [
            "留出类别",
            "已知准确率",
            "已知接受率",
            "未知拒识率",
            "错误接受率",
            "AUROC",
        ][: len(compact_open.columns)]
        story.extend([Spacer(1, 2 * mm), _dataframe_table(compact_open, font)])

    prediction_list = list(predictions or [])
    if prediction_list:
        story.append(_paragraph("4. 未知样品结果", heading))
        prediction_frame = pd.DataFrame([p.to_dict() for p in prediction_list])
        compact = prediction_frame[
            ["status", "predicted_class", "confidence", "distance", "reasons"]
        ]
        story.append(_dataframe_table(compact, font))

    if ablation_results is not None and not ablation_results.empty:
        story.append(_paragraph("5. 通道融合与消融", heading))
        ablation_columns = [
            "fusion_mode",
            "channels",
            "feature_count",
            "accuracy",
            "macro_f1",
            "known_acceptance_rate",
            "unknown_rejection_rate",
        ]
        compact_ablation = ablation_results[
            [column for column in ablation_columns if column in ablation_results]
        ].copy()
        compact_ablation.columns = [
            "融合",
            "通道",
            "特征数",
            "Accuracy",
            "Macro-F1",
            "已知接受率",
            "未知拒识率",
        ][: len(compact_ablation.columns)]
        story.append(_dataframe_table(compact_ablation, font))

    story.extend(
        [
            _paragraph("方法边界", heading),
            _paragraph(
                "本报告中的性能仅适用于所记录的数据拆分、项目配置和模型版本。PCA、LDA、UMAP 点间距离用于探索性展示，不能直接解释为化学结构距离或浓度差异。",
                body,
            ),
        ]
    )
    doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return target


def _table(rows: list[list[object]], font: str, header: bool = False) -> Table:
    table = Table(rows, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4D1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        (
            "ROWBACKGROUNDS",
            (0, 0),
            (-1, -1),
            [colors.white, colors.HexColor("#F4F7FA")],
        ),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#214E6F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ]
        )
    table.setStyle(TableStyle(commands))
    return table


def _dataframe_table(frame: pd.DataFrame, font: str) -> Table:
    display = frame.copy()
    for column in display.columns:
        display[column] = display[column].map(
            lambda value: f"{value:.4g}" if isinstance(value, float) else str(value)
        )
    cell_style = ParagraphStyle("TableCell", fontName=font, fontSize=7, leading=9)
    header_style = ParagraphStyle(
        "TableHeader", parent=cell_style, textColor=colors.white
    )
    rows = [[_paragraph(column, header_style) for column in display.columns]]
    rows.extend(
        [
            [_paragraph(value, cell_style) for value in row]
            for row in display.astype(str).values.tolist()
        ]
    )
    lengths = []
    for column in display.columns:
        longest = max(
            [len(str(column)), *(len(str(value)) for value in display[column].head(30))]
        )
        lengths.append(min(max(longest, 6), 24))
    total = sum(lengths) or 1
    widths = [180 * mm * length / total for length in lengths]
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4D1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F4F7FA")],
                ),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#214E6F")),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _page_footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setTitle("AI Chemical Sensor Platform V6.0 Scientific Report")
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#60727D"))
    canvas.drawString(15 * mm, 8 * mm, "AI Chemical Sensor Platform V6.0")
    canvas.drawRightString(A4[0] - 15 * mm, 8 * mm, f"Page {document.page}")
    canvas.restoreState()
