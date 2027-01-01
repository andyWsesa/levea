from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from chemical_sensor.config import ProjectConfig, ProjectRegistry
from chemical_sensor.data_manager import (
    load_dataset,
    manual_sample_from_json,
    validate_dataset,
)
from chemical_sensor.explainability import (
    global_permutation_importance,
    local_perturbation_explanation,
)
from chemical_sensor.feature_engineering import (
    extract_rgb_from_image,
    feature_diagnostics,
)
from chemical_sensor.fusion import AblationResult, ablation_experiment
from chemical_sensor.models import (
    ModelArtifact,
    leave_one_class_out_evaluation,
    train_and_compare,
)
from chemical_sensor.reporting import generate_scientific_report
from chemical_sensor.visualization import (
    ablation_figure,
    confusion_matrix_figure,
    correlation_figure,
    export_figure,
    model_comparison_figure,
    projection_figure,
)

PROJECT_DIR = ROOT / "projects"
EXAMPLE_DIR = ROOT / "examples"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
EXPORT_DIR = ROOT / "exports"
for directory in (PROJECT_DIR, EXAMPLE_DIR, MODEL_DIR, REPORT_DIR, EXPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

REGISTRY = ProjectRegistry(PROJECT_DIR)


def _projects() -> dict[str, ProjectConfig]:
    return REGISTRY.list()


def _config(project_id: str) -> ProjectConfig:
    return REGISTRY.get(project_id)


def _config_markdown(project_id: str) -> str:
    config = _config(project_id)
    channels = "\n".join(
        f"- **{channel.name}** (`{name}`): {', '.join(channel.features)}"
        + ("" if channel.required else "（预留/可选）")
        for name, channel in config.channels.items()
    )
    return (
        f"### {config.display_name}\n\n"
        f"项目 ID：`{config.project_id}`  ·  类别列：`{config.target_column}`  ·  独立样品分组：`{config.group_column}`\n\n"
        f"{channels}\n\n"
        f"模型特征：`{', '.join(config.model_features)}`\n\n{config.notes}"
    )


def _manual_template(project_id: str) -> str:
    config = _config(project_id)
    record = {
        config.id_column: "unknown-001",
        config.group_column: "unknown-prep-001",
        config.batch_column: "unknown-batch",
        config.target_column: "UNKNOWN",
    }
    record.update({feature: 0.0 for feature in config.required_raw_features})
    return json.dumps(record, ensure_ascii=False, indent=2)


def select_project(project_id: str):
    return (
        _config_markdown(project_id),
        _manual_template(project_id),
        f"已选择项目：{_config(project_id).display_name}",
    )


def create_project(config_text: str):
    try:
        data = json.loads(config_text)
        config = REGISTRY.create(data, overwrite=False)
        return gr.update(
            choices=list(_projects()), value=config.project_id
        ), f"✅ 已创建项目 `{config.project_id}`。"
    except Exception as exc:
        return gr.update(), f"❌ 创建失败：{exc}"


def _load_and_check(frame: pd.DataFrame, project_id: str):
    config = _config(project_id)
    report = validate_dataset(frame, config, for_training=True)
    return frame, frame.head(100), report.issue_frame(), report.to_markdown()


def upload_data(file_path: str | None, project_id: str):
    if not file_path:
        return None, pd.DataFrame(), pd.DataFrame(), "❌ 请先选择 CSV/XLSX 文件。"
    try:
        return _load_and_check(load_dataset(file_path), project_id)
    except Exception as exc:
        return None, pd.DataFrame(), pd.DataFrame(), f"❌ 导入失败：{exc}"


def load_demo(project_id: str):
    path = EXAMPLE_DIR / f"{project_id}_demo.csv"
    if not path.exists():
        return (
            None,
            pd.DataFrame(),
            pd.DataFrame(),
            f"❌ 该项目没有演示数据：{path.name}",
        )
    return _load_and_check(load_dataset(path), project_id)


def calculate_features(df: pd.DataFrame | None, project_id: str):
    if df is None or len(df) == 0:
        return pd.DataFrame(), pd.DataFrame(), "❌ 请先导入数据。"
    try:
        engineered, diagnostics = feature_diagnostics(df, _config(project_id))
        return (
            engineered.head(100),
            diagnostics,
            "✅ 特征计算完成；无穷值已转换为缺失并明确计数。",
        )
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), f"❌ 特征计算失败：{exc}"


def image_rgb(image_path: str | None, reference_path: str | None):
    if not image_path:
        return {}, "❌ 请上传样品图片。"
    try:
        values = extract_rgb_from_image(
            image_path, reference_path=reference_path or None
        )
        return (
            values,
            "✅ 已从整幅图像提取平均 RGB；科研使用时建议固定 ROI、光源、曝光和白平衡。",
        )
    except Exception as exc:
        return {}, f"❌ RGB 提取失败：{exc}"


def train_models(
    df: pd.DataFrame | None,
    project_id: str,
    selected_models: list[str],
    hyperparameter_text: str,
):
    if df is None or len(df) == 0:
        return None, None, pd.DataFrame(), "❌ 请先导入训练数据。", None
    if not selected_models:
        return None, None, pd.DataFrame(), "❌ 至少选择一个模型。", None
    try:
        config = _config(project_id)
        quality = validate_dataset(df, config, for_training=True)
        if not quality.is_valid:
            return (
                None,
                None,
                pd.DataFrame(),
                "❌ 数据质量检查存在错误，请先修复模块 1 中的错误项。",
                None,
            )
        hyperparameters = json.loads(hyperparameter_text or "{}")
        result = train_and_compare(
            df, config, model_names=selected_models, hyperparameters=hyperparameters
        )
        saved = []
        for artifact in result.artifacts.values():
            saved.append(str(artifact.save(MODEL_DIR)))
        figure = model_comparison_figure(result.comparison)
        status = (
            f"✅ 训练完成。最佳模型：**{result.best_model}**；"
            f"模型、预处理器、特征名、拒识阈值已整体保存。\n\n"
            + "\n".join(f"- `{path}`" for path in saved)
        )
        return result, result.best_artifact, result.comparison, status, figure
    except Exception as exc:
        return None, None, pd.DataFrame(), f"❌ 训练失败：{exc}", None


def load_saved_model(file_path: str | None):
    if not file_path:
        return None, "❌ 请选择 model.joblib。"
    try:
        artifact = ModelArtifact.load(file_path)
        return artifact, f"✅ 已加载 `{artifact.version}`（{artifact.model_name}）。"
    except Exception as exc:
        return None, f"❌ 模型加载失败：{exc}"


def predict_unknown(sample_text: str, artifact: ModelArtifact | None):
    if artifact is None:
        return [], pd.DataFrame(), "❌ 请先训练或加载模型。"
    try:
        sample = manual_sample_from_json(sample_text, artifact.project_config)
        predictions = artifact.predict_open_set(sample)
        frame = pd.DataFrame([prediction.to_dict() for prediction in predictions])
        item = predictions[0]
        warning = "未知样本拒识只表示不符合当前已知分布，不代表已经确定其化学身份。"
        status = f"### {item.status}\n\n候选类别：**{item.predicted_class or '-'}**\n\n原因：{'；'.join(item.reasons)}\n\n> {warning}"
        return predictions, frame, status
    except Exception as exc:
        return [], pd.DataFrame(), f"❌ 预测失败：{exc}"


def run_loco(df: pd.DataFrame | None, artifact: ModelArtifact | None, project_id: str):
    if df is None or len(df) == 0:
        return pd.DataFrame(), "❌ 请先导入数据。"
    try:
        model_name = artifact.model_name if artifact is not None else "RF"
        result = leave_one_class_out_evaluation(
            df, _config(project_id), model_name=model_name
        )
        return (
            result,
            "✅ 留一类别开放集测试完成；每轮被留出的整个类别均未参与训练或阈值确定。",
        )
    except Exception as exc:
        return pd.DataFrame(), f"❌ LOCO 测试失败：{exc}"


def run_ablation(
    df: pd.DataFrame | None, project_id: str, model_name: str, include_loco: bool
):
    if df is None or len(df) == 0:
        return None, pd.DataFrame(), "❌ 请先导入数据。", None
    try:
        result = ablation_experiment(
            df,
            _config(project_id),
            model_name=model_name,
            include_open_set_loco=include_loco,
        )
        figure = ablation_figure(result.comparison)
        return (
            result,
            result.comparison,
            "✅ 单通道、早期融合和决策级晚期融合已使用同一拆分完成比较。",
            figure,
        )
    except Exception as exc:
        return None, pd.DataFrame(), f"❌ 消融实验失败：{exc}", None


def _with_roles(df: pd.DataFrame, artifact: ModelArtifact) -> pd.DataFrame:
    working = df.copy()
    if len(working) == len(artifact.split_assignments):
        working["split_role"] = artifact.split_assignments["split_role"].to_numpy()
    else:
        working["split_role"] = "未标记"
    return working


def make_visual(
    df: pd.DataFrame | None,
    artifact: ModelArtifact | None,
    kind: str,
    dimensions: int,
    classes: list[str],
):
    if df is None or artifact is None:
        return None, None, "❌ 请先导入数据并训练/加载模型。"
    try:
        working = _with_roles(df, artifact)
        if kind in {"PCA", "LDA", "UMAP"}:
            figure = projection_figure(
                artifact,
                working,
                method=kind,
                dimensions=int(dimensions),
                selected_classes=classes or None,
            )
        elif kind == "Confusion Matrix":
            figure = confusion_matrix_figure(artifact)
        else:
            figure = correlation_figure(artifact, working)
        return (
            figure,
            figure,
            "✅ 交互图已生成，可旋转/缩放/悬停；降维距离仅用于探索性展示。",
        )
    except Exception as exc:
        return None, None, f"❌ 绘图失败：{exc}"


def export_visual(figure: go.Figure | None, extension: str):
    if figure is None:
        return None, "❌ 请先生成图形。"
    try:
        path = (
            EXPORT_DIR
            / f"visual_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{extension.lower()}"
        )
        export_figure(figure, path)
        return str(path), f"✅ 已导出 {path.name}。"
    except Exception as exc:
        return None, f"❌ 导出失败：{exc}"


def explain_global(df: pd.DataFrame | None, artifact: ModelArtifact | None):
    if df is None or artifact is None:
        return pd.DataFrame(), "❌ 请先导入数据并训练/加载模型。"
    try:
        mask = artifact.split_assignments["split_role"] == "test"
        evaluation = df.loc[mask.to_numpy()] if len(mask) == len(df) else df
        result = global_permutation_importance(artifact, evaluation)
        return result, "✅ 置换重要性基于独立测试集 Macro-F1 下降计算。"
    except Exception as exc:
        return pd.DataFrame(), f"❌ 全局解释失败：{exc}"


def explain_local(
    sample_text: str, df: pd.DataFrame | None, artifact: ModelArtifact | None
):
    if df is None or artifact is None:
        return pd.DataFrame(), "❌ 请先导入数据并训练/加载模型。"
    try:
        sample = manual_sample_from_json(sample_text, artifact.project_config)
        result = local_perturbation_explanation(artifact, sample, df)
        return (
            result,
            "✅ 局部贡献为模型无关的单特征中位数替换敏感度，不解释为因果关系。",
        )
    except Exception as exc:
        return pd.DataFrame(), f"❌ 局部解释失败：{exc}"


def build_report(
    artifact: ModelArtifact | None,
    predictions: list | None,
    quality_frame: pd.DataFrame | None,
    loco_frame: pd.DataFrame | None,
    ablation: AblationResult | None,
):
    if artifact is None:
        return None, "❌ 请先训练或加载模型。"
    try:
        path = (
            REPORT_DIR
            / f"V6_Report_{artifact.project_config.project_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        )
        generate_scientific_report(
            artifact,
            path,
            predictions=predictions or [],
            quality_issues=quality_frame,
            open_set_results=loco_frame,
            ablation_results=ablation.comparison if ablation else None,
        )
        return str(path), f"✅ PDF 科研报告已生成：`{path.name}`"
    except Exception as exc:
        return None, f"❌ 报告生成失败：{exc}"


CSS = """
.hero {background: linear-gradient(120deg,#0e3b53,#147d89); color:white; padding:22px; border-radius:16px;}
.hero h1 {margin:0 0 6px 0; font-size:28px;}
.compact-note {font-size:13px; color:#465b66;}
"""


project_choices = list(_projects())
default_project = (
    "tetracycline" if "tetracycline" in project_choices else project_choices[0]
)

with gr.Blocks(
    title="AI Chemical Sensor Platform V6.0", css=CSS, theme=gr.themes.Soft()
) as demo:
    dataset_state = gr.State(None)
    training_state = gr.State(None)
    artifact_state = gr.State(None)
    prediction_state = gr.State([])
    ablation_state = gr.State(None)
    figure_state = gr.State(None)

    gr.HTML(
        """<div class='hero'><h1>AI Chemical Sensor Platform V6.0</h1><div>Multimodal Chemical Sensing and Intelligent Recognition System</div></div>"""
    )
    with gr.Row():
        project = gr.Dropdown(
            project_choices, value=default_project, label="检测项目", scale=2
        )
        global_status = gr.Markdown(
            "本地运行 · V5.5 原程序保持独立 · V6 模型带版本记录"
        )

    with gr.Tabs():
        with gr.Tab("1 多通道数据管理"):
            config_view = gr.Markdown(_config_markdown(default_project))
            with gr.Row():
                data_file = gr.File(
                    label="CSV / XLSX", file_types=[".csv", ".xlsx"], type="filepath"
                )
                with gr.Column():
                    upload_button = gr.Button("导入并检查", variant="primary")
                    demo_button = gr.Button("载入内置演示数据")
            quality_summary = gr.Markdown()
            quality_table = gr.Dataframe(label="数据质量问题", interactive=False)
            data_preview = gr.Dataframe(
                label="数据预览（前 100 行）", interactive=False
            )
            with gr.Accordion("创建新检测项目（JSON 配置）", open=False):
                new_project_json = gr.Code(
                    label="项目配置",
                    language="json",
                    value=(PROJECT_DIR / "new-project-template.json").read_text(
                        encoding="utf-8"
                    ),
                )
                create_project_button = gr.Button("保存为新项目")
                create_project_status = gr.Markdown()

        with gr.Tab("2 化学指纹与特征工程"):
            gr.Markdown(
                "空白校正、比率安全除法、光热 ΔT/斜率、光谱峰值/位移和 RGB 图像提取均由项目配置驱动。标准化与缺失值填补只在训练集拟合。"
            )
            feature_button = gr.Button("计算并检查派生特征", variant="primary")
            feature_status = gr.Markdown()
            feature_preview = gr.Dataframe(label="派生特征预览", interactive=False)
            feature_stats = gr.Dataframe(label="特征诊断", interactive=False)
            with gr.Accordion("图像 RGB 提取", open=False):
                with gr.Row():
                    sample_image = gr.Image(type="filepath", label="样品图片")
                    reference_image = gr.Image(
                        type="filepath", label="空白/参考图片（可选）"
                    )
                rgb_button = gr.Button("提取平均 RGB")
                rgb_output = gr.JSON(label="RGB / ΔRGB")
                rgb_status = gr.Markdown()

        with gr.Tab("3 机器学习训练与分类"):
            with gr.Row():
                selected_models = gr.CheckboxGroup(
                    ["RF", "SVM", "KNN"], value=["RF", "SVM", "KNN"], label="候选模型"
                )
                hyperparameters = gr.Code(
                    label="超参数（JSON，可留空对象）", language="json", value="{}"
                )
            train_button = gr.Button("分组拆分、交叉验证并训练", variant="primary")
            train_status = gr.Markdown()
            model_comparison = gr.Dataframe(label="模型比较", interactive=False)
            model_comparison_plot = gr.Plot(label="模型性能")

        with gr.Tab("4 未知样本拒识与可靠性"):
            manual_json = gr.Code(
                label="单个未知样品（JSON）",
                language="json",
                value=_manual_template(default_project),
            )
            predict_button = gr.Button("两级判断：分类 + 可靠性", variant="primary")
            prediction_status = gr.Markdown()
            prediction_table = gr.Dataframe(
                label="预测、阈值、距离与原因", interactive=False
            )
            gr.Markdown(
                "> Rejected 仅表示超出当前已知分布；不得据此声称已经确定未知样品的化学身份。"
            )
            loco_button = gr.Button("运行 Leave-One-Class-Out 开放集测试")
            loco_status = gr.Markdown()
            loco_table = gr.Dataframe(label="LOCO 开放集指标", interactive=False)

        with gr.Tab("5 多通道融合与消融"):
            with gr.Row():
                ablation_model = gr.Dropdown(
                    ["RF", "SVM", "KNN"], value="RF", label="统一基模型"
                )
                include_loco = gr.Checkbox(
                    value=True, label="同时计算七组 LOCO 未知拒识率（较慢）"
                )
            ablation_button = gr.Button(
                "运行七组消融 + Early/Late Fusion", variant="primary"
            )
            ablation_status = gr.Markdown()
            ablation_table = gr.Dataframe(label="公平对比表", interactive=False)
            ablation_plot = gr.Plot(label="通道贡献")

        with gr.Tab("6 二维与三维可视化"):
            with gr.Row():
                visual_kind = gr.Dropdown(
                    ["PCA", "LDA", "UMAP", "Confusion Matrix", "Correlation"],
                    value="PCA",
                    label="图形",
                )
                visual_dimensions = gr.Radio([2, 3], value=3, label="维度")
                visual_classes = gr.CheckboxGroup([], label="显示类别（空=全部）")
            visual_button = gr.Button("生成交互图", variant="primary")
            visual_status = gr.Markdown()
            visual_plot = gr.Plot(label="交互图")
            with gr.Row():
                export_type = gr.Radio(
                    ["HTML", "PNG", "SVG"], value="HTML", label="导出格式"
                )
                export_button = gr.Button("导出当前图")
            export_file = gr.File(label="图形文件")
            export_status = gr.Markdown()

        with gr.Tab("7 可解释性机器学习"):
            explain_global_button = gr.Button(
                "计算独立测试集全局置换重要性", variant="primary"
            )
            explain_global_status = gr.Markdown()
            importance_table = gr.Dataframe(label="全局特征重要性", interactive=False)
            explain_local_button = gr.Button("解释模块 4 中的手工未知样品")
            explain_local_status = gr.Markdown()
            local_table = gr.Dataframe(label="局部特征贡献", interactive=False)

        with gr.Tab("8 PDF 报告与本地运行"):
            gr.Markdown(
                "模型目录保存完整 Pipeline、项目配置、特征名称、验证集拒识阈值、指标和拆分记录。可重新加载后离线预测。"
            )
            with gr.Row():
                model_file = gr.File(
                    label="重新加载 model.joblib",
                    file_types=[".joblib"],
                    type="filepath",
                )
                load_model_button = gr.Button("加载模型")
            load_model_status = gr.Markdown()
            report_button = gr.Button("生成当前分析 PDF 科研报告", variant="primary")
            report_status = gr.Markdown()
            report_file = gr.File(label="PDF 报告")
            gr.Markdown(
                "Windows 启动：首次运行 `1_INSTALL_FIRST.cmd`，以后双击 `3_START_WITH_CONSOLE.cmd`。原样 V5.5 兼容入口为 `5_START_V5_COMPAT.cmd`。"
            )

    project.change(select_project, project, [config_view, manual_json, global_status])
    create_project_button.click(
        create_project, new_project_json, [project, create_project_status]
    )
    upload_button.click(
        upload_data,
        [data_file, project],
        [dataset_state, data_preview, quality_table, quality_summary],
    )
    demo_button.click(
        load_demo,
        project,
        [dataset_state, data_preview, quality_table, quality_summary],
    )
    feature_button.click(
        calculate_features,
        [dataset_state, project],
        [feature_preview, feature_stats, feature_status],
    )
    rgb_button.click(
        image_rgb, [sample_image, reference_image], [rgb_output, rgb_status]
    )
    train_button.click(
        train_models,
        [dataset_state, project, selected_models, hyperparameters],
        [
            training_state,
            artifact_state,
            model_comparison,
            train_status,
            model_comparison_plot,
        ],
    ).then(
        lambda df, pid: (
            gr.update(
                choices=sorted(
                    df[_config(pid).target_column].astype(str).unique().tolist()
                )
            )
            if df is not None
            else gr.update()
        ),
        [dataset_state, project],
        visual_classes,
    )
    load_model_button.click(
        load_saved_model, model_file, [artifact_state, load_model_status]
    )
    predict_button.click(
        predict_unknown,
        [manual_json, artifact_state],
        [prediction_state, prediction_table, prediction_status],
    )
    loco_button.click(
        run_loco, [dataset_state, artifact_state, project], [loco_table, loco_status]
    )
    ablation_button.click(
        run_ablation,
        [dataset_state, project, ablation_model, include_loco],
        [ablation_state, ablation_table, ablation_status, ablation_plot],
    )
    visual_button.click(
        make_visual,
        [dataset_state, artifact_state, visual_kind, visual_dimensions, visual_classes],
        [visual_plot, figure_state, visual_status],
    )
    export_button.click(
        export_visual, [figure_state, export_type], [export_file, export_status]
    )
    explain_global_button.click(
        explain_global,
        [dataset_state, artifact_state],
        [importance_table, explain_global_status],
    )
    explain_local_button.click(
        explain_local,
        [manual_json, dataset_state, artifact_state],
        [local_table, explain_local_status],
    )
    report_button.click(
        build_report,
        [artifact_state, prediction_state, quality_table, loco_table, ablation_state],
        [report_file, report_status],
    )


if __name__ == "__main__":
    server_port = int(os.environ.get("CHEM_SENSOR_PORT", "7860"))
    shared_mode = os.environ.get("CHEM_SENSOR_SHARED") == "1"
    server_name = "0.0.0.0" if shared_mode else "127.0.0.1"
    auth = None
    if shared_mode:
        auth_user = os.environ.get("CHEM_SENSOR_AUTH_USER", "").strip()
        auth_password = os.environ.get("CHEM_SENSOR_AUTH_PASSWORD", "")
        if not auth_user or not auth_password:
            raise SystemExit(
                "Lab sharing requires CHEM_SENSOR_AUTH_USER and "
                "CHEM_SENSOR_AUTH_PASSWORD. Start with 6_START_FOR_LAB.cmd."
            )
        auth = (auth_user, auth_password)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=server_name,
        server_port=server_port,
        inbrowser=not shared_mode,
        auth=auth,
    )
