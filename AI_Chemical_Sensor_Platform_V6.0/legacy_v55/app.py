# -*- coding: utf-8 -*-
"""
AI Chemical Sensor Platform V5.5 — V4-Style Full Workbench

功能：
1. 上传 CSV / XLSX：第一列为类别，后 3 列为传感通道
2. StandardScaler + PCA + Random Forest 特征重要性 + HCA
3. KNN / SVM / Random Forest / LDA 多模型比较
4. Soft-Voting 集成模型分层交叉验证
5. OOF（out-of-fold）混淆矩阵：每个样品均由“未见过它”的模型预测
6. 未知样品在线识别
7. Plotly 可拖动 / 缩放 / 悬停查看的交互式 3D 标准化特征空间
8. 预测类别中心 + 95% 类内距离球 + OOD 分布外判断
9. Min-Max 雷达指纹 + 候选类别综合得分
10. 各通道相对预测类别均值的偏离（以类内 SD 表示）
11. 拒识（rejection）机制：低分、分布外或空间冲突时输出 Unknown / Rejected
12. 拒识理由诊断：逐条说明触发条件，并给出主要异常通道及偏离程度
13. 当前盲样识别结果一键导出 PDF 报告（含结果、拒识理由、模型得分、3D 静态图、雷达图和 OOF 验证信息）

14. 首页双路线选择：四环素类识别 / 氨基酸识别，两条路线拥有独立训练数据、模型状态、预测结果与 PDF 报告

推荐环境：VS Code + Python 3.11/3.12（也可在兼容的本地 Python 环境运行）
"""

# ============================================================
# 1. Imports
# ============================================================
import re
import warnings
import io
import os
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from reportlab.lib import colors as rl_colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, PageBreak, KeepTogether
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont

warnings.filterwarnings("ignore")

# ============================================================
# 本地 VS Code 项目目录
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 2. 可调参数
# ============================================================
HIGH_SCORE_THRESHOLD = 80.0
MODERATE_SCORE_THRESHOLD = 70.0
OOD_PERCENTILE = 95.0
RANDOM_STATE = 42

# 拒识机制默认阈值（也可在界面中动态调整）
DEFAULT_REJECT_SCORE_THRESHOLD = 70.0
DEFAULT_REJECT_DISTANCE_RATIO = 1.25
DEFAULT_REJECT_ON_CENTROID_MISMATCH = True

# Plotly 固定类别颜色（便于每张图保持一致）
CLASS_COLOR_MAP = {
    "CTC": "#1f77b4",   # blue
    "DOX": "#d62728",   # red
    "OTC": "#17becf",   # cyan
    "TC":  "#e377c2",   # pink
}
DEFAULT_PLOTLY_COLORS = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
]

# ============================================================
# 3. 辅助函数
# ============================================================
def clean_to_english(text):
    """尽量从列名/标签中提取英文，避免 Matplotlib 中文字体缺失。"""
    text = str(text).strip()
    match = re.search(r"\(([A-Za-z0-9_\-\s\.]+)\)", text)
    if match:
        return match.group(1).strip()

    text = (
        text.replace("Δ", "Delta_")
        .replace("°", "deg")
        .replace("₀", "0")
    )
    ascii_str = re.sub(r"[^\x00-\x7F]+", "", text).strip(" _-")
    if ascii_str:
        return ascii_str

    # 对纯中文类别（例如“甘氨酸”“半胱氨酸”）保留原标签。
    # Matplotlib 字体列表中已加入常见中文字体作为回退。
    return text.strip() if text.strip() else "Sample"


def get_class_color(class_name, index=0):
    return CLASS_COLOR_MAP.get(
        str(class_name),
        DEFAULT_PLOTLY_COLORS[index % len(DEFAULT_PLOTLY_COLORS)]
    )


def aligned_predict_proba(model, X_scaled, classes):
    """将不同分类器 predict_proba 的类别列对齐到统一 classes 顺序。"""
    probs = model.predict_proba(X_scaled)
    out = np.zeros((probs.shape[0], len(classes)), dtype=float)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    for j, c in enumerate(model.classes_):
        if c in class_to_idx:
            out[:, class_to_idx[c]] = probs[:, j]

    return out


def minmax_for_radar(values, mins, maxs):
    """仅用于雷达图显示，不参与模型训练。"""
    values = np.asarray(values, dtype=float)
    mins = np.asarray(mins, dtype=float)
    maxs = np.asarray(maxs, dtype=float)
    denom = maxs - mins
    denom = np.where(denom == 0, 1.0, denom)
    return np.clip((values - mins) / denom, 0.0, 1.0)


def build_estimators(n_neighbors):
    """构建基础分类器。"""
    return {
        "KNN": KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights="distance"
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ),
        "LDA": LinearDiscriminantAnalysis(),
    }


def make_sphere(center, radius, n_u=40, n_v=24):
    """生成 3D 球面坐标，用于 Plotly 95% 类内距离范围显示。"""
    center = np.asarray(center, dtype=float)
    u = np.linspace(0, 2 * np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)

    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def safe_class_sd(X_class):
    """计算类内 SD；避免 SD=0 导致除零。"""
    sd = np.std(X_class, axis=0, ddof=1 if len(X_class) > 1 else 0)
    sd = np.where(~np.isfinite(sd) | (sd == 0), 1e-12, sd)
    return sd


def format_rejection_reason_block(
    rejected,
    ensemble_score,
    reject_score_threshold,
    distance_ratio,
    reject_distance_ratio,
    winner_dist,
    winner_threshold,
    winner,
    nearest_class,
    reject_on_centroid_mismatch,
    class_z,
    channels,
):
    """
    生成面向用户的拒识理由说明。

    注意：逐通道偏离仅作为诊断解释，不额外改变拒识判据。
    """
    if not rejected:
        return ""

    reasons = []

    # 1) 综合识别得分不足
    if ensemble_score < float(reject_score_threshold):
        gap = float(reject_score_threshold) - ensemble_score
        reasons.append(
            f"1. **候选得分不足**：最高候选类别 **{winner}** 的 Soft-Voting 得分为 "
            f"`{ensemble_score:.1f}%`，低于接受阈值 `{float(reject_score_threshold):.1f}%` "
            f"（低 `{gap:.1f}` 个百分点）。这表示多个分类器对该类别的支持不够一致或不够强。"
        )

    # 2) 分布外
    if distance_ratio > float(reject_distance_ratio):
        excess = distance_ratio / float(reject_distance_ratio) if float(reject_distance_ratio) > 0 else np.inf
        reasons.append(
            f"2. **超出已知类分布范围**：样品到 **{winner}** 类中心的标准化距离为 "
            f"`{winner_dist:.2f}`，该类训练样本的 {OOD_PERCENTILE:.0f}% 典型距离阈值为 "
            f"`{winner_threshold:.2f}`；距离比为 `{distance_ratio:.2f}`，高于拒识阈值 "
            f"`{float(reject_distance_ratio):.2f}`（约为该拒识边界的 `{excess:.2f}` 倍）。"
        )

    # 3) 类中心冲突
    if bool(reject_on_centroid_mismatch) and nearest_class != winner:
        reasons.append(
            f"3. **分类结果与特征空间位置不一致**：Soft-Voting 的最高候选类别是 **{winner}**，"
            f"但三维标准化特征空间中最近的类别中心是 **{nearest_class}**。因此模型判定与空间结构存在冲突。"
        )

    # 4) 主要异常通道（解释性信息，不作为新增触发条件）
    abs_z = np.abs(np.asarray(class_z, dtype=float))
    order = np.argsort(abs_z)[::-1]
    abnormal = []
    for idx in order:
        z = float(class_z[idx])
        # ≥2 SD 才列为明显偏离；若都不足2，则至少列出偏离最大的通道
        if abs(z) >= 2.0:
            direction = "高于" if z > 0 else "低于"
            abnormal.append(
                f"**{channels[idx]}**：{direction} {winner} 类均值约 `{abs(z):.2f} SD`"
            )

    if not abnormal and len(order) > 0:
        idx = int(order[0])
        z = float(class_z[idx])
        direction = "高于" if z > 0 else "低于"
        abnormal.append(
            f"**{channels[idx]}**：{direction} {winner} 类均值约 `{abs(z):.2f} SD`（三通道中偏离最大）"
        )

    if abnormal:
        reasons.append(
            "4. **主要偏离通道（辅助解释）**：" + "；".join(abnormal) +
            "。这一项用于解释样品为什么可能落在已知类分布之外，本身不作为额外拒识条件。"
        )

    return "### ⛔ 拒识理由\n" + "\n\n".join(reasons)


# ============================================================
# 4. 默认演示数据
# ============================================================
default_template = [
    ["TC", 1.65, 4.20, 1.25],
    ["TC", 1.70, 4.10, 1.30],
    ["TC", 1.60, 4.30, 1.20],
    ["CTC", 1.45, 1.30, 2.90],
    ["CTC", 1.40, 1.25, 2.85],
    ["CTC", 1.50, 1.35, 2.95],
    ["OTC", 1.25, 2.60, 1.70],
    ["OTC", 1.30, 2.55, 1.75],
    ["OTC", 1.20, 2.65, 1.65],
    ["DOX", 0.85, 3.10, 2.30],
    ["DOX", 0.90, 3.15, 2.25],
    ["DOX", 0.80, 3.05, 2.35],
]

initial_df = pd.DataFrame(
    default_template,
    columns=["Analyte", "A652", "I_ratio", "Delta_T"]
)

# 全局状态：训练完成后存储模型和统计量
model_state = {}

# 最近一次盲样识别状态：用于导出当前结果 PDF
latest_prediction_state = {}


# ============================================================
# 5. 训练引擎
# ============================================================
def train_on_user_data(df):
    global model_state, latest_prediction_state
    latest_prediction_state = {}

    if df is None:
        return "❌ 没有数据。", None, None, None, initial_df

    try:
        df = pd.DataFrame(df).copy()
    except Exception as e:
        return f"❌ 无法转换表格：{e}", None, None, None, initial_df

    # 删除空行
    df = df.dropna(how="all").reset_index(drop=True)

    if len(df) < 4:
        return "❌ 有效样本太少。", None, None, None, df

    label_col = df.columns[0]
    feature_cols_raw = [c for c in df.columns if c != label_col]

    if not (2 <= len(feature_cols_raw) <= 5):
        return (
            f"❌ 当前模型要求选择 2–5 个传感特征通道；目前检测到 {len(feature_cols_raw)} 个。",
            None, None, None, df
        )

    try:
        # 仅对关键列 dropna，避免字符串空值/无效值混入
        work = df[[label_col] + feature_cols_raw].copy().dropna().reset_index(drop=True)
        X = work[feature_cols_raw].to_numpy(dtype=float)
        y = np.array([
            clean_to_english(v)
            for v in work[label_col].astype(str).values
        ])
        feature_cols = [clean_to_english(c) for c in feature_cols_raw]
        df = work
    except Exception as e:
        return f"❌ 数据格式错误：{e}", None, None, None, df

    if not np.isfinite(X).all():
        return "❌ 数据中存在 NaN / Inf。", None, None, None, df

    classes = sorted(np.unique(y).tolist())
    if len(classes) < 2:
        return "❌ 至少需要 2 个类别。", None, None, None, df

    class_counts = {c: int(np.sum(y == c)) for c in classes}
    min_class_count = min(class_counts.values())
    max_class_count = max(class_counts.values())
    duplicate_count = int(work.duplicated().sum())

    if min_class_count < 2:
        return "❌ 每个类别至少需要 2 个样品。", None, None, None, df

    # 最多 5 折；若某类少于 5 个则自动降低折数
    cv_splits = min(5, min_class_count)
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # KNN 邻居数不要过大
    n_neighbors = max(1, min(5, min_class_count - 1))
    candidate_estimators = build_estimators(n_neighbors)

    # 训练集质量提示：不阻止合法的小样本实验，但避免把高分误解为充分验证。
    quality_notes = []
    if min_class_count < 5:
        quality_notes.append(
            f"⚠️ **小样本提示**：最少类别只有 `{min_class_count}` 个样品，因此当前使用 "
            f"`{cv_splits}` 折交叉验证。建议每类至少收集 5 个相互独立的实验批次后，"
            "再将结果用于正式结论。"
        )
    if min_class_count / max_class_count < 0.60:
        quality_notes.append(
            f"⚠️ **类别不平衡提示**：最大/最小类别样本数为 `{max_class_count}/{min_class_count}`。"
            "后续补样时应优先补充样本较少的类别。"
        )
    if duplicate_count:
        quality_notes.append(
            f"⚠️ **重复记录提示**：发现 `{duplicate_count}` 行类别与所选通道完全相同的记录。"
            "若它们不是有意保留的平行测定，建议核对后再训练。"
        )
    if not quality_notes:
        quality_notes.append(
            "✅ **数据检查**：各类别至少有 5 个样品，未发现完全相同的类别-通道记录。"
        )
    quality_notes.append(
        "ℹ️ 交叉验证只在样本相互独立时才具有代表性；同一批次的重复测定应避免同时分到训练集和验证集。"
    )

    # --------------------------------------------------------
    # 5.1 各模型交叉验证
    # StandardScaler 必须放在 Pipeline 内，以防 CV 数据泄漏
    # --------------------------------------------------------
    valid_estimators = {}
    cv_results = {}

    for name, estimator in candidate_estimators.items():
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", clone(estimator)),
        ])

        try:
            scores = cross_val_score(
                pipe,
                X,
                y,
                cv=cv,
                scoring="accuracy"
            )
            cv_results[name] = {
                "mean": float(scores.mean() * 100),
                "std": float(scores.std() * 100),
            }
            valid_estimators[name] = clone(estimator)
        except Exception as e:
            print(f"[Warning] {name} skipped: {e}")

    if not valid_estimators:
        return "❌ 所有分类模型都无法训练，请检查数据。", None, None, None, df

    # --------------------------------------------------------
    # 5.2 Soft-Voting Ensemble + OOF 混淆矩阵
    # --------------------------------------------------------
    aliases = {
        "KNN": "knn",
        "SVM": "svm",
        "Random Forest": "rf",
        "LDA": "lda",
    }

    voting_estimators = [
        (aliases[name], clone(estimator))
        for name, estimator in valid_estimators.items()
    ]

    ensemble = VotingClassifier(
        estimators=voting_estimators,
        voting="soft"
    )

    ensemble_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ensemble", ensemble),
    ])

    try:
        ens_scores = cross_val_score(
            ensemble_pipe,
            X,
            y,
            cv=cv,
            scoring="accuracy"
        )
        ens_cv_mean = float(ens_scores.mean() * 100)
        ens_cv_std = float(ens_scores.std() * 100)

        oof_pred = cross_val_predict(
            ensemble_pipe,
            X,
            y,
            cv=cv,
            method="predict"
        )
    except Exception as e:
        return f"❌ Ensemble 交叉验证失败：{e}", None, None, None, df

    cv_results["Ensemble"] = {
        "mean": ens_cv_mean,
        "std": ens_cv_std,
    }

    oof_cm = confusion_matrix(y, oof_pred, labels=classes)
    oof_acc = float(accuracy_score(y, oof_pred) * 100)

    # --------------------------------------------------------
    # 5.3 用全部训练数据拟合最终在线模型
    # --------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    fitted_models = {}
    for name, estimator in valid_estimators.items():
        try:
            fitted_models[name] = clone(estimator).fit(X_scaled, y)
        except Exception as e:
            print(f"[Warning] Final fit failed for {name}: {e}")

    if not fitted_models:
        return "❌ 最终模型拟合失败。", None, None, None, df

    # 训练集重预测：只作为拟合参考，不作为泛化证据
    train_prob_list = [
        aligned_predict_proba(m, X_scaled, classes)
        for m in fitted_models.values()
    ]
    train_probs = np.mean(train_prob_list, axis=0)
    train_pred = np.array(classes)[np.argmax(train_probs, axis=1)]
    train_acc = float(accuracy_score(y, train_pred) * 100)

    # --------------------------------------------------------
    # 5.4 PCA：仅用于训练数据总体结构可视化
    # --------------------------------------------------------
    pca = PCA(n_components=2)
    pca_2d = pca.fit_transform(X_scaled)
    var_pc1, var_pc2 = pca.explained_variance_ratio_[:2] * 100

    # 3D 可视化：
    # - 3 个通道：直接显示三维标准化原始特征空间；
    # - 2 个通道：嵌入 z=0 平面；
    # - 4–5 个通道：使用 PCA 前 3 主成分显示，拒识距离仍在完整所选通道空间计算。
    if X_scaled.shape[1] > 3:
        pca_3d = PCA(n_components=3)
        pca_3d_coords = pca_3d.fit_transform(X_scaled)
        pca_3d_var = pca_3d.explained_variance_ratio_[:3] * 100
    else:
        pca_3d = None
        pca_3d_coords = None
        pca_3d_var = None

    # --------------------------------------------------------
    # 5.5 类中心、95% 类内欧氏距离阈值、类内原始均值与 SD
    # --------------------------------------------------------
    class_templates = {}
    class_centers = {}
    class_thresholds = {}
    class_raw_stats = {}

    for c in classes:
        mask = (y == c)
        Xc_raw = X[mask]
        Xc_scaled = X_scaled[mask]

        raw_mean = np.mean(Xc_raw, axis=0)
        raw_sd = safe_class_sd(Xc_raw)

        center = np.mean(Xc_scaled, axis=0)
        dists = np.linalg.norm(Xc_scaled - center, axis=1)
        threshold = float(np.percentile(dists, OOD_PERCENTILE))

        class_templates[c] = raw_mean
        class_centers[c] = center
        class_thresholds[c] = max(threshold, 1e-8)
        class_raw_stats[c] = {
            "mean": raw_mean,
            "sd": raw_sd,
        }

    feature_mins = X.min(axis=0)
    feature_maxs = X.max(axis=0)

    rf_model = fitted_models.get("Random Forest")
    if rf_model is not None and hasattr(rf_model, "feature_importances_"):
        importances = rf_model.feature_importances_
    else:
        importances = np.ones(len(feature_cols)) / len(feature_cols)

    # --------------------------------------------------------
    # 5.6 保存训练状态
    # --------------------------------------------------------
    model_state = {
        "trained": True,
        "classes": classes,
        "feature_cols": feature_cols,
        "X_raw": X,
        "X_scaled": X_scaled,
        "y": y,
        "scaler": scaler,
        "pca": pca,
        "pca_2d": pca_2d,
        "pca_3d": pca_3d,
        "pca_3d_coords": pca_3d_coords,
        "pca_3d_var": pca_3d_var,
        "var_pc1": float(var_pc1),
        "var_pc2": float(var_pc2),
        "models": fitted_models,
        "class_templates": class_templates,
        "class_centers": class_centers,
        "class_thresholds": class_thresholds,
        "class_raw_stats": class_raw_stats,
        "feature_mins": feature_mins,
        "feature_maxs": feature_maxs,
        "cv_results": cv_results,
        "cv_splits": cv_splits,
        "ens_cv_mean": ens_cv_mean,
        "ens_cv_std": ens_cv_std,
        "oof_cm": oof_cm,
        "oof_acc": oof_acc,
        "train_acc": train_acc,
        "importances": importances,
        "class_counts": class_counts,
        "quality_notes": quality_notes,
    }

    # ========================================================
    # 看板 1：PCA + 特征重要性
    # ========================================================
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    mpl_colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))

    for idx, c in enumerate(classes):
        mask = (y == c)
        ax1.scatter(
            pca_2d[mask, 0],
            pca_2d[mask, 1],
            label=c,
            color=mpl_colors[idx],
            s=50,
            alpha=0.72,
            edgecolors="k",
            linewidths=0.3
        )

    ax1.set_title(
        f"Learned PCA Space ({len(df)} samples)",
        fontweight="bold"
    )
    ax1.set_xlabel(f"PC1 ({var_pc1:.2f}%)")
    ax1.set_ylabel(f"PC2 ({var_pc2:.2f}%)")
    ax1.legend(fontsize=8)
    ax1.grid(True, linestyle=":", alpha=0.55)

    imp_pct = importances * 100
    ax2.barh(
        feature_cols,
        imp_pct,
        alpha=0.85,
        edgecolor="black"
    )
    ax2.set_title("Feature Importance (Random Forest)", fontweight="bold")
    ax2.set_xlabel("Importance Weight (%)")

    for i, v in enumerate(imp_pct):
        ax2.text(v + 0.8, i, f"{v:.1f}%", va="center", fontweight="bold")

    ax2.set_xlim(0, max(imp_pct) + 18)
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    fig1.tight_layout()

    # ========================================================
    # 看板 2：CV + OOF 混淆矩阵
    # ========================================================
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(13, 4.6))

    model_names = list(cv_results.keys())
    means = [cv_results[n]["mean"] for n in model_names]
    stds = [cv_results[n]["std"] for n in model_names]
    xpos = np.arange(len(model_names))

    ax3.bar(
        xpos,
        means,
        yerr=stds,
        capsize=5,
        alpha=0.85,
        edgecolor="black"
    )
    ax3.set_xticks(xpos)
    ax3.set_xticklabels(model_names, rotation=10)
    ax3.set_ylabel(f"{cv_splits}-Fold CV Accuracy (%)")
    ax3.set_ylim(max(0, min(means) - 20), 105)
    ax3.set_title("Cross-Validation Performance", fontweight="bold")
    ax3.grid(axis="y", linestyle=":", alpha=0.55)

    for i, v in enumerate(means):
        ax3.text(
            i,
            min(102, v + 1.3),
            f"{v:.1f}%",
            ha="center",
            fontweight="bold"
        )

    # 按真实类别（行）归一化：1.00 表示该真实类别有 100% 被预测到对应列
    row_sums = oof_cm.sum(axis=1, keepdims=True)
    oof_cm_norm = np.divide(
        oof_cm.astype(float),
        row_sums,
        out=np.zeros_like(oof_cm, dtype=float),
        where=row_sums != 0
    )

    im = ax4.imshow(
        oof_cm_norm,
        cmap="Blues",
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0
    )
    ax4.set_xticks(range(len(classes)))
    ax4.set_yticks(range(len(classes)))
    ax4.set_xticklabels(classes, rotation=25, ha="right")
    ax4.set_yticklabels(classes)
    ax4.set_xlabel("Predicted Class")
    ax4.set_ylabel("True Class")
    ax4.set_title(
        f"{cv_splits}-Fold OOF Ensemble Confusion Matrix\n"
        f"Accuracy = {oof_acc:.1f}%  |  1.00 = 100%",
        fontweight="bold"
    )

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = oof_cm_norm[i, j]
            ax4.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if val > 0.50 else "black",
                fontweight="bold"
            )

    cbar = fig2.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized proportion (1 = 100%)")
    fig2.tight_layout()

    # ========================================================
    # 看板 3：HCA
    # ========================================================
    fig3, ax5 = plt.subplots(figsize=(9, 4.6))
    class_means_scaled = np.array([class_centers[c] for c in classes])

    Z = linkage(
        class_means_scaled,
        method="ward",
        metric="euclidean"
    )
    dendrogram(Z, labels=classes, ax=ax5)
    ax5.set_title(
        "Hierarchical Cluster Analysis (HCA Dendrogram)",
        fontweight="bold"
    )
    ax5.set_ylabel("Ward Distance in Standardized Feature Space")
    ax5.grid(axis="y", linestyle=":", alpha=0.55)
    fig3.tight_layout()

    # ========================================================
    # 训练报告
    # ========================================================
    class_count_text = ", ".join(
        [f"{c}: {class_counts[c]}" for c in classes]
    )

    rows = [
        "| Model | CV Accuracy | SD |",
        "|---|---:|---:|",
    ]
    for name in model_names:
        rows.append(
            f"| {name} | {cv_results[name]['mean']:.1f}% | "
            f"{cv_results[name]['std']:.1f}% |"
        )
    cv_table = "\n".join(rows)

    report = f"""### 🎉 模型训练完成
* **样本数**：`{len(df)}`
* **类别**：`{len(classes)}` 种（{', '.join(classes)}）
* **各类样本数**：{class_count_text}
* **传感通道**：{', '.join(feature_cols)}
* **Soft-Voting {cv_splits} 折 CV Accuracy**：**{ens_cv_mean:.1f} ± {ens_cv_std:.1f}%**
* **OOF 总体准确率**：**{oof_acc:.1f}%**
* **训练集重预测准确率**：`{train_acc:.1f}%`（仅反映拟合，不作为未知样泛化证据）

{cv_table}

> 交叉验证时 `StandardScaler` 在每一折内部重新拟合，因此避免了预处理阶段的数据泄漏。

#### 🧭 数据质量与结果解读
{"\n\n".join(quality_notes)}
"""

    return report, fig1, fig2, fig3, df


# ============================================================
# 6. 文件上传
# ============================================================
def handle_file_upload_and_train(file):
    if file is None:
        return "⚠️ 未选择文件。", None, None, None, initial_df

    try:
        path = file.name if hasattr(file, "name") else str(file)

        if path.lower().endswith(".csv"):
            new_df = pd.read_csv(path)
        elif path.lower().endswith(".xlsx"):
            new_df = pd.read_excel(path)
        else:
            return "❌ 仅支持 CSV / XLSX。", None, None, None, initial_df

        return train_on_user_data(new_df)

    except Exception as e:
        return f"❌ 文件读取失败：{e}", None, None, None, initial_df



def get_visual_3d_projection(sample_scaled=None):
    """
    返回用于显示的三维坐标。

    OOD / 拒识始终使用完整“所选通道”的标准化空间计算。
    这里仅负责可视化：
      - 2 通道：z=0 平面；
      - 3 通道：直接 z-score 三维空间；
      - 4–5 通道：PCA 3D 投影。
    """
    X_scaled = model_state["X_scaled"]
    y = model_state["y"]
    classes = model_state["classes"]
    channels = model_state["feature_cols"]
    n_features = X_scaled.shape[1]

    if n_features == 2:
        coords = np.column_stack([
            X_scaled[:, 0],
            X_scaled[:, 1],
            np.zeros(len(X_scaled))
        ])
        sample_coord = None
        if sample_scaled is not None:
            sample_coord = np.array([
                sample_scaled[0], sample_scaled[1], 0.0
            ], dtype=float)
        axis_titles = [
            f"z({channels[0]})",
            f"z({channels[1]})",
            "Visualization plane"
        ]
        mode_label = "2-channel standardized plane"

    elif n_features == 3:
        coords = np.asarray(X_scaled, dtype=float)
        sample_coord = (
            np.asarray(sample_scaled, dtype=float)
            if sample_scaled is not None else None
        )
        axis_titles = [
            f"z({channels[0]})",
            f"z({channels[1]})",
            f"z({channels[2]})"
        ]
        mode_label = "3-channel standardized sensor space"

    else:
        pca_3d = model_state["pca_3d"]
        coords = model_state["pca_3d_coords"]
        sample_coord = None
        if sample_scaled is not None:
            sample_coord = pca_3d.transform(
                np.asarray(sample_scaled, dtype=float).reshape(1, -1)
            )[0]

        var = model_state["pca_3d_var"]
        axis_titles = [
            f"PC1 ({var[0]:.1f}%)",
            f"PC2 ({var[1]:.1f}%)",
            f"PC3 ({var[2]:.1f}%)"
        ]
        mode_label = "PCA 3D projection of selected channels"

    centers = {}
    thresholds = {}
    for c in classes:
        mask = (y == c)
        center = np.mean(coords[mask], axis=0)
        centers[c] = center
        d = np.linalg.norm(coords[mask] - center, axis=1)
        thresholds[c] = max(
            float(np.percentile(d, OOD_PERCENTILE)),
            1e-8
        )

    return {
        "coords": coords,
        "sample": sample_coord,
        "centers": centers,
        "thresholds": thresholds,
        "axis_titles": axis_titles,
        "mode_label": mode_label,
        "n_features": n_features,
    }



# ============================================================
# 7. Plotly 交互式 3D 图
# ============================================================
def make_interactive_3d_plot(sample_raw, sample_scaled, winner, rejected=False):
    """
    可拖动交互式 3D：
    - 2 通道：二维标准化平面嵌入 3D；
    - 3 通道：直接显示三维标准化传感空间；
    - 4–5 通道：显示 PCA 3D 投影。

    注意：拒识/OOD 距离始终在完整所选通道标准化空间计算；
    3D 图是可视化辅助。
    """
    X_raw = model_state["X_raw"]
    y = model_state["y"]
    classes = model_state["classes"]
    channels = model_state["feature_cols"]
    raw_stats = model_state["class_raw_stats"]

    proj = get_visual_3d_projection(sample_scaled)
    coords = proj["coords"]
    sample_coord = proj["sample"]
    centers = proj["centers"]
    viz_thresholds = proj["thresholds"]
    axis_titles = proj["axis_titles"]
    mode_label = proj["mode_label"]

    fig = go.Figure()

    # 训练样品
    for idx, c in enumerate(classes):
        mask = (y == c)
        color = get_class_color(c, idx)

        hover_text = []
        raw_rows = X_raw[mask]
        for row in raw_rows:
            values = "<br>".join(
                f"{ch} = {val:.4g}"
                for ch, val in zip(channels, row)
            )
            hover_text.append(
                f"<b>{c}</b><br>{values}<br>"
                f"3D display = ({coords[mask][len(hover_text),0]:.2f}, "
                f"{coords[mask][len(hover_text),1]:.2f}, "
                f"{coords[mask][len(hover_text),2]:.2f})"
            )

        fig.add_trace(go.Scatter3d(
            x=coords[mask, 0],
            y=coords[mask, 1],
            z=coords[mask, 2],
            mode="markers",
            name=c,
            marker=dict(
                size=5.5,
                color=color,
                opacity=0.72,
                line=dict(width=0.4, color="rgba(0,0,0,0.45)")
            ),
            hovertext=hover_text,
            hoverinfo="text"
        ))

    # 各类中心
    for idx, c in enumerate(classes):
        center = centers[c]
        color = get_class_color(c, idx)
        raw_mean = raw_stats[c]["mean"]
        values = "<br>".join(
            f"Mean {ch} = {val:.4g}"
            for ch, val in zip(channels, raw_mean)
        )

        fig.add_trace(go.Scatter3d(
            x=[center[0]],
            y=[center[1]],
            z=[center[2]],
            mode="markers+text",
            text=[c],
            textposition="top center",
            name=f"{c} center",
            showlegend=False,
            marker=dict(
                size=10,
                color=color,
                symbol="circle",
                line=dict(color="black", width=2)
            ),
            hovertext=[
                f"<b>{c} center</b><br>{values}<br>"
                f"3D display = ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})"
            ],
            hoverinfo="text"
        ))

    # 未知样品
    sample_label = "REJECTED / Unknown" if rejected else "Your Sample"
    sample_color = "#FF3B30" if rejected else "#FFD700"
    sample_values = "<br>".join(
        f"{ch} = {val:.4g}"
        for ch, val in zip(channels, sample_raw)
    )

    fig.add_trace(go.Scatter3d(
        x=[sample_coord[0]],
        y=[sample_coord[1]],
        z=[sample_coord[2]],
        mode="markers+text",
        text=[sample_label],
        textposition="top center",
        name=sample_label,
        marker=dict(
            size=13 if rejected else 12,
            color=sample_color,
            symbol="diamond",
            line=dict(color="black", width=3)
        ),
        hovertext=[
            f"<b>Unknown Sample</b><br>{sample_values}<br>"
            f"3D display = ({sample_coord[0]:.2f}, "
            f"{sample_coord[1]:.2f}, {sample_coord[2]:.2f})"
        ],
        hoverinfo="text"
    ))

    # 连接最高候选类别中心
    winner_center = centers[winner]
    winner_index = classes.index(winner)
    winner_color = get_class_color(winner, winner_index)

    fig.add_trace(go.Scatter3d(
        x=[sample_coord[0], winner_center[0]],
        y=[sample_coord[1], winner_center[1]],
        z=[sample_coord[2], winner_center[2]],
        mode="lines",
        name=f"To {winner} center",
        showlegend=False,
        line=dict(color="black", width=5, dash="dash"),
        hoverinfo="skip"
    ))

    # 可视化区域：
    # 3 通道时与完整标准化空间一致；
    # 4–5 通道时仅是 PCA 3D 投影中的典型区域。
    if proj["n_features"] >= 3:
        radius = viz_thresholds[winner]
        sx, sy, sz = make_sphere(winner_center, radius)
        fig.add_trace(go.Surface(
            x=sx, y=sy, z=sz,
            opacity=0.12,
            showscale=False,
            name=f"{winner} projected {OOD_PERCENTILE:.0f}% region",
            showlegend=True,
            hoverinfo="skip",
            colorscale=[[0, winner_color], [1, winner_color]]
        ))
    else:
        radius = 0.0

    all_points = np.vstack([
        coords,
        sample_coord.reshape(1, -1),
        winner_center.reshape(1, -1),
    ])
    mins = all_points.min(axis=0)
    maxs = all_points.max(axis=0)
    ctr = (mins + maxs) / 2
    spans = np.maximum(maxs - mins, 1.0)
    half = max(spans.max() * 0.62, radius * 1.25, 1.0)

    ranges = [
        [ctr[0] - half, ctr[0] + half],
        [ctr[1] - half, ctr[1] + half],
        [ctr[2] - half, ctr[2] + half],
    ]

    fig.update_layout(
        title=(
            f"Interactive 3D — {mode_label}<br>"
            f"Selected channels: {', '.join(channels)}"
        ),
        height=690,
        margin=dict(l=0, r=0, t=72, b=0),
        legend=dict(
            x=0.01, y=0.98,
            bgcolor="rgba(255,255,255,0.78)",
            bordercolor="lightgray",
            borderwidth=1
        ),
        scene=dict(
            xaxis=dict(title=axis_titles[0], range=ranges[0]),
            yaxis=dict(title=axis_titles[1], range=ranges[1]),
            zaxis=dict(title=axis_titles[2], range=ranges[2]),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.55, y=1.45, z=1.15))
        )
    )

    return fig


def make_prediction_detail_plot(sample_raw, winner, ensemble_probs, rejected=False):
    classes = model_state["classes"]
    channels = model_state["feature_cols"]
    mins = model_state["feature_mins"]
    maxs = model_state["feature_maxs"]
    template = model_state["class_templates"][winner]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.7), subplot_kw={"polar": False})

    # Matplotlib 不能直接在同一个 subplots 调用里只让一个轴 polar，
    # 因此删除左轴后重建为 polar。
    fig.delaxes(ax1)
    ax1 = fig.add_subplot(1, 2, 1, polar=True)

    # -------------------- Radar --------------------
    num_ch = len(channels)
    angles = np.linspace(0, 2 * np.pi, num_ch, endpoint=False).tolist()
    angles += angles[:1]

    template_norm = minmax_for_radar(template, mins, maxs)
    sample_norm = minmax_for_radar(sample_raw, mins, maxs)

    template_plot = template_norm.tolist() + [template_norm[0]]
    sample_plot = sample_norm.tolist() + [sample_norm[0]]

    ax1.plot(
        angles,
        template_plot,
        linewidth=2.0,
        linestyle="--",
        label=f"{winner} Mean"
    )
    ax1.plot(
        angles,
        sample_plot,
        linewidth=2.2,
        label="Current Sample"
    )
    ax1.fill(angles, sample_plot, alpha=0.20)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(channels, fontsize=9)
    ax1.set_ylim(0, 1.05)
    ax1.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax1.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7)
    ax1.set_title(
        "Normalized Fingerprint Comparison",
        fontweight="bold",
        pad=16
    )
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.20, -0.08), fontsize=8)

    # -------------------- Candidate scores --------------------
    bars = ax2.bar(
        classes,
        ensemble_probs * 100,
        alpha=0.88,
        edgecolor="black"
    )
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Ensemble Classification Score (%)")
    ax2.set_title("Candidate Ensemble Scores" + (" — REJECTED" if rejected else ""), fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.55)

    for bar in bars:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )

    fig.tight_layout()
    return fig


# ============================================================
# 9. 未知样在线预测
# ============================================================
def predict_sample_values(sample_values, enable_rejection=True,
                          reject_score_threshold=DEFAULT_REJECT_SCORE_THRESHOLD,
                          reject_distance_ratio=DEFAULT_REJECT_DISTANCE_RATIO,
                          reject_on_centroid_mismatch=DEFAULT_REJECT_ON_CENTROID_MISMATCH):
    """对任意 2–5 个已训练通道进行未知样预测。"""
    global latest_prediction_state

    if not model_state.get("trained", False):
        return "⚠️ 请先完成模型训练。", None, None

    try:
        sample = np.asarray(sample_values, dtype=float).reshape(-1)
    except Exception:
        return "❌ 请输入有效数字。", None, None

    channels = model_state["feature_cols"]
    if len(sample) != len(channels):
        return (
            f"❌ 当前模型使用 {len(channels)} 个通道（{', '.join(channels)}），"
            f"但收到 {len(sample)} 个测试值。请重新训练或检查通道选择。",
            None, None
        )

    if not np.isfinite(sample).all():
        return "❌ 输入包含 NaN / Inf。", None, None

    classes = model_state["classes"]
    scaler = model_state["scaler"]
    models = model_state["models"]
    sample_scaled = scaler.transform(sample.reshape(1, -1))[0]

    # 各模型 Soft-Voting
    per_model_probs = {}
    prob_list = []
    for name, model in models.items():
        p = aligned_predict_proba(
            model,
            sample_scaled.reshape(1, -1),
            classes
        )[0]
        per_model_probs[name] = p
        prob_list.append(p)

    ensemble_probs = np.mean(np.vstack(prob_list), axis=0)
    winner_idx = int(np.argmax(ensemble_probs))
    winner = classes[winner_idx]
    ensemble_score = float(ensemble_probs[winner_idx] * 100)

    # OOD：完整所选通道标准化空间
    centroid_distances = {
        c: float(np.linalg.norm(
            sample_scaled - model_state["class_centers"][c]
        ))
        for c in classes
    }
    nearest_class = min(centroid_distances, key=centroid_distances.get)
    winner_dist = centroid_distances[winner]
    winner_threshold = model_state["class_thresholds"][winner]
    distance_ratio = (
        winner_dist / winner_threshold
        if winner_threshold > 0 else np.inf
    )
    is_ood = winner_dist > winner_threshold
    centroid_consistent = (nearest_class == winner)

    # 可靠性
    if is_ood:
        reliability = "Low"
    elif ensemble_score >= HIGH_SCORE_THRESHOLD and centroid_consistent:
        reliability = "High"
    elif ensemble_score >= MODERATE_SCORE_THRESHOLD and centroid_consistent:
        reliability = "Moderate"
    else:
        reliability = "Low"

    # 拒识
    reject_reasons = []
    if bool(enable_rejection):
        if ensemble_score < float(reject_score_threshold):
            reject_reasons.append(
                f"综合识别得分 {ensemble_score:.1f}% < "
                f"拒识阈值 {float(reject_score_threshold):.1f}%"
            )
        if distance_ratio > float(reject_distance_ratio):
            reject_reasons.append(
                f"到候选类别中心的距离比 {distance_ratio:.2f} > "
                f"拒识阈值 {float(reject_distance_ratio):.2f}"
            )
        if bool(reject_on_centroid_mismatch) and not centroid_consistent:
            reject_reasons.append(
                f"候选类别 {winner} 与最近类别中心 {nearest_class} 不一致"
            )

    rejected = bool(enable_rejection) and len(reject_reasons) > 0
    final_decision = "REJECTED / Unknown" if rejected else winner
    if rejected:
        reliability = "Rejected"

    # 逐通道偏离
    raw_mean = model_state["class_raw_stats"][winner]["mean"]
    raw_sd = model_state["class_raw_stats"][winner]["sd"]
    class_z = (sample - raw_mean) / raw_sd

    rejection_reason_block = format_rejection_reason_block(
        rejected=rejected,
        ensemble_score=ensemble_score,
        reject_score_threshold=reject_score_threshold,
        distance_ratio=distance_ratio,
        reject_distance_ratio=reject_distance_ratio,
        winner_dist=winner_dist,
        winner_threshold=winner_threshold,
        winner=winner,
        nearest_class=nearest_class,
        reject_on_centroid_mismatch=reject_on_centroid_mismatch,
        class_z=class_z,
        channels=channels,
    )

    feature_rows = [
        "| Channel | Unknown | " + f"{winner} Mean" +
        " | " + f"{winner} SD" + " | Deviation (SD) |",
        "|---|---:|---:|---:|---:|",
    ]
    for i, ch in enumerate(channels):
        feature_rows.append(
            f"| {ch} | {sample[i]:.4g} | {raw_mean[i]:.4g} | "
            f"{raw_sd[i]:.4g} | **{class_z[i]:+.2f}** |"
        )
    feature_table = "\n".join(feature_rows)

    # 模型概率表
    table_lines = [
        "| Model | " + " | ".join(classes) + " | Prediction |",
        "|---|" + "---:|" * len(classes) + "---|",
    ]
    for name, p in per_model_probs.items():
        pred = classes[int(np.argmax(p))]
        vals = " | ".join(f"{100*x:.1f}%" for x in p)
        table_lines.append(f"| {name} | {vals} | **{pred}** |")

    ens_vals = " | ".join(f"{100*x:.1f}%" for x in ensemble_probs)
    table_lines.append(
        f"| **Ensemble** | {ens_vals} | **{winner}** |"
    )
    prob_table = "\n".join(table_lines)

    alerts = []
    if is_ood:
        alerts.append(
            f"⚠️ **分布外警告**：样品到 **{winner}** 类中心的完整所选通道"
            f"标准化距离为 `{winner_dist:.2f}`，超过训练样本 "
            f"{OOD_PERCENTILE:.0f}% 距离阈值 `{winner_threshold:.2f}`；"
            f"距离比 = `{distance_ratio:.2f}`。"
        )
    if not centroid_consistent:
        alerts.append(
            f"⚠️ **模型-空间不一致**：Soft-Voting 预测为 **{winner}**，"
            f"但完整所选通道空间最近类别中心为 **{nearest_class}**。"
        )
    if ensemble_score < MODERATE_SCORE_THRESHOLD:
        alerts.append(
            f"⚠️ **综合识别得分低于 {MODERATE_SCORE_THRESHOLD:.0f}%**，"
            "建议复测或暂按不确定样品处理。"
        )
    if rejected:
        alerts.insert(
            0,
            "⛔ **已触发拒识**：该样品不会被强制归入已知类别；"
            "具体原因见下方“拒识理由”。"
        )

    alert_text = "\n\n".join(alerts) if alerts else \
        "✅ 未发现明显分布外、类别中心冲突或低综合得分。"

    if rejected:
        next_step_advice = (
            "⛔ **建议下一步**：先复测该盲样；若复测结果仍触发拒识，"
            "请考虑它是否属于未覆盖的新类别、混合样或异常实验批次，而不是强制归类。"
        )
    elif reliability == "High":
        next_step_advice = (
            "✅ **建议下一步**：该结果可作为当前模型覆盖范围内的高可信候选；"
            "正式检测仍建议结合平行实验和实验室质量控制样确认。"
        )
    else:
        next_step_advice = (
            "⚠️ **建议下一步**：结果未被拒识，但置信度有限；建议复测并与候选类别的"
            "标准样或其他表征结果交叉确认。"
        )

    input_signal_text = "；".join(
        f"{ch} = `{val:.6g}`"
        for ch, val in zip(channels, sample)
    )

    decision_icon = "⛔" if rejected else "✅"
    report = f"""### 🎯 盲样智能识别结果
* **最终输出**：{decision_icon} **【 {final_decision} 】**
* **最高候选类别**：**{winner}**
* **训练/测试所用通道**：**{', '.join(channels)}**
* **Soft-Voting 综合识别得分**：`{ensemble_score:.1f}%`
* **可靠性等级**：**{reliability}**
* **拒识机制**：{'已启用' if bool(enable_rejection) else '未启用'}
* **当前拒识阈值**：候选得分 ≥ `{float(reject_score_threshold):.1f}%`；距离比 ≤ `{float(reject_distance_ratio):.2f}`；类别中心一致性 = `{'要求一致' if bool(reject_on_centroid_mismatch) else '不强制'}`
* **完整所选通道空间最近类别中心**：**{nearest_class}**
* **输入实测信号**：{input_signal_text}
* **到预测类别中心距离**：`{winner_dist:.2f}`；{OOD_PERCENTILE:.0f}% 阈值 = `{winner_threshold:.2f}`；距离比 = `{distance_ratio:.2f}`

{alert_text}

{next_step_advice}

{rejection_reason_block}

#### 🔬 与预测类别均值的逐通道比较
{feature_table}

#### 🤖 各模型输出
{prob_table}

> **拒识距离的计算空间**：始终使用训练时勾选的全部通道进行 StandardScaler 标准化后计算。若选择 4–5 个通道，网页中的 3D 图采用 PCA 3D 投影，仅用于直观显示，不替代完整多维拒识距离。

> “综合识别得分”是各分类器 `predict_proba()` 的等权 Soft-Voting 结果，用于候选类别排序；不等同于经过严格概率校准后的真实统计概率。
"""

    interactive_3d = make_interactive_3d_plot(
        sample_raw=sample,
        sample_scaled=sample_scaled,
        winner=winner,
        rejected=rejected
    )
    detail_fig = make_prediction_detail_plot(
        sample_raw=sample,
        winner=winner,
        ensemble_probs=ensemble_probs,
        rejected=rejected
    )

    latest_prediction_state = {
        "generated_at": datetime.now(),
        "sample_raw": sample.copy(),
        "sample_scaled": sample_scaled.copy(),
        "channels": list(channels),
        "classes": list(classes),
        "winner": winner,
        "final_decision": final_decision,
        "rejected": bool(rejected),
        "ensemble_score": float(ensemble_score),
        "reliability": reliability,
        "enable_rejection": bool(enable_rejection),
        "reject_score_threshold": float(reject_score_threshold),
        "reject_distance_ratio": float(reject_distance_ratio),
        "reject_on_centroid_mismatch": bool(reject_on_centroid_mismatch),
        "nearest_class": nearest_class,
        "winner_dist": float(winner_dist),
        "winner_threshold": float(winner_threshold),
        "distance_ratio": float(distance_ratio),
        "centroid_consistent": bool(centroid_consistent),
        "is_ood": bool(is_ood),
        "raw_mean": np.asarray(raw_mean, dtype=float).copy(),
        "raw_sd": np.asarray(raw_sd, dtype=float).copy(),
        "class_z": np.asarray(class_z, dtype=float).copy(),
        "per_model_probs": {
            name: np.asarray(p, dtype=float).copy()
            for name, p in per_model_probs.items()
        },
        "ensemble_probs": np.asarray(ensemble_probs, dtype=float).copy(),
        "reject_reasons": list(reject_reasons),
        "alerts": list(alerts),
    }

    return report, interactive_3d, detail_fig


def predict_new_sample(ch1_val, ch2_val, ch3_val,
                       enable_rejection=True,
                       reject_score_threshold=DEFAULT_REJECT_SCORE_THRESHOLD,
                       reject_distance_ratio=DEFAULT_REJECT_DISTANCE_RATIO,
                       reject_on_centroid_mismatch=DEFAULT_REJECT_ON_CENTROID_MISMATCH):
    """保留四环素三通道接口。"""
    return predict_sample_values(
        [ch1_val, ch2_val, ch3_val],
        enable_rejection,
        reject_score_threshold,
        reject_distance_ratio,
        reject_on_centroid_mismatch
    )


# ============================================================
# 9.5 快捷模拟盲样生成器
# ============================================================
def generate_simulated_sample(class_name):
    """
    根据当前训练数据中指定类别的联合多通道分布，
    随机生成一组新的模拟盲样，不直接复制训练样本。
    """
    if not model_state.get("trained", False):
        raise gr.Error("请先完成训练，再生成模拟盲样。")

    classes = model_state["classes"]
    if class_name not in classes:
        raise gr.Error(
            f"当前训练数据中没有类别 {class_name}。已有类别：{', '.join(classes)}"
        )

    X_raw = model_state["X_raw"]
    y = model_state["y"]
    scaler = model_state["scaler"]
    center = model_state["class_centers"][class_name]
    threshold = model_state["class_thresholds"][class_name]
    n_features = X_raw.shape[1]

    Xc = X_raw[y == class_name]
    mean = np.mean(Xc, axis=0)
    sd = safe_class_sd(Xc)

    class_min = np.min(Xc, axis=0)
    class_max = np.max(Xc, axis=0)
    class_range = np.maximum(class_max - class_min, sd)
    lower = class_min - 0.10 * class_range
    upper = class_max + 0.10 * class_range

    rng = np.random.default_rng()

    if len(Xc) >= 3:
        cov = np.asarray(np.cov(Xc, rowvar=False), dtype=float)
        if cov.shape != (n_features, n_features) or not np.all(np.isfinite(cov)):
            cov = np.diag(sd ** 2)
    else:
        cov = np.diag(sd ** 2)

    reg = np.maximum(np.diag(cov) * 1e-6, 1e-10)
    cov = cov + np.diag(reg)
    cov_typical = cov * 0.55

    for _ in range(300):
        candidate = rng.multivariate_normal(mean, cov_typical)
        if np.any(candidate < lower) or np.any(candidate > upper):
            continue
        scaled = scaler.transform([candidate])[0]
        dist = float(np.linalg.norm(scaled - center))
        if dist <= threshold * 0.90:
            if np.min(np.linalg.norm(Xc - candidate, axis=1)) > 1e-8:
                return tuple(np.round(candidate, 3))

    for _ in range(200):
        base = Xc[rng.integers(0, len(Xc))]
        candidate = base + rng.normal(
            0.0, 0.12 * sd, size=n_features
        )
        candidate = np.clip(candidate, lower, upper)
        scaled = scaler.transform([candidate])[0]
        dist = float(np.linalg.norm(scaled - center))
        if dist <= threshold:
            return tuple(np.round(candidate, 3))

    candidate = mean + rng.normal(
        0.0, 0.03 * sd, size=n_features
    )
    return tuple(np.round(candidate, 3))


def generate_rejection_test_sample():
    """生成明显远离所有已知类别中心的多通道拒识测试样本。"""
    if not model_state.get("trained", False):
        raise gr.Error("请先完成训练，再生成拒识测试样本。")

    scaler = model_state["scaler"]
    centers = model_state["class_centers"]
    thresholds = model_state["class_thresholds"]
    n_features = len(model_state["feature_cols"])
    rng = np.random.default_rng()

    for _ in range(500):
        direction = rng.normal(size=n_features)
        norm = np.linalg.norm(direction)
        if norm == 0:
            continue
        direction = direction / norm
        radius = rng.uniform(3.5, 5.5)
        z = direction * radius

        ratios = [
            np.linalg.norm(z - centers[c]) /
            max(thresholds[c], 1e-8)
            for c in model_state["classes"]
        ]
        if min(ratios) > 1.8:
            raw = scaler.inverse_transform(
                z.reshape(1, -1)
            )[0]
            return tuple(np.round(raw, 3))

    z = np.zeros(n_features)
    z[::2] = 4.0
    z[1::2] = -4.0
    raw = scaler.inverse_transform(z.reshape(1, -1))[0]
    return tuple(np.round(raw, 3))


# ============================================================
# 10. PDF 报告导出
# ============================================================
def _register_pdf_font():
    """注册 ReportLab 内置中文 CID 字体，不依赖外部字体文件。"""
    try:
        pdfmetrics.getFont("STSong-Light")
    except Exception:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    return "STSong-Light"


def _fig_to_png_buffer(fig, dpi=180):
    """将 Matplotlib Figure 转为内存 PNG，供 ReportLab 插入。"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf


def _make_pdf_static_3d_figure(sample_scaled, winner, rejected):
    """PDF 中使用当前所选通道的静态 3D 可视化。"""
    y = model_state["y"]
    classes = model_state["classes"]
    channels = model_state["feature_cols"]

    proj = get_visual_3d_projection(sample_scaled)
    coords = proj["coords"]
    sample_coord = proj["sample"]
    centers = proj["centers"]
    thresholds = proj["thresholds"]
    axis_titles = proj["axis_titles"]
    mode_label = proj["mode_label"]

    fig = plt.figure(figsize=(8.4, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    mpl_colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))

    for idx, c in enumerate(classes):
        mask = (y == c)
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            coords[mask, 2],
            s=28,
            alpha=0.62,
            label=c,
            color=mpl_colors[idx],
        )
        center = centers[c]
        ax.scatter(
            center[0], center[1], center[2],
            s=100, marker="o",
            color=mpl_colors[idx],
            edgecolors="black", linewidths=1.0
        )
        ax.text(
            center[0], center[1], center[2],
            f"  {c}", fontsize=8
        )

    sample_marker_color = "red" if rejected else "gold"
    ax.scatter(
        sample_coord[0], sample_coord[1], sample_coord[2],
        s=220, marker="*", color=sample_marker_color,
        edgecolors="black", linewidths=1.2,
        label="Unknown sample"
    )

    center = centers[winner]
    ax.plot(
        [sample_coord[0], center[0]],
        [sample_coord[1], center[1]],
        [sample_coord[2], center[2]],
        linestyle="--", linewidth=1.4, color="black"
    )

    if proj["n_features"] >= 3:
        radius = thresholds[winner]
        sx, sy, sz = make_sphere(
            center, radius, n_u=34, n_v=20
        )
        ax.plot_surface(
            sx, sy, sz,
            alpha=0.08,
            linewidth=0,
            antialiased=True
        )

    ax.set_xlabel(axis_titles[0], labelpad=8)
    ax.set_ylabel(axis_titles[1], labelpad=8)
    ax.set_zlabel(axis_titles[2], labelpad=8)
    ax.set_title(
        f"{mode_label} - Candidate: {winner}"
        + (" - REJECTED" if rejected else " - ACCEPTED"),
        fontweight="bold"
    )
    ax.view_init(elev=24, azim=-52)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def _make_pdf_oof_cm_figure():
    """生成 PDF 用的归一化 OOF 混淆矩阵。"""
    classes = model_state["classes"]
    oof_cm = model_state["oof_cm"]
    oof_acc = model_state["oof_acc"]
    cv_splits = model_state["cv_splits"]

    row_sums = oof_cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        oof_cm.astype(float),
        row_sums,
        out=np.zeros_like(oof_cm, dtype=float),
        where=row_sums != 0
    )

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=25, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(
        f"{cv_splits}-Fold OOF Ensemble Confusion Matrix\n"
        f"Accuracy = {oof_acc:.1f}% | 1.00 = 100%",
        fontweight="bold"
    )

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_norm[i, j]
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if val > 0.50 else "black",
                fontweight="bold"
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized proportion")
    fig.tight_layout()
    return fig


def _pdf_paragraph(text, style):
    """安全生成 Paragraph，避免 & / < / > 破坏 ReportLab XML。"""
    return Paragraph(xml_escape(str(text)).replace("\n", "<br/>"), style)


def export_current_result_pdf():
    """
    导出最近一次“立即识别未知样品”的结果。
    PDF 包含：
    - 当前输入与最终结论
    - 拒识状态与拒识理由
    - 三通道相对候选类别均值的偏离
    - 各模型候选得分
    - 3D 标准化空间静态图
    - 雷达图 + 候选得分图
    - 训练模型 OOF 混淆矩阵与 CV 指标
    """
    if not model_state.get("trained", False):
        raise gr.Error("请先完成模型训练。")

    if not latest_prediction_state:
        raise gr.Error("请先点击“立即识别未知样品”，得到一次识别结果后再导出 PDF。")

    s = latest_prediction_state
    font_name = _register_pdf_font()
    route_label = model_state.get("route_label", "化学传感")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    route_slug = "Amino_Acid" if route_label == "氨基酸" else "Tetracycline"
    filename = f"{route_slug}_Blind_Sample_Report_{timestamp}.pdf"
    out_path = str(REPORTS_DIR / filename)

    doc = SimpleDocTemplate(
        out_path,
        pagesize=A4,
        rightMargin=14 * mm,
        leftMargin=14 * mm,
        topMargin=13 * mm,
        bottomMargin=13 * mm,
        title=f"{route_label} Blind Sample Recognition Report",
        author="AI Chemical Sensor Platform V5.5",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CNTitle",
        parent=styles["Title"],
        fontName=font_name,
        fontSize=18,
        leading=23,
        alignment=TA_CENTER,
        spaceAfter=8,
    )
    h1 = ParagraphStyle(
        "CNH1",
        parent=styles["Heading1"],
        fontName=font_name,
        fontSize=13,
        leading=17,
        spaceBefore=8,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "CNBody",
        parent=styles["BodyText"],
        fontName=font_name,
        fontSize=9.3,
        leading=14,
        alignment=TA_LEFT,
        spaceAfter=4,
    )
    small = ParagraphStyle(
        "CNSmall",
        parent=body,
        fontSize=8.2,
        leading=11.5,
    )
    emphasis = ParagraphStyle(
        "CNEmphasis",
        parent=body,
        fontSize=11,
        leading=15,
        spaceAfter=5,
    )

    story = []

    # --------------------------------------------------------
    # Title
    # --------------------------------------------------------
    story.append(_pdf_paragraph(f"{route_label}盲样智能识别报告", title_style))
    story.append(_pdf_paragraph(
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}　"
        f"平台版本：AI Chemical Sensor Platform V5.5",
        small
    ))
    story.append(Spacer(1, 4 * mm))

    # --------------------------------------------------------
    # 1. Conclusion
    # --------------------------------------------------------
    story.append(_pdf_paragraph("1. 识别结论", h1))

    decision_prefix = "拒识 / Unknown" if s["rejected"] else "接受分类"
    decision_text = (
        f"最终输出：{s['final_decision']}　|　"
        f"最高候选类别：{s['winner']}　|　"
        f"Soft-Voting 综合识别得分：{s['ensemble_score']:.1f}%　|　"
        f"状态：{decision_prefix}"
    )
    story.append(_pdf_paragraph(decision_text, emphasis))

    sample_data = [
        [_pdf_paragraph("项目", small), _pdf_paragraph("结果", small)],
        [_pdf_paragraph("可靠性等级", small), _pdf_paragraph(s["reliability"], small)],
        [_pdf_paragraph("最近类别中心", small), _pdf_paragraph(s["nearest_class"], small)],
        [_pdf_paragraph("到候选类中心距离", small), _pdf_paragraph(f"{s['winner_dist']:.3f}", small)],
        [_pdf_paragraph(f"{OOD_PERCENTILE:.0f}% 类内距离阈值", small), _pdf_paragraph(f"{s['winner_threshold']:.3f}", small)],
        [_pdf_paragraph("距离比", small), _pdf_paragraph(f"{s['distance_ratio']:.3f}", small)],
    ]
    t = Table(sample_data, colWidths=[58 * mm, 105 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#E9EEF5")),
        ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#AAB2BD")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t)
    story.append(Spacer(1, 4 * mm))

    # --------------------------------------------------------
    # 2. Input
    # --------------------------------------------------------
    story.append(_pdf_paragraph("2. 输入实测信号", h1))
    input_rows = [[
        _pdf_paragraph("通道", small),
        _pdf_paragraph("实测值", small)
    ]]
    for ch, val in zip(s["channels"], s["sample_raw"]):
        input_rows.append([
            _pdf_paragraph(ch, small),
            _pdf_paragraph(f"{float(val):.6g}", small)
        ])
    t = Table(input_rows, colWidths=[75 * mm, 88 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#E9EEF5")),
        ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#AAB2BD")),
        ("ALIGN", (1, 1), (1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t)

    # --------------------------------------------------------
    # 3. Rejection reasons
    # --------------------------------------------------------
    story.append(_pdf_paragraph("3. 拒识诊断", h1))
    if s["rejected"]:
        detailed_reasons = []
        if s["ensemble_score"] < s["reject_score_threshold"]:
            detailed_reasons.append(
                f"候选得分不足：{s['ensemble_score']:.1f}% 低于接受阈值 "
                f"{s['reject_score_threshold']:.1f}%。"
            )
        if s["distance_ratio"] > s["reject_distance_ratio"]:
            detailed_reasons.append(
                f"超出已知类分布：距离比 {s['distance_ratio']:.2f} 高于拒识阈值 "
                f"{s['reject_distance_ratio']:.2f}。"
            )
        if s["reject_on_centroid_mismatch"] and not s["centroid_consistent"]:
            detailed_reasons.append(
                f"模型-空间不一致：Soft-Voting 最高候选为 {s['winner']}，"
                f"但最近类别中心为 {s['nearest_class']}。"
            )

        abs_z = np.abs(s["class_z"])
        abnormal_idx = np.where(abs_z >= 2.0)[0]
        if len(abnormal_idx) > 0:
            parts = []
            for idx in abnormal_idx[np.argsort(abs_z[abnormal_idx])[::-1]]:
                direction = "高于" if s["class_z"][idx] > 0 else "低于"
                parts.append(
                    f"{s['channels'][idx]} {direction} {s['winner']} 类均值 "
                    f"{abs(s['class_z'][idx]):.2f} SD"
                )
            detailed_reasons.append("主要异常通道：" + "；".join(parts) + "。")

        if not detailed_reasons:
            detailed_reasons = list(s.get("reject_reasons", []))

        for i, reason in enumerate(detailed_reasons, 1):
            story.append(_pdf_paragraph(f"{i}. {reason}", body))
    else:
        story.append(_pdf_paragraph(
            "当前样品未触发拒识规则，已接受最高候选类别作为最终分类结果。",
            body
        ))

    # --------------------------------------------------------
    # 4. Per-channel deviation
    # --------------------------------------------------------
    story.append(_pdf_paragraph("4. 与最高候选类别的逐通道比较", h1))
    feature_rows = [[
        _pdf_paragraph("Channel", small),
        _pdf_paragraph("Unknown", small),
        _pdf_paragraph(f"{s['winner']} Mean", small),
        _pdf_paragraph(f"{s['winner']} SD", small),
        _pdf_paragraph("Deviation (SD)", small),
    ]]
    for i, ch in enumerate(s["channels"]):
        feature_rows.append([
            _pdf_paragraph(ch, small),
            _pdf_paragraph(f"{s['sample_raw'][i]:.5g}", small),
            _pdf_paragraph(f"{s['raw_mean'][i]:.5g}", small),
            _pdf_paragraph(f"{s['raw_sd'][i]:.5g}", small),
            _pdf_paragraph(f"{s['class_z'][i]:+.2f}", small),
        ])
    t = Table(feature_rows, colWidths=[36 * mm, 29 * mm, 32 * mm, 28 * mm, 38 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#E9EEF5")),
        ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#AAB2BD")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t)

    # --------------------------------------------------------
    # 5. Model scores
    # --------------------------------------------------------
    story.append(_pdf_paragraph("5. 各模型候选得分", h1))
    classes = s["classes"]
    model_rows = [[
        _pdf_paragraph("Model", small),
        *[_pdf_paragraph(c, small) for c in classes],
        _pdf_paragraph("Prediction", small),
    ]]
    for name, probs in s["per_model_probs"].items():
        pred = classes[int(np.argmax(probs))]
        model_rows.append([
            _pdf_paragraph(name, small),
            *[_pdf_paragraph(f"{100*p:.1f}%", small) for p in probs],
            _pdf_paragraph(pred, small),
        ])

    ens_pred = classes[int(np.argmax(s["ensemble_probs"]))]
    model_rows.append([
        _pdf_paragraph("Ensemble", small),
        *[_pdf_paragraph(f"{100*p:.1f}%", small) for p in s["ensemble_probs"]],
        _pdf_paragraph(ens_pred, small),
    ])
    usable_w = 163 * mm
    col_w = usable_w / (len(classes) + 2)
    t = Table(model_rows, colWidths=[col_w] * (len(classes) + 2), repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#E9EEF5")),
        ("BACKGROUND", (0, -1), (-1, -1), rl_colors.HexColor("#F4F7FA")),
        ("GRID", (0, 0), (-1, -1), 0.45, rl_colors.HexColor("#AAB2BD")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t)

    # --------------------------------------------------------
    # 6. Figures
    # --------------------------------------------------------
    story.append(PageBreak())
    story.append(_pdf_paragraph("6. 三维标准化特征空间", h1))
    fig3d = _make_pdf_static_3d_figure(
        s["sample_scaled"], s["winner"], s["rejected"]
    )
    buf3d = _fig_to_png_buffer(fig3d, dpi=180)
    plt.close(fig3d)
    img3d = RLImage(buf3d, width=168 * mm, height=124 * mm)
    story.append(img3d)
    story.append(_pdf_paragraph(
        f"注：PDF 为静态报告，因此 3D 图采用固定视角。网页中的 Plotly 图仍可拖动旋转。"
        f"3 个通道时半透明球对应标准化空间典型区域；4–5 个通道时 3D 图为 PCA 投影，拒识仍按完整所选通道空间计算。",
        small
    ))

    story.append(_pdf_paragraph("7. 雷达指纹与候选类别得分", h1))
    detail_fig = make_prediction_detail_plot(
        sample_raw=s["sample_raw"],
        winner=s["winner"],
        ensemble_probs=s["ensemble_probs"],
        rejected=s["rejected"]
    )
    buf_detail = _fig_to_png_buffer(detail_fig, dpi=180)
    plt.close(detail_fig)
    detail_img = RLImage(buf_detail, width=168 * mm, height=63 * mm)
    story.append(detail_img)

    # --------------------------------------------------------
    # 8. Validation
    # --------------------------------------------------------
    story.append(PageBreak())
    story.append(_pdf_paragraph("8. 模型训练与泛化验证摘要", h1))
    cv_rows = [[
        _pdf_paragraph("Model", small),
        _pdf_paragraph("CV Accuracy", small),
        _pdf_paragraph("SD", small),
    ]]
    for name, vals in model_state["cv_results"].items():
        cv_rows.append([
            _pdf_paragraph(name, small),
            _pdf_paragraph(f"{vals['mean']:.1f}%", small),
            _pdf_paragraph(f"{vals['std']:.1f}%", small),
        ])
    t = Table(cv_rows, colWidths=[72 * mm, 46 * mm, 45 * mm], repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#E9EEF5")),
        ("GRID", (0, 0), (-1, -1), 0.45, rl_colors.HexColor("#AAB2BD")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t)
    story.append(Spacer(1, 3 * mm))
    story.append(_pdf_paragraph(
        f"Soft-Voting {model_state['cv_splits']} 折 CV Accuracy："
        f"{model_state['ens_cv_mean']:.1f} ± {model_state['ens_cv_std']:.1f}%；"
        f"OOF 总体准确率：{model_state['oof_acc']:.1f}%。",
        body
    ))

    cm_fig = _make_pdf_oof_cm_figure()
    cm_buf = _fig_to_png_buffer(cm_fig, dpi=180)
    plt.close(cm_fig)
    cm_img = RLImage(cm_buf, width=145 * mm, height=118 * mm)
    story.append(cm_img)

    # --------------------------------------------------------
    # 9. Notes
    # --------------------------------------------------------
    story.append(_pdf_paragraph("9. 结果解释说明", h1))
    story.append(_pdf_paragraph(
        "Soft-Voting 综合识别得分来自多个分类器 predict_proba() 的等权平均，"
        "适合作为候选类别排序和工程判定依据，但不应直接表述为经过严格概率校准的真实统计概率。",
        body
    ))
    story.append(_pdf_paragraph(
        "拒识规则由最低候选得分、到候选类别中心的距离比，以及可选的类别中心一致性共同决定。"
        "这些阈值属于可调工程判据；正式研究中建议使用独立盲样进一步优化拒识阈值，并报告误识率和拒识率。",
        body
    ))

    doc.build(story)

    return out_path



# ============================================================
# 11. 双路线状态管理：四环素 / 氨基酸
# ============================================================
import threading

ROUTE_LOCK = threading.RLock()

# 两条路线完全独立保存模型与最近一次预测，避免互相覆盖。
route_states = {
    "tetracycline": {
        "model_state": {},
        "latest_prediction_state": {},
        "route_label": "四环素类",
    },
    "amino_acid": {
        "model_state": {},
        "latest_prediction_state": {},
        "route_label": "氨基酸",
    },
}

# 氨基酸路线不内置虚构实验数据；上传真实数据后训练。
AMINO_CHANNELS = ["比色", "荧光", "电化学", "光热", "SERS"]

amino_initial_df = pd.DataFrame(
    [["", None, None, None, None, None] for _ in range(10)],
    columns=["Amino_Acid"] + AMINO_CHANNELS
)


def _call_in_route(route_key, func, *args, **kwargs):
    """
    在指定路线自己的 model_state / latest_prediction_state 上调用原有引擎。
    原有算法代码保持不变，两条路线只是在状态层隔离。
    """
    global model_state, latest_prediction_state

    with ROUTE_LOCK:
        previous_model = model_state
        previous_latest = latest_prediction_state

        state = route_states[route_key]
        model_state = state["model_state"]
        latest_prediction_state = state["latest_prediction_state"]

        try:
            result = func(*args, **kwargs)
        finally:
            # train_on_user_data / predict_new_sample 会重新绑定全局字典，
            # 因此必须在恢复前把新对象保存回路线状态。
            state["model_state"] = model_state
            state["latest_prediction_state"] = latest_prediction_state

            if state["model_state"].get("trained", False):
                state["model_state"]["route_label"] = state["route_label"]

            model_state = previous_model
            latest_prediction_state = previous_latest

        return result


# ---------- 四环素路线 wrappers ----------
def _validate_tetracycline_dataframe(df):
    """四环素界面固定为 3 通道，避免训练成功后却无法在 3 个输入框中预测。"""
    if df is None:
        return None, initial_df

    try:
        data = pd.DataFrame(df).dropna(how="all").reset_index(drop=True)
    except Exception:
        # 让通用训练引擎给出更具体的转换错误。
        return None, df

    if data.empty:
        return None, data

    feature_count = len(data.columns) - 1
    if feature_count != 3:
        return (
            "❌ **四环素路线固定使用 3 个传感通道**：第一列为类别名称，后面必须正好是 "
            f"3 列数值通道；当前检测到 `{feature_count}` 列。请调整数据表后重新训练。",
            data,
        )
    return None, data


def tet_train(df):
    validation_error, normalized_df = _validate_tetracycline_dataframe(df)
    if validation_error:
        return validation_error, None, None, None, normalized_df
    return _call_in_route("tetracycline", train_on_user_data, normalized_df)


def tet_upload(file):
    if file is None:
        return "⚠️ 未选择文件。", None, None, None, initial_df

    try:
        path = file.name if hasattr(file, "name") else str(file)
        if path.lower().endswith(".csv"):
            data = pd.read_csv(path)
        elif path.lower().endswith(".xlsx"):
            data = pd.read_excel(path)
        else:
            return "❌ 仅支持 CSV / XLSX。", None, None, None, initial_df
    except Exception as e:
        return f"❌ 文件读取失败：{e}", None, None, None, initial_df

    return tet_train(data)


def tet_predict(ch1, ch2, ch3, enable_rejection, reject_score, reject_distance, reject_centroid):
    return _call_in_route(
        "tetracycline",
        predict_new_sample,
        ch1, ch2, ch3,
        enable_rejection, reject_score, reject_distance, reject_centroid
    )


def tet_generate(class_name):
    return _call_in_route("tetracycline", generate_simulated_sample, class_name)


def tet_generate_unknown():
    return _call_in_route("tetracycline", generate_rejection_test_sample)


def tet_export_pdf():
    return _call_in_route("tetracycline", export_current_result_pdf)


# ---------- 氨基酸路线 wrappers ----------
def _normalize_amino_df(df):
    """
    统一氨基酸数据列名。
    推荐格式：
      第一列 = 氨基酸类别
      后续可包含：比色、荧光、电化学、光热、SERS
    同时兼容若干英文别名。
    """
    data = pd.DataFrame(df).copy()
    if data.empty:
        return data

    cols = list(data.columns)
    label_col = cols[0]

    aliases = {
        "比色": ["比色", "Colorimetric", "Color", "Absorbance", "A_color"],
        "荧光": ["荧光", "Fluorescence", "Fluorescent", "I_ratio", "FL"],
        "电化学": ["电化学", "Electrochemical", "Electrochemistry", "Echem", "Rct"],
        "光热": ["光热", "Photothermal", "Delta_T", "ΔT", "Temperature"],
        "SERS": ["SERS", "Raman", "拉曼", "Surface-enhanced Raman"],
    }

    rename_map = {}
    lower_lookup = {str(c).strip().lower(): c for c in cols[1:]}

    for canonical, names in aliases.items():
        if canonical in cols:
            continue
        for alias in names:
            key = str(alias).strip().lower()
            if key in lower_lookup:
                rename_map[lower_lookup[key]] = canonical
                break

    data = data.rename(columns=rename_map)
    data = data.rename(columns={data.columns[0]: "Amino_Acid"})

    # 缺失通道补为空列，保证交互表始终有 5 个候选通道。
    for ch in AMINO_CHANNELS:
        if ch not in data.columns:
            data[ch] = np.nan

    return data[["Amino_Acid"] + AMINO_CHANNELS]


def _validate_amino_selection(selected_channels):
    selected = [
        ch for ch in AMINO_CHANNELS
        if ch in (selected_channels or [])
    ]
    if len(selected) < 2:
        raise gr.Error("氨基酸模型至少勾选 2 个通道进行训练与测试。")
    return selected


def _amino_input_updates(selected):
    selected_set = set(selected)
    return tuple(
        gr.update(
            interactive=(ch in selected_set),
            label=f"{ch}{' ✓ 已用于模型' if ch in selected_set else '（未选）'}"
        )
        for ch in AMINO_CHANNELS
    )


def amino_train(df, selected_channels):
    selected = _validate_amino_selection(selected_channels)
    full_df = _normalize_amino_df(df)

    subset = full_df[["Amino_Acid"] + selected].copy()
    result = _call_in_route(
        "amino_acid",
        train_on_user_data,
        subset
    )

    state = route_states["amino_acid"]["model_state"]
    report, fig1, fig2, fig3, _ = result

    if state.get("trained", False):
        state["selected_amino_channels"] = list(selected)
        state["route_label"] = "氨基酸"
        classes = state.get("classes", [])
        dropdown_update = gr.update(
            choices=classes,
            value=classes[0] if classes else None
        )
        channel_info = (
            "✅ **当前氨基酸模型已使用通道：** "
            + " + ".join(selected)
            + f"（共 {len(selected)} 个）"
        )
    else:
        dropdown_update = gr.update()
        channel_info = "⚠️ 氨基酸模型尚未完成训练。"

    return (
        report, fig1, fig2, fig3, full_df,
        dropdown_update,
        channel_info,
        *_amino_input_updates(selected)
    )


def amino_upload(file, selected_channels):
    if file is None:
        raise gr.Error("请选择氨基酸 CSV / XLSX 文件。")

    path = file.name if hasattr(file, "name") else str(file)
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    elif path.lower().endswith(".xlsx"):
        df = pd.read_excel(path)
    else:
        raise gr.Error("仅支持 CSV / XLSX。")

    return amino_train(df, selected_channels)


def _get_amino_test_values(selected_channels,
                           colorimetric, fluorescence,
                           electrochemical, photothermal, sers):
    selected = _validate_amino_selection(selected_channels)
    state = route_states["amino_acid"]["model_state"]

    if not state.get("trained", False):
        raise gr.Error("请先训练氨基酸模型。")

    trained_selected = state.get(
        "selected_amino_channels",
        state.get("feature_cols", [])
    )
    if list(selected) != list(trained_selected):
        raise gr.Error(
            "当前勾选通道与已训练模型不一致。"
            "请按当前勾选通道重新训练后再测试。"
        )

    values_map = {
        "比色": colorimetric,
        "荧光": fluorescence,
        "电化学": electrochemical,
        "光热": photothermal,
        "SERS": sers,
    }

    return selected, [values_map[ch] for ch in selected]


def amino_predict(selected_channels,
                  colorimetric, fluorescence,
                  electrochemical, photothermal, sers,
                  enable_rejection, reject_score,
                  reject_distance, reject_centroid):
    selected, values = _get_amino_test_values(
        selected_channels,
        colorimetric, fluorescence,
        electrochemical, photothermal, sers
    )
    return _call_in_route(
        "amino_acid",
        predict_sample_values,
        values,
        enable_rejection,
        reject_score,
        reject_distance,
        reject_centroid
    )


def _map_generated_amino_values(values):
    state = route_states["amino_acid"]["model_state"]
    selected = state.get(
        "selected_amino_channels",
        state.get("feature_cols", [])
    )
    value_map = {
        ch: val for ch, val in zip(selected, values)
    }
    return tuple(
        gr.update(
            value=value_map.get(ch, None),
            interactive=(ch in selected),
            label=f"{ch}{' ✓ 已用于模型' if ch in selected else '（未选）'}"
        )
        for ch in AMINO_CHANNELS
    )


def amino_generate_selected(class_name):
    if class_name is None or str(class_name).strip() == "":
        raise gr.Error("请先训练氨基酸模型，并选择一个已学习类别。")
    values = _call_in_route(
        "amino_acid",
        generate_simulated_sample,
        str(class_name)
    )
    return _map_generated_amino_values(values)


def amino_generate_unknown():
    values = _call_in_route(
        "amino_acid",
        generate_rejection_test_sample
    )
    return _map_generated_amino_values(values)


def amino_export_pdf():
    return _call_in_route(
        "amino_acid",
        export_current_result_pdf
    )


# ---------- 首页导航 ----------
def show_home():
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
    )


def show_tetracycline():
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
    )


def show_amino_acid():
    return (
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
    )


# ============================================================
# 11. Gradio UI — 首页双路线选择
# ============================================================
V55_CSS = """
.gradio-container {
    max-width: 1440px !important;
}
.route-home {
    max-width: 1180px;
    margin: 0 auto;
}
.gr-group {
    border: 1px solid rgba(148, 163, 184, 0.32) !important;
    border-radius: 14px !important;
    box-shadow: 0 5px 18px rgba(15, 23, 42, 0.08) !important;
}
.route-button button {
    min-height: 92px !important;
    font-size: 22px !important;
    font-weight: 700 !important;
    border-radius: 14px !important;
}
.route-subtitle {
    text-align: center;
    color: #666;
}
.prose table {
    font-size: 0.92rem;
}
"""

with gr.Blocks(
    title="AI Chemical Sensor Platform V5.5",
    css=V55_CSS
) as demo:

    # ========================================================
    # 首页：选择检测路线
    # ========================================================
    with gr.Column(visible=True, elem_classes=["route-home"]) as home_panel:
        gr.Markdown(
            "# 🧪 AI Chemical Sensor Platform V5.5"
        )
        gr.Markdown(
            "### 请选择检测路线",
            elem_classes=["route-subtitle"]
        )
        gr.Markdown(
            "四环素类与氨基酸使用**相互独立的训练数据库、机器学习模型、盲样预测状态与 PDF 报告**。"
            "进入某一路线后，可随时返回首页切换。"
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown(
                    "## 💊 四环素类检测\n"
                    "用于 **TC / CTC / OTC / DOX** 等四环素类多通道识别；"
                    "保留原有四环素训练、交互式 3D、拒识和 PDF 功能。"
                )
                enter_tet_btn = gr.Button(
                    "💊 进入四环素类检测",
                    variant="primary",
                    size="lg",
                    elem_classes=["route-button"]
                )

            with gr.Column():
                gr.Markdown(
                    "## 🧬 氨基酸检测\n"
                    "用于多种氨基酸的三通道化学传感分类。"
                    "氨基酸种类和三个通道名称**直接从您上传的数据自动学习**，不预设虚构类别。"
                )
                enter_amino_btn = gr.Button(
                    "🧬 进入氨基酸检测",
                    variant="secondary",
                    size="lg",
                    elem_classes=["route-button"]
                )

        gr.Markdown(
            "#### 数据格式\n"
            "四环素路线采用：**第一列 = 类别名称；后 3 列 = 三个传感响应通道**。"
            "氨基酸路线采用：**第一列 = 类别名称；从 5 个候选通道中勾选 2–5 个训练**。"
            "氨基酸数据的类别名称可以使用 `Gly`、`Cys`、`Lys`，也可以使用 `甘氨酸 (Gly)` 等形式。"
        )

    # ========================================================
    # Route A：四环素类
    # ========================================================
    with gr.Column(visible=False) as tet_panel:
        with gr.Row():
            tet_back_btn = gr.Button("← 返回路线选择", size="sm")
            gr.Markdown("## 💊 四环素类智能识别模块")

        gr.Markdown(
            "当前路线的模型、训练数据和预测结果只属于**四环素类**，不会与氨基酸路线互相覆盖。"
        )

        # Step 1
        with gr.Group():
            gr.Markdown("## 📥 Step 1：四环素类实验数据")
            with gr.Row():
                tet_file_uploader = gr.File(
                    label="📁 上传四环素 Excel / CSV（第一列类别，后面必须正好 3 个传感通道）",
                    file_types=[".csv", ".xlsx"]
                )
                with gr.Column():
                    gr.Markdown(
                        "💡 可直接编辑下方表格后重新训练。每类至少 2 个样品可运行，"
                        "建议每类至少 5 个相互独立样品以获得更稳定的验证结果。"
                    )
                    tet_train_btn = gr.Button(
                        "🧠 重新训练四环素模型",
                        variant="primary",
                        size="lg"
                    )

            tet_data_table = gr.Dataframe(
                value=initial_df,
                headers=["Analyte", "A652", "I_ratio", "Delta_T"],
                datatype=["str", "number", "number", "number"],
                interactive=True,
                wrap=True
            )

        # Step 2
        with gr.Group():
            gr.Markdown("## 📊 Step 2：四环素模型学习结果")
            tet_train_report = gr.Markdown()
            with gr.Tabs():
                with gr.TabItem("📈 PCA 空间与特征贡献"):
                    tet_plot_pca = gr.Plot()
                with gr.TabItem("🏆 模型对比与 OOF 混淆矩阵"):
                    tet_plot_cm = gr.Plot()
                with gr.TabItem("🌳 HCA 层次聚类"):
                    tet_plot_hca = gr.Plot()

        # Step 3
        with gr.Group():
            gr.Markdown("## 🔍 Step 3：四环素未知盲样识别")
            with gr.Row():
                with gr.Column(scale=1):
                    tet_ch1 = gr.Number(value=0.85, label="Channel 1 (A652)")
                    tet_ch2 = gr.Number(value=3.10, label="Channel 2 (I_ratio)")
                    tet_ch3 = gr.Number(value=2.30, label="Channel 3 (Delta_T)")

                    tet_predict_btn = gr.Button(
                        "🚀 立即识别四环素盲样",
                        variant="secondary",
                        size="lg"
                    )

                    gr.Markdown("#### ⛔ Unknown / Rejected 设置")
                    tet_enable_rejection = gr.Checkbox(
                        value=True,
                        label="启用拒识机制（推荐）"
                    )
                    tet_reject_score = gr.Slider(
                        minimum=50, maximum=95,
                        value=DEFAULT_REJECT_SCORE_THRESHOLD, step=1,
                        label="最低接受综合得分 (%)"
                    )
                    tet_reject_distance = gr.Slider(
                        minimum=1.0, maximum=3.0,
                        value=DEFAULT_REJECT_DISTANCE_RATIO, step=0.05,
                        label="最大允许距离比"
                    )
                    tet_reject_centroid = gr.Checkbox(
                        value=DEFAULT_REJECT_ON_CENTROID_MISMATCH,
                        label="候选类别与最近类别中心不一致时拒识"
                    )

                    gr.Markdown("#### 🧪 四环素模拟盲样")
                    with gr.Row():
                        tet_btn_tc = gr.Button("TC", size="sm")
                        tet_btn_ctc = gr.Button("CTC", size="sm")
                    with gr.Row():
                        tet_btn_otc = gr.Button("OTC", size="sm")
                        tet_btn_dox = gr.Button("DOX", size="sm")
                    tet_btn_unknown = gr.Button("⛔ 生成拒识测试样本", size="sm")

                    gr.Markdown("#### 📄 结果导出")
                    tet_export_btn = gr.Button(
                        "📄 导出四环素结果 PDF",
                        variant="primary",
                        size="lg"
                    )
                    tet_pdf_file = gr.File(
                        label="四环素 PDF 报告",
                        interactive=False
                    )

                with gr.Column(scale=2):
                    tet_pred_report = gr.Markdown()

            gr.Markdown("### 🧭 四环素可拖动三维标准化空间")
            tet_plot_3d = gr.Plot()
            gr.Markdown("### 📌 雷达指纹与候选得分")
            tet_plot_detail = gr.Plot()

    # ========================================================
    # Route B：氨基酸
    # ========================================================
    with gr.Column(visible=False) as amino_panel:
        with gr.Row():
            amino_back_btn = gr.Button("← 返回路线选择", size="sm")
            gr.Markdown("## 🧬 氨基酸多通道智能识别模块")

        gr.Markdown(
            "氨基酸路线支持 **5 个候选传感通道：比色、荧光、电化学、光热、SERS**。"
            "训练前可以自由勾选其中 **2–5 个通道**；测试时程序只使用训练时勾选的通道。"
            "如果改变通道组合，需要重新训练模型。"
        )

        # A-Step 1
        with gr.Group():
            gr.Markdown("## 🧬 Step A1：选择通道并上传氨基酸实验数据")

            amino_channel_select = gr.CheckboxGroup(
                choices=AMINO_CHANNELS,
                value=["比色", "荧光", "电化学"],
                label="✅ 勾选用于训练与测试的通道（至少 2 个）"
            )

            gr.Markdown(
                "**推荐数据表格式：** 第一列为氨基酸类别，后面 5 列依次为 "
                "`比色 / 荧光 / 电化学 / 光热 / SERS`。"
                "没有选择的通道可以保留数据，也不会参与当前模型。"
            )

            with gr.Row():
                amino_file_uploader = gr.File(
                    label="📁 上传氨基酸 Excel / CSV",
                    file_types=[".csv", ".xlsx"]
                )
                with gr.Column():
                    gr.Markdown(
                        "💡 上传后会按当前勾选的通道立即训练；"
                        "也可以编辑下方表格，再重新训练。"
                    )
                    amino_train_btn = gr.Button(
                        "🧠 按勾选通道训练氨基酸模型",
                        variant="primary",
                        size="lg"
                    )

            amino_data_table = gr.Dataframe(
                value=amino_initial_df,
                headers=["Amino_Acid"] + AMINO_CHANNELS,
                datatype=[
                    "str", "number", "number",
                    "number", "number", "number"
                ],
                interactive=True,
                wrap=True
            )

        # A-Step 2
        with gr.Group():
            gr.Markdown("## 📊 Step A2：氨基酸模型学习结果")
            amino_channel_info = gr.Markdown(
                "当前默认勾选：比色 + 荧光 + 电化学。上传真实数据后训练。"
            )
            amino_train_report = gr.Markdown(
                "请先上传氨基酸训练数据。"
            )

            with gr.Tabs():
                with gr.TabItem("📈 PCA & Feature Importance"):
                    amino_plot_pca = gr.Plot()
                with gr.TabItem("🏆 模型对比与 OOF 混淆矩阵"):
                    amino_plot_cm = gr.Plot()
                with gr.TabItem("🌳 HCA 层次聚类"):
                    amino_plot_hca = gr.Plot()

        # A-Step 3
        with gr.Group():
            gr.Markdown("## 🔬 Step A3：氨基酸未知盲样识别")
            gr.Markdown(
                "下面 5 个输入框对应五类候选通道。"
                "**只有训练时勾选的通道会参与预测**；未选通道会被忽略。"
            )

            with gr.Row():
                with gr.Column(scale=1):
                    amino_color = gr.Number(
                        value=0.0,
                        label="比色 ✓ 已用于模型"
                    )
                    amino_fluor = gr.Number(
                        value=0.0,
                        label="荧光 ✓ 已用于模型"
                    )
                    amino_echem = gr.Number(
                        value=0.0,
                        label="电化学 ✓ 已用于模型"
                    )
                    amino_photo = gr.Number(
                        value=None,
                        label="光热（未选）",
                        interactive=False
                    )
                    amino_sers = gr.Number(
                        value=None,
                        label="SERS（未选）",
                        interactive=False
                    )

                    amino_predict_btn = gr.Button(
                        "🚀 按勾选通道识别氨基酸盲样",
                        variant="secondary",
                        size="lg"
                    )

                    gr.Markdown("#### ⛔ Unknown / Rejected 设置")
                    amino_enable_rejection = gr.Checkbox(
                        value=True,
                        label="启用拒识机制（推荐）"
                    )
                    amino_reject_score = gr.Slider(
                        minimum=50, maximum=95,
                        value=DEFAULT_REJECT_SCORE_THRESHOLD, step=1,
                        label="最低接受综合得分 (%)"
                    )
                    amino_reject_distance = gr.Slider(
                        minimum=1.0, maximum=3.0,
                        value=DEFAULT_REJECT_DISTANCE_RATIO, step=0.05,
                        label="最大允许距离比"
                    )
                    amino_reject_centroid = gr.Checkbox(
                        value=DEFAULT_REJECT_ON_CENTROID_MISMATCH,
                        label="候选类别与最近类别中心不一致时拒识"
                    )

                    gr.Markdown(
                        "#### 🧪 模拟氨基酸盲样\n"
                        "训练后会自动列出已学习的氨基酸类别。"
                    )
                    amino_sim_class = gr.Dropdown(
                        choices=[],
                        label="选择已学习的氨基酸类别"
                    )
                    amino_sim_btn = gr.Button(
                        "生成该氨基酸模拟盲样",
                        size="sm"
                    )
                    amino_unknown_btn = gr.Button(
                        "⛔ 生成拒识测试样本",
                        size="sm"
                    )

                    gr.Markdown("#### 📄 结果导出")
                    amino_export_btn = gr.Button(
                        "📄 导出氨基酸结果 PDF",
                        variant="primary",
                        size="lg"
                    )
                    amino_pdf_file = gr.File(
                        label="氨基酸 PDF 报告",
                        interactive=False
                    )

                with gr.Column(scale=2):
                    amino_pred_report = gr.Markdown(
                        "训练完成后输入盲样数据。"
                    )

            gr.Markdown(
                "### 🧭 氨基酸可拖动多通道 3D 可视化\n"
                "- 选择 2 个通道：二维标准化平面；\n"
                "- 选择 3 个通道：直接三维标准化传感空间；\n"
                "- 选择 4–5 个通道：PCA 三维投影。\n\n"
                "**拒识/OOD 始终使用全部勾选通道计算，不只依赖 3D 投影。**"
            )
            amino_plot_3d = gr.Plot()

            gr.Markdown("### 📌 氨基酸雷达指纹与候选得分")
            amino_plot_detail = gr.Plot()


    # ========================================================
    # 首页导航事件
    # ========================================================
    enter_tet_btn.click(
        show_tetracycline,
        inputs=None,
        outputs=[home_panel, tet_panel, amino_panel]
    )
    enter_amino_btn.click(
        show_amino_acid,
        inputs=None,
        outputs=[home_panel, tet_panel, amino_panel]
    )
    tet_back_btn.click(
        show_home,
        inputs=None,
        outputs=[home_panel, tet_panel, amino_panel]
    )
    amino_back_btn.click(
        show_home,
        inputs=None,
        outputs=[home_panel, tet_panel, amino_panel]
    )

    # ========================================================
    # 四环素事件
    # ========================================================
    tet_file_uploader.upload(
        tet_upload,
        inputs=[tet_file_uploader],
        outputs=[
            tet_train_report,
            tet_plot_pca,
            tet_plot_cm,
            tet_plot_hca,
            tet_data_table,
        ]
    )

    tet_train_btn.click(
        tet_train,
        inputs=[tet_data_table],
        outputs=[
            tet_train_report,
            tet_plot_pca,
            tet_plot_cm,
            tet_plot_hca,
            tet_data_table,
        ]
    )

    tet_btn_tc.click(
        lambda: tet_generate("TC"),
        inputs=None,
        outputs=[tet_ch1, tet_ch2, tet_ch3]
    )
    tet_btn_ctc.click(
        lambda: tet_generate("CTC"),
        inputs=None,
        outputs=[tet_ch1, tet_ch2, tet_ch3]
    )
    tet_btn_otc.click(
        lambda: tet_generate("OTC"),
        inputs=None,
        outputs=[tet_ch1, tet_ch2, tet_ch3]
    )
    tet_btn_dox.click(
        lambda: tet_generate("DOX"),
        inputs=None,
        outputs=[tet_ch1, tet_ch2, tet_ch3]
    )
    tet_btn_unknown.click(
        tet_generate_unknown,
        inputs=None,
        outputs=[tet_ch1, tet_ch2, tet_ch3]
    )

    tet_predict_btn.click(
        tet_predict,
        inputs=[
            tet_ch1, tet_ch2, tet_ch3,
            tet_enable_rejection,
            tet_reject_score,
            tet_reject_distance,
            tet_reject_centroid,
        ],
        outputs=[
            tet_pred_report,
            tet_plot_3d,
            tet_plot_detail,
        ]
    )

    tet_export_btn.click(
        tet_export_pdf,
        inputs=None,
        outputs=[tet_pdf_file]
    )

    # ========================================================
    # 氨基酸事件
    # ========================================================
    amino_file_uploader.upload(
        amino_upload,
        inputs=[
            amino_file_uploader,
            amino_channel_select
        ],
        outputs=[
            amino_train_report,
            amino_plot_pca,
            amino_plot_cm,
            amino_plot_hca,
            amino_data_table,
            amino_sim_class,
            amino_channel_info,
            amino_color,
            amino_fluor,
            amino_echem,
            amino_photo,
            amino_sers,
        ]
    )

    amino_train_btn.click(
        amino_train,
        inputs=[
            amino_data_table,
            amino_channel_select
        ],
        outputs=[
            amino_train_report,
            amino_plot_pca,
            amino_plot_cm,
            amino_plot_hca,
            amino_data_table,
            amino_sim_class,
            amino_channel_info,
            amino_color,
            amino_fluor,
            amino_echem,
            amino_photo,
            amino_sers,
        ]
    )

    amino_sim_btn.click(
        amino_generate_selected,
        inputs=[amino_sim_class],
        outputs=[
            amino_color,
            amino_fluor,
            amino_echem,
            amino_photo,
            amino_sers,
        ]
    )

    amino_unknown_btn.click(
        amino_generate_unknown,
        inputs=None,
        outputs=[
            amino_color,
            amino_fluor,
            amino_echem,
            amino_photo,
            amino_sers,
        ]
    )

    amino_predict_btn.click(
        amino_predict,
        inputs=[
            amino_channel_select,
            amino_color,
            amino_fluor,
            amino_echem,
            amino_photo,
            amino_sers,
            amino_enable_rejection,
            amino_reject_score,
            amino_reject_distance,
            amino_reject_centroid,
        ],
        outputs=[
            amino_pred_report,
            amino_plot_3d,
            amino_plot_detail,
        ]
    )

    amino_export_btn.click(
        amino_export_pdf,
        inputs=None,
        outputs=[amino_pdf_file]
    )


    # 默认只训练四环素演示数据；氨基酸不使用虚构演示数据。
    demo.load(
        tet_train,
        inputs=[tet_data_table],
        outputs=[
            tet_train_report,
            tet_plot_pca,
            tet_plot_cm,
            tet_plot_hca,
            tet_data_table,
        ]
    )


# ============================================================
# 13. 启动
# ============================================================
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True
    )
