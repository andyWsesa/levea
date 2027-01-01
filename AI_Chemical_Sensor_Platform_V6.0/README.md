# AI Chemical Sensor Platform V6.0

Windows 本地多模态化学传感、机器学习分类与开放集拒识平台。V6.0 是独立工作副本；原 V5.5 目录未被删除或覆盖，原样兼容代码另存于 `legacy_v55/`。

## 快速启动

1. 双击 `1_INSTALL_FIRST.cmd` 创建 Python 3.12 虚拟环境并安装固定依赖。
2. 可选：双击 `2_CREATE_DESKTOP_ICON.cmd` 创建桌面快捷方式。
3. 双击 `3_START_WITH_CONSOLE.cmd` 启动 V6.0，浏览器访问 `http://127.0.0.1:7860`。
4. 如需查看原 V5.5 工作台副本，双击 `5_START_V5_COMPAT.cmd`。

主环境固定为 Gradio 4.44.1、Hugging Face Hub 0.25.2、FastAPI 0.112.2、Starlette 0.38.2、Pydantic 2.10.6，避免已知导入和 JSON Schema 兼容问题。UMAP 是可选功能：`pip install -r requirements-optional.txt`。

## 八个功能模块

1. CSV/XLSX 导入、项目配置、技术重复/独立制备标识、数据质量检查。
2. 配置驱动的 RGB、吸光度、荧光比率/峰值/位移、光热 ΔT/斜率和安全除法。
3. 分组无泄漏拆分、RF/SVM/KNN、交叉验证、模型比较、整体 Pipeline 保存/加载。
4. 验证集确定的置信度与分布距离阈值，输出 Accepted/Rejected/Review/Invalid；支持 LOCO。
5. 三个单通道、三个双通道、三通道 Early Fusion，以及单通道模型 Late Fusion。
6. Plotly PCA/LDA/UMAP 2D/3D、混淆矩阵、相关性和模型/通道比较，支持 HTML/PNG/SVG。
7. 独立测试集置换重要性和单样品局部扰动解释。
8. PDF 科研报告、模型版本目录和 Windows 启停脚本。

## 数据格式

建议保留 `sample_id`、`measurement_id`、`preparation_id`、`batch_id`、`analyte`、`concentration`、`concentration_unit`、`matrix`。技术重复应使用不同 `sample_id`/`measurement_id`，但共享同一个 `preparation_id`；训练/验证/测试按 `preparation_id` 或完整独立批次拆分。

各项目的实际波长和特征列只在 `projects/*.json` 中定义，不在算法中写死。内置 `tetracycline` 与 `amino-acid` 演示项目，`new-project-template.json` 可复制为新项目。电化学和 SERS 已预留通道接口，但不进入默认算法。

## 开放集边界

拒识阈值来自已知类别验证集的经验分布，不使用固定 0.8/0.9。LOCO 每轮把一个完整类别从训练中移除，再将其作为未知类别测试。Rejected 只说明样品不符合当前已建立的识别分布，不代表确定了它的化学身份。

## 测试

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pytest
```

测试覆盖数据质量、除零保护、派生特征、分组无泄漏、三类模型、模型保存/加载、LOCO、七组消融、Late Fusion、PCA 3D 和 PDF 输出。

## 研究方向说明

功能设计参考用户给出的多模态传感、机器学习解释和开放集识别文献 DOI：`10.1016/j.bios.2025.117286`、`10.1021/acs.analchem.6c01082`、`10.1016/j.snb.2026.139848`、`10.1016/j.snb.2022.131652`、`10.1002/adsr.202500172`。本软件不声称复现原论文模型或准确率。
