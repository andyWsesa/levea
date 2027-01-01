
AI Chemical Sensor Platform V5.5

环境:
Python 3.12.10 x64

第一次使用:
1. 双击 1_INSTALL_FIRST.cmd
2. 等待依赖安装完成
3. 双击 3_START_WITH_CONSOLE.cmd

功能规划:
- 四环素类检测
- 氨基酸检测
- 农药检测
- 抗生素检测
- 金属离子检测
- 阴离子检测
- 食品添加剂检测

支持通道:
比色
荧光强度
荧光比率
荧光峰位
荧光寿命
电化学
光热
SERS

机器学习:
KNN
SVM
Random Forest
LDA
Soft Voting Ensemble

包含:
PCA空间展示
3D可视化
Unknown拒识
PDF报告接口

当前可用路线:
- 四环素类：第一列为类别，后面必须正好 3 个传感通道。
- 氨基酸：第一列为类别，可从 比色 / 荧光 / 电化学 / 光热 / SERS 中勾选 2–5 个通道训练。

数据与结果解读:
- 每个类别至少需要 2 个样品；建议每类至少 5 个相互独立样品。
- 页面展示交叉验证和 OOF 结果；同一批次的重复测定不应同时用于训练和验证，否则准确率可能偏高。
- 出现 Unknown / Rejected 时，建议先复测；不要将分布外样品强制归入已知类别。

停止服务:
运行 4_STOP_SERVICE.cmd。它只会停止当前平台目录启动的服务，不会结束其他 Python 程序。
