# DMC-TopoNet 裂缝分割研究代码

本项目使用 PyTorch 实现裂缝分割研究模型，读取 `datasets/` 中的多边形标注；训练过程不依赖 Ultralytics，也不会在训练时读取测试集。

## 研究问题

与普通 U-Net 相比，显式建模尺度选择、方向信息和拓扑结构，能否减少细裂缝漏检及预测断裂？

提出的 **DMC-TopoNet**（方向多尺度上下文与拓扑辅助监督网络）包括以下设计：

1. **自适应多尺度上下文**：并行空洞卷积分支捕捉不同宽度的裂缝和周围纹理，再通过尺度注意力按图像自适应融合。
2. **方向上下文与门控跳连**：水平、垂直条形卷积提取细长结构；门控解码器抑制纹理噪声通过高分辨率特征传入预测结果。
3. **拓扑感知损失**：将区域 BCE、Dice 与软 clDice、骨架辅助分支结合，并用低权重的解码器掩码进行深度监督。

这些设计是需要实验验证的研究假设，不代表已经达到当前最佳水平。多尺度、方向注意力和拓扑感知裂缝分割已有相关研究，因此不能仅凭组合这些模块就宣称创新。论文贡献需要由裂缝连续性提升、严格消融、跨数据集测试和清楚的适用边界来支撑。

## 数据使用规范

- 数据加载器会将 YOLO 分割多边形标注栅格化为二值掩码。
- 训练阶段只读取 `train`；模型选择使用 `val` 上 Dice 与 clDice 的均值；测试集只通过单独的评估命令读取。
- 有一张空标签但图像中可见裂缝的样本已从当前有效数据划分中移除。
- 不要根据测试结果反复调阈值或改模型。若根据实验结果多次做出设计决策，应另找外部数据集或重新建立独立留出集。

## 安装依赖

先根据 GPU 和 CUDA 驱动安装相匹配的 CUDA 版 PyTorch，再安装其余依赖：

```powershell
pip install -r requirements-research.txt
```

## 训练

请在项目根目录运行。默认训练 120 轮、批量大小为 8、数据加载 worker 数为 2，使用 AdamW、余弦学习率衰减；检测到 CUDA 时启用混合精度，并使用早停。若显存不足，请调小批量大小。

```powershell
python train_crackseg.py --data datasets/crack-seg.yaml --variant full --output runs/dmc_toponet
```

运行结果保存在指定目录，包括 `best.pt`、`last.pt`、`history.csv` 和 `summary.json`。`best.pt` 根据验证集 Dice 与 clDice 的均值选出。

## 消融实验

每条命令都会启动一个新实验，并把结果写入独立目录：

```powershell
python train_crackseg.py --variant unet --output runs/ablation_unet
python train_crackseg.py --variant no_direction --output runs/ablation_no_direction
python train_crackseg.py --variant no_attention --output runs/ablation_no_attention
python train_crackseg.py --variant no_topology --output runs/ablation_no_topology
```

- `unet`：移除上下文模块和门控跳连，只使用 BCE 与 Dice 损失。
- `no_direction`：移除条形方向卷积分支。
- `no_attention`：尺度分支使用均匀融合权重，并移除空间门控。
- `no_topology`：保留完整网络，但移除拓扑损失和骨架监督。

建议每种设置至少使用三个随机种子重复训练，并在论文表格中报告均值和标准差。

## 最终测试集评估

使用验证集确定模型和检查点后，再单独评估一次留出的测试集：

```powershell
python evaluate_crackseg.py --data datasets/crack-seg.yaml --checkpoint runs/dmc_toponet/best.pt --split test --save-predictions
```

评估器输出按图像平均的 Dice、IoU、Precision、Recall 和 clDice。预测二值掩码保存在 `runs/dmc_toponet/evaluation/test_masks`。若要投稿，建议在许可和标签格式允许的前提下，增加 Crack500、DeepCrack 或 CFD 等独立数据集；仅用当前 112 张测试图像，不足以支撑有力的跨场景泛化结论。

## 论文实验建议

- 与 U-Net 基线及独立实现的标准分割模型比较，例如 U-Net++、DeepLabV3+ 和 SegFormer-B0；统一输入分辨率、数据划分和增强设置。
- 分别消融尺度选择、方向分支、跳连门控和拓扑监督。
- 报告 Dice、IoU、Precision、Recall，并补充 clDice 或骨架连通性指标；若论文声称模型高效，还需报告参数量、吞吐速度和显存占用。
- 展示困难样本（细裂缝、交叉点、低对比度、纹理误检）和失败案例，不要只展示效果最好的图片。
- 如果数据来源显示存在同一原始场景的裁剪图或近重复图，应按来源或场景分组划分数据集。

