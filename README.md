# DMC-TopoNet — 裂缝分割研究代码

基于 PyTorch 的裂缝（crack）分割实验代码，训练过程不依赖 Ultralytics，直接读取 YOLO 格式的多边形标注并栅格化为二值掩码。

研究问题：相比普通 U-Net，显式建模**尺度选择、方向信息、拓扑结构**，能否减少细裂缝漏检与预测断裂。

完整的实验设计、消融设置与论文写作建议见 [README_RESEARCH.md](README_RESEARCH.md)。

## 目录结构

```
crack-seg/
├── crackseg_research/          # 核心包
│   ├── model.py                # DMC_TopoNet、多尺度方向上下文、门控跳连
│   ├── data.py                 # 数据集读取与标注栅格化
│   └── losses.py               # BCE / Dice / 软 clDice / 骨架监督
├── datasets/
│   └── crack-seg.yaml          # 数据集配置（图片与标签不入库）
├── train_crackseg.py           # 训练（含消融变体）
├── evaluate_crackseg.py        # 验证集 / 测试集评估
├── predict_test_visualize.py   # 预测结果可视化
├── requirements-research.txt   # 依赖
└── README_RESEARCH.md          # 研究说明与实验方案
```

## 环境准备

推荐用 conda 建一个独立环境（本项目验证过 Python 3.9 + PyTorch 2.8）：

```powershell
conda create -n crackseg python=3.9 -y
conda activate crackseg
pip install -r requirements-research.txt
```

如需 GPU，先按显卡驱动版本安装对应的 CUDA 版 PyTorch，再装其余依赖：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-research.txt
```

## 数据说明

`datasets/images/`（4028 张）与 `datasets/labels/` 合计约 105 MB，**不随仓库分发**，已在 `.gitignore` 中排除。

数据为 Ultralytics 公开的 crack-seg 数据集，可直接下载：

```powershell
# 下载后解压到 datasets/ 下，保持 images/ 与 labels/ 的目录结构
curl -L -o crack-seg.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip
```

划分：train 3717 张 / val 199 张 / test 112 张，单类别 `crack`。路径配置见 `datasets/crack-seg.yaml`。

## 训练

在项目根目录执行：

```powershell
python train_crackseg.py --data datasets/crack-seg.yaml --variant full --output runs/dmc_toponet
```

默认 120 轮、batch 8、AdamW + 余弦衰减，检测到 CUDA 时启用混合精度与早停。显存不足就调小 `--batch-size`。

产物：`best.pt`、`last.pt`、`history.csv`、`summary.json`，其中 `best.pt` 按验证集 Dice 与 clDice 的均值选出。

消融实验（每个变体写入独立目录）：

```powershell
python train_crackseg.py --variant unet          --output runs/ablation_unet
python train_crackseg.py --variant no_direction  --output runs/ablation_no_direction
python train_crackseg.py --variant no_attention  --output runs/ablation_no_attention
python train_crackseg.py --variant no_topology   --output runs/ablation_no_topology
```

## 评估与可视化

```powershell
python evaluate_crackseg.py --data datasets/crack-seg.yaml --checkpoint runs/dmc_toponet/best.pt --split test --save-predictions
python predict_test_visualize.py --checkpoint runs/dmc_toponet/best.pt
```

评估输出按图像平均的 Dice、IoU、Precision、Recall 与 clDice。

## 在 VS Code 中使用

1. 用 VS Code 打开项目根目录：`code .`，或菜单「文件 → 打开文件夹」选中 `crack-seg`
2. 按 `Ctrl+Shift+P` → 输入 `Python: Select Interpreter` → 选择装了 torch 的那个环境
   （本机为 `E:\anaconda3\envs\yolo\python.exe`，已在 `.vscode/settings.json` 中预置）
3. 首次打开会提示安装推荐扩展（Python），装完即可补全与断点调试
4. 按 `F5` 打开调试面板，已内置「训练」「评估」「可视化」三个配置，可直接运行
5. 想在终端里跑，用 `Ctrl+~` 打开集成终端，确认提示符前有环境名即可

## 注意

- 训练只读取 `train`，模型选择用 `val`，测试集必须单独评估，不要反复拿测试结果调参
- `runs/` 与权重文件已排除在版本控制外，需要分享结果请另存
