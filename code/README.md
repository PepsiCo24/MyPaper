# rsdet — 遥感目标检测实验框架

面向论文《遥感目标检测》实验复现的完整代码库：DIOR / HRRSD 数据准备、Faster R-CNN / RetinaNet / SSD / YOLOv8 基线、本文方法（CBAM 注意力 + ASFF 多尺度注意力融合 + 空洞上下文）、训练评估、跨数据集测试、消融实验与结果可视化。

```
code/
├── configs/                 # 所有实验的 YAML 配置
├── rsdet/
│   ├── data/                # VOC→COCO 转换、数据集、数据增强
│   ├── models/              # 注意力模块、FPN/ASFF 颈部、骨干、检测器
│   ├── engine/              # 训练循环、评估器
│   ├── tools/               # 命令行入口 (prepare/train/eval/ablation/...)
│   └── metrics.py           # COCO 指标 + F1
├── scripts/                 # Windows PowerShell / macOS shell 一键脚本
├── requirements.txt
└── README.md
```

## 1. 环境安装

推荐 Python 3.10–3.12。

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

GPU (CUDA 12.1) 环境：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

> macOS 只支持 CPU / MPS。本项目默认自动选择 `cuda > mps > cpu`，
> 可用 `--set train.device=cpu` 强制指定。

## 2. 数据准备

数据统一放在仓库根目录的 `datasets/`：

```
datasets/
├── DIOR/
│   ├── Annotations/trainval/*.xml
│   ├── Images/trainval/ Images/test/
│   └── coco/                # 本框架生成的 COCO json
└── HRRSD/
    ├── Annotations/*.xml    # 21,761 个 VOC 标注
    ├── JpegImages/*.jpg     # 21,761 张
    ├── labels/*.txt         # 官方 YOLO 标注
    ├── ImageSets/Main/*.txt # 官方 train/val/test 划分
    ├── coco/                # 本框架生成的 COCO json
    └── Classes.csv          # 类别索引
```

把 VOC XML 标注转换为统一 COCO 格式（DIOR 按 8:1:1 随机划分，HRRSD 使用官方划分）：

```bash
python -m rsdet.tools.prepare_data --dataset all
# 只处理 DIOR / 只取 10% 样本做调试
python -m rsdet.tools.prepare_data --dataset DIOR --sample-fraction 0.1
```

输出：`instances_{train,val,test}.json`、`instances_all.json`、`stats.json`
（含类别分布、small/medium/large 目标占比，可直接用于论文表 1）。

## 3. 训练

```bash
# 本文方法 (DIOR)
python -m rsdet.tools.train --config configs/dior_ours.yaml

# 基线
python -m rsdet.tools.train --config configs/dior_fasterrcnn.yaml
python -m rsdet.tools.train --config configs/dior_retinanet.yaml

# HRRSD
python -m rsdet.tools.train --config configs/hrrsd_ours.yaml
```

常用命令行覆盖（无需改文件）：

```bash
python -m rsdet.tools.train --config configs/dior_ours.yaml \
  --set train.epochs=50 train.batch_size=4 train.device=mps train.output_dir=results/dior_try
```

输出目录（`results/DIOR/ours/`）包含 `train.log`、`metrics.csv`、`best_model.pth`、
`last_model.pth`、`classes.json`、`config.yaml`、`test_metrics.json`、`summary.json`。

### YOLOv8 基线

```bash
python -m rsdet.tools.train_yolo --annotations ../datasets/DIOR/coco \
  --model yolov8n.pt --epochs 100 --imgsz 640 --batch 16 --name dior_yolov8n
```

会先把 COCO json 转成 YOLO txt 格式（`datasets/yolo_format/DIOR`），再调用 Ultralytics 训练。

## 4. 评估与可视化

```bash
# 测试集指标 (mAP/AP50/AP75/F1/APs/APm/APl + 逐类 AP)
python -m rsdet.tools.evaluate --config configs/dior_ours.yaml \
  --weights results/DIOR/ours/best_model.pth --split test --save-preds

# 训练曲线
python -m rsdet.tools.plot_curves --csv results/DIOR/ours/metrics.csv \
  results/DIOR/fasterrcnn/metrics.csv --out results/curves.png

# PR 曲线
python -m rsdet.tools.plot_pr_curve --preds results/DIOR/ours/eval_test_preds.json \
  --gt ../datasets/DIOR/coco/instances_test.json --out results/pr_dior.png

# 单图 / 目录推理
python -m rsdet.tools.detect --config configs/dior_ours.yaml \
  --weights results/DIOR/ours/best_model.pth --source ../datasets/DIOR/Images/test --out results/detect

# 参数量与推理时延
python -m rsdet.tools.bench --config configs/dior_ours.yaml --size 640
```

## 5. 跨数据集实验

在源域训练、目标域测试，仅统计两数据集**共有类别**：

```bash
python -m rsdet.tools.cross_dataset --config configs/dior_ours.yaml \
  --weights results/DIOR/ours/best_model.pth --target HRRSD

python -m rsdet.tools.cross_dataset --config configs/hrrsd_ours.yaml \
  --weights results/HRRSD/ours/best_model.pth --target DIOR
```

结果写入 `results/<dataset>/<exp>/cross_<target>/cross_metrics.json`。

## 6. 消融实验

```bash
python -m rsdet.tools.ablation --config configs/ablation_dior.yaml --out results/ablation/dior
python -m rsdet.tools.ablation --config configs/ablation_hrrsd.yaml --out results/ablation/hrrsd
```

| 变体 | 说明 |
| --- | --- |
| `full` | 完整模型（CBAM + ASFF + 空洞上下文） |
| `no_attention` | 去掉注意力（替换为恒等映射） |
| `se_attention` | 注意力换成 SE |
| `no_asff` | 特征融合改为普通 FPN 相加 |
| `no_context` | 去掉空洞上下文模块 |
| `resnet18_light` | 换成轻量骨干 ResNet-18 |
| `onestage` | 单阶段版本（RetinaNet 头） |

## 7. 模型与实现要点

| 模块 | 实现 | 位置 |
| --- | --- | --- |
| 骨干 | ResNet-18/34/50/101 (ImageNet 预训练) | `models/backbone.py` |
| 通道注意力 | SE / CBAM 通道分支 | `models/attention.py` |
| 空间注意力 | CBAM 空间分支 (7×7) | `models/attention.py` |
| 多尺度融合 | FPN 自顶向下 + 横向连接 | `models/neck.py` |
| 注意力融合 | ASFF (softmax 权重自适应融合) | `models/neck.py` |
| 上下文增强 | 空洞卷积 (dilation=1,2,3) + 全局分支 | `models/neck.py` |
| 检测头 | Faster R-CNN (RPN + RoIAlign) / RetinaNet | `models/detectors.py` |

损失函数由 torchvision 检测器提供：分类交叉熵 / Focal Loss，框回归 Smooth-L1，
RPN 使用二分类交叉熵 + Smooth-L1。训练采用 SGD(momentum=0.9) 或 AdamW、
余弦退火、warmup、梯度裁剪，支持混合精度（CUDA）。

## 8. 复现论文表格的推荐流程

1. `python -m rsdet.tools.prepare_data --dataset all`
2. 依次训练 `dior_fasterrcnn / dior_retinanet / dior_ours` 与对应 HRRSD 配置；
3. `python -m rsdet.tools.evaluate ... --split test` 得到表 2（mAP/AP50/AP75/F1）；
4. `python -m rsdet.tools.cross_dataset ...` 得到表 3（跨数据集）；
5. `python -m rsdet.tools.ablation ...` 得到表 4（消融）；
6. `plot_curves.py` / `plot_pr_curve.py` 生成图 2 与 PR 曲线。

> 单卡 RTX 4090 上，640×640 输入、batch=16 时，Faster R-CNN 系列约 12–24 h/数据集；
> Apple Silicon CPU 仅适合冒烟测试与调试（`configs/smoke_dior.yaml`）。

## 9. 本机验证记录 (macOS / Apple Silicon, CPU)

| 检查项 | 结果 |
| --- | --- |
| 依赖安装 | torch 2.9.1 + torchvision 0.24.1 (CPU)，numpy/pycocotools/opencv/matplotlib 均可用 |
| 数据 | DIOR 23,463 图 / 192,465 实例 / 20 类；HRRSD 21,761 图 / 57,136 实例 / 13 类 |
| 标注转换 | `prepare_data --dataset all` 通过，生成 `instances_{train,val,test}.json` |
| 模型构建 | Faster R-CNN / RetinaNet / 单阶段 / SSD 均可前向+反向 |
| 端到端训练 | `configs/smoke_dior.yaml`（DIOR 64 张，1 epoch）通过 |
| 过拟合自检 | `python -m rsdet.tools.self_test` 通过（8 张合成图，mAP≈0.07，证明链路连通） |
| 评估 | `evaluate`（mAP/AP50/AP75/F1/APs/APm/APl + 逐类 AP）通过 |
| 跨数据集 | `cross_dataset --target HRRSD --limit 200` 通过（自动取共有类别） |
| 消融 | `ablation` 多配置串行执行通过 |
| 可视化 | `plot_curves` / `plot_pr_curve` / `detect` 均生成图片 |
| 基准 | `bench` 输出参数量与 CPU 时延（ResNet-18@320: 29.4 M, 116 ms/图） |

> 说明：CPU 上仅做"链路正确性"验证。真实精度需要用 GPU 按 `configs/*.yaml`
> 训练完整 50–100 epoch；执行摘要表 2/表 3 中的数值是示例占位，需用本框架跑出的
> `test_metrics.json` 替换。

## 10. 常见问题

- **显存不足**：调小 `train.batch_size` 与 `data.train_size`，或用 `train.accumulate` 梯度累积。
- **`num_classes` 不匹配**：模型类别数由数据自动推断（`classes.json`），换数据集无需改代码。
- **mAP 为 0**：检查 `instances_*.json` 的 `info.image_root` 是否为绝对路径。
- **Windows 路径**：脚本使用 `pathlib`/`os.path`，PowerShell 下直接运行即可。
