# RSDet v2.1 · RTX 4090

[实验方案](../RSDet_v21_研究与实验方案.md) · [正式配置](configs/v21)

正式训练从 code 目录执行。请预先安装 CUDA 版 PyTorch、torchvision 和 requirements.txt 中的依赖。Windows 脚本优先使用 code/.venv/Scripts/python.exe，否则使用当前环境的 python。正式实验需选择单张 CUDA 显卡。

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
```

输出：`instances_{train,val,test}.json`、`instances_all.json`、`stats.json`
（含类别分布、small/medium/large 目标占比，可直接用于论文表 1）。

已有完整标注时请跳过数据准备，避免重建固定划分。

## 正式实验

| 数据集 | 阶段 | 微批 × 梯度累积 | 最终权重 |
|---|---|---|---|
| DIOR | 640 × 100 轮 → 800 × 40 轮 | 8 × 1 → 4 × 2 | 第二阶段 best_map50.pth |
| HRRSD | 640 × 200 轮 | 4 × 2 | last_model.pth |

```powershell
# 任选数据集，默认 Full。DIOR 自动按阶段串行。
.\scripts\02_train_dior.ps1
.\scripts\03_train_hrrsd.ps1
# 只训练三个分组留一变体
.\scripts\05_ablation.ps1 -Dataset DIOR
# 如需从头运行全部六个变体、两个数据集，以下入口替代上面三条
.\scripts\run_all.ps1
```

指定单个变体时使用 -Variant，允许 full、v2_control、no_scene、no_cbam、no_asff、no_context。各阶段主配置独立继承 configs/base.yaml。`v2_control` 是 v2.1 的同协议对照。分组消融统一使用 `scripts/05_ablation.ps1`。Faster R-CNN、RetinaNet 和 Ours-1stage 配置供基线对比使用，CPU 冒烟配置仅供调试。

脚本遇错即停，不清理已有结果。续训用 python -m rsdet.tools.train --config 对应阶段配置 --resume 对应阶段断点。若 DIOR 第一阶段已完成，请直接使用对应的 dior_800 配置。

## 最新参数与断点

三个阶段统一使用 `scale_rank: 128`。v2.1 选择器启用 `action_interaction: true` 和 `action_regret: 0.25`，v2_control 仅使用相同的尺度投影。旧权重不可作为新实验的起点。采用补充实验覆盖项时，请用 Python 入口，并在接续、评测时保持相同的模型参数。

## RTX 4090 吞吐记录

新实验默认 `train.fast_io=true`。训练进程跨轮复用，输入按微批以 uint8 上传，框与类别分别合并。图像在 GPU 上归一化。每轮的吞吐与峰值显存写入 `throughput.csv`。新目录带 `_fastio`，恢复和 DIOR 两阶段接续均须保持输入模式一致。使用已开始的旧实验时请沿用原提交，避免改变样本顺序。Windows 内存紧张时可在新实验开始前将三个主配置中的 `data.num_workers` 从 4 统一降到 2 或 0。

最终 TTA 在 CUDA 上默认按每个视图 2 张推理，评测 JSON 的 `tta_passes` 记录耗时与图像吞吐。可在 Python 评测命令末尾添加 `--set train.tta_batch_size=1` 恢复逐图推理，所有正式变体需统一设置。

## 最终评测

训练不自动使用测试集。锁定权重后，使用 04_evaluate.ps1 并明确提供 -Dataset、-Variant、-Weights 和 -Out。原图与水平翻转合并后按类别 NMS，主表只用 mAP50。跨数据集评测为独立诊断，不进入主表。详见根目录实验方案。
