# RSDet v2.1 · RTX 4090

[实验方案](../RSDet_v21_研究与实验方案.md) · [正式配置](configs/v21)

正式训练从 code 目录执行。请预先安装 CUDA 版 PyTorch、torchvision 和 requirements.txt 中的依赖。Windows 脚本优先使用 code/.venv/Scripts/python.exe，否则使用当前环境的 python。正式实验需选择单张 CUDA 显卡。

数据根目录为仓库下 datasets/DIOR 和 datasets/HRRSD。

从 code 目录操作。使用开发者发布的 ImageSets/Main 下 train.txt、val.txt、test.txt，提供完整图像和水平框 XML。若同时有旋转标注，请将水平框放在名称含 Horizontal 或 HBB 的目录。首次转换生成 coco_official，旧 coco 不参与。已有新格式标注时跳过转换。脚本只训练，评测需显式调用。

```powershell
.\scripts\01_prepare_data.ps1 -Dataset all
# 全部 48 个阶段，或按需用下方分组入口，勿重复运行
.\scripts\run_all.ps1
# 分组方案（以 DIOR 为例）
.\scripts\07_compare.ps1 -Dataset DIOR
.\scripts\05_ablation.ps1 -Dataset DIOR
# 单变体示例（与上述队列二选一）
.\scripts\02_train_dior.ps1 -Variant full -Seed 43
.\scripts\03_train_hrrsd.ps1 -Variant full -Seed 43
```

评测示例中 $Weights 指向对应末轮 last_model.pth，权重和配置的种子须一致。增加 -NoTTA 并更换输出文件可做单视图诊断。

```powershell
.\scripts\04_evaluate.ps1 -Dataset DIOR -Variant full -Seed 42 -Weights $Weights -Out results/dior_full_42.json
```

已完成第一阶段时仅用 Python 入口启动对应的 dior_800 配置。中断后以同阶段配置和 --resume 指定断点，非默认种子追加 --set seed=43 或 seed=44。

## RTX 4090 吞吐记录

新实验默认 `train.fast_io=true`。训练进程跨轮复用，输入按微批以 uint8 上传，框与类别分别合并。图像在 GPU 上归一化。每轮的吞吐与峰值显存写入 `throughput.csv`。新目录带 `_fastio`，恢复和 DIOR 两阶段接续均须保持输入模式一致。使用已开始的旧实验时请沿用原提交，避免改变样本顺序。Windows 内存紧张时可在新实验开始前将三个主配置中的 `data.num_workers` 从 4 统一降到 2 或 0。

最终 TTA 在 CUDA 上默认按每个视图 2 张推理，评测 JSON 的 `tta_passes` 记录耗时与图像吞吐。可在 Python 评测命令末尾添加 `--set train.tta_batch_size=1` 恢复逐图推理，所有正式变体需统一设置。

## 最终评测

训练不自动使用测试集。锁定权重后，使用 04_evaluate.ps1 并明确提供 -Dataset、-Variant、-Weights 和 -Out。原图与水平翻转合并后按类别 NMS，主表只用 mAP50。跨数据集评测为独立诊断，不进入主表。详见根目录实验方案。
