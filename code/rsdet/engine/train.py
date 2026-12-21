"""训练与评估引擎。"""
from __future__ import annotations

import json
from contextlib import contextmanager
import os
import random
from time import perf_counter
from typing import Dict
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from ..data.dataset import (CocoDetectionDataset, build_eval_transforms,
                            build_train_transforms, collate_fn)
from ..data.throughput import EpochImages, EpochOrder, pack_train, unpack_train
from ..metrics import DetectionEvaluator
from ..models.detectors import build_model
from ..utils.config import Config, configure_run, save_config
from .versions import check_protocol, checkpoint_model, initialize, managed
from ..utils.misc import (CsvLogger, Timer, count_parameters, load_checkpoint,
                          save_checkpoint, set_seed, setup_logger)


def _device(name: str = "auto") -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _ann_dir(cfg: Config) -> str:
    path = str(cfg.data.annotations_dir)
    try:
        return path.format(dataset=cfg.data.dataset)
    except (KeyError, IndexError):
        return path


def build_loaders(cfg: Config, logger, *, fast_io=False) -> Dict[str, DataLoader]:
    ann_dir = _ann_dir(cfg)
    train_ds = CocoDetectionDataset(
        os.path.join(ann_dir, "instances_train.json"),
        transforms=build_train_transforms(cfg.data), skip_empty=bool(cfg.data.get("skip_empty", False)),
        max_samples=cfg.data.get("max_train_samples"), uint8_images=fast_io,
    )
    val_ds = CocoDetectionDataset(
        os.path.join(ann_dir, "instances_val.json"),
        transforms=build_eval_transforms(cfg.data), max_samples=cfg.data.get("max_val_samples"),
    )
    if cfg.data.get("train_split") == "trainval":
        extra = CocoDetectionDataset(os.path.join(ann_dir, "instances_val.json"),
                                     transforms=build_train_transforms(cfg.data), uint8_images=fast_io,
                                     skip_empty=bool(cfg.data.get("skip_empty", False)))
        if extra.cat_id_to_label != train_ds.cat_id_to_label or extra.classes != train_ds.classes:
            raise ValueError("Incompatible train/val categories")
        if set(train_ds.img_ids).intersection(extra.img_ids):
            raise ValueError("Overlapping train and val image IDs")
        combined = ConcatDataset([train_ds, extra])
        combined.classes, combined.num_classes = train_ds.classes, train_ds.num_classes
        combined.cat_id_to_label = train_ds.cat_id_to_label
        train_ds = combined
    if cfg.data.get("expected_train") and len(train_ds) != cfg.data.expected_train:
        raise ValueError(f"Frozen training count mismatch: {len(train_ds)} vs {cfg.data.expected_train}")
    test_ds = CocoDetectionDataset(
        os.path.join(ann_dir, "instances_test.json"),
        transforms=build_eval_transforms(cfg.data), max_samples=cfg.data.get("max_test_samples"),
    )
    num_workers = int(cfg.data.get("num_workers", 0))
    batch = int(cfg.train.get("batch_size", 4))
    tuned = cfg.train.get("hardware_profile") == "rtx4090"
    io = {}
    if tuned:
        io["pin_memory"] = True
        if num_workers > 0:
            io["prefetch_factor"] = int(cfg.data.get("prefetch_factor", 2))
    if fast_io:
        seed = int(cfg.get("seed", 42))
        train_loader = DataLoader(
            EpochImages(train_ds), sampler=EpochOrder(train_ds, seed),
            generator=torch.Generator().manual_seed(seed),
            batch_size=batch, num_workers=num_workers, persistent_workers=num_workers > 0,
            collate_fn=pack_train, drop_last=False, **io)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch, shuffle=True, num_workers=num_workers,
            collate_fn=collate_fn, drop_last=False,
            **(io if tuned else {"pin_memory": torch.cuda.is_available()}))
    loaders = {
        "train": train_loader,
        "val": DataLoader(val_ds, batch_size=int(cfg.train.get("eval_batch_size", batch)),
                          shuffle=False, num_workers=num_workers, collate_fn=collate_fn, **io),
        "test": DataLoader(test_ds, batch_size=int(cfg.train.get("eval_batch_size", batch)),
                           shuffle=False, num_workers=num_workers, collate_fn=collate_fn, **io),
    }
    logger.info(f"数据集: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
                f"classes={train_ds.num_classes}")
    return {"loaders": loaders, "datasets": {"train": train_ds, "val": val_ds, "test": test_ds}}


@torch.no_grad()
def evaluate(model, loader, dataset, device, ann_file: str, amp: bool = False) -> Dict:
    model.eval()
    label_to_cat = {v: k for k, v in dataset.cat_id_to_label.items()}
    evaluator = DetectionEvaluator(ann_file, label_to_cat)
    for images, targets in loader:
        images = [img.to(device, non_blocking=loader.pin_memory) for img in images]
        with torch.autocast(device_type=device.type, enabled=amp):
            outputs = model(images)
        evaluator.update(outputs, targets)
    return evaluator.compute()


def _param_groups(model, base_lr: float, backbone_lr_scale: float = 1.0):
    backbone, head = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (backbone if "backbone" in name else head).append(param)
    groups = [{"params": head, "lr": base_lr}]
    if backbone:
        groups.append({"params": backbone, "lr": base_lr * backbone_lr_scale})
    return groups


def _build_scheduler(optimizer, cfg, steps_per_epoch: int):
    epochs = int(cfg.train.epochs)
    kind = str(cfg.train.get("scheduler", "cosine")).lower()
    if kind == "step":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=cfg.train.get("milestones", [int(epochs * 0.6), int(epochs * 0.85)]),
            gamma=float(cfg.train.get("gamma", 0.1)))
    if kind == "none":
        return None
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - int(cfg.train.get("warmup_epochs", 0)), 1),
        eta_min=float(cfg.train.get("min_lr", 1e-5)))


def _rng_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


@contextmanager
def _training_precision(t):
    """Scope TF32 to this study, including validation, never to other runs."""
    if t.get("hardware_profile") != "rtx4090":
        yield
        return
    if not torch.cuda.is_available() or _device(t.get("device", "auto")).type != "cuda":
        raise RuntimeError("Select a single CUDA device for the RTX 4090 profile")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The RTX 4090 study expects one process and one GPU")
    mm, conv = torch.backends.cuda.matmul, torch.backends.cudnn
    previous = mm.allow_tf32, conv.allow_tf32
    try:
        mm.allow_tf32 = t.tf32
        conv.allow_tf32 = t.tf32
        yield
    finally:
        mm.allow_tf32, conv.allow_tf32 = previous


def train(cfg: Config) -> Dict:
    cfg = configure_run(cfg)
    check_protocol(cfg)
    with _training_precision(cfg.train):
        return _train(cfg)


def _train(cfg: Config) -> Dict:
    tuned = cfg.train.get("hardware_profile") == "rtx4090"
    out_dir = cfg.train.output_dir
    if tuned and not cfg.train.get("resume") and any(
            os.path.isfile(os.path.join(out_dir, f))
            for f in ("last_model.pth", "best_map50.pth", "metrics.csv")):
        raise FileExistsError(f"Preserve previous study: use --resume or a new --output-dir: {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logger(os.path.join(out_dir, "train.log"))
    set_seed(int(cfg.get("seed", 42)))
    device = _device(cfg.train.get("device", "auto"))
    logger.info(f"设备: {device} | 模型: {cfg.model.name} | 数据集: {cfg.data.dataset}")

    fast_io = tuned and cfg.train.get("fast_io", False)
    built = build_loaders(cfg, logger, fast_io=fast_io)
    loaders, datasets = built["loaders"], built["datasets"]
    train_ds = datasets["train"]
    num_classes = train_ds.num_classes + 1
    model = build_model(cfg.model, num_classes).to(device)
    restored, stage_source, updates = initialize(cfg, model, train_ds.classes)
    if stage_source and cfg.train.get("stage") == "dior_800":
        logger.info(f"DIOR 800 source={stage_source['path']} epoch={stage_source['epochs']} "
                    f"lr={cfg.train.lr} warmup_epochs={cfg.train.get('warmup_epochs', 0)}")
    save_config(cfg, os.path.join(out_dir, "config.yaml"))
    logger.info(f"可训练参数: {count_parameters(model) / 1e6:.2f} M")

    with open(os.path.join(out_dir, "classes.json"), "w", encoding="utf-8") as fp:
        json.dump({"classes": train_ds.classes,
                   "cat_id_to_label": {str(k): v for k, v in train_ds.cat_id_to_label.items()}},
                  fp, ensure_ascii=False, indent=2)

    lr = float(cfg.train.lr)
    if str(cfg.train.get("optimizer", "sgd")).lower() == "adamw":
        optimizer = torch.optim.AdamW(_param_groups(model, lr, float(cfg.train.get("backbone_lr_scale", 0.1))),
                                      weight_decay=float(cfg.train.get("weight_decay", 1e-4)))
    else:
        optimizer = torch.optim.SGD(_param_groups(model, lr, float(cfg.train.get("backbone_lr_scale", 0.1))),
                                    momentum=float(cfg.train.get("momentum", 0.9)),
                                    weight_decay=float(cfg.train.get("weight_decay", 5e-4)), nesterov=True,
                                    **({"foreach": False} if tuned else {}))
    accum = max(int(cfg.train.get("accumulate", 1)), 1)
    max_iters = cfg.train.get("max_iters_per_epoch")
    num_batches = min(len(loaders["train"]), int(max_iters)) if max_iters else len(loaders["train"])
    updates_per_epoch = (num_batches + accum - 1) // accum
    schedule_steps = updates_per_epoch if tuned else len(loaders["train"])
    scheduler = _build_scheduler(optimizer, cfg, schedule_steps)
    warmup_iters = int(cfg.train.get("warmup_epochs", 0)) * schedule_steps
    if tuned:
        logger.info(f"GPU={torch.cuda.get_device_name(device)} micro={cfg.train.batch_size} "
                    f"accumulate={accum} effective={cfg.train.batch_size * accum} "
                    f"updates/epoch={updates_per_epoch} warmup_updates={warmup_iters} "
                    f"tf32={cfg.train.tf32} roi_chunk={cfg.model.roi_chunk}")
    initial_lrs = [group["lr"] for group in optimizer.param_groups]
    selection = "AP50" if cfg.train.get("study21") else "mAP"
    best_file = "best_map50.pth" if selection == "AP50" else "best_model.pth"
    start_epoch, best_map = 0, -1.0
    use_amp = bool(cfg.train.get("amp", False)) and device.type == "cuda"
    scaled = use_amp and managed(cfg)
    scaler = (torch.amp.GradScaler("cuda", enabled=scaled) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=scaled))
    run_id = uuid4().hex if managed(cfg) else None
    if managed(cfg):
        # Keep sampler and worker seeds independent of the number of optional layers.
        set_seed(int(cfg.get("seed", 42)))
    resume = cfg.train.get("resume")
    global_iter = 0
    if restored is not None:
        if managed(cfg) or "optimizer" in restored:
            optimizer.load_state_dict(restored["optimizer"])
        if managed(cfg):
            global_iter = restored["stage_steps"]
            run_id = restored.get("run_id")
            if scaled and restored.get("scaler"):
                scaler.load_state_dict(restored["scaler"])
            if restored.get("rng"):
                _restore_rng(restored["rng"], device)
            else:
                logger.warning("Checkpoint predates RNG state capture. Sample order may differ.")
            if scheduler is not None:
                scheduler.load_state_dict(restored["scheduler"])
        start_epoch = restored.get("epoch", 0) + 1
        best_map = restored.get("best_map", -1.0)
        del restored
        logger.info(f"从 {resume} 恢复, epoch={start_epoch}")

    def record_update(opt, args, kwargs):
        # GradScaler skips optimizer.step on overflow, so this hook will not fire.
        nonlocal global_iter, updates
        global_iter += 1
        updates += 1
        if global_iter < warmup_iters:
            scale = (global_iter + 1) / max(warmup_iters, 1)
            for group, base_lr in zip(opt.param_groups, initial_lrs):
                group["lr"] = base_lr * scale

    if cfg.train.get("study21") and not global_iter and warmup_iters:
        # Only the new controlled study adjusts the first update as well.
        for group, base_lr in zip(optimizer.param_groups, initial_lrs):
            group["lr"] = base_lr / warmup_iters
    optimizer.register_step_post_hook(record_update)
    grad_clip = float(cfg.train.get("grad_clip", 10.0))
    epochs = int(cfg.train.epochs)
    eval_every = int(cfg.train.get("eval_every", 1))
    csv = CsvLogger(os.path.join(out_dir, "metrics.csv"))
    loss_keys = ("loss_classifier", "loss_box_reg", "loss_rpn_box_reg", "loss_objectness",
                 "loss_route", "loss_probe", "loss_context")
    if cfg.model.get("version") == "v2_1":
        loss_keys += ("loss_v21_cls", "loss_v21_reg", "loss_v21_occ")
    if tuned:
        if fast_io:
            clock = CsvLogger(os.path.join(out_dir, "throughput.csv"),
                              ["epoch", "images", "train_seconds", "images_per_second",
                               "updates_per_second", "skipped_updates", "peak_allocated_mib",
                               "peak_reserved_mib"])
            logger.info(f"Packed uint8 input, workers={cfg.data.num_workers}, "
                        f"persistent={cfg.data.num_workers > 0}, sampler=seed+epoch")
        csv.fieldnames.extend(["updates", "skipped_updates", "peak_train_allocated_mib",
                               "peak_train_reserved_mib", *loss_keys[4:]])
    trainval = cfg.data.get("train_split") == "trainval"
    if trainval:
        logger.info("trainval includes validation images. Using last_model.pth without validation selection.")
    heads = getattr(model, "roi_heads", None)
    has_aux = hasattr(heads, "update_step")
    for epoch in range(start_epoch, epochs):
        model.train()
        if tuned:
            torch.cuda.reset_peak_memory_stats(device)
            epoch_start_updates = updates
            optimizer.zero_grad(set_to_none=True)
        if fast_io:
            loaders["train"].sampler.epoch = epoch
            # Bound timings to the train pass. Include I/O, omit validation & saving.
            torch.cuda.synchronize(device)
            started = perf_counter()
        timer = Timer()
        totals = torch.zeros(1 + len(loss_keys), device=device)
        seen = 0
        for step, (images, targets) in enumerate(loaders["train"]):
            if max_iters and step >= int(max_iters):
                break
            if fast_io:
                images, targets = unpack_train(images, targets, device)
            else:
                images = [img.to(device, non_blocking=True) for img in images]
                targets = [{k: (v.to(device, non_blocking=tuned) if torch.is_tensor(v) else v)
                            for k, v in t.items()} for t in targets]
            if has_aux:
                heads.update_step = updates
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            if tuned:
                # No drop_last: weight each mean by its share of actual window images.
                first = (step // accum) * accum * cfg.train.batch_size
                window = min(cfg.train.batch_size * accum, len(train_ds) - first)
                backward_loss = loss * (len(images) / window)
            else:
                divisor = min(accum, num_batches - (step // accum) * accum)
                backward_loss = loss / divisor
            scaler.scale(backward_loss).backward()
            del backward_loss
            if (step + 1) % accum == 0 or step + 1 == num_batches:
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            weight = len(images) if tuned else 1
            with torch.no_grad():
                zero = loss.new_zeros(())
                totals.add_(torch.stack([loss] + [loss_dict.get(k, zero) for k in loss_keys]),
                            alpha=weight)
            seen += weight
            del loss_dict, loss, images, targets
            if step % int(cfg.train.get("log_interval", 20)) == 0:
                logger.info(f"epoch {epoch + 1}/{epochs} iter {step}/{len(loaders['train'])} "
                            f"loss {totals[0].item() / seen:.4f} lr {optimizer.param_groups[0]['lr']:.2e}")
        if (scheduler is not None and epoch >= int(cfg.train.get("warmup_epochs", 0))
                and (not tuned or (global_iter >= warmup_iters and updates > epoch_start_updates))):
            scheduler.step()

        avg = (totals / max(seen, 1)).tolist()
        row = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": avg[0], "loss_cls": avg[1], "loss_box": avg[2],
               "loss_rpn_box": avg[3], "loss_obj": avg[4]}
        if tuned:
            row.update(zip(loss_keys[4:], avg[5:]))
            done = updates - epoch_start_updates
            row.update(updates=done, skipped_updates=updates_per_epoch-done,
                       peak_train_allocated_mib=round(torch.cuda.max_memory_allocated(device)/2**20, 1),
                       peak_train_reserved_mib=round(torch.cuda.max_memory_reserved(device)/2**20, 1))
            if fast_io:
                # Converting totals to a list above has already synchronized CUDA.
                seconds = max(perf_counter() - started, 1e-9)
                clock.log(dict(epoch=epoch + 1, images=seen, train_seconds=seconds,
                               images_per_second=seen / seconds, updates_per_second=done / seconds,
                               skipped_updates=row["skipped_updates"],
                               peak_allocated_mib=row["peak_train_allocated_mib"],
                               peak_reserved_mib=row["peak_train_reserved_mib"]))
                logger.info(f"Train throughput {seen / seconds:.2f} images/s ({seconds:.1f}s)")
            logger.info(f"Optimizer updates {done}/{updates_per_epoch}, "
                        f"peak allocated {row['peak_train_allocated_mib']} MiB, "
                        f"reserved {row['peak_train_reserved_mib']} MiB")
        if has_aux:
            logger.info(f"Weighted epoch averages: route={avg[5]:.6g} probe={avg[6]:.6g} context={avg[7]:.6g}")
        if not tuned and cfg.model.get("version") == "v2_1":
            row.update(zip(loss_keys[7:], avg[8:]))
        extra_state = {}
        if managed(cfg):
            extra_state = dict(run_id=run_id, scaler=scaler.state_dict(),
                               optimizer_steps=updates, stage_steps=global_iter, stage_source=stage_source,
                               scheduler=scheduler.state_dict() if scheduler is not None else None)
        # Once val is used for training it cannot select a checkpoint.
        do_eval = not trainval and ((epoch + 1) % eval_every == 0 or epoch + 1 == epochs)
        if do_eval:
            metrics = evaluate(model, loaders["val"], datasets["val"], device,
                               os.path.join(_ann_dir(cfg), "instances_val.json"), use_amp)
            row.update({k: metrics[k] for k in ("mAP", "AP50", "AP75", "F1")})
            logger.info(f"[val] epoch {epoch + 1}: mAP={metrics['mAP']:.4f} "
                        f"AP50={metrics['AP50']:.4f} AP75={metrics['AP75']:.4f} F1={metrics['F1']:.4f}")
            if managed(cfg):
                extra_state["rng"] = _rng_state(device)
            if metrics[selection] > best_map:
                best_map = metrics[selection]
                save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "epoch": epoch, "best_map": best_map, "config": dict(cfg),
                                 "classes": train_ds.classes, **extra_state},
                                os.path.join(out_dir, best_file))
                logger.info(f"保存最优模型 ({selection}={best_map:.4f})")
        elif managed(cfg):
            extra_state["rng"] = _rng_state(device)
        row["time"] = timer.elapsed()
        csv.log(row)
        save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "epoch": epoch, "best_map": best_map, "config": dict(cfg),
                         "classes": train_ds.classes, **extra_state},
                        os.path.join(out_dir, "last_model.pth"))

    ckpt_path = os.path.join(out_dir, best_file)
    if cfg.train.get("study21") and not trainval and not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing validation AP50 winner: {ckpt_path}")
    if trainval or not os.path.exists(ckpt_path):
        if not trainval and managed(cfg):
            logger.warning("No local best checkpoint available. Falling back to last_model.pth.")
        ckpt_path = os.path.join(out_dir, "last_model.pth")
    test_metrics = {}
    if cfg.train.get("eval_test", True):
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        checkpoint_model(cfg, ckpt)
        if managed(cfg) and ckpt.get("run_id") != run_id:
            raise ValueError("Selected checkpoint belongs to a different run")
        model.load_state_dict(ckpt["model"])
        del ckpt
        test_metrics = evaluate(model, loaders["test"], datasets["test"], device,
                                os.path.join(_ann_dir(cfg), "instances_test.json"), use_amp)
        logger.info(f"[test] mAP={test_metrics['mAP']:.4f} AP50={test_metrics['AP50']:.4f} "
                    f"AP75={test_metrics['AP75']:.4f} F1={test_metrics['F1']:.4f}")
        with open(os.path.join(out_dir, "test_metrics.json"), "w", encoding="utf-8") as fp:
            json.dump(test_metrics, fp, ensure_ascii=False, indent=2)
    summary = {"best_val_mAP": None if trainval else best_map, "test": test_metrics, "checkpoint": ckpt_path}
    if selection == "AP50":
        summary["best_val_AP50"] = summary.pop("best_val_mAP")
        summary["official_digest"] = cfg.data.official_digest
        summary["seed"] = cfg.seed
    if managed(cfg):
        summary["stage_source"] = stage_source
        summary["checkpoint_selection"] = ("last_trainval" if trainval else
                                           "best_val_AP50" if selection == "AP50" else
                                           "best_val_mAP50_95" if os.path.basename(ckpt_path) == "best_model.pth"
                                           else "last_fallback")
        summary["test_uses_tta"] = False
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)
    return summary
