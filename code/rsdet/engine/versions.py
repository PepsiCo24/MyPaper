"""Explicit checkpoint boundaries for RSDet. Legacy checkpoints need no new keys."""
import os

from ..utils.config import resolve_model
from ..utils.misc import load_checkpoint


def managed(cfg):
    return cfg.model.get("version") in ("v2", "v2_1") or cfg.train.get("frozen_protocol", False)


def _architecture(m):
    # Resolution may change only in the explicit stage transfer or TTA after loading.
    return {k: v for k, v in m.items()
            if k not in ("size", "min_size", "max_size", "pretrained", "backbone_pretrained", "roi_chunk")}


def checkpoint_model(cfg, ckpt, *, transfer=False):
    saved = ckpt.get("config") or {}
    source = saved.get("model") or {}
    if source.get("version", "legacy") != cfg.model.get("version", "legacy"):
        raise ValueError("Architecture version mismatch. Legacy migration requires train.migrate_legacy")
    if not managed(cfg):
        return dict(source or cfg.model)
    check_protocol(cfg)
    if saved.get("data", {}).get("official_digest") != cfg.data.get("official_digest"):
        raise ValueError("Official annotations differ from the checkpoint")
    if saved.get("seed") != cfg.get("seed"):
        raise ValueError("Checkpoint seed differs")
    original = resolve_model(source)
    if _architecture(original) != _architecture(cfg.model):
        raise ValueError("Checkpoint architecture, module switches or auxiliary settings differ")
    stage = "dior_640" if transfer else cfg.train.get("stage", "single")
    train = saved.get("train", {})
    data = saved.get("data", {})
    if cfg.train.get("study21") or train.get("study21"):
        if not (cfg.train.get("study21") and train.get("study21")):
            raise ValueError("Do not mix historical runs with the v2.1 study")
        if not transfer and any(train.get(k) != cfg.train.get(k)
                                for k in ("lr", "warmup_epochs", "epochs", "selection_metric")):
            raise ValueError("Study schedule or checkpoint selection changed")
    if train.get("stage", "single") != stage or data.get("dataset") != cfg.data.dataset:
        raise ValueError("Checkpoint dataset or training stage mismatch")
    if bool(train.get("frozen_protocol")) != bool(cfg.train.get("frozen_protocol")):
        raise ValueError("Checkpoint protocol mismatch")
    if data.get("train_split", "train") != cfg.data.get("train_split", "train"):
        raise ValueError("Checkpoint training split mismatch")
    size = 640 if transfer else cfg.model.get("size", 640)
    if (original.get("size", 640) != size or (transfer and train.get("epochs") != 100)
            or original.get("min_size", size) != (size if transfer else cfg.model.get("min_size", size))
            or original.get("max_size", size * 2) != (size * 2 if transfer else cfg.model.get("max_size", size * 2))):
        raise ValueError("Checkpoint resolution or stage length mismatch")
    if stage == "dior_800":
        origin = ckpt.get("stage_source") or {}
        if (origin.get("stage") != "dior_640" or origin.get("epochs") != 100
                or origin.get("architecture") != _architecture(original)
                or not origin.get("path")):
            raise ValueError("Inconsistent DIOR stage-one provenance")
        if cfg.train.get("stage_weights") and os.path.normpath(cfg.train.stage_weights) != os.path.normpath(origin["path"]):
            raise ValueError("Requested DIOR stage-one source differs from checkpoint provenance")
    return dict(cfg.model)


def _check_single_gpu(t, d):
    if t.get("hardware_profile") is None:
        return
    if (t.hardware_profile != "rtx4090" or not t.get("study21")
            or not t.get("frozen_protocol")):
        raise ValueError("Unsupported hardware profile or missing v2.1 study protocol")
    micro, accum = t.get("batch_size"), t.get("accumulate")
    if (type(micro) is not int or type(accum) is not int
            or min(micro, accum) < 1 or micro * accum != 8):
        raise ValueError("Single-GPU study requires batch_size * accumulate == 8")
    if t.get("amp") is not True or type(t.get("tf32")) is not bool:
        raise ValueError("RTX 4090 requires AMP and an explicit TF32 setting")
    if type(t.get("fast_io", False)) is not bool:
        raise ValueError("train.fast_io must be boolean")
    for key, value, minimum in (("tta_batch_size", t.get("tta_batch_size", 1), 1),
                                 ("eval_batch_size", t.get("eval_batch_size"), 1),
                                 ("num_workers", d.get("num_workers"), 0),
                                 ("prefetch_factor", d.get("prefetch_factor", 2), 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid RTX 4090 option: {key}")


def check_protocol(cfg):
    t, m, d = cfg.train, cfg.model, cfg.data
    _check_single_gpu(t, d)
    if t.get("migrate_legacy") and (t.get("resume") or t.get("stage_weights")
                                    or t.get("frozen_protocol") or m.get("version") != "v2"):
        raise ValueError("Legacy migration is only for a new, non-protocol v2 run")
    if t.get("stage_weights") and t.get("stage") != "dior_800":
        raise ValueError("stage_weights is only for DIOR 800")
    if not t.get("frozen_protocol"):
        if t.get("stage") in ("dior_640", "dior_800", "hrrsd_640"):
            raise ValueError("Reserved stage requires frozen_protocol")
        return
    if t.get("study21"):
        from ..data.official import fingerprint
        folder = d.annotations_dir.format(dataset=d.dataset)
        d.official_digest = fingerprint(folder, d.dataset)
    expected = {
        "hrrsd_640": ("HRRSD", "resnet101", "trainval", 10818, 640, 200),
        "dior_640": ("DIOR", "resnet50", "trainval", 11725, 640, 100),
        "dior_800": ("DIOR", "resnet50", "trainval", 11725, 800, 40),
    }
    if t.get("study21"):
        ft = t.stage == "dior_800"
        if (t.get("checkpoint_policy") != "last" or t.get("selection_metric") != "AP50" or t.get("eval_test", True)
                or t.lr != (.001 if ft else .005) or t.warmup_epochs != (1 if ft else 2)
                or cfg.seed not in (42, 43, 44)):
            raise ValueError("Study needs fixed AP50 protocol, no automatic test, registered seed and fixed LR")
    size = m.size
    ratios = (0.25, 0.5, 1.0, 2.0, 4.0) if d.dataset == "DIOR" else (0.5, 1.0, 2.0)
    if tuple(m.get("aspect_ratios", (0.5, 1.0, 2.0))) != ratios:
        raise ValueError(f"Frozen {d.dataset} anchor ratios must be {ratios}")
    actual = (d.dataset, m.backbone, d.train_split, d.expected_train, size, t.epochs)
    if (expected.get(t.stage) != actual or d.train_size != [size, size] or d.test_size != [size, size]
            or m.get("min_size", size) != size or m.get("max_size", size * 2) != size * 2
            or t.get("max_iters_per_epoch") or d.get("max_train_samples")
            or d.get("max_val_samples") or d.get("max_test_samples") or d.get("skip_empty")):
        raise ValueError("Frozen stage, backbone, split, resolution or epochs changed")


def initialize(cfg, model, classes):
    """Return resume state separately from a detector-only stage transfer."""
    t = cfg.train
    resume, migration = t.get("resume"), t.get("migrate_legacy")
    transfer = not resume and t.get("stage") == "dior_800"
    path = resume or migration
    if transfer:
        path = t.get("stage_weights") or os.path.join(os.path.dirname(t.output_dir),
                                                     "dior_640", "last_model.pth")
    if not path:
        return None, None, 0
    if transfer and t.get("study21") and os.path.basename(path) != "last_model.pth":
        raise ValueError("Study transfer requires the final stage-one last_model.pth")
    state = load_checkpoint(path, map_location="cpu")
    if managed(cfg) and state.get("classes") != classes:
        raise ValueError("Checkpoint class order mismatch")
    weights = state["model"]
    if migration:
        source = (state.get("config") or {}).get("model", {})
        if source.get("version", "legacy") != "legacy":
            raise ValueError("Expected legacy source")
        current = model.state_dict()
        added = {k for k in current if k.startswith(("roi_heads.ugsf.", "roi_heads.cir."))}
        if set(weights) != set(current) - added:
            raise ValueError("Legacy key set differs outside the registered v2 branches")
        for key, value in weights.items():
            if value.shape != current[key].shape:
                raise ValueError(f"Legacy tensor shape mismatch: {key} {value.shape} vs {current[key].shape}")
        model.load_state_dict({**weights, **{k: current[k] for k in added}}, strict=True)
        return None, None, 0
    checkpoint_model(cfg, state, transfer=transfer)
    if resume or transfer:
        previous = state["config"]["train"] if managed(cfg) else {}
        if previous.get("hardware_profile") or t.get("hardware_profile"):
            if any(previous.get(k) != t.get(k) for k in ("hardware_profile", "tf32", "amp")):
                raise ValueError("Do not mix hardware/precision protocols across training runs")
            if previous.get("fast_io", False) != t.get("fast_io", False):
                raise ValueError("Keep the same training input profile on resume and transfer")
            if resume and (state["config"]["model"].get("roi_chunk") != cfg.model.roi_chunk
                           or state["config"]["data"].get("num_workers") != cfg.data.num_workers
                           or previous.get("eval_batch_size") != t.eval_batch_size):
                raise ValueError("Resume requires matching worker count, eval batch and RoI chunk")
    if transfer and state["epoch"] != 99:
        raise ValueError("DIOR 800 requires the same variant's completed 100-epoch checkpoint")
    if resume and managed(cfg):
        old = state["config"]["train"]
        for key in ("optimizer", "scheduler", "accumulate", "epochs", "batch_size", "warmup_epochs",
                    "lr", "backbone_lr_scale", "momentum", "weight_decay", "min_lr", "amp",
                    "milestones", "gamma", "grad_clip", "eval_every", "max_iters_per_epoch"):
            if old.get(key) != t.get(key):
                raise ValueError(f"Resume setting differs: {key}")
        for key in ("train_size", "test_size", "augment", "skip_empty", "expected_train"):
            if state["config"]["data"].get(key) != cfg.data.get(key):
                raise ValueError(f"Resume data setting differs: {key}")
    model.load_state_dict(weights, strict=True)
    steps = state["optimizer_steps"] if managed(cfg) else 0
    if transfer:
        origin = dict(path=str(path), stage="dior_640", epochs=state["epoch"] + 1,
                      run_id=state.get("run_id"), optimizer_steps=steps,
                      architecture=_architecture(state["config"]["model"]))
        return None, origin, steps
    state.pop("model")
    return state, state.get("stage_source"), steps
