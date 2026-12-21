"""配置读取: YAML + 命令行点号覆盖。"""
from __future__ import annotations

import copy
import math
import os
from typing import Any, Dict, List

import yaml


class Config(dict):
    """支持属性访问与点号路径访问的字典配置。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, value in list(self.items()):
            if isinstance(value, dict) and not isinstance(value, Config):
                self[key] = Config(value)
            elif isinstance(value, list):
                self[key] = [Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v
                             for v in value]

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(item) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def get_path(self, path: str, default: Any = None) -> Any:
        node: Any = self
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, path: str, value: Any) -> None:
        parts = path.split(".")
        node = self
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value


def deep_merge(base: Dict, override: Dict) -> Dict:
    """递归合并, override 优先。"""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_scalar(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def _read_config(path: str) -> Config:
    """读取 YAML 配置, 并应用 ``key.sub=value`` 形式的覆盖项。"""
    with open(path, "r", encoding="utf-8") as fp:
        raw = yaml.safe_load(fp) or {}
    # 支持继承: _base_: ../base.yaml
    base_path = raw.get("_base_")
    if base_path:
        base_file = base_path
        if not os.path.isabs(base_file):
            base_file = os.path.join(os.path.dirname(os.path.abspath(path)), base_path)
        base_cfg = _read_config(base_file)
    else:
        base_cfg = Config()
    return merge_options(base_cfg, {k: v for k, v in raw.items() if k != "_base_"})


GROUPS = (("asff", "ugsf"), ("context", "cir"))
V2_DEFAULTS = dict(route_loss_weight=.10, context_loss_weight=.10, probe_loss_weight=.05,
                   context_risk_weight=0., gain_interval=4, aux_warmup_steps=500,
                   route_temperature=1., context_temperature=1., gain_threshold=.05,
                   aux_positive=32, aux_negative=32, roi_chunk=128)


def resolve_model(model):
    m = Config(model)
    version = m.get("version", "legacy")
    if version == "legacy":
        if m.get("ugsf") or m.get("cir"):
            raise ValueError("UGSF/CIR require model.version=v2")
        return m
    if version not in ("v2", "v2_1") or m.get("name", "ours_fasterrcnn").lower() not in (
            "ours", "ours_fasterrcnn", "ours_two_stage", "proposed"):
        raise ValueError("Unknown version or unsupported RSDet v2 detector")
    m.setdefault("attention", "cbam")
    for parent, child in GROUPS:
        m.setdefault(parent, True)
        m.setdefault(child, m[parent])
        if not all(isinstance(m[k], bool) for k in (parent, child)):
            raise ValueError(f"{parent}/{child} must be booleans")
        if m[child] and not m[parent]:
            raise ValueError(f"model.{child}=true conflicts with model.{parent}=false")
    for key, default in V2_DEFAULTS.items():
        value = m.setdefault(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid model.{key}")
        if isinstance(default, int) and not isinstance(value, int):
            raise ValueError(f"model.{key} must be an integer")
        if value < 0 or (not value and key in ("gain_interval", "roi_chunk",
                                               "route_temperature", "context_temperature")):
            raise ValueError(f"Invalid model.{key}")
    rank = m.get("scale_rank", 0)
    if type(rank) is not int or not 0 <= rank < 1024:
        raise ValueError("scale_rank must be an integer in [0, 1024)")
    if version == "v2_1":
        if type(m.get("action_interaction", False)) is not bool:
            raise ValueError("action_interaction must be a boolean")
        conditional = m.get("conditional", 0.)
        if type(conditional) not in (int, float) or not 0 <= conditional <= 1:
            raise ValueError("conditional must be in [0,1]")
        regret = m.get("action_regret", 0.)
        if type(regret) not in (int, float) or not 0 <= regret <= 1:
            raise ValueError("action_regret must be in [0, 1]")
        if not (m.cir or m.ugsf):
            raise ValueError("v2_1 needs a residual action; select v2 for both disabled")
        if not isinstance(m.setdefault("scene", True), bool):
            raise ValueError("scene must be a bool")
        at = m.setdefault("action_start", 1500)
        if type(at) is not int or at <= m.aux_warmup_steps:
            raise ValueError("action_start must follow auxiliary warmup")
        for key in ("action_margin_cls", "action_margin_reg"):
            v = m.setdefault(key, .01)
            if type(v) not in (int,float) or not math.isfinite(v) or v < 0:
                raise ValueError(f"Invalid model.{key}")
    if m.cir and m.context_loss_weight and not m.probe_loss_weight:
        raise ValueError("CIR reliability supervision requires a supervised probe")
    return m


def merge_options(base, overrides):
    layer = Config({k: v for k, v in overrides.items() if "." not in k})
    for path, value in overrides.items():
        if "." in path:
            layer.set_path(path, value)
    out = Config(deep_merge(base, layer))
    explicit = layer.get("model", {})
    if not isinstance(explicit, dict) or not isinstance(out.get("model"), dict):
        return out
    if explicit.get("version") == "legacy" and base.get("model", {}).get("version") in ("v2", "v2_1"):
        for key in (*V2_DEFAULTS, "ugsf", "cir", "scale_rank"):
            if key != "roi_chunk" and key not in explicit:
                out.model.pop(key, None)
    if explicit.get("version") in ("legacy", "v2") and base.get("model", {}).get("version") == "v2_1":
        for key in ("scene","action_start","action_margin_cls","action_margin_reg",
                    "action_interaction","action_regret","conditional"):
            out.model.pop(key, None)
    for parent, child in GROUPS:
        if parent in explicit and child not in explicit and not explicit[parent]:
            out.model.pop(child, None)
    return out


def load_config(path: str, overrides: List[str] | None = None) -> Config:
    options = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"覆盖项格式应为 key=value, 收到: {item}")
        key, value = item.split("=", 1)
        options[key.strip()] = _parse_scalar(value.strip())
    cfg = merge_options(_read_config(path), options)
    if not isinstance(cfg.get("model"), dict):
        return cfg
    if "train" in cfg and "data" in cfg:
        return configure_run(cfg)
    cfg.model = resolve_model(cfg.model)
    return cfg


def _plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def save_config(cfg: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        yaml.safe_dump(_plain(cfg), fp, allow_unicode=True, sort_keys=False)


def configure_run(cfg):
    """Resolve after CLI/suite overrides, including a replacement output root."""
    cfg.model = resolve_model(cfg.model)
    m = cfg.model
    if m.get("version") not in ("v2", "v2_1") and not cfg.train.get("frozen_protocol"):
        return cfg
    flags = [str(m.get("attention", "cbam")), "asff" if m.get("asff", True) else "noasff",
             "context" if m.get("context", True) else "noctx"]
    if m.get("version") in ("v2", "v2_1"):
        flags.extend(["ugsf" if m.ugsf else "nougsf", "cir" if m.cir else "nocir"])
    if m.get("version") == "v2_1":
        flags.append("scene" if m.scene else "noscene")
    if "scale_rank" in m:
        flags.append(f"r{m.scale_rank}")
    if m.get("version") == "v2_1" and ("action_interaction" in m or "action_regret" in m):
        flags.append("int" if m.get("action_interaction") else "plain")
        flags.append("regret" + str(float(m.get("action_regret", 0.))))
    if cfg.train.get("study21"):
        flags.extend(["official", m.name, f"seed{cfg.seed}"])
        if "conditional" in m:
            flags.append("pair" + str(m.conditional))
    if cfg.train.get("hardware_profile") == "rtx4090":
        # Same parent directory for the 640 -> 800 transfer despite different microbatches.
        flags.append("rtx4090")
        if cfg.train.get("fast_io"):
            flags.append("fastio")
    stage = cfg.train.get("stage", "single")
    suffix = os.path.join("rsdet_" + m.get("version", "legacy"), cfg.data.dataset,
                          "_".join(flags), stage)
    root = os.path.normpath(cfg.train.output_dir)
    previous = cfg.train.get("run_suffix")
    if previous and root.endswith(os.path.normpath(previous)):
        root = root[:-len(os.path.normpath(previous))] or "."
    cfg.train.output_dir = os.path.join(root, suffix)
    cfg.train.run_suffix = suffix
    return cfg
