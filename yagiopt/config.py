"""YAML model loading, validation and parameter access.

The file layout is compatible with the old model_loader.py:

    control:    {freq_mhz, conductivity, sweep_*  (new: nested `sweep:`), ...}
    model:      [ {id, type, ...}, ... ]
    optimize:   [ {name: "<id>.<field>", lo, hi, default?}, ... ]
    objective:  {gain_weight, swr_goal, swr_weight, fb_goal_db, fb_weight}   (new)
    blueprint:  {allowance_mm, page}                                         (new)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List

import yaml

from .elements import REGISTRY


class ConfigError(ValueError):
    pass


# --------------------------------------------------------------------------
# Settings blocks
# --------------------------------------------------------------------------
@dataclass
class Control:
    freq_mhz: float = 1090.0
    z0_ohm: float = 50.0
    wire_radius_mm: float = 0.5
    target_seg_len_cm: float = 1.0
    conductivity: float = 5.8e7
    sweep_start_mhz: float = 1000.0
    sweep_stop_mhz: float = 1200.0
    sweep_step_mhz: float = 1.0
    segmentation: str = "frozen"
    segment_plan: Dict[str, int] = field(default_factory=dict)


@dataclass
class ObjectiveCfg:
    gain_weight: float = 2.0
    swr_goal: float = 1.0
    swr_weight: float = 2.0
    fb_goal_db: float = 16.0
    fb_weight: float = 0.005
    # gain is rated towards (theta_deg, phi_deg); the default is the +x boresight
    theta_deg: float = 90.0
    phi_deg: float = 0.0


@dataclass
class BlueprintCfg:
    allowance_mm: float = 5.0
    page: str = "auto"      # auto = A4; A3 or LETTER on request
    scale: str = "auto"     # auto = the largest standard scale that fits the page, or e.g. "1:10"
    units: str = "auto"     # auto = mm for small antennas, cm above 1 m; or mm / cm / m


def _f(src: Dict[str, Any], key: str, default: float) -> float:
    v = src.get(key, default)
    try:
        return float(v)  # YAML turns 6.3e7 into a string, so always cast
    except (TypeError, ValueError):
        raise ConfigError(f"'{key}' must be a number, got {v!r}")


def control_from(cfg: Dict[str, Any]) -> Control:
    c = cfg.get("control") or {}
    sw = c.get("sweep") or {}
    d = Control()
    mode = str(c.get("segmentation", d.segmentation)).lower()
    if mode not in ("frozen", "adaptive"):
        raise ConfigError("control.segmentation must be 'frozen' or 'adaptive'")
    return Control(
        freq_mhz=_f(c, "freq_mhz", d.freq_mhz),
        z0_ohm=_f(c, "z0_ohm", d.z0_ohm),
        wire_radius_mm=_f(c, "wire_radius_mm", d.wire_radius_mm),
        target_seg_len_cm=_f(c, "target_seg_len_cm", d.target_seg_len_cm),
        conductivity=_f(c, "conductivity", d.conductivity),
        sweep_start_mhz=_f(sw, "start_mhz", _f(c, "sweep_start_mhz", d.sweep_start_mhz)),
        sweep_stop_mhz=_f(sw, "stop_mhz", _f(c, "sweep_stop_mhz", d.sweep_stop_mhz)),
        sweep_step_mhz=_f(sw, "step_mhz", _f(c, "sweep_step_mhz", d.sweep_step_mhz)),
        segmentation=mode,
        segment_plan={str(k): int(v) for k, v in (c.get("segment_plan") or {}).items()},
    )


def _check_objective_keys(o: Dict[str, Any]) -> None:
    if str(o.get("mode", "direction")).lower() != "direction":
        raise ConfigError("objective.mode: only directional antennas are supported "
                          "(omit 'mode' or use 'direction')")


def objective_from(cfg: Dict[str, Any]) -> ObjectiveCfg:
    o = cfg.get("objective") or {}
    _check_objective_keys(o)
    d = ObjectiveCfg()
    return ObjectiveCfg(
        gain_weight=_f(o, "gain_weight", d.gain_weight),
        swr_goal=_f(o, "swr_goal", d.swr_goal),
        swr_weight=_f(o, "swr_weight", d.swr_weight),
        fb_goal_db=_f(o, "front_back_goal_db", d.fb_goal_db),
        fb_weight=_f(o, "front_back_weight", d.fb_weight),
        theta_deg=_f(o, "theta_deg", d.theta_deg),
        phi_deg=_f(o, "phi_deg", d.phi_deg),
    )


def blueprint_from(cfg: Dict[str, Any]) -> BlueprintCfg:
    b = cfg.get("blueprint") or {}
    d = BlueprintCfg()
    scale = str(b.get("scale", d.scale)).strip().lower()
    if scale != "auto":
        try:
            den = float(scale.split(":")[-1])
            if ":" in scale and scale.split(":")[0].strip() != "1":
                raise ValueError
            if den < 1:
                raise ValueError
        except ValueError:
            raise ConfigError("blueprint.scale must be auto, '1:N' or N (N >= 1), e.g. '1:10'")
    units = str(b.get("units", d.units)).strip().lower()
    if units not in ("auto", "mm", "cm", "m"):
        raise ConfigError("blueprint.units must be auto, mm, cm or m")
    return BlueprintCfg(allowance_mm=_f(b, "allowance_mm", d.allowance_mm),
                        page=str(b.get("page", d.page)), scale=scale, units=units)


# --------------------------------------------------------------------------
# Parameter access ("<element id>.<field>[.<index>...]")
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Param:
    ref: str
    lo: float
    hi: float
    default: float


def _find(cfg: Dict[str, Any], eid: str) -> Dict[str, Any]:
    for el in cfg["model"]:
        if el.get("id") == eid:
            return el
    raise KeyError(f"element '{eid}' not found")


def _step(cur: Any, key: str) -> Any:
    return cur[int(key)] if isinstance(cur, list) else cur[key]


def get_param(cfg: Dict[str, Any], ref: str) -> Any:
    eid, _, path = ref.partition(".")
    cur: Any = _find(cfg, eid)
    keys = path.split(".")
    for k in keys:
        try:
            cur = _step(cur, k)
        except (KeyError, IndexError, ValueError):
            raise KeyError(f"'{ref}' is not present in the model")
    return cur


def set_param(cfg: Dict[str, Any], ref: str, value: Any) -> None:
    eid, _, path = ref.partition(".")
    cur: Any = _find(cfg, eid)
    keys = path.split(".")
    for k in keys[:-1]:
        cur = _step(cur, k)
    last = keys[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def load_params(cfg: Dict[str, Any]) -> List[Param]:
    out = []
    for e in cfg.get("optimize") or []:
        default = float(e["default"]) if "default" in e else float(get_param(cfg, e["name"]))
        out.append(Param(e["name"], float(e["lo"]), float(e["hi"]), default))
    return out


def apply_values(cfg: Dict[str, Any], values: Dict[str, float]) -> Dict[str, Any]:
    """Return a deep copy of cfg with the given parameter values applied."""
    out = copy.deepcopy(cfg)
    for ref, v in values.items():
        set_param(out, ref, float(v))
    return out


# --------------------------------------------------------------------------
# Loading + validation
# --------------------------------------------------------------------------
def _check_loop(el: Dict[str, Any], eid: str, errs: List[str]) -> None:
    keys = ("diam_v_cm", "diam_h_cm", "diam_cm", "circumference_cm", "length_cm")
    if not any(k in el for k in keys):
        errs.append(f"{eid}: loop needs diam_cm, circumference_cm or diam_v_cm+diam_h_cm")
    if "diam_v_cm" in el and "diam_h_cm" not in el:
        errs.append(f"{eid}: diam_v_cm given without diam_h_cm")
    if "aspect" in el:
        try:
            if float(el["aspect"]) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            errs.append(f"{eid}: aspect must be a positive number")
    if el.get("num_roots") is not None:
        try:
            if int(el["num_roots"]) < 4:
                raise ValueError
        except (TypeError, ValueError):
            errs.append(f"{eid}: num_roots must be an integer >= 4")


def validate(cfg: Dict[str, Any]) -> None:
    errs: List[str] = []
    model = cfg.get("model")
    if not isinstance(model, list) or not model:
        raise ConfigError("missing or empty top-level 'model' list")
    seen: List[str] = []
    feeds = 0
    for i, el in enumerate(model):
        if not isinstance(el, dict) or not el.get("id") or not el.get("type"):
            errs.append(f"model[{i}]: every element needs 'id' and 'type'")
            continue
        eid, typ = str(el["id"]), el["type"]
        et = REGISTRY.get(typ)
        if et is None:
            errs.append(f"{eid}: unknown type '{typ}' (known: {', '.join(sorted(REGISTRY))})")
        else:
            miss = [k for k in et.required if k not in el]
            if miss:
                errs.append(f"{eid}: type '{typ}' is missing {miss}")
            if et.name == "loop":
                _check_loop(el, eid, errs)
        placed = ("x_pos_cm" in el or "position_cm" in el or "at" in el
                  or ("x_after" in el and ("gap_cm" in el or "tip_gap_cm" in el)))
        if not placed and i > 0:
            errs.append(f"{eid}: give x_pos_cm, position_cm, at, or x_after + gap_cm / tip_gap_cm "
                        "(only the first element may omit its position)")
        if "x_after" in el and el["x_after"] not in seen:
            errs.append(f"{eid}: x_after '{el['x_after']}' must name an earlier element")
        if "at" in el:
            ref = str(el["at"]).partition(".")
            if not ref[2] or ref[0] not in seen:
                errs.append(f"{eid}: at '{el['at']}' must be '<earlier element id>.<anchor>'")
        if "position_cm" in el and not (isinstance(el["position_cm"], (list, tuple))
                                        and len(el["position_cm"]) == 3):
            errs.append(f"{eid}: position_cm must be [x, y, z]")
        if eid in seen:
            errs.append(f"duplicate element id '{eid}'")
        seen.append(eid)
        feeds += bool(el.get("is_feed"))
    if feeds != 1:
        errs.append(f"exactly one element must have is_feed: true (found {feeds})")

    opt = cfg.get("optimize") or []
    if not isinstance(opt, list):
        errs.append("'optimize' must be a list")
        opt = []
    for e in opt:
        if not isinstance(e, dict) or not all(k in e for k in ("name", "lo", "hi")):
            errs.append(f"optimize entry {e!r} needs name, lo, hi")
            continue
        name = str(e["name"])
        if "." not in name or name.split(".", 1)[0] not in seen:
            errs.append(f"optimize '{name}': must be '<element id>.<field>' with a known id")
            continue
        try:
            lo, hi = float(e["lo"]), float(e["hi"])
            default = float(e["default"]) if "default" in e else float(get_param(cfg, name))
        except KeyError:
            errs.append(f"optimize '{name}': field not in the model and no default given")
            continue
        except (TypeError, ValueError):
            errs.append(f"optimize '{name}': lo/hi/default must be numbers")
            continue
        if not lo < hi:
            errs.append(f"optimize '{name}': lo must be smaller than hi")
        elif not lo <= default <= hi:
            errs.append(f"optimize '{name}': default {default} lies outside [{lo}, {hi}]")
    try:
        control_from(cfg)
        objective_from(cfg)
        blueprint_from(cfg)
    except ConfigError as exc:
        errs.append(str(exc))
    if errs:
        raise ConfigError("\n  - " + "\n  - ".join(errs))


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ConfigError("model file must be a YAML mapping")
    validate(cfg)
    return cfg
