"""Optimization objective: gain, SWR and front-to-back ratio at one frequency.

    cost = -w_gain * gain_dBi
           + w_swr * max(0, SWR - swr_goal)
           + w_fb  * max(0, fb_goal - front_to_back_dB)

The old script scored |50 - |Z||, which cannot tell a reactive mismatch from a
good one. SWR against z0 uses the full complex impedance.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from . import necio
from .config import (ObjectiveCfg, Param, apply_values, control_from, load_params,
                     objective_from)
from .elements import GeometryError, Model, Segmenter, build_model

FAIL_COST = 1e3


@dataclass
class Evaluation:
    cost: float
    gain_dbi: Optional[float] = None
    z: Optional[complex] = None
    swr: Optional[float] = None
    fb_db: Optional[float] = None
    error: str = ""


def pattern_rp(st: ObjectiveCfg) -> necio.RP:
    """Pattern points the objective needs: the target direction and the opposite one."""
    if abs(st.theta_deg - 90.0) < 1e-9:
        return necio.RP(1, 2, 90.0, st.phi_deg, 0.0, 180.0)
    # target (theta, phi) and the opposite direction (180 - theta, phi + 180): a 2 x 2 grid
    return necio.RP(2, 2, st.theta_deg, st.phi_deg, 180.0 - 2.0 * st.theta_deg, 180.0)


def pattern_metrics(st: ObjectiveCfg, pat: necio.Pattern) -> Tuple[Optional[float], Optional[float]]:
    """(gain_dBi towards the target direction, front/back ratio in dB)."""
    gain = pat.gain_at(st.theta_deg, st.phi_deg)
    back = pat.gain_at(180.0 - st.theta_deg, st.phi_deg + 180.0)
    return gain, (None if gain is None or back is None else gain - back)


def make_segmenter(cfg: Dict[str, Any]) -> Segmenter:
    c = control_from(cfg)
    return Segmenter(target_len_m=c.target_seg_len_cm / 100.0,
                     frozen=(c.segmentation == "frozen"),
                     plan=c.segment_plan)


def model_from_cfg(cfg: Dict[str, Any], seg: Optional[Segmenter] = None) -> Model:
    seg = seg or make_segmenter(cfg)
    return build_model(cfg["model"], seg, control_from(cfg).wire_radius_mm)


def gain_label(st: ObjectiveCfg) -> str:
    if abs(st.theta_deg - 90.0) < 1e-9 and abs(st.phi_deg) < 1e-9:
        return "gain (boresight)"
    return f"gain (theta {st.theta_deg:g}, phi {st.phi_deg:g})"


class Objective:
    """Callable cost function; picklable, so differential_evolution can use workers."""

    def __init__(self, cfg: Dict[str, Any], nec_exe: str = necio.DEFAULT_EXE,
                 backend: str = "auto"):
        self.cfg = copy.deepcopy(cfg)
        self.nec_exe = nec_exe
        self.backend = necio.resolve_backend(backend)
        self.params: List[Param] = load_params(self.cfg)
        self.control = control_from(self.cfg)
        self.settings = objective_from(self.cfg)
        self.seg = make_segmenter(self.cfg)
        # One build with the default values fixes the segmentation for the whole run.
        model_from_cfg(apply_values(self.cfg, self.values(self.defaults())), self.seg)

    # -- parameter vector helpers ------------------------------------------
    def defaults(self) -> List[float]:
        return [p.default for p in self.params]

    def bounds(self) -> List[Tuple[float, float]]:
        return [(p.lo, p.hi) for p in self.params]

    def values(self, vec) -> Dict[str, float]:
        return {p.ref: float(v) for p, v in zip(self.params, vec)}

    def cfg_for(self, vec) -> Dict[str, Any]:
        return apply_values(self.cfg, self.values(vec))

    # -- evaluation ----------------------------------------------------------
    def evaluate(self, vec, strict: bool = False) -> Evaluation:
        try:
            cfg = self.cfg_for(vec)
            model = model_from_cfg(cfg, self.seg)
            res = necio.simulate_model(model, self.control, pattern_rp(self.settings),
                                       self.control.freq_mhz, exe=self.nec_exe,
                                       backend=self.backend)
        except necio.NecNotFound:
            raise  # a missing executable is a setup problem, not a bad design
        except (GeometryError, ValueError, KeyError, ArithmeticError) as exc:
            if strict:
                raise
            return Evaluation(FAIL_COST, error=f"geometry: {exc}")
        if not res.ok:
            if strict:
                raise necio.NecError(res.error)
            return Evaluation(FAIL_COST, error=res.error)

        fr = res.freqs[0]
        st = self.settings
        gain, fb = pattern_metrics(st, fr.pattern)
        if gain is None or fr.z is None:
            return Evaluation(FAIL_COST, error="requested gain missing in the simulation output")
        s = necio.swr(fr.z, self.control.z0_ohm)

        cost = -st.gain_weight * gain + st.swr_weight * max(0.0, s - st.swr_goal)
        if st.fb_weight > 0 and fb is not None:
            cost += st.fb_weight * max(0.0, st.fb_goal_db - fb)
        return Evaluation(cost, gain, fr.z, s, fb)

    def __call__(self, vec) -> float:
        return self.evaluate(vec).cost
