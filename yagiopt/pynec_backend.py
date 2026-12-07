"""PyNEC backend: nec2++ as a Python library instead of a subprocess.

No text parsing, no temp files. One nec_context is built per frequency (robust, and the
geometry build is cheap). Python-level errors from PyNEC are turned into a failed SimResult;
a hard crash inside the C++ library cannot be caught, so use --backend cli if a run of random
geometries ever takes the whole process down.

The PyNEC calls used here (nec_context, get_geometry().wire, geometry_complete, ld_card,
ex_card, fr_card, rp_card, get_input_parameters(i).get_impedance(),
get_radiation_pattern(i).get_gain()) follow the PyNEC examples. Run
`python -m yagiopt check model.yaml --compare` to confirm they agree with the nec2++ CLI.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .config import Control
from .elements import Model

_MOD = None


class BackendUnavailable(RuntimeError):
    pass


def _module():
    global _MOD
    if _MOD is None:
        try:
            import PyNEC  # type: ignore
        except Exception as exc:  # ImportError, or a broken binary extension
            raise BackendUnavailable(f"PyNEC could not be imported: {exc}")
        _MOD = PyNEC
    return _MOD


def available() -> bool:
    try:
        _module()
        return True
    except BackendUnavailable:
        return False


def _gain_array(rp, n_theta: int, n_phi: int) -> np.ndarray:
    """Total gain in dBi as an (n_theta, n_phi) array, whatever shape PyNEC hands back."""
    getter = None
    for name in ("get_gain_tot", "get_gain"):
        if hasattr(rp, name):
            getter = getattr(rp, name)
            break
    if getter is None:
        raise RuntimeError("radiation pattern object has no get_gain/get_gain_tot; "
                           f"available: {[n for n in dir(rp) if n.startswith('get_')]}")
    arr = np.asarray(getter(), dtype=float)
    if arr.size != n_theta * n_phi:
        raise RuntimeError(f"gain array has {arr.size} values, expected {n_theta}x{n_phi}")
    if arr.shape == (n_theta, n_phi):
        return arr
    if arr.shape == (n_phi, n_theta):
        return arr.T
    # Flat array (observed with the real PyNEC): nec2++ stores index = theta + n_theta * phi,
    # i.e. theta runs fastest. Reading it theta-major scrambles every point except the centre
    # of the grid, so this order matters.
    return arr.reshape(-1).reshape(n_phi, n_theta).T


def simulate(model: Model, control: Control, rp, start_mhz: float,
             stop_mhz: Optional[float] = None, step_mhz: float = 0.0):
    from . import necio   # local import: necio imports this module lazily too

    nec = _module()
    n, step = necio.freq_plan(start_mhz, stop_mhz, step_mhz)
    out: List[necio.FreqResult] = []
    try:
        for i in range(n):
            f = start_mhz + i * step
            ctx = nec.nec_context()
            geo = ctx.get_geometry()
            for w in model.wires:
                geo.wire(w.tag, w.segs, *w.p1, *w.p2, w.radius, 1.0, 1.0)
            ctx.geometry_complete(0)
            ctx.ld_card(5, 0, 0, 0, float(control.conductivity), 0.0, 0.0)
            ctx.ex_card(0, model.feed_tag, model.feed_seg, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            ctx.fr_card(0, 1, float(f), 0.0)
            ctx.rp_card(0, rp.n_theta, rp.n_phi, 0, 0, 0, 0,
                        rp.theta0, rp.phi0, rp.d_theta, rp.d_phi, 0.0, 0.0)
            z = np.atleast_1d(ctx.get_input_parameters(0).get_impedance())[0]
            gains = _gain_array(ctx.get_radiation_pattern(0), rp.n_theta, rp.n_phi)
            th = rp.theta0 + rp.d_theta * np.arange(rp.n_theta)
            ph = rp.phi0 + rp.d_phi * np.arange(rp.n_phi)
            tt, pp = np.meshgrid(th, ph, indexing="ij")
            out.append(necio.FreqResult(
                float(f), complex(z),
                necio.Pattern(tt.ravel(), pp.ravel(), gains.ravel())))
    except Exception as exc:
        return necio.SimResult(False, error=f"PyNEC: {type(exc).__name__}: {exc}")
    return necio.SimResult(True, out, raw="")
