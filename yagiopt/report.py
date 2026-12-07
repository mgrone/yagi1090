"""Simulation reports: frequency response (with Smith chart), radiation patterns, run_report().

The blueprint PDF lives in blueprint.py. Everything produced here is a plain PNG/CSV/text file.
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import necio  # noqa: E402
from . import blueprint  # noqa: E402
from .config import (Control, ObjectiveCfg, blueprint_from, control_from,  # noqa: E402
                     objective_from)
from .elements import Model  # noqa: E402
from .objective import gain_label, model_from_cfg, pattern_metrics, pattern_rp  # noqa: E402

STYLE = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
         "axes.labelsize": 9, "legend.fontsize": 8, "lines.linewidth": 1.5,
         "grid.alpha": 0.3, "grid.linewidth": 0.6}


# ==========================================================================
# Simulation helpers
# ==========================================================================
@dataclass
class Sweep:
    f: np.ndarray
    z: np.ndarray
    swr: np.ndarray
    gain: np.ndarray
    fb: np.ndarray             # front/back ratio in dB



def run_sweep(model: Model, control: Control, exe: str, raw_path: Optional[str] = None,
              notes: Optional[List[str]] = None, backend: str = "cli",
              settings: Optional[ObjectiveCfg] = None) -> Sweep:
    """Frequency sweep. One multi-frequency run; if nec2++ output does not split into the
    expected number of frequency blocks, fall back to one run per frequency."""
    notes = notes if notes is not None else []
    settings = settings or ObjectiveCfg()
    rp = pattern_rp(settings)
    n, step = necio.freq_plan(control.sweep_start_mhz, control.sweep_stop_mhz,
                              control.sweep_step_mhz)
    fgrid = [control.sweep_start_mhz + i * step for i in range(n)]
    res = necio.simulate_model(model, control, rp, control.sweep_start_mhz,
                               control.sweep_stop_mhz, control.sweep_step_mhz, exe=exe,
                               backend=backend, title="sweep")
    if raw_path and res.raw:
        with open(raw_path, "w", encoding="utf-8") as fh:
            fh.write(res.raw)
    freqs = list(res.freqs) if res.ok else []
    if len(freqs) != n:
        notes.append(f"sweep: nec2++ output held {len(freqs)} of {n} frequency blocks; "
                     f"re-running one frequency at a time (raw output: {raw_path})")
        freqs = []
        for f in fgrid:
            r = necio.simulate_model(model, control, rp, f, exe=exe,
                                     backend=backend)
            if not r.ok:
                raise necio.NecError(f"sweep at {f:g} MHz failed: {r.error}")
            r.freqs[0].freq_mhz = f
            freqs.append(r.freqs[0])
    f_out, z, g, fb = [], [], [], []
    for i, fr in enumerate(freqs):
        f_out.append(fgrid[i])
        z.append(fr.z)
        gg, bb = pattern_metrics(settings, fr.pattern)
        g.append(np.nan if gg is None else gg)
        fb.append(np.nan if bb is None else bb)
    z = np.array(z, dtype=complex)
    swr = np.array([necio.swr(v, control.z0_ohm) for v in z])
    return Sweep(np.array(f_out), z, swr, np.array(g), np.array(fb))


def swr_bandwidth(sw: Sweep, f0: float, limit: float) -> Optional[Tuple[float, float]]:
    """Contiguous band around f0 with SWR <= limit (linear interpolation at the edges)."""
    i0 = int(np.argmin(np.abs(sw.f - f0)))
    if sw.swr[i0] > limit:
        return None
    lo = i0
    while lo > 0 and sw.swr[lo - 1] <= limit:
        lo -= 1
    hi = i0
    while hi < len(sw.f) - 1 and sw.swr[hi + 1] <= limit:
        hi += 1

    def edge(a: int, b: int) -> float:
        if b < 0 or b >= len(sw.f):
            return sw.f[a]
        t = (limit - sw.swr[a]) / (sw.swr[b] - sw.swr[a])
        return sw.f[a] + t * (sw.f[b] - sw.f[a])

    return edge(lo, lo - 1), edge(hi, hi + 1)


ANG = np.arange(0, 360, 5)


def cut_h(pat: necio.Pattern) -> np.ndarray:
    """Azimuth cut (theta=90): angle from boresight towards +y."""
    return np.array([np.nan if (g := pat.gain_at(90.0, float(a))) is None else g for a in ANG])


def cut_e(pat: necio.Pattern) -> np.ndarray:
    """Vertical cut (x/z plane): angle from boresight towards +z (up)."""
    out = []
    for a in ANG:
        if a <= 90:
            th, ph = 90.0 - a, 0.0
        elif a >= 270:
            th, ph = 90.0 - (a - 360.0), 0.0
        else:
            th, ph = a - 90.0, 180.0
        g = pat.gain_at(th, ph)
        out.append(np.nan if g is None else g)
    return np.array(out)


def half_power_width(g: np.ndarray) -> float:
    n = len(g)
    i0 = int(np.nanargmax(g))
    thr = g[i0] - 3.0
    step = 360.0 / n

    def walk(d: int) -> float:
        for k in range(1, n):
            j = (i0 + d * k) % n
            if g[j] < thr:
                jp = (i0 + d * (k - 1)) % n
                frac = (g[jp] - thr) / (g[jp] - g[j])
                return (k - 1 + frac) * step
        return 360.0
    return min(walk(1) + walk(-1), 360.0)


# ==========================================================================
# Plots
# ==========================================================================
def draw_smith(ax, f: np.ndarray, z: np.ndarray, z0: float, f0: float,
               swr_goal: float) -> None:
    """Smith chart (normalised to z0) with the impedance locus over the sweep."""
    grid = dict(color="#bbb", lw=0.5)

    def gamma(zn):
        return (zn - 1.0) / (zn + 1.0)

    t = np.concatenate([-np.logspace(3, -3, 300), [0.0], np.logspace(-3, 3, 300)])
    for r in (0.2, 0.5, 1.0, 2.0, 5.0):                      # constant resistance circles
        g = gamma(r + 1j * t)
        ax.plot(g.real, g.imag, **grid)
        ax.text((r - 1) / (r + 1) - 0.01, 0.015, f"{r:g}", fontsize=6, ha="right", color="#666")
    rr = np.concatenate([[0.0], np.logspace(-3, 3, 400)])
    for x in (0.2, 0.5, 1.0, 2.0, 5.0):                      # constant reactance arcs
        for sgn in (1, -1):
            g = gamma(rr + 1j * sgn * x)
            ax.plot(g.real, g.imag, **grid)
            e = gamma(1j * sgn * x)
            ax.text(e.real * 1.07, e.imag * 1.07, f"{sgn * x:+g}j", fontsize=6, ha="center",
                    va="center", color="#666")
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color="k", lw=0.8)
    ax.plot([-1, 1], [0, 0], **grid)
    for lim, ls, col in ((swr_goal, "--", "#2a7"), (2.0, ":", "#888")):
        rad = (lim - 1.0) / (lim + 1.0)
        ax.plot(rad * np.cos(th), rad * np.sin(th), color=col, ls=ls, lw=0.9)
        ax.text(0, rad + 0.015, f"SWR {lim:g}", fontsize=6, ha="center", color=col)
    g = gamma(z / z0)
    ax.plot(g.real, g.imag, color="#c33", lw=1.4, marker="o" if len(g) < 15 else None, ms=3)
    ax.plot(g.real[:1], g.imag[:1], marker="s", color="#c33", ms=5)
    ax.text(g.real[0], g.imag[0], f"  {f[0]:g}", fontsize=7, color="#c33")
    ax.plot(g.real[-1:], g.imag[-1:], marker="^", color="#c33", ms=5)
    ax.text(g.real[-1], g.imag[-1], f"  {f[-1]:g}", fontsize=7, color="#c33")
    i0 = int(np.argmin(np.abs(f - f0)))
    ax.plot([g.real[i0]], [g.imag[i0]], marker="o", color="k", ms=6, mfc="none", mew=1.4)
    ax.text(g.real[i0], g.imag[i0], f"  {f[i0]:g} MHz", fontsize=8, weight="bold")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Smith chart, Z0 = {z0:g} Ω ({f[0]:g} to {f[-1]:g} MHz)", fontsize=10)


def plot_frequency_response(sw: Sweep, control: Control, swr_goal: float, path: str,
                            gain_name: str = "gain (boresight)") -> None:
    with plt.rc_context(STYLE):
        _plot_frequency_response(sw, control, swr_goal, path, gain_name)


def _plot_frequency_response(sw: Sweep, control: Control, swr_goal: float, path: str,
                             gain_name: str = "gain (boresight)") -> None:
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1.0])
    ax = [fig.add_subplot(gs[0, 0])]
    ax += [fig.add_subplot(gs[1, 0], sharex=ax[0]), fig.add_subplot(gs[2, 0], sharex=ax[0])]
    sm = fig.add_subplot(gs[:, 1])
    f0 = control.freq_mhz
    mk = "o" if len(sw.f) < 15 else None
    s11 = np.array([necio.s11_db(v, control.z0_ohm) for v in sw.z])
    l1, = ax[0].plot(sw.f, sw.swr, color="#d0d", marker=mk, label="SWR")
    ax[0].axhline(swr_goal, color="gray", ls="--", lw=0.8, label=f"SWR goal {swr_goal:g}")
    ax[0].set_ylabel(f"SWR (Z0 = {control.z0_ohm:g} Ω)", color="#d0d")
    ax[0].set_ylim(1.0, max(3.0, min(10.0, float(np.nanmax(sw.swr)))))
    ax_s11 = ax[0].twinx()
    l2, = ax_s11.plot(sw.f, s11, color="#0aa", marker=mk, label="S11")
    ax_s11.set_ylabel("S11 [dB]", color="#0aa")
    ax_s11.set_ylim(min(-20.0, float(np.nanmin(s11)) - 3.0), 0.0)
    ax[0].legend(handles=[l1, l2, ax[0].lines[1]], loc="upper right", fontsize=8)
    ax[1].plot(sw.f, sw.z.real, marker=mk, label="R")
    ax[1].plot(sw.f, sw.z.imag, marker=mk, label="X")
    ax[1].axhline(control.z0_ohm, color="gray", ls="--", lw=0.8)
    ax[1].axhline(0.0, color="gray", lw=0.5)
    ax[1].set_ylabel("Impedance [Ω]")
    ax[2].plot(sw.f, sw.gain, marker=mk, label=gain_name)
    ax[2].plot(sw.f, sw.fb, marker=mk, label="front/back")
    ax[2].set_ylabel("dB")
    ax[2].set_xlabel("Frequency [MHz]")
    for a in ax:
        a.axvline(f0, color="red", lw=0.8, alpha=0.6)
        a.grid(alpha=0.3)
        if a is not ax[0]:
            a.legend(loc="best", fontsize=8)
    draw_smith(sm, sw.f, sw.z, control.z0_ohm, f0, swr_goal)
    fig.suptitle(f"Frequency response (design frequency {f0:g} MHz)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


ARRL_RINGS = (-30, -20, -10, -6, -3)   # dB below the outer ring, innermost first


def arrl_radius(db_rel):
    """ARRL polar scale: radius = 10**(dB/40) (outer ring = 0 dB, centre = -inf).

    The ring radii measured from a plot-antenna ARRL plot match this to about 1 %:
    -3 dB at 0.84, -6 at 0.71, -10 at 0.56, -20 at 0.32, -30 at 0.18 of the outer ring.
    """
    return 10.0 ** (np.maximum(db_rel, -80.0) / 40.0)


def plot_patterns(pat: necio.Pattern, f0: float, path: str,
                  title: str = "yagiopt model") -> Dict[str, float]:
    """Azimuth and elevation pattern in the plot-antenna / ARRL look.

    0 degrees is +x (boresight) at the right, angles run counter-clockwise, rings are
    labelled in dB below the outer ring, which is the peak gain of the whole pattern.
    """
    gmax = float(np.nanmax(pat.total))
    h, e = cut_h(pat), cut_e(pat)
    stats = {"peak_dbi": gmax, "bw_h_deg": half_power_width(h), "bw_e_deg": half_power_width(e)}
    fig = plt.figure(figsize=(8, 4.8))
    panels = (
        ("Azimuth Pattern", h, "Elevation: 0.00°", [0.1475, 0.30, 0.339, 0.565], stats["bw_h_deg"]),
        ("Elevation Pattern", e, "Azimuth: 0.00° (X=0°)", [0.5885, 0.30, 0.339, 0.565],
         stats["bw_e_deg"]),
    )
    for name, g, cut, rect, bw in panels:
        ax = fig.add_axes(rect, projection="polar")
        rel = np.nan_to_num(g - gmax, nan=-80.0)
        th = np.radians(np.append(ANG, 360))
        ax.plot(th, arrl_radius(np.append(rel, rel[0])), lw=1.5)
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.set_thetagrids(np.arange(0, 360, 15), fontsize=8)
        ax.set_ylim(0.0, 1.0)
        ax.set_rgrids([float(arrl_radius(d)) for d in ARRL_RINGS],
                      labels=[str(d) for d in ARRL_RINGS], angle=0, fontsize=8)
        ax.tick_params(axis="y", labelrotation=90, labelsize=8)
        ax.grid(True, lw=0.6)
        lines = [name, f"Title: {title}", f"Frequency: {f0 / 1000.0:.2f} GHz",
                 f"Outer ring: {gmax:.2f} dBi", "Scaling: ARRL", cut,
                 f"-3 dB beamwidth: {bw:.0f}°"]
        fig.text(rect[0] - 0.115, 0.255, "\n".join(lines), fontsize=8, va="top", ha="left",
                 linespacing=1.25)
    fig.text(0.317, 0.955, "Y", fontsize=14, ha="center", va="center")
    fig.text(0.532, 0.5825, "X", fontsize=14, ha="center", va="center")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return stats



# ==========================================================================
# Orchestration
# ==========================================================================
def run_report(cfg: Dict[str, Any], out_dir: str, exe: str = necio.DEFAULT_EXE,
               page: Optional[str] = None, simulate: bool = True, seg=None,
               title: str = "yagiopt model", backend: str = "auto") -> Dict[str, Any]:
    from .objective import make_segmenter  # noqa: F401  (kept for API symmetry)
    from .config import objective_from

    os.makedirs(out_dir, exist_ok=True)
    backend = necio.resolve_backend(backend) if simulate else "cli"
    control = control_from(cfg)
    bp = blueprint_from(cfg)
    if page:
        bp.page = page
    model = model_from_cfg(cfg, seg)
    out: Dict[str, Any] = {"files": [], "warnings": [], "n_segments": model.n_segments,
                           "backend": backend}

    deck = necio.make_deck(model, control, necio.RP_FULL, control.sweep_start_mhz,
                           control.sweep_stop_mhz, control.sweep_step_mhz,
                           title="yagiopt best model")
    p = os.path.join(out_dir, "model.nec")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(deck)
    out["files"].append(p)

    summary = None
    if simulate:
        one = necio.simulate_model(model, control, necio.RP_FULL, control.freq_mhz, exe=exe,
                                   backend=backend)
        if not one.ok:
            raise necio.NecError(one.error)
        fr = one.freqs[0]
        st = objective_from(cfg)
        obj_res = necio.simulate_model(model, control, pattern_rp(st), control.freq_mhz, exe=exe,
                                       backend=backend)
        if not obj_res.ok:
            raise necio.NecError(obj_res.error)
        gain, fb = pattern_metrics(st, obj_res.freqs[0].pattern)
        summary = {"gain_dbi": gain, "z": fr.z, "swr": necio.swr(fr.z, control.z0_ohm),
                   "gain_label": gain_label(st), "fb_db": fb}
        summary.update(plot_patterns(fr.pattern, control.freq_mhz,
                                     os.path.join(out_dir, "pattern.png"), title))
        out["files"].append(os.path.join(out_dir, "pattern.png"))
        sw = run_sweep(model, control, exe, os.path.join(out_dir, "sweep_raw.out"),
                       out["warnings"], backend, st)
        plot_frequency_response(sw, control, st.swr_goal,
                                os.path.join(out_dir, "frequency_response.png"),
                                gain_label(st))
        out["files"].append(os.path.join(out_dir, "frequency_response.png"))
        summary["bandwidth"] = {lim: swr_bandwidth(sw, control.freq_mhz, lim)
                                for lim in (1.1, 1.5, 2.0)}
        with open(os.path.join(out_dir, "sweep.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["freq_mhz", "r_ohm", "x_ohm", "swr", "s11_db", "gain_dbi", "front_back_db"])
            for i in range(len(sw.f)):
                wr.writerow([f"{sw.f[i]:.3f}", f"{sw.z[i].real:.3f}", f"{sw.z[i].imag:.3f}",
                             f"{sw.swr[i]:.4f}", f"{necio.s11_db(sw.z[i], control.z0_ohm):.3f}",
                             f"{sw.gain[i]:.3f}", f"{sw.fb[i]:.3f}"])
        out["files"].append(os.path.join(out_dir, "sweep.csv"))
        if backend == "cli":
            out["files"].append(os.path.join(out_dir, "sweep_raw.out"))
        out["summary"] = summary

    name, warns, scales = blueprint.write_blueprint(
        model, control, bp, os.path.join(out_dir, "blueprint.pdf"), summary)
    out["page"] = name
    out["scales"] = scales
    out["warnings"] += warns
    out["files"].append(os.path.join(out_dir, "blueprint.pdf"))
    blueprint.write_cutlist(model, bp, os.path.join(out_dir, "cutlist.csv"))
    out["files"].append(os.path.join(out_dir, "cutlist.csv"))
    return out
