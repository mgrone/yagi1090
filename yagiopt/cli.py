"""Command line interface.

    python -m yagiopt check     model.yaml     validate, list geometry, simulate once
    python -m yagiopt optimize  model.yaml     differential evolution, then full report
    python -m yagiopt report    model.yaml     plots + blueprint for the model as it is
    python -m yagiopt blueprint model.yaml     blueprint only (no nec2++ needed)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List

import yaml
from scipy.optimize import differential_evolution

from . import blueprint, necio, report
from .config import ConfigError, apply_values, control_from, load_config
from .elements import GeometryError
from .objective import Objective, make_segmenter, model_from_cfg


def _print_geometry(cfg: Dict[str, Any], seg=None) -> None:
    ctl = control_from(cfg)
    model = model_from_cfg(cfg, seg)
    lam = 299792.458 / ctl.freq_mhz
    print(f"design frequency {ctl.freq_mhz:g} MHz (wavelength {lam:.1f} mm)")
    print(f"{'id':<12}{'type':<15}{'x [mm]':>9}{'w [mm]':>9}{'h [mm]':>9}{'wires':>7}{'segs':>7}")
    for e in model.elements:
        b = blueprint._bbox(e, 0.0)
        print(f"{e.id:<12}{e.type:<15}{e.x_m * 1000:>9.1f}{b[1] - b[0]:>9.1f}{b[3] - b[2]:>9.1f}"
              f"{len(e.built.wires):>7d}{sum(w.segs for w in e.built.wires):>7d}"
              f"{'   <- feed' if e.is_feed else ''}")
    print(f"total: {len(model.wires)} wires, {model.n_segments} segments")


def _fmt_eval(ev) -> str:
    if ev.gain_dbi is None:
        return f"FAILED ({ev.error})"
    fb = "" if ev.fb_db is None else f"  F/B {ev.fb_db:.1f} dB"
    return (f"gain {ev.gain_dbi:.2f} dBi  Z {ev.z.real:.1f}{ev.z.imag:+.1f}j  "
            f"SWR {ev.swr:.2f}{fb}  cost {ev.cost:.3f}")


def pattern_diff(p1: "necio.Pattern", p2: "necio.Pattern", window_db: float = 30.0):
    """Largest gain difference over the whole grid, ignoring points deep in the nulls.

    Returns (max_abs_diff_dB, theta, phi, n_points_compared)."""
    g1 = {(round(float(t), 1), round(float(p), 1)): float(g)
          for t, p, g in zip(p1.theta, p1.phi, p1.total)}
    g2 = {(round(float(t), 1), round(float(p), 1)): float(g)
          for t, p, g in zip(p2.theta, p2.phi, p2.total)}
    keys = [k for k in g1 if k in g2]
    if not keys:
        return float("inf"), None, None, 0
    top = max(max(g1[k], g2[k]) for k in keys)
    worst, where, n = 0.0, None, 0
    for k in keys:
        if max(g1[k], g2[k]) < top - window_db:
            continue
        n += 1
        d = abs(g1[k] - g2[k])
        if d > worst:
            worst, where = d, k
    return worst, (where[0] if where else None), (where[1] if where else None), n


def compare_backends(cfg: Dict[str, Any], exe: str, seg=None) -> int:
    """Simulate the default design on the nec2++ CLI and on PyNEC and compare the results."""
    ctl = control_from(cfg)
    model = model_from_cfg(cfg, seg)
    necio.resolve_backend("pynec")     # raises NecNotFound if PyNEC is missing
    out = {}
    for be in ("cli", "pynec"):
        res = necio.simulate_model(model, ctl, necio.RP_FULL, ctl.freq_mhz, exe=exe, backend=be)
        if not res.ok:
            print(f"{be}: FAILED - {res.error}")
            return 4
        fr = res.freqs[0]
        out[be] = (fr.z, fr.pattern.gain_at(90.0, 0.0), fr.pattern.gain_at(90.0, 180.0),
                   float(fr.pattern.total.max()), fr.pattern)
    (z1, g1, b1, m1, pat1), (z2, g2, b2, m2, pat2) = out["cli"], out["pynec"]
    print(f"{'':<22}{'nec2++ CLI':>16}{'PyNEC':>16}{'difference':>14}")
    print(f"{'R [ohm]':<22}{z1.real:>16.3f}{z2.real:>16.3f}{z2.real - z1.real:>14.3f}")
    print(f"{'X [ohm]':<22}{z1.imag:>16.3f}{z2.imag:>16.3f}{z2.imag - z1.imag:>14.3f}")
    for name, a, b in (("gain boresight [dBi]", g1, g2), ("gain back [dBi]", b1, b2),
                       ("gain max [dBi]", m1, m2)):
        print(f"{name:<22}{a:>16.3f}{b:>16.3f}{b - a:>14.3f}")
    worst, th, ph, n = pattern_diff(pat1, pat2)
    where = "" if th is None else f" at theta={th:g}, phi={ph:g}"
    print(f"{'whole pattern':<22}{n:>16d} pts{'':>7}max |diff| {worst:.3f} dB{where}")
    dz = abs(z2 - z1)
    tol_z = 0.01 * abs(z1) + 0.1
    ok = dz <= tol_z and worst <= 0.05 and abs(g2 - g1) <= 0.05
    print("backends agree" if ok else
          f"MISMATCH (|dZ| {dz:.3f} ohm, allowed {tol_z:.3f}; max pattern difference "
          f"{worst:.3f} dB, allowed 0.05)")
    return 0 if ok else 4


def cmd_check(args) -> int:
    cfg = load_config(args.model)
    obj = Objective(cfg, args.nec, args.backend)
    _print_geometry(cfg, obj.seg)
    print(f"simulation backend: {obj.backend}")
    if args.deck:
        model = model_from_cfg(cfg, obj.seg)
        ctl = control_from(cfg)
        with open(args.deck, "w", encoding="utf-8") as fh:
            fh.write(necio.make_deck(model, ctl, necio.RP_FULL, ctl.freq_mhz))
        print(f"deck written to {args.deck}")
    if not obj.params:
        print("note: no 'optimize' section, nothing to optimize")
    ev = obj.evaluate(obj.defaults(), strict=True)
    print("result with the default values:")
    print("  " + _fmt_eval(ev))
    if args.compare:
        print("\ncomparing the nec2++ CLI with PyNEC on the default design:")
        return compare_backends(obj.cfg_for(obj.defaults()), args.nec, obj.seg)
    return 0


def _write_best_yaml(cfg: Dict[str, Any], best: Dict[str, float], plan: Dict[str, int],
                     path: str) -> Dict[str, Any]:
    out = apply_values(cfg, best)
    for p in out.get("optimize", []):
        p["default"] = float(best[p["name"]])
    out.setdefault("control", {})["segment_plan"] = plan
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(out, fh, sort_keys=False, default_flow_style=None)
    return out


def cmd_optimize(args) -> int:
    cfg = load_config(args.model)
    obj = Objective(cfg, args.nec, args.backend)
    if not obj.params:
        print("The model has no 'optimize' section.")
        return 2
    os.makedirs(args.out_dir, exist_ok=True)
    _print_geometry(cfg, obj.seg)
    print(f"simulation backend: {obj.backend}")
    print("starting point: " + _fmt_eval(obj.evaluate(obj.defaults(), strict=True)))

    log_path = os.path.join(args.out_dir, "progress.csv")
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["generation", "cost", "gain_dbi", "z_real", "z_imag", "swr",
                                 "fb_db", "params"])
    state = {"gen": 0, "t0": time.time()}

    def callback(xk, convergence=None):
        state["gen"] += 1
        ev = obj.evaluate(xk)
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow([
                state["gen"], f"{ev.cost:.4f}", ev.gain_dbi,
                None if ev.z is None else ev.z.real, None if ev.z is None else ev.z.imag,
                ev.swr, ev.fb_db, json.dumps(obj.values(xk))])
        print(f"gen {state['gen']:3d}  {_fmt_eval(ev)}  [{time.time() - state['t0']:.0f}s]",
              flush=True)
        return False

    result = differential_evolution(
        obj, obj.bounds(), maxiter=args.maxiter, popsize=args.popsize, seed=args.seed,
        tol=args.tol, polish=False, workers=args.workers,
        updating="deferred" if args.workers != 1 else "immediate",
        x0=None if args.no_seed else obj.defaults(), callback=callback)

    best = obj.values(result.x)
    print("\noptimization finished:", result.message)
    for ref, v in best.items():
        print(f"  {ref:<28} {v:.3f}")
    best_path = os.path.join(args.out_dir, "best.yaml")
    best_cfg = _write_best_yaml(cfg, best, obj.seg.plan, best_path)
    print(f"best model written to {best_path} (YAML comments are not preserved)")

    info = report.run_report(best_cfg, args.out_dir, args.nec, args.page, simulate=True,
                             seg=make_segmenter(best_cfg),
                             title=os.path.basename(args.model), backend=obj.backend)
    _print_report(info)
    return 0


def _print_report(info: Dict[str, Any]) -> None:
    s = info.get("summary")
    if s:
        print(f"\nat the design frequency: gain {s['gain_dbi']:.2f} dBi, "
              f"Z {s['z'].real:.1f}{s['z'].imag:+.1f}j, SWR {s['swr']:.2f}, "
              f"-3 dB beamwidth {s['bw_h_deg']:.0f}° (H) / {s['bw_e_deg']:.0f}° (E)")
        for lim, band in s["bandwidth"].items():
            txt = "not reached" if band is None else (
                f"{band[0]:.1f} .. {band[1]:.1f} MHz ({band[1] - band[0]:.1f} MHz wide)")
            print(f"  SWR <= {lim:g}: {txt}")
    if info.get("backend") and s:
        print(f"simulated with: {info['backend']}")
    sc = info["scales"]
    print(f"blueprint: page {info['page']}, scale {blueprint.scale_text(sc['overview'])} "
          f"(overview) / {blueprint.scale_text(sc['elements'])} (element drawings), "
          f"numbers in {sc['units']}")
    for w in info["warnings"]:
        print("WARNING:", w)
    print("files:")
    for f in info["files"]:
        print("  ", f)


def cmd_report(args) -> int:
    cfg = load_config(args.model)
    info = report.run_report(cfg, args.out_dir, args.nec, args.page, simulate=True,
                             title=os.path.basename(args.model), backend=args.backend)
    _print_report(info)
    return 0


def cmd_blueprint(args) -> int:
    cfg = load_config(args.model)
    info = report.run_report(cfg, args.out_dir, args.nec, args.page, simulate=False)
    _print_report(info)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="yagiopt", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, out=True):
        sp.add_argument("model", help="YAML model file")
        sp.add_argument("--nec", default=necio.DEFAULT_EXE,
                        help="nec2++ executable for the cli backend "
                             "(default: $YAGIOPT_NEC or 'nec2++')")
        sp.add_argument("--backend", choices=necio.BACKENDS,
                        default=os.environ.get("YAGIOPT_BACKEND", "auto"),
                        help="auto = PyNEC if it imports, else the nec2++ CLI (default)")
        if out:
            sp.add_argument("--out-dir", "-o", default="out", help="output directory")
            sp.add_argument("--page", default=None,
                            help="blueprint page: auto (default), A4, A3, LETTER")

    sp = sub.add_parser("check", help="validate, list geometry, simulate the default values")
    common(sp, out=False)
    sp.add_argument("--deck", help="also write the NEC deck to this file")
    sp.add_argument("--compare", action="store_true",
                    help="simulate the default design on the nec2++ CLI and on PyNEC and compare")
    sp.set_defaults(func=cmd_check)

    sp = sub.add_parser("optimize", help="run differential evolution, then the full report")
    common(sp)
    sp.add_argument("--maxiter", type=int, default=40)
    sp.add_argument("--popsize", type=int, default=15)
    sp.add_argument("--workers", type=int, default=1, help="-1 = all cores")
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--tol", type=float, default=1e-3)
    sp.add_argument("--no-seed", action="store_true",
                    help="do not put the YAML default values into the start population")
    sp.set_defaults(func=cmd_optimize)

    sp = sub.add_parser("report", help="plots and blueprint for the model as written")
    common(sp)
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("blueprint", help="blueprint PDF only, no simulation")
    common(sp)
    sp.set_defaults(func=cmd_blueprint)
    return p


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, GeometryError) as exc:
        print(f"model error: {exc}", file=sys.stderr)
        return 2
    except necio.NecError as exc:
        print(f"nec2++ error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
