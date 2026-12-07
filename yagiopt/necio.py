"""NEC deck writer, nec2++ runner and output parser.

nec2++ is invoked exactly like in the old compute_antenna.py
(`nec2++ -i <file> -s`, results read from stdout). The parser is anchored on the
same header lines the old one used, but reads the whole frequency sweep and the
full radiation-pattern table instead of two hard-coded values.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .config import Control
from .elements import Model

DEFAULT_EXE = os.environ.get("YAGIOPT_NEC", "nec2++")



@dataclass(frozen=True)
class RP:
    """Radiation-pattern request: n_theta x n_phi points starting at (theta0, phi0)."""
    n_theta: int
    n_phi: int
    theta0: float
    phi0: float
    d_theta: float
    d_phi: float

    def card(self) -> str:
        return (f"RP 0 {self.n_theta} {self.n_phi} 1000 {self.theta0:.1f} {self.phi0:.1f} "
                f"{self.d_theta:.1f} {self.d_phi:.1f} 0.0 0.0")


# (theta=90, phi=0) = boresight (+x) and (theta=90, phi=180) = straight back
RP_BORESIGHT = RP(1, 2, 90.0, 0.0, 0.0, 180.0)
RP_FULL = RP(37, 73, 0.0, 0.0, 5.0, 5.0)


class NecError(RuntimeError):
    pass


class NecNotFound(NecError):
    pass


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
@dataclass
class Pattern:
    theta: np.ndarray
    phi: np.ndarray
    total: np.ndarray  # total power gain, dBi

    def gain_at(self, theta: float, phi: float, tol: float = 0.01) -> Optional[float]:
        dphi = (self.phi - phi + 180.0) % 360.0 - 180.0
        hit = np.where((np.abs(self.theta - theta) < tol) & (np.abs(dphi) < tol))[0]
        return float(self.total[hit[0]]) if len(hit) else None


@dataclass
class FreqResult:
    freq_mhz: float
    z: Optional[complex]
    pattern: Optional[Pattern]


@dataclass
class SimResult:
    ok: bool
    freqs: List[FreqResult] = field(default_factory=list)
    error: str = ""
    raw: str = ""


def swr(z: complex, z0: float = 50.0) -> float:
    if abs(z + z0) < 1e-12:
        return math.inf
    g = min(abs((z - z0) / (z + z0)), 0.9999)
    return (1.0 + g) / (1.0 - g)


def s11_db(z: complex, z0: float = 50.0) -> float:
    """Return loss S11 in dB (negative numbers, 0 dB = total reflection), floored at -80 dB."""
    if abs(z + z0) < 1e-12:
        return 0.0
    g = abs((z - z0) / (z + z0))
    return 20.0 * math.log10(max(g, 1e-4))


# --------------------------------------------------------------------------
# Deck
# --------------------------------------------------------------------------
def freq_plan(start: float, stop: Optional[float], step: float) -> Tuple[int, float]:
    if stop is None or step is None or step <= 0 or abs(stop - start) < 1e-12:
        return 1, 0.0
    return int(round((stop - start) / step)) + 1, step


def make_deck(model: Model, control: Control, rp, start_mhz: float,
              stop_mhz: Optional[float] = None, step_mhz: float = 0.0,
              title: str = "yagiopt model") -> str:
    n, step = freq_plan(start_mhz, stop_mhz, step_mhz)
    rp_card = rp.card() if isinstance(rp, RP) else rp
    lines = [f"CM {title}", "CE", *model.geometry_cards(), "GE 0",
             f"FR 0 {n} 0 0 {start_mhz:.5f} {step:.5f}",
             f"EX 0 {model.feed_tag} {model.feed_seg} 0 1.0 0.0",
             f"LD 5 0 0 0 {control.conductivity:.5E} 0.0 0.0",
             rp_card, "EN"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------
_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?"
_FREQ_RE = re.compile(r"FREQUENCY\s*:\s*(" + _FLOAT + r")\s*MHZ", re.I)


def _nums(line: str) -> List[float]:
    return [float(m) for m in re.findall(_FLOAT, line)]


def parse_output(text: str) -> List[FreqResult]:
    blocks: List[dict] = []
    cur: Optional[dict] = None
    mode: Optional[str] = None

    def ensure() -> dict:
        nonlocal cur
        if cur is None:
            cur = {"f": math.nan, "z": None, "rows": []}
            blocks.append(cur)
        return cur

    for line in text.splitlines():
        m = _FREQ_RE.search(line)
        if m:
            cur = {"f": float(m.group(1)), "z": None, "rows": []}
            blocks.append(cur)
            mode = None
            continue
        up = line.upper()
        if "ANTENNA INPUT PARAMETERS" in up:
            ensure()
            mode = "input"
            continue
        if "RADIATION PATTERNS" in up:
            ensure()
            mode = "pat_header"
            continue
        if mode == "input":
            s = line.strip()
            if s and re.match(r"\d+\s", s):
                v = _nums(s)
                if len(v) >= 8 and cur is not None and cur["z"] is None:
                    # tag seg Vre Vim Ire Iim Zre Zim ...
                    cur["z"] = complex(v[6], v[7])
                    mode = None
            continue
        if mode == "pat_header":
            if "DEGREES" in up and " DB" in up:
                mode = "pat_rows"
            continue
        if mode == "pat_rows":
            s = line.strip()
            if not s:
                continue
            tok = s.split()
            try:
                vals = [float(t) for t in tok[:5]]
            except ValueError:
                mode = None
                continue
            if len(vals) < 5:
                mode = None
                continue
            ensure()["rows"].append(vals)

    out: List[FreqResult] = []
    for b in blocks:
        pat = None
        if b["rows"]:
            a = np.array(b["rows"], dtype=float)
            pat = Pattern(a[:, 0], a[:, 1], a[:, 4])
        out.append(FreqResult(b["f"], b["z"], pat))
    return out


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
_CACHE: "OrderedDict[str, SimResult]" = OrderedDict()
_CACHE_MAX = 2048


def run_nec(deck: str, exe: str = DEFAULT_EXE, timeout: float = 180.0) -> Tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix="yagiopt_") as td:
        path = os.path.join(td, "model.nec")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(deck)
        try:
            p = subprocess.run([exe, "-i", path, "-s"], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, timeout=timeout,
                               check=False)
        except FileNotFoundError:
            raise NecNotFound(f"NEC executable not found: '{exe}' "
                              "(install nec2++ or pass --nec /path/to/nec2++)")
        except subprocess.TimeoutExpired:
            return -3, "", f"nec2++ timed out after {timeout:.0f} s"
        return p.returncode, p.stdout, p.stderr


def simulate(deck: str, exe: str = DEFAULT_EXE, use_cache: bool = True) -> SimResult:
    key = hashlib.sha256((exe + "\0" + deck).encode()).hexdigest()
    if use_cache and key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    rc, out, err = run_nec(deck, exe)
    raw = out + ("\n" + err if err else "")
    if rc != 0:
        res = SimResult(False, error=f"nec2++ exited with code {rc}: {err.strip()[:300]}", raw=raw)
    else:
        freqs = parse_output(out)
        good = [f for f in freqs if f.z is not None and f.pattern is not None]
        if good:
            res = SimResult(True, good, raw=raw)
        else:
            tail = " | ".join(l.strip() for l in raw.splitlines() if l.strip())[-300:]
            res = SimResult(False, error=f"could not parse nec2++ output: {tail}", raw=raw)
    if use_cache:
        _CACHE[key] = res
        if len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return res


# --------------------------------------------------------------------------
# Backend selection
# --------------------------------------------------------------------------
BACKENDS = ("auto", "pynec", "cli")
_MODEL_CACHE: "OrderedDict[str, SimResult]" = OrderedDict()


def resolve_backend(name: str = "auto") -> str:
    """'auto' -> 'pynec' if PyNEC imports, else 'cli'. 'pynec' fails loudly when missing."""
    name = (name or "auto").lower()
    if name not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    from . import pynec_backend
    if name == "auto":
        return "pynec" if pynec_backend.available() else "cli"
    if name == "pynec" and not pynec_backend.available():
        raise NecNotFound("PyNEC backend requested but PyNEC cannot be imported "
                          "(use --backend cli or install PyNEC)")
    return name


def simulate_model(model: Model, control: Control, rp, start_mhz: float,
                   stop_mhz: Optional[float] = None, step_mhz: float = 0.0,
                   exe: str = DEFAULT_EXE, backend: str = "cli",
                   title: str = "yagiopt model") -> SimResult:
    """Run one simulation on the chosen backend ('cli' or 'pynec'; resolve 'auto' first)."""
    if backend == "pynec":
        from . import pynec_backend
        deck = make_deck(model, control, rp, start_mhz, stop_mhz, step_mhz, title)
        key = hashlib.sha256(("pynec\0" + deck).encode()).hexdigest()
        if key in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(key)
            return _MODEL_CACHE[key]
        res = pynec_backend.simulate(model, control, rp, start_mhz, stop_mhz, step_mhz)
        _MODEL_CACHE[key] = res
        if len(_MODEL_CACHE) > _CACHE_MAX:
            _MODEL_CACHE.popitem(last=False)
        return res
    return simulate(make_deck(model, control, rp, start_mhz, stop_mhz, step_mhz, title), exe)
