"""Fake PyNEC for the tests: same invented physics as tests/fake_nec2pp.py, PyNEC-like API.

Default: flat gain array, theta fastest (as the real PyNEC returns it).
FAKE_PYNEC_TRANSPOSE=1: 2-D (n_phi, n_theta).  FAKE_PYNEC_FLAT_SLOW=1: flat, theta slowest (wrong layout).
"""
import math
import os

import numpy as np


class _Geo:
    def __init__(self):
        self.wires = []

    def wire(self, tag, segs, x1, y1, z1, x2, y2, z2, rad, rdel, rrad):
        self.wires.append((x1, y1, z1, x2, y2, z2))


class _Ipt:
    def __init__(self, z):
        self._z = z

    def get_impedance(self):
        return self._z


class _RP:
    def __init__(self, g):
        self._g = g

    def get_gain(self):
        return self._g


class nec_context:
    def __init__(self):
        self._geo = _Geo()
        self.f = 1090.0

    def get_geometry(self):
        return self._geo

    def geometry_complete(self, flag):
        pass

    def ld_card(self, *a):
        pass

    def ex_card(self, *a):
        pass

    def fr_card(self, ifrq, nfrq, f, df):
        self.f = f

    def rp_card(self, calc, nth, nph, fmt, norm, d, a, th0, ph0, dth, dph, rd, gn):
        w = self._geo.wires
        total = sum(math.dist(x[:3], x[3:]) for x in w)
        xmax = max(max(x[0], x[3]) for x in w)
        gain = 9.0 - 8.0 * abs(total - 1.0) - 0.01 * abs(self.f - 1090.0)
        self._z = complex(50.0 + 150.0 * (xmax - 0.14), 60.0 * (total - 1.0) + 0.5 * (self.f - 1090.0))
        g = np.zeros((nth, nph))
        for i in range(nth):
            for j in range(nph):
                th, ph = th0 + i * dth, ph0 + j * dph
                cg = math.sin(math.radians(th)) * math.cos(math.radians(ph))
                g[i, j] = gain + 10 * math.log10(max(cg, 0.0) ** 2 + 0.05)
        if os.environ.get("FAKE_PYNEC_TRANSPOSE"):
            self._g = g.T.copy()                  # 2-D, (n_phi, n_theta)
        elif os.environ.get("FAKE_PYNEC_FLAT_SLOW"):
            self._g = g.ravel()                   # flat, theta SLOWEST: a layout we do not expect
        else:
            self._g = g.T.ravel()                 # flat, theta fastest: what the real PyNEC returned

    def get_input_parameters(self, i):
        return _Ipt(self._z)

    def get_radiation_pattern(self, i):
        return _RP(self._g)
