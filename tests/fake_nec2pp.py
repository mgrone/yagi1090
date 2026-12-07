#!/usr/bin/env python3
"""Stand-in for nec2++ used by the tests (no real physics!).

It reads the deck, invents a smooth gain/impedance from the geometry and prints
them in the NEC2 output layout the parser expects. It only proves that deck
writing, running, parsing, optimizing and reporting work together.
"""
import math
import sys


def main():
    args = sys.argv[1:]
    deck = open(args[args.index("-i") + 1]).read().splitlines()
    wires, fr, rp = [], None, None
    for ln in deck:
        t = ln.split()
        if not t:
            continue
        if t[0] == "GW":
            wires.append([float(v) for v in t[3:9]])
        elif t[0] == "FR":
            fr = (int(t[2]), float(t[5]), float(t[6]))
        elif t[0] == "RP":
            rp = (int(t[2]), int(t[3]), float(t[5]), float(t[6]), float(t[7]), float(t[8]))
    total = sum(math.dist(w[:3], w[3:]) for w in wires)
    xmax = max(max(w[0], w[3]) for w in wires)
    out = []
    n, f0, df = fr
    import os
    if os.environ.get("FAKE_NEC_SINGLE"):
        n = 1   # simulate a nec2++ whose sweep output does not split into frequency blocks
    for i in range(n):
        f = f0 + i * df
        gain = 9.0 - 8.0 * abs(total - 1.0) - 0.01 * abs(f - 1090.0)
        r = 50.0 + 150.0 * (xmax - 0.14)
        x = 60.0 * (total - 1.0) + 0.5 * (f - 1090.0)
        out += ["", "      ---------- FREQUENCY ----------", "",
                f"      FREQUENCY :  {f:.4E} MHZ", "",
                "                       - - - ANTENNA INPUT PARAMETERS - - -",
                "  TAG   SEG       VOLTAGE (VOLTS)         CURRENT (AMPS)         IMPEDANCE (OHMS)        ADMITTANCE (MHOS)     POWER",
                "  NO.   NO.     REAL      IMAGINARY     REAL      IMAGINARY     REAL      IMAGINARY     REAL      IMAGINARY   (WATTS)",
                f"    2     1  1.0000E+00  0.0000E+00  1.0000E-02 -1.0000E-03  {r:.4E}  {x:.4E}  1.0E-02 1.0E-03  5.0E-03",
                "", "                       - - - RADIATION PATTERNS - - -", "",
                " - - ANGLES - -     - - POWER GAINS - -   - - - POLARIZATION - - -",
                "  THETA     PHI      VERT.    HOR.    TOTAL   AXIAL     TILT   SENSE",
                " DEGREES   DEGREES     DB       DB       DB     RATIO    DEG."]
        nth, nph, th0, ph0, dth, dph = rp
        for a in range(nth):
            for b in range(nph):
                th, ph = th0 + a * dth, ph0 + b * dph
                cg = math.sin(math.radians(th)) * math.cos(math.radians(ph))
                g = gain + 10 * math.log10(max(cg, 0.0) ** 2 + 0.05)
                out.append(f"  {th:7.2f}  {ph:7.2f}  {g - 3:8.2f} {g - 3:8.2f} {g:8.2f}  0.00000  0.00 LINEAR")
        out += ["", "  AVERAGE POWER GAIN: 1.0 - SOLID ANGLE USED IN AVERAGING: 4*PI STERADIANS"]
    print("\n".join(out))


main()
