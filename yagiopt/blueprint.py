"""Blueprint PDF: side view, element drawings, dimension sheet, cut list.

Everything is drawn in millimetres on the page. Real sizes are multiplied by the scale
factor k (1 = true size, 0.1 = 1:10); the numbers printed on the page are always real sizes.
There are two scale groups: the overview (side view) and the element drawings. Each page shows
its scale in a large badge: green for true size, orange for reduced drawings.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Arc, FancyBboxPatch, Rectangle  # noqa: E402

from .config import BlueprintCfg, Control  # noqa: E402
from .elements import ElementInfo, Model  # noqa: E402

PAGES_MM = {"A4": (297.0, 210.0), "A3": (420.0, 297.0), "LETTER": (279.4, 215.9)}
MARGIN = 15.0
TOP = 28.0          # header band: title, scale bar, scale badge
BOTTOM = 14.0
PAD, LABEL_H, NOTE_H, GAP = 4.0, 5.0, 5.0, 4.0
DIM_COLOR = "#036"
GREEN, ORANGE, GREY = "#2e7d32", "#e65100", "#555555"
SCALE_DENOMS = [1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000]


# ==========================================================================
# Units and scales
# ==========================================================================
@dataclass(frozen=True)
class Units:
    name: str  # mm | cm | m

    @property
    def _div(self) -> float:
        return {"mm": 1.0, "cm": 10.0, "m": 1000.0}[self.name]

    def fmt(self, mm: float) -> str:
        return f"{mm / self._div:.{3 if self.name == 'm' else 1}f}"

    def txt(self, mm: float) -> str:
        return f"{self.fmt(mm)} {self.name}"

    def short(self, mm: float) -> str:
        return f"{mm / self._div:g} {self.name}"


def pick_units(model: Model, setting: str) -> Units:
    if setting in ("mm", "cm", "m"):
        return Units(setting)
    pts = [q for e in model.elements for w in e.built.wires for q in (w.p1, w.p2)]
    extent = max(max(q[i] for q in pts) - min(q[i] for q in pts) for i in range(3)) * 1000.0
    return Units("mm" if extent <= 1000.0 else "cm" if extent <= 25000.0 else "m")


def scale_text(k: float) -> str:
    d = 1.0 / k
    return "1:1" if abs(d - 1.0) < 1e-9 else f"1:{d:g}"


def _parse_scale(s: str) -> Optional[float]:
    s = str(s).strip().lower()
    if s == "auto":
        return None
    return 1.0 / float(s.split(":")[-1])


# ==========================================================================
# Geometry helpers (real millimetres)
# ==========================================================================
def _extents(info: ElementInfo) -> Tuple[float, float, float]:
    pts = [q for w in info.built.wires for q in (w.p1, w.p2)]
    return tuple((max(q[i] for q in pts) - min(q[i] for q in pts)) * 1000.0 for i in range(3))


def _plane_of(info: ElementInfo) -> str:
    """Axis plane in which the element is drawn: the one with the largest extent."""
    ex, ey, ez = _extents(info)
    area = {"yz": ey * ez, "xz": ex * ez, "xy": ex * ey}
    best = max(area, key=lambda k: (area[k], k == "yz"))
    return best if area[best] > 1e-6 else "yz"


def _proj(info: ElementInfo, q, plane: str) -> Tuple[float, float]:
    dx, y, z = (q[0] - info.x_m) * 1000.0, q[1] * 1000.0, q[2] * 1000.0
    return {"yz": (y, z), "xz": (dx, z), "xy": (dx, y)}[plane]


def _dproj(d, plane: str) -> Tuple[float, float]:
    return {"yz": (d[1], d[2]), "xz": (d[0], d[2]), "xy": (d[0], d[1])}[plane]


def _off_plane_mm(info: ElementInfo, plane: str) -> float:
    return _extents(info)[{"yz": 0, "xz": 1, "xy": 2}[plane]]


_VIEW_NAME = {"yz": "front", "xz": "side", "xy": "top"}


def _views(info: ElementInfo) -> List[str]:
    """Planes to draw an element in: the best one, plus the next best if it is not flat."""
    ex, ey, ez = _extents(info)
    area = {"yz": ey * ez, "xz": ex * ez, "xy": ex * ey}
    order = sorted(area, key=lambda k: (-area[k], k != "yz"))
    main = _plane_of(info)
    views = [main]
    if _off_plane_mm(info, main) > 0.5:
        for k in order:
            if k != main and area[k] > 1e-6:
                views.append(k)
                break
    return views


def _bbox(info: ElementInfo, allow: float, plane: Optional[str] = None):
    """Bounding box (u0, u1, v0, v1) in the drawing plane, real mm, incl. the cut allowance."""
    plane = plane or _plane_of(info)
    us, vs = [0.0], [0.0]
    for w in info.built.wires:
        for q in (w.p1, w.p2):
            u, v = _proj(info, q, plane)
            us.append(u)
            vs.append(v)
    for e in info.built.cut_ends:
        u, v = _proj(info, e.point, plane)
        du, dv = _dproj(e.direction, plane)
        n = math.hypot(du, dv)
        if n > 0.3:
            us.append(u + du / n * allow)
            vs.append(v + dv / n * allow)
    return min(us), max(us), min(vs), max(vs)


def _wire_len_mm(info: ElementInfo) -> float:
    return sum(w.length for w in info.built.wires) * 1000.0


def _cell(info: ElementInfo, allow: float, plane: str, k: float):
    """Drawing-cell geometry (real mm boxes; dimension-line room depends on the drawn size)."""
    box = _bbox(info, allow, plane)
    nominal = _bbox(info, 0.0, plane)
    dim_l = 12.0 if (nominal[3] - nominal[2]) * k > 6 else 0.0   # height dimension at the left
    dim_b = 7.0 if (nominal[1] - nominal[0]) * k > 6 else 0.0    # width dimension below
    return box, nominal, dim_l, dim_b


# ==========================================================================
# Scale selection
# ==========================================================================
def _overview_extent(model: Model) -> Tuple[float, float]:
    pts = [q for e in model.elements for w in e.built.wires for q in (w.p1, w.p2)]
    xspan = (max(q[0] for q in pts) - min(q[0] for q in pts)) * 1000.0
    zspan = (max(0.0, max(q[2] for q in pts)) - min(0.0, min(q[2] for q in pts))) * 1000.0
    return xspan, zspan


def _overview_fits(model: Model, W: float, H: float, k: float) -> bool:
    xspan, zspan = _overview_extent(model)
    return xspan * k + 55 <= W and zspan * k + TOP + 40 <= H


def _elements_fit(model: Model, W: float, H: float, bp: BlueprintCfg, k: float) -> bool:
    for e in model.elements:
        for pl in _views(e):
            (y0, y1, z0, z1), _, dim_l, dim_b = _cell(e, bp.allowance_mm, pl, k)
            if (y1 - y0) * k + 2 * PAD + dim_l > W - 2 * MARGIN:
                return False
            if (z1 - z0) * k + 2 * PAD + LABEL_H + NOTE_H + dim_b > H - TOP - BOTTOM:
                return False
    return True


def choose_scales(model: Model, W: float, H: float,
                  bp: BlueprintCfg) -> Tuple[float, float, List[str]]:
    """Largest standard scale per group (overview, elements) at which everything fits one page."""
    warnings: List[str] = []
    forced = _parse_scale(bp.scale)
    cands = [1.0 / d for d in SCALE_DENOMS]
    if forced is not None:
        ok_o, ok_e = _overview_fits(model, W, H, forced), _elements_fit(model, W, H, bp, forced)
        if not (ok_o and ok_e):
            warnings.append(f"blueprint.scale {scale_text(forced)} is too big for the page; "
                            "parts of the drawing are cut off")
        return forced, forced, warnings
    k_over = next((k for k in cands if _overview_fits(model, W, H, k)), cands[-1])
    k_elem = next((k for k in cands if _elements_fit(model, W, H, bp, k)), cands[-1])
    if not _overview_fits(model, W, H, k_over) or not _elements_fit(model, W, H, bp, k_elem):
        warnings.append("the design does not fit a page even at the smallest scale")
    return k_over, k_elem, warnings


# ==========================================================================
# Page furniture
# ==========================================================================
@dataclass
class Sheet:
    model: Model
    W: float
    H: float
    bp: BlueprintCfg
    control: Control
    u: Units
    k_over: float
    k_elem: float
    summary: Optional[Dict[str, Any]] = None


_MEASURE: Dict[str, Any] = {}


def _text_w(text: str, fontsize: float, weight: str = "normal") -> float:
    """Width of a text in page millimetres, measured with the real font (no guessing)."""
    if "fig" not in _MEASURE:
        _MEASURE["fig"] = plt.figure(figsize=(4, 1), dpi=100)
        _MEASURE["fig"].canvas.draw()
    fig = _MEASURE["fig"]
    t = fig.text(0, 0, text, fontsize=fontsize, weight=weight)
    w_px = t.get_window_extent(fig.canvas.get_renderer()).width
    t.remove()
    return w_px / fig.dpi * 25.4


def _new_page(W: float, H: float):
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def _nice_length(k: float, max_page_mm: float = 100.0) -> float:
    cands = [10.0 ** e * m for e in range(-1, 7) for m in (1, 2, 5)]
    ok = [c for c in cands if c * k <= max_page_mm]
    return max(ok) if ok else cands[0]


def _scale_bar(ax, sh: Sheet, k: float, x: float, y: float) -> None:
    length = _nice_length(k)
    page_len = length * k
    ax.plot([x, x + page_len], [y, y], color="k", lw=0.9)
    for i in range(11):
        ax.plot([x + page_len * i / 10] * 2, [y, y - (3 if i in (0, 5, 10) else 1.8)],
                color="k", lw=0.6)
    ax.text(x, y - 4, "0", ha="center", va="top", fontsize=6)
    ax.text(x + page_len, y - 4, sh.u.short(length), ha="center", va="top", fontsize=6)
    ax.text(x + page_len + 4, y, "scale bar", va="center", fontsize=6, color="#444")


def _header(ax, sh: Sheet, title: str, k: Optional[float], foot: str = "",
            note: str = "") -> None:
    """Title, the big scale badge, scale bar and footer. k = None for pages that are not drawings."""
    W, H = sh.W, sh.H
    ax.text(MARGIN, H - 10, title, fontsize=12, weight="bold", va="top")
    bw, bh = 74.0, 14.0
    bx, by = W - MARGIN - bw, H - 22.0
    if k is None:
        color, big, sub = GREY, "REAL SIZES", "all numbers on this page are\nreal sizes (not a drawing)"
    elif abs(k - 1.0) < 1e-9:
        color, big, sub = GREEN, "SCALE 1:1", "TRUE SIZE\nprint at 100 %"
    else:
        color, big = ORANGE, f"SCALE {scale_text(k)}"
        sub = "REDUCED - NOT true size\nDo not measure the paper:\nuse the numbers"
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=2.5",
                                fc=color, ec="none"))
    ax.text(bx + bw / 2, by + bh / 2, big, ha="center", va="center", fontsize=19, color="white",
            weight="bold")
    ax.text(bx - 3, by + bh / 2, sub, ha="right", va="center", fontsize=6.5, color=color,
            linespacing=1.2, weight="bold")
    if k is not None:
        _scale_bar(ax, sh, k, MARGIN, H - 19.0)
    if note:
        ax.text(W - MARGIN, by - 2.0, note, fontsize=8, weight="bold", va="top", ha="right",
                color=ORANGE if abs(sh.k_elem - 1.0) > 1e-9 else GREEN)
    foot_note = ("Print at 100 % (actual size, no 'fit to page'); the scale bar must measure "
                 "its stated length." if k is not None else "")
    text = "   |   ".join(t for t in (foot, foot_note) if t)
    if text:
        ax.text(MARGIN, 7, text, fontsize=6, va="bottom", color="#444")


def _dim_h(ax, x0: float, x1: float, y: float, text: str) -> None:
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="<->", lw=0.5, color=DIM_COLOR, shrinkA=0, shrinkB=0))
    ax.text((x0 + x1) / 2, y + 0.8, text, ha="center", va="bottom", fontsize=6.5, color=DIM_COLOR)


def _dim_v(ax, x: float, y0: float, y1: float, text: str) -> None:
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="<->", lw=0.5, color=DIM_COLOR, shrinkA=0, shrinkB=0))
    ax.text(x - 0.8, (y0 + y1) / 2, text, ha="right", va="center", rotation=90, fontsize=6.5,
            color=DIM_COLOR)


def _unit2(d) -> Tuple[float, float]:
    n = math.hypot(d[0], d[1])
    return (d[0] / n, d[1] / n) if n > 1e-9 else (1.0, 0.0)


def _angle_arc(ax, c: Tuple[float, float], a1: float, a2: float, r: float, text: str) -> None:
    """Arc of radius r around c between page directions a1 and a2 (degrees), with a label."""
    diff = (a2 - a1 + 180.0) % 360.0 - 180.0
    t1, t2 = (a1, a1 + diff) if diff > 0 else (a1 + diff, a1)
    ax.add_patch(Arc(c, 2 * r, 2 * r, theta1=t1, theta2=t2, color=DIM_COLOR, lw=0.6))
    mid = math.radians((t1 + t2) / 2.0)
    ax.text(c[0] + (r + 4.5) * math.cos(mid), c[1] + (r + 4.5) * math.sin(mid), text,
            ha="center", va="center", fontsize=7, color=DIM_COLOR, weight="bold")


def _along(ax, p, d, other_side_of, text: str, off: float = 3.5) -> None:
    """Label text parallel to a line through p with direction d, pushed away from other_side_of."""
    ux, uy = _unit2(d)
    nx, ny = -uy, ux
    if nx * (other_side_of[0] - p[0]) + ny * (other_side_of[1] - p[1]) > 0:
        nx, ny = -nx, -ny
    rot = math.degrees(math.atan2(uy, ux))
    rot = rot - 180 if rot > 90 else rot + 180 if rot < -90 else rot
    ax.text(p[0] + nx * off, p[1] + ny * off, text, ha="center", va="center", rotation=rot,
            fontsize=6.5, color=DIM_COLOR)


def _cut_marks(ax, info: ElementInfo, allow_page: float, to_page, dproj) -> None:
    """Dashed cutting allowance + end tick at every open wire end (allow_page in page mm)."""
    for e in info.built.cut_ends:
        px, py = to_page(e.point)
        du, dv = dproj(e.direction)
        n = math.hypot(du, dv)
        if n < 0.3:
            continue
        du, dv = du / n, dv / n
        ex, ey = px + du * allow_page, py + dv * allow_page
        ax.plot([px, ex], [py, ey], color="#c00", lw=0.8, ls=(0, (2, 1.5)))
        ax.plot([ex - dv * 2, ex + dv * 2], [ey + du * 2, ey - du * 2], color="#c00", lw=0.8)


# ==========================================================================
# V-shape helpers and overlays
# ==========================================================================
def _vee_arms(info: ElementInfo):
    w = info.built.wires
    return (w[1], w[2]) if len(w) == 3 else (w[0], w[1])


def _vee_angle(info: ElementInfo) -> float:
    a, b = _vee_arms(info)
    va = [a.p2[i] - a.p1[i] for i in range(3)]
    vb = [b.p2[i] - b.p1[i] for i in range(3)]
    c = sum(x * y for x, y in zip(va, vb)) / (math.hypot(*va) * math.hypot(*vb))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _overlay(ax, sh: Sheet, e: ElementInfo, plane: str, to_page, k: float) -> None:
    """Shape-specific dimensions: the angle and the arm lengths of a V."""
    if e.type not in ("vee", "v_dipole"):
        return
    a, b = _vee_arms(e)
    apex = tuple((a.p1[i] + b.p1[i]) / 2.0 for i in range(3))
    c = to_page(apex)
    ua = _unit2(_dproj([a.p2[i] - a.p1[i] for i in range(3)], plane))
    ub = _unit2(_dproj([b.p2[i] - b.p1[i] for i in range(3)], plane))
    arm_page = min(a.length, b.length) * 1000.0 * k
    r = max(4.0, min(12.0, 0.4 * arm_page))
    _angle_arc(ax, c, math.degrees(math.atan2(ua[1], ua[0])),
               math.degrees(math.atan2(ub[1], ub[0])), r, f"{_vee_angle(e):.1f}°")
    mids = [to_page(tuple((w.p1[i] + w.p2[i]) / 2.0 for i in range(3))) for w in (a, b)]
    for w, m, other in ((a, mids[0], mids[1]), (b, mids[1], mids[0])):
        d = _dproj([w.p2[i] - w.p1[i] for i in range(3)], plane)
        _along(ax, m, d, other, sh.u.fmt(w.length * 1000.0))


# ==========================================================================
# Pages
# ==========================================================================
def _page_side(pdf, sh: Sheet) -> None:
    k, u, bp, model = sh.k_over, sh.u, sh.bp, sh.model
    W, H = sh.W, sh.H
    fig, ax = _new_page(W, H)
    note = ""
    if abs(sh.k_elem - sh.k_over) > 1e-12:
        note = f"Element drawings: scale {scale_text(sh.k_elem)}"
    _header(ax, sh, "Yagi blueprint - side view (boom along x)", k,
            foot=f"{sh.control.freq_mhz:g} MHz   |   blue numbers: distance from the first element "
                 f"[{u.name}]   |   dimensions: spacing centre to centre [{u.name}]   |   "
                 f"red dashed: cutting allowance +{u.short(bp.allowance_mm)}", note=note)
    els = model.elements
    pts = [q for e in els for w in e.built.wires for q in (w.p1, w.p2)]
    xmin, xmax = min(q[0] for q in pts), max(q[0] for q in pts)
    zhi = max(0.0, max(q[2] for q in pts) * 1000.0)
    zlo = min(0.0, min(q[2] for q in pts) * 1000.0)
    ref0 = min(e.x_m for e in els)
    boom_y = H - TOP - 8 - zhi * k
    xoff = MARGIN + 15

    def X(xm: float) -> float:
        return xoff + (xm - xmin) * 1000.0 * k

    ax.plot([X(xmin) - 10, X(xmax) + 10], [boom_y, boom_y], color="#888", lw=2.2,
            solid_capstyle="butt")
    ax.text(X(xmin) - 10, boom_y + 2, "boom", fontsize=6, color="#666")
    fx, fy, fz = model.feed_point()
    label_edge = [-1e9, -1e9, -1e9]
    for e in sorted(els, key=lambda el: el.x_m):
        ztop = max(q[2] for w in e.built.wires for q in (w.p1, w.p2)) * 1000.0
        for w in e.built.wires:
            ax.plot([X(w.p1[0]), X(w.p2[0])],
                    [boom_y + w.p1[2] * 1000.0 * k, boom_y + w.p2[2] * 1000.0 * k],
                    color="k", lw=1.3, solid_capstyle="round")
        _cut_marks(ax, e, bp.allowance_mm * k,
                   lambda q: (X(q[0]), boom_y + q[2] * 1000.0 * k), lambda d: (d[0], d[2]))
        lw_ = _text_w(e.id, 7)
        level = next((i for i, edge in enumerate(label_edge) if X(e.x_m) - lw_ / 2 >= edge + 1.0),
                     len(label_edge) - 1)          # stagger crowded element names
        label_edge[level] = X(e.x_m) + lw_ / 2
        ax.text(X(e.x_m), boom_y + ztop * k + bp.allowance_mm * k + 2 + 4.0 * level, e.id,
                ha="center", fontsize=7)
        ax.text(X(e.x_m) + 1.5, boom_y + 1.5, u.fmt((e.x_m - ref0) * 1000.0), fontsize=6,
                color=DIM_COLOR)
        ax.plot([X(e.x_m)], [boom_y], marker="|", ms=6, color=DIM_COLOR)
    ax.plot([X(fx)], [boom_y + fz * 1000.0 * k], marker="o", ms=5, mfc="none", mec="#c00")
    ax.text(X(fx) + 3, boom_y + fz * 1000.0 * k, "feed", fontsize=6, color="#c00")
    ydim = boom_y + zlo * k - 8
    for a, b in zip(els[:-1], els[1:]):
        X1, X2 = X(a.x_m), X(b.x_m)
        for Xe in (X1, X2):
            ax.plot([Xe, Xe], [boom_y + zlo * k - 2, ydim - 2], color="#999", lw=0.4)
        ax.annotate("", xy=(X2, ydim), xytext=(X1, ydim),
                    arrowprops=dict(arrowstyle="<->", lw=0.6))
        ax.text((X1 + X2) / 2, ydim + 1.5, u.fmt((b.x_m - a.x_m) * 1000.0), ha="center",
                fontsize=6.5)
    pdf.savefig(fig)
    plt.close(fig)


def _page_faces(pdf, sh: Sheet) -> None:
    k, u, bp, model = sh.k_elem, sh.u, sh.bp, sh.model
    W, H = sh.W, sh.H
    allow = bp.allowance_mm
    state = {"fig": None, "ax": None, "x": MARGIN, "ytop": 0.0, "row_h": 0.0, "placed": 0}

    def start() -> None:
        fig, ax = _new_page(W, H)
        _header(ax, sh, "Yagi blueprint - element drawings", k,
                foot="blue: dimensions and angles   |   blue + : boom axis crossing   |   "
                     "red dashed: cutting allowance   |   red circle: feed")
        state.update(fig=fig, ax=ax, x=MARGIN, ytop=H - TOP, row_h=0.0, placed=0)

    def finish() -> None:
        pdf.savefig(state["fig"])
        plt.close(state["fig"])
        state["fig"] = None

    start()
    first_x = min(m.x_m for m in model.elements) * 1000.0
    jobs = [(e, pl) for e in model.elements for pl in _views(e)]
    for e, plane in jobs:
        (y0, y1, z0, z1), b0, dim_l, dim_b = _cell(e, allow, plane, k)
        label = (f"{e.id} ({e.type})  x = {u.txt(e.x_m * 1000.0 - first_x)}  "
                 f"[{_VIEW_NAME[plane]} view]")
        proj = " (projected)" if _off_plane_mm(e, plane) > 0.5 else ""
        note = (f"{u.fmt(b0[1] - b0[0])} x {u.fmt(b0[3] - b0[2])} {u.name}   "
                f"wire {u.txt(_wire_len_mm(e))}{proj}")
        sy0, sy1, sz0, sz1 = y0 * k, y1 * k, z0 * k, z1 * k
        cw = max((sy1 - sy0) + 2 * PAD + dim_l, _text_w(label, 7, "bold") + 5,
                 _text_w(note, 6) + 5)
        ch = (sz1 - sz0) + 2 * PAD + LABEL_H + NOTE_H + dim_b
        if state["x"] + cw > W - MARGIN and state["x"] > MARGIN:
            state["x"] = MARGIN
            state["ytop"] -= state["row_h"] + GAP
            state["row_h"] = 0.0
        if state["ytop"] - ch < BOTTOM and state["placed"] > 0:
            finish()
            start()
        ax = state["ax"]
        cx, cy = state["x"], state["ytop"] - ch
        ox = cx + dim_l + (cw - dim_l - (sy1 - sy0)) / 2.0 - sy0
        oy = cy + PAD + NOTE_H + dim_b - sz0

        def to_page(q, e=e, plane=plane, ox=ox, oy=oy):
            uu, vv = _proj(e, q, plane)
            return ox + uu * k, oy + vv * k

        ax.add_patch(Rectangle((cx, cy), cw, ch, fill=False, ec="#ccc", lw=0.4))
        ax.text(cx + 2, cy + ch - 1.5, label, fontsize=7, va="top", weight="bold")
        for w in e.built.wires:
            (xa, ya), (xb, yb) = to_page(w.p1), to_page(w.p2)
            ax.plot([xa, xb], [ya, yb], color="k", lw=1.0, solid_capstyle="round")
        _cut_marks(ax, e, allow * k, to_page, lambda d, plane=plane: _dproj(d, plane))
        ax.plot([ox - 3, ox + 3], [oy, oy], color="#06c", lw=0.5)
        ax.plot([ox, ox], [oy - 3, oy + 3], color="#06c", lw=0.5)
        if e.is_feed:
            fxp, fyp = to_page(model.feed_point())
            ax.plot([fxp], [fyp], marker="o", ms=5, mfc="none", mec="#c00")
        if dim_l:
            _dim_v(ax, ox + sy0 - 4, oy + b0[2] * k, oy + b0[3] * k, u.fmt(b0[3] - b0[2]))
        if dim_b:
            _dim_h(ax, ox + b0[0] * k, ox + b0[1] * k, oy + sz0 - 4, u.fmt(b0[1] - b0[0]))
        _overlay(ax, sh, e, plane, to_page, k)
        ax.text(cx + 2, cy + 1.5, note, fontsize=6, color="#333")
        state["x"] += cw + GAP
        state["row_h"] = max(state["row_h"], ch)
        state["placed"] += 1
    finish()


def cut_rows(model: Model, bp: BlueprintCfg) -> List[Dict[str, Any]]:
    """Per-element numbers in millimetres (also written to cutlist.csv)."""
    rows = []
    x0 = min(e.x_m for e in model.elements) * 1000.0
    prev = None
    for e in model.elements:
        plane = _plane_of(e)
        b = _bbox(e, 0.0, plane)
        wl = _wire_len_mm(e)
        cl = wl + bp.allowance_mm * len(e.built.cut_ends)
        x = e.x_m * 1000.0 - x0
        rows.append({
            "id": e.id, "type": e.type, "x_from_first_mm": round(x, 2),
            "gap_to_previous_mm": None if prev is None else round(x - prev, 2),
            "width_mm": round(b[1] - b[0], 2), "height_mm": round(b[3] - b[2], 2),
            "wire_length_mm": round(wl, 2), "cut_length_mm": round(cl, 2),
            "view": _VIEW_NAME[plane], "feed": "yes" if e.is_feed else "",
        })
        prev = x
    return rows


def write_cutlist(model: Model, bp: BlueprintCfg, path: str) -> None:
    rows = cut_rows(model, bp)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def _page_table(pdf, sh: Sheet) -> None:
    u, bp, model, control = sh.u, sh.bp, sh.model, sh.control
    fig, ax = _new_page(sh.W, sh.H)
    _header(ax, sh, "Yagi blueprint - cut list", None)
    rows = cut_rows(model, bp)
    n = u.name
    hdr = (f"{'id':<12}{'type':<14}{'x [' + n + ']':>11}{'gap [' + n + ']':>11}"
           f"{'w [' + n + ']':>11}{'h [' + n + ']':>11}{'wire [' + n + ']':>13}"
           f"{'cut [' + n + ']':>12}  {'view':<6}feed")
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        gap = "" if r["gap_to_previous_mm"] is None else u.fmt(r["gap_to_previous_mm"])
        lines.append(f"{r['id']:<12}{r['type']:<14}{u.fmt(r['x_from_first_mm']):>11}{gap:>11}"
                     f"{u.fmt(r['width_mm']):>11}{u.fmt(r['height_mm']):>11}"
                     f"{u.fmt(r['wire_length_mm']):>13}{u.fmt(r['cut_length_mm']):>12}"
                     f"  {r['view']:<6}{r['feed']}")
    lines += ["",
              f"cut = wire length + {u.txt(bp.allowance_mm)} allowance per open end "
              "(shortening is easy, lengthening is not).",
              "Closed shapes (loops, quads, grids) have no open ends; their wire length is the",
              f"nominal length. Model wire radius: {control.wire_radius_mm:g} mm, "
              f"segments in model: {model.n_segments}."]
    s = sh.summary
    if s:
        lines += ["", f"Simulated at {control.freq_mhz:g} MHz with nec2++:",
                  f"  {s.get('gain_label', 'gain (boresight)')}  {s['gain_dbi']:.2f} dBi",
                  f"  impedance         {s['z'].real:.1f} {s['z'].imag:+.1f}j ohm",
                  f"  SWR (Z0={control.z0_ohm:g})    {s['swr']:.2f}"]
        if s.get("fb_db") is not None:
            lines.append(f"  front/back        {s['fb_db']:.1f} dB")
        if s.get("peak_dbi") is not None:
            lines.append(f"  peak gain         {s['peak_dbi']:.2f} dBi (anywhere)")
        lines.append("  The model is an estimate; tune the real antenna with a VNA.")
    ax.text(MARGIN, sh.H - TOP, "\n".join(lines), family="monospace", fontsize=7, va="top",
            linespacing=1.5)
    pdf.savefig(fig)
    plt.close(fig)


def dimension_blocks(model: Model, bp: BlueprintCfg, u: Optional[Units] = None) -> List[List[str]]:
    """Plain-text dimensions per element, for rebuilding the antenna with a ruler or tape."""
    u = u or Units("mm")
    blocks: List[List[str]] = []
    first_x = min(e.x_m for e in model.elements) * 1000.0
    allow = bp.allowance_mm
    prev: Optional[float] = None
    for e in model.elements:
        plane = _plane_of(e)
        b0 = _bbox(e, 0.0, plane)
        x = e.x_m * 1000.0 - first_x
        w = e.built.wires
        head = f"{e.id}  ({e.type})" + ("   <- feed" if e.is_feed else "")
        pos = f"  boom position   x = {u.txt(x)}"
        if prev is not None:
            pos += f"  ({u.txt(x - prev)} after the previous element)"
        lines = [head, pos]
        if "at" in e.params:
            lines.append(f"  attached at     {e.params['at']}")
        t = e.type
        if t in ("rod", "vertical", "dipole"):
            length = w[0].length * 1000.0
            lines.append(f"  length          {u.txt(length)}   "
                         f"(cut {u.txt(length + 2 * allow)} with allowance)")
        elif t in ("vee", "v_dipole"):
            a, b = _vee_arms(e)
            tip_to_tip = math.dist(a.p2, b.p2) * 1000.0
            xs = [q[0] for q in (a.p1, a.p2, b.p1, b.p2)]
            dx = a.p2[0] - a.p1[0]
            toward = ("+x (towards the director side)" if dx > 1e-9 else
                      "-x (towards the reflector side)" if dx < -1e-9 else "none (straight)")
            lines += [f"  included angle  {_vee_angle(e):.1f} deg   "
                      f"(angle_deg as entered: {e.params.get('angle_deg')})",
                      f"  arm length      {u.txt(a.length * 1000.0)} each   "
                      f"(cut {u.txt(a.length * 1000.0 + allow)} with allowance)",
                      f"  bends towards   {toward}",
                      f"  tip to tip      {u.txt(tip_to_tip)}",
                      f"  depth along x   {u.txt((max(xs) - min(xs)) * 1000.0)}"]
            if len(w) == 3:
                lines.append(f"  feed gap        {u.txt(w[0].length * 1000.0)}")
        elif t in ("horn", "curved_horn"):
            n = (len(w) - 1) // 2
            up = w[1:1 + n]
            xs = [q[0] for ww in w for q in (ww.p1, ww.p2)]
            lines += [f"  depth along x   {u.txt((max(xs) - min(xs)) * 1000.0)}",
                      f"  mouth (tip to tip) {u.txt(math.dist(w[n].p2, w[2 * n].p2) * 1000.0)}",
                      f"  feed gap        {u.txt(w[0].length * 1000.0)}",
                      "  upper arm nodes (mirror for the lower arm); x from the throat, z from "
                      "the boom axis:",
                      f"    node  x [{u.name}]  z [{u.name}]"]
            for i, q in enumerate([up[0].p1] + [uu.p2 for uu in up]):
                lines.append(f"    {i:>4}  {u.fmt((q[0] - e.x_m) * 1000.0):>9}  "
                             f"{u.fmt(q[2] * 1000.0):>9}")
        elif t == "moxon":
            straight, tail = w[0], w[1]
            sgn = 1.0 if (tail.p2[0] - tail.p1[0]) > 0 else -1.0
            lines += [f"  straight section {u.txt(straight.length * 1000.0)} "
                      "(then bend both ends)",
                      f"  tails           2 x {u.txt(tail.length * 1000.0)} "
                      f"(cut {u.txt(tail.length * 1000.0 + allow)} each)",
                      f"  tails point     {'+x (director side)' if sgn > 0 else '-x (reflector side)'}",
                      f"  wire in total   {u.txt(_wire_len_mm(e))}"]
            for other in model.elements:
                if other is e or other.type != "moxon":
                    continue
                ow = other.built.wires
                osg = 1.0 if (ow[1].p2[0] - ow[1].p1[0]) > 0 else -1.0
                if sgn * (other.x_m - e.x_m) > 0 and osg * (e.x_m - other.x_m) > 0:
                    lines.append(f"  tail-tip gap to {other.id}: "
                                 f"{u.txt(abs(tail.p2[0] - ow[1].p2[0]) * 1000.0)}")
        elif t in ("quad", "folded_dipole"):
            lines.append(f"  size            {u.fmt(b0[1] - b0[0])} (w) x {u.fmt(b0[3] - b0[2])} "
                         f"(h) {u.name}   wire {u.txt(_wire_len_mm(e))}")
        elif t == "loop":
            lines.append(f"  size            {u.fmt(b0[1] - b0[0])} (w) x {u.fmt(b0[3] - b0[2])} "
                         f"(h) {u.name}   circumference about {u.txt(_wire_len_mm(e))}, "
                         f"{len(w)} sides")
        elif t == "polyline":
            pts = e.params.get("points_cm") or []
            lines.append(f"  size            {u.fmt(b0[1] - b0[0])} x {u.fmt(b0[3] - b0[2])} "
                         f"{u.name}   wire {u.txt(_wire_len_mm(e))}")
            if pts and len(pts[0]) == 3:
                lines.append(f"  points [{u.name}] (x, y, z), relative to the element origin:")
                lines += [f"    {u.fmt(float(p[0]) * 10):>9}  {u.fmt(float(p[1]) * 10):>9}  "
                          f"{u.fmt(float(p[2]) * 10):>9}" for p in pts]
            else:
                lines.append(f"  points [{u.name}] (y, z):")
                lines += [f"    {u.fmt(float(p[0]) * 10):>9}  {u.fmt(float(p[1]) * 10):>9}"
                          for p in pts]
            lines.append(f"  piece lengths [{u.name}]: "
                         + ", ".join(u.fmt(q.length * 1000.0) for q in w))
        else:
            lines.append(f"  size            {u.fmt(b0[1] - b0[0])} x {u.fmt(b0[3] - b0[2])} "
                         f"{u.name}   wire {u.txt(_wire_len_mm(e))} in {len(w)} pieces")
        blocks.append(lines)
        prev = x
    return blocks


def _page_dims(pdf, sh: Sheet) -> None:
    W, H = sh.W, sh.H
    blocks = dimension_blocks(sh.model, sh.bp, sh.u)
    ncol = max(1, int((W - 2 * MARGIN) // 135))
    colw = (W - 2 * MARGIN) / ncol
    lh, top = 3.4, H - TOP

    def new_page():
        fig, ax = _new_page(W, H)
        _header(ax, sh, "Yagi blueprint - dimension sheet", None,
                foot=f"all numbers in {sh.u.name} / degrees; for rebuilding the antenna with a "
                     "ruler or tape measure")
        return fig, ax

    fig, ax = new_page()
    col, y = 0, top
    for lines in blocks:
        need = len(lines) * lh + 4
        if y - need < BOTTOM:
            col += 1
            y = top
            if col >= ncol:
                pdf.savefig(fig)
                plt.close(fig)
                fig, ax = new_page()
                col = 0
        ax.text(MARGIN + col * colw, y, "\n".join(lines), family="monospace", fontsize=6.5,
                va="top", linespacing=1.3)
        y -= need
    pdf.savefig(fig)
    plt.close(fig)


# ==========================================================================
# Entry point
# ==========================================================================
def write_blueprint(model: Model, control: Control, bp: BlueprintCfg, path: str,
                    summary: Optional[Dict[str, Any]] = None
                    ) -> Tuple[str, List[str], Dict[str, Any]]:
    """Write the PDF. Returns (page name, warnings, {'overview': k, 'elements': k, 'units': name})."""
    page = "A4" if bp.page.lower() == "auto" else bp.page.upper()
    if page not in PAGES_MM:
        raise ValueError(f"unknown page '{bp.page}' (use auto, {', '.join(PAGES_MM)})")
    W, H = PAGES_MM[page]
    u = pick_units(model, bp.units)
    k_over, k_elem, warnings = choose_scales(model, W, H, bp)
    sh = Sheet(model, W, H, bp, control, u, k_over, k_elem, summary)
    reduced = abs(k_over - 1.0) > 1e-12 or abs(k_elem - 1.0) > 1e-12
    pages = ([_page_dims, _page_side, _page_faces, _page_table] if reduced
             else [_page_side, _page_faces, _page_dims, _page_table])   # numbers first when scaled
    with PdfPages(path) as pdf:
        for fn in pages:
            fn(pdf, sh)
    return page, warnings, {"overview": k_over, "elements": k_elem, "units": u.name}
