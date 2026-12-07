"""Element shapes for Yagi-style NEC models.

Coordinate system
-----------------
The boom runs along +x. Every element lies in the y/z plane at its own x
position, z is up (vertical polarisation). YAML lengths are centimetres,
everything inside this module is metres.

Every element type may additionally use these generic keys:
    y_pos_cm, z_pos_cm   shift of the element centre off the boom axis
    position_cm          [x, y, z] in one go (instead of x_pos_cm / y_pos_cm / z_pos_cm)
    at                   "<id>.<anchor>": put the element's origin exactly on a named point of
                         an earlier element (e.g. director1.top); at_offset_cm [dx, dy, dz]
    rotation_deg         rotate the element in its y/z plane (about its centre)
    radius_mm            wire radius override for this element
    is_feed              put the voltage source on this element (exactly one)
    feed_wire            index of the wire that carries the source (optional)
    x_pos_cm             absolute position along the boom, or
    x_after + gap_cm     position relative to an earlier element (reference to reference), or
    x_after + tip_gap_cm clearance between that element's frontmost point and this one's
                         rearmost point (keeps bent tails, e.g. a Moxon, from colliding)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

Point = Tuple[float, float, float]


class GeometryError(ValueError):
    """Raised when a parameter set cannot be turned into valid geometry."""


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------
@dataclass
class Wire:
    p1: Point
    p2: Point
    segs: int
    radius: float
    tag: int = 0

    @property
    def length(self) -> float:
        return math.dist(self.p1, self.p2)


@dataclass
class CutEnd:
    """An open wire end; the blueprint adds a cutting allowance beyond it."""
    point: Point
    direction: Point  # outward unit vector


@dataclass
class Built:
    wires: List[Wire]
    feed: Optional[Tuple[int, int]] = None  # (wire index, segment number)
    cut_ends: List[CutEnd] = field(default_factory=list)
    # Named points other elements can attach to with  at: <id>.<anchor>
    anchors: Dict[str, Point] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------
class Segmenter:
    """Hands out segment counts.

    In frozen mode the first count requested for a key is reused afterwards.
    That keeps the optimizer's cost surface continuous: without it the segment
    count of a wire jumps whenever its length crosses a threshold, which shows
    up as noise in gain and impedance.
    """

    def __init__(self, target_len_m: float = 0.01, min_segs: int = 3,
                 max_segs: int = 99, frozen: bool = True,
                 plan: Optional[Dict[str, int]] = None):
        self.target_len_m = target_len_m
        self.min_segs = min_segs
        self.max_segs = max_segs
        self.frozen = frozen
        self._plan: Dict[str, int] = dict(plan or {})

    @property
    def plan(self) -> Dict[str, int]:
        return dict(self._plan)

    def _calc(self, length_m: float, min_segs: Optional[int]) -> int:
        lo = self.min_segs if min_segs is None else min_segs
        n = max(lo, math.ceil(length_m / self.target_len_m))
        if n % 2 == 0:
            n += 1  # odd count -> a true centre segment exists
        top = self.max_segs if self.max_segs % 2 else self.max_segs - 1
        return min(n, top)

    def count(self, key: str, length_m: float, min_segs: Optional[int] = None) -> int:
        if self.frozen and key in self._plan:
            return self._plan[key]
        n = self._calc(length_m, min_segs)
        if self.frozen:
            self._plan[key] = n
        return n

    def fixed(self, key: str, value: int) -> int:
        if self.frozen and key in self._plan:
            return self._plan[key]
        if self.frozen:
            self._plan[key] = int(value)
        return int(value)


@dataclass
class Ctx:
    """Per-element build context handed to the generators."""
    eid: str
    x: float
    radius: float
    seg: Segmenter
    n: int = 0

    def wire(self, y1: float, z1: float, y2: float, z2: float,
             min_segs: Optional[int] = 3, segs: Optional[int] = None) -> Wire:
        """Wire inside the element's y/z plane."""
        return self.wire3(0.0, y1, z1, 0.0, y2, z2, min_segs, segs)

    def wire3(self, dx1: float, y1: float, z1: float, dx2: float, y2: float, z2: float,
              min_segs: Optional[int] = 3, segs: Optional[int] = None) -> Wire:
        """Wire with x offsets (dx) relative to the element's boom position."""
        p1 = (self.x + dx1, y1, z1)
        p2 = (self.x + dx2, y2, z2)
        if math.dist(p1, p2) < 1e-6:
            raise GeometryError(f"{self.eid}: zero-length wire")
        key = f"{self.eid}.w{self.n}"
        self.n += 1
        if segs is None:
            count = self.seg.count(key, math.dist(p1, p2), min_segs)
        else:
            count = self.seg.fixed(key, int(segs))
        return Wire(p1, p2, count, self.radius)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ElementType:
    name: str
    func: Callable[[Dict[str, Any], Ctx], Built]
    required: Tuple[str, ...]
    doc: str


REGISTRY: Dict[str, ElementType] = {}


def element(name: str, required: Tuple[str, ...] = (), aliases: Tuple[str, ...] = ()):
    def deco(fn):
        et = ElementType(name, fn, tuple(required), (fn.__doc__ or "").strip())
        for n in (name, *aliases):
            REGISTRY[n] = et
        return fn
    return deco


def _num(p: Dict[str, Any], key: str) -> float:
    try:
        return float(p[key])
    except (KeyError, TypeError, ValueError):
        raise GeometryError(f"missing or non-numeric '{key}'")


# --------------------------------------------------------------------------
# Shapes
# --------------------------------------------------------------------------
@element("rod", required=("length_cm",), aliases=("vertical", "dipole"))
def _rod(p, c):
    """Straight vertical rod/dipole. Feed (if any) sits on the centre segment."""
    half = _num(p, "length_cm") / 200.0
    w = c.wire(0.0, -half, 0.0, half)
    ends = [CutEnd((c.x, 0.0, half), (0.0, 0.0, 1.0)),
            CutEnd((c.x, 0.0, -half), (0.0, 0.0, -1.0))]
    return Built([w], (0, w.segs // 2 + 1), ends,
                 {"bottom": (c.x, 0.0, -half), "top": (c.x, 0.0, half)})


@element("quad", required=("height_cm", "width_cm"))
def _quad(p, c):
    """Rectangular loop. feed_side: left (default), right, top, bottom."""
    hh = _num(p, "height_cm") / 200.0
    hw = _num(p, "width_cm") / 200.0
    wires = [
        c.wire(-hw, hh, hw, hh),     # 0 top
        c.wire(-hw, -hh, hw, -hh),   # 1 bottom
        c.wire(hw, -hh, hw, hh),     # 2 right
        c.wire(-hw, -hh, -hw, hh),   # 3 left
    ]
    side = str(p.get("feed_side", "left")).lower()
    idx = {"top": 0, "bottom": 1, "right": 2, "left": 3}.get(side)
    if idx is None:
        raise GeometryError(f"{c.eid}: feed_side must be left/right/top/bottom")
    return Built(wires, (idx, wires[idx].segs // 2 + 1))


@element("folded_dipole", required=("length_cm", "spacing_cm"))
def _folded(p, c):
    """Folded dipole as a tall thin rectangle (length_cm x spacing_cm), fed on a long side."""
    q = dict(p)
    q["height_cm"] = p["length_cm"]
    q["width_cm"] = p["spacing_cm"]
    return _quad(q, c)


def _ramanujan(a: float, b: float) -> float:
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def _loop_axes(p: Dict[str, Any]) -> Tuple[float, float, float]:
    """Return (a, b, perimeter) in metres: a = horizontal (y), b = vertical (z) semi-axis."""
    if "diam_h_cm" in p:
        a = float(p["diam_h_cm"]) / 200.0
        b = float(p.get("diam_v_cm", p.get("length_cm", 0.0))) / 200.0
        return a, b, _ramanujan(a, b)
    if p.get("diam_cm") is not None:
        r = float(p["diam_cm"]) / 200.0
        return r, r, 2 * math.pi * r
    circ_cm = p.get("circumference_cm", p.get("length_cm"))
    if circ_cm is None:
        raise GeometryError("loop needs diam_cm, circumference_cm or diam_v_cm+diam_h_cm")
    circ = float(circ_cm) / 100.0
    asp = p.get("aspect")
    if asp is None or float(asp) <= 0:
        r = circ / (2 * math.pi)
        return r, r, circ
    asp = float(asp)
    b = circ / (2 * math.pi) / math.sqrt(asp)
    for _ in range(60):
        per = _ramanujan(asp * b, b)
        ratio = circ / per
        b *= ratio
        if abs(ratio - 1.0) < 1e-12:
            break
    return asp * b, b, circ


@element("loop", required=())
def _loop(p, c):
    """Circle/ellipse approximated by a polygon.

    Give one of: diam_cm | circumference_cm [+ aspect] | diam_v_cm + diam_h_cm.
    num_roots forces the polygon side count, segs_per_edge (default 1) sets the
    NEC segments per side. The feed sits on the +y side (vertical current).
    """
    a, b, per = _loop_axes(p)
    if "num_roots" in p and p["num_roots"] is not None:
        n = int(p["num_roots"])
    else:
        n = max(12, min(99, math.ceil(per / c.seg.target_len_m)))
    n = c.seg.fixed(f"{c.eid}.n", n)
    step = 2 * math.pi / n
    start = -step / 2.0
    verts = [(a * math.cos(start + k * step), b * math.sin(start + k * step))
             for k in range(n)]
    spe = int(p.get("segs_per_edge", 1))
    wires = []
    for k in range(n):
        (y1, z1), (y2, z2) = verts[k], verts[(k + 1) % n]
        wires.append(c.wire(y1, z1, y2, z2, min_segs=1, segs=spe))
    return Built(wires, (0, wires[0].segs // 2 + 1))


@element("rods", required=("n_rods", "length_cm", "pitch_cm"), aliases=("rod_array",))
def _rods(p, c):
    """n parallel vertical rods spaced pitch_cm apart along y (screen reflector). Not fed."""
    n = int(p["n_rods"])
    if n < 1:
        raise GeometryError(f"{c.eid}: n_rods must be >= 1")
    half = _num(p, "length_cm") / 200.0
    pitch = _num(p, "pitch_cm") / 100.0
    wires, ends = [], []
    for i in range(n):
        y = (i - (n - 1) / 2.0) * pitch
        wires.append(c.wire(y, -half, y, half))
        ends.append(CutEnd((c.x, y, half), (0.0, 0.0, 1.0)))
        ends.append(CutEnd((c.x, y, -half), (0.0, 0.0, -1.0)))
    return Built(wires, None, ends)


@element("grid_reflector", required=("height_cm", "width_cm"))
def _grid(p, c):
    """Rectangular wire grid. num_cols/num_rows or pitch_cm (default 3 cm). Not fed."""
    h = _num(p, "height_cm") / 100.0
    w = _num(p, "width_cm") / 100.0
    pitch = float(p.get("pitch_cm", 3.0)) / 100.0
    cols = p.get("num_cols") if p.get("num_cols") is not None else max(1, round(w / pitch))
    rows = p.get("num_rows") if p.get("num_rows") is not None else max(1, round(h / pitch))
    cols = c.seg.fixed(f"{c.eid}.cols", max(1, int(cols)))
    rows = c.seg.fixed(f"{c.eid}.rows", max(1, int(rows)))
    ys = [-w / 2.0 + i * w / cols for i in range(cols + 1)]
    zs = [-h / 2.0 + j * h / rows for j in range(rows + 1)]
    wires = []
    for z in zs:
        for i in range(cols):
            wires.append(c.wire(ys[i], z, ys[i + 1], z, min_segs=1))
    for y in ys:
        for j in range(rows):
            wires.append(c.wire(y, zs[j], y, zs[j + 1], min_segs=1))
    return Built(wires, None)


@element("polyline", required=("points_cm",))
def _polyline(p, c):
    """Arbitrary path through points_cm; closed: true closes it. Any shape: diamond, meander,
    a bent or wavy radiator ...

    Points are [y, z] (flat in the element's y/z plane) or [x, y, z] (x relative to the
    element, so the path may run along the boom or off it). The element's origin is (0, 0, 0)
    of this list, which is where  at: <id>.<anchor>  puts it; list the attachment point first
    ([0, 0, 0]). Anchors: p0, p1, ... and end. The source goes on wire feed_wire (default:
    the middle one).
    """
    pts = []
    try:
        for q in p["points_cm"]:
            if len(q) == 2:
                pts.append((0.0, float(q[0]) / 100.0, float(q[1]) / 100.0))
            elif len(q) == 3:
                pts.append((float(q[0]) / 100.0, float(q[1]) / 100.0, float(q[2]) / 100.0))
            else:
                raise ValueError
    except (TypeError, ValueError):
        raise GeometryError(f"{c.eid}: points_cm must be a list of [y, z] or [x, y, z] points")
    if len(pts) < 2:
        raise GeometryError(f"{c.eid}: polyline needs at least 2 points")
    closed = bool(p.get("closed", False))
    nxt = pts[1:] + ([pts[0]] if closed else [])
    wires = [c.wire3(a[0], a[1], a[2], b[0], b[1], b[2]) for a, b in zip(pts, nxt)]
    ends: List[CutEnd] = []
    if not closed:
        def abs_pt(q):
            return (c.x + q[0], q[1], q[2])
        ends = [CutEnd(abs_pt(pts[0]), _unit(abs_pt(pts[1]), abs_pt(pts[0]))),
                CutEnd(abs_pt(pts[-1]), _unit(abs_pt(pts[-2]), abs_pt(pts[-1])))]
    anchors = {f"p{i}": (c.x + q[0], q[1], q[2]) for i, q in enumerate(pts)}
    anchors["end"] = anchors[f"p{len(pts) - 1}"]
    mid = len(wires) // 2
    return Built(wires, (mid, wires[mid].segs // 2 + 1), ends, anchors)


def _direction(p: Dict[str, Any], c: Ctx) -> float:
    d = str(p.get("direction", "forward")).lower()
    if d not in ("forward", "backward"):
        raise GeometryError(f"{c.eid}: direction must be forward or backward")
    return 1.0 if d == "forward" else -1.0


def _unit(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Point:
    d = math.dist(a, b)
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d, (b[2] - a[2]) / d)


@element("vee", required=("arm_length_cm", "angle_deg"), aliases=("v_dipole",))
def _vee(p, c):
    """V-shaped dipole in the x/z plane (the arms bend along the boom).

    arm_length_cm   length of each arm
    angle_deg       10..350. Up to 180 it is the included angle between the arms (180 =
                    straight dipole). Above 180 the bend switches direction: 220 behaves
                    like 140 with the opposite direction, so one value can sweep through
                    straight and the optimizer can pick the bend direction itself.
    direction       forward (default, arms point to +x) or backward; flipped when
                    angle_deg > 180
    feed_gap_cm     feed gap at the apex (default 0.5 cm when is_feed, else the arms
                    simply meet). Use rotation_deg: 90 for horizontal arms.
    """
    L = _num(p, "arm_length_cm") / 100.0
    ang = _num(p, "angle_deg")
    if not 10.0 <= ang <= 350.0:
        raise GeometryError(f"{c.eid}: angle_deg must be between 10 and 350")
    sg = _direction(p, c)
    if ang > 180.0:          # past straight: the arms bend the other way
        ang, sg = 360.0 - ang, -sg
    gap = float(p.get("feed_gap_cm", 0.5 if p.get("is_feed") else 0.0)) / 100.0
    h = math.radians(ang / 2.0)
    ux, uz = sg * math.cos(h), math.sin(h)
    top0, bot0 = gap / 2.0, -gap / 2.0
    top1 = (L * ux, 0.0, top0 + L * uz)
    bot1 = (L * ux, 0.0, bot0 - L * uz)
    wires: List[Wire] = []
    feed = None
    if gap > 0:
        wires.append(c.wire3(0.0, 0.0, bot0, 0.0, 0.0, top0, min_segs=1, segs=1))
        feed = (0, 1)
    wires.append(c.wire3(0.0, 0.0, top0, *top1))
    wires.append(c.wire3(0.0, 0.0, bot0, *bot1))
    t = [(c.x + top1[0], 0.0, top1[2]), (c.x, 0.0, top0)]
    b = [(c.x + bot1[0], 0.0, bot1[2]), (c.x, 0.0, bot0)]
    ends = [CutEnd(t[0], _unit(t[1], t[0])), CutEnd(b[0], _unit(b[1], b[0]))]
    return Built(wires, feed, ends)


@element("moxon", required=("width_cm", "tail_cm"))
def _moxon(p, c):
    """Moxon-style element: a straight section with both ends bent 90 degrees along the boom.

    width_cm    length of the straight section (along z)
    tail_cm     length of each bent tail (along x)
    direction   backward (default: tails point to -x, towards the reflector side, the usual
                Moxon driven element) or forward (tails point to +x, a Moxon reflector)
    The source sits on the middle of the straight section. For a full Moxon use one
    element for the driven part and one with the opposite direction as reflector, and place
    the driven one with  x_after: <reflector>  +  tip_gap_cm  (gap between the facing tail tips).
    """
    h = _num(p, "width_cm") / 200.0
    t = _num(p, "tail_cm") / 100.0
    if t <= 0 or h <= 0:
        raise GeometryError(f"{c.eid}: width_cm and tail_cm must be > 0")
    sg = 1.0 if str(p.get("direction", "backward")).lower() == "forward" else -1.0
    if str(p.get("direction", "backward")).lower() not in ("forward", "backward"):
        raise GeometryError(f"{c.eid}: direction must be forward or backward")
    wires = [c.wire3(0.0, 0.0, -h, 0.0, 0.0, h),
             c.wire3(0.0, 0.0, h, sg * t, 0.0, h),
             c.wire3(0.0, 0.0, -h, sg * t, 0.0, -h)]
    ends = [CutEnd((c.x + sg * t, 0.0, h), (sg, 0.0, 0.0)),
            CutEnd((c.x + sg * t, 0.0, -h), (sg, 0.0, 0.0))]
    return Built(wires, (0, wires[0].segs // 2 + 1), ends)


@element("horn", required=("depth_cm", "flare_cm", "k"), aliases=("curved_horn",))
def _horn(p, c):
    """Horn-like element: two arms that flare out exponentially (x/z plane).

    depth_cm    extent along the boom (x)
    flare_cm    how far each arm has opened up at the mouth, measured from the throat
    k           curvature (b*L of the exponential); 0 gives straight arms (a plain V)
    feed_gap_cm feed gap at the throat (default 0.5 cm)
    sections    straight pieces per arm (default 8)
    direction   forward (default) or backward
    """
    D = _num(p, "depth_cm") / 100.0
    F = _num(p, "flare_cm") / 100.0
    k = _num(p, "k")
    if D <= 0 or F <= 0 or k < 0:
        raise GeometryError(f"{c.eid}: depth_cm and flare_cm must be > 0 and k >= 0")
    n = c.seg.fixed(f"{c.eid}.sections", max(2, int(p.get("sections", 8))))
    sg = _direction(p, c)
    gap = float(p.get("feed_gap_cm", 0.5)) / 100.0
    h = gap / 2.0

    def zf(t: float) -> float:  # t in 0..1 along the arm
        if k < 1e-6:
            return h + F * t
        return h + F * (math.exp(k * t) - 1.0) / (math.exp(k) - 1.0)

    pts = [(sg * D * i / n, zf(i / n)) for i in range(n + 1)]
    wires: List[Wire] = [c.wire3(0.0, 0.0, -h, 0.0, 0.0, h, min_segs=1, segs=1)]
    for sign in (1.0, -1.0):
        for a, b in zip(pts[:-1], pts[1:]):
            wires.append(c.wire3(a[0], 0.0, sign * a[1], b[0], 0.0, sign * b[1]))
    ends = []
    for sign in (1.0, -1.0):
        a = (c.x + pts[-2][0], 0.0, sign * pts[-2][1])
        b = (c.x + pts[-1][0], 0.0, sign * pts[-1][1])
        ends.append(CutEnd(b, _unit(a, b)))
    return Built(wires, (0, 1), ends)


# --------------------------------------------------------------------------
# Transform + model assembly
# --------------------------------------------------------------------------
def _transform(b: Built, rot_deg: float, dy: float, dz: float) -> None:
    if rot_deg == 0.0 and dy == 0.0 and dz == 0.0:
        return
    cs, sn = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))

    def pt(q: Point) -> Point:
        x, y, z = q
        return (x, y * cs - z * sn + dy, y * sn + z * cs + dz)

    def vec(q: Point) -> Point:
        x, y, z = q
        return (x, y * cs - z * sn, y * sn + z * cs)

    for w in b.wires:
        w.p1, w.p2 = pt(w.p1), pt(w.p2)
    for e in b.cut_ends:
        e.point, e.direction = pt(e.point), vec(e.direction)
    b.anchors = {k: pt(v) for k, v in b.anchors.items()}


@dataclass
class ElementInfo:
    id: str
    type: str
    x_m: float
    params: Dict[str, Any]
    first_tag: int
    last_tag: int
    built: Built
    is_feed: bool


@dataclass
class Model:
    elements: List[ElementInfo]
    feed_tag: int
    feed_seg: int

    @property
    def wires(self) -> List[Wire]:
        return [w for e in self.elements for w in e.built.wires]

    @property
    def n_segments(self) -> int:
        return sum(w.segs for w in self.wires)

    def geometry_cards(self) -> List[str]:
        return [
            f"GW {w.tag} {w.segs} "
            f"{w.p1[0]:.6f} {w.p1[1]:.6f} {w.p1[2]:.6f} "
            f"{w.p2[0]:.6f} {w.p2[1]:.6f} {w.p2[2]:.6f} {w.radius:.6f}"
            for w in self.wires
        ]

    def wire_by_tag(self, tag: int) -> Wire:
        for w in self.wires:
            if w.tag == tag:
                return w
        raise KeyError(tag)

    def feed_point(self) -> Point:
        w = self.wire_by_tag(self.feed_tag)
        f = (self.feed_seg - 0.5) / w.segs
        return tuple(a + f * (b - a) for a, b in zip(w.p1, w.p2))  # type: ignore


def _resolve_anchor(ref: str, by_id: Dict[str, "ElementInfo"], who: str) -> Point:
    eid, _, name = ref.partition(".")
    if eid not in by_id or not name:
        raise GeometryError(f"{who}: at '{ref}' must be '<earlier element id>.<anchor>'")
    anchors = by_id[eid].built.anchors
    if name not in anchors:
        raise GeometryError(f"{who}: element '{eid}' has no anchor '{name}' "
                            f"(available: {', '.join(sorted(anchors)) or 'none'})")
    return anchors[name]


def build_model(elements: List[Dict[str, Any]], seg: Segmenter,
                default_radius_mm: float = 0.5) -> Model:
    """Turn the YAML 'model' list into tagged wires with one feed.

    Placement of an element (first match wins):
      at: "<id>.<anchor>" [+ at_offset_cm]   origin on a named point of an earlier element
      position_cm: [x, y, z]                  absolute
      x_after: <id> + gap_cm                  distance between the two reference positions
      x_after: <id> + tip_gap_cm              clearance between the frontmost point of <id>
                                              and the rearmost point of this element
      x_pos_cm (+ y_pos_cm, z_pos_cm)         absolute along the boom
    An element without any of these sits at x = 0 (y_pos_cm / z_pos_cm still apply).
    """
    infos: List[ElementInfo] = []
    x_cm: Dict[str, float] = {}
    by_id: Dict[str, ElementInfo] = {}
    tag = 1
    feed_tag = feed_seg = None

    def make(el: Dict[str, Any], x_m: float, y_m: float, z_m: float) -> Built:
        et = REGISTRY.get(el["type"])
        if et is None:
            raise GeometryError(f"unknown element type '{el['type']}'")
        ctx = Ctx(el["id"], x_m, float(el.get("radius_mm", default_radius_mm)) / 1000.0, seg)
        built = et.func(el, ctx)
        built.anchors.setdefault("origin", (x_m, 0.0, 0.0))
        _transform(built, float(el.get("rotation_deg", 0.0)), y_m, z_m)
        return built

    for el in elements:
        eid, typ = el["id"], el["type"]
        y_m = float(el.get("y_pos_cm", 0.0)) / 100.0
        z_m = float(el.get("z_pos_cm", 0.0)) / 100.0
        if "at" in el:
            ax_, ay_, az_ = _resolve_anchor(str(el["at"]), by_id, eid)
            off = [float(v) / 100.0 for v in (el.get("at_offset_cm") or (0.0, 0.0, 0.0))]
            x_m, y_m, z_m = ax_ + off[0], ay_ + off[1], az_ + off[2]
        elif "position_cm" in el:
            px, py, pz = (float(v) / 100.0 for v in el["position_cm"])
            x_m, y_m, z_m = px, py, pz
        elif "x_after" in el:
            ref = el["x_after"]
            if ref not in x_cm:
                raise GeometryError(f"{eid}: x_after '{ref}' must be an earlier element")
            if "tip_gap_cm" in el:
                front = max(q[0] for w in by_id[ref].built.wires for q in (w.p1, w.p2))
                rear = min(q[0] for w in make(el, 0.0, y_m, z_m).wires for q in (w.p1, w.p2))
                x_m = (front - rear) + float(el["tip_gap_cm"]) / 100.0
            else:
                x_m = (x_cm[ref] + float(el["gap_cm"])) / 100.0
        else:
            x_m = float(el.get("x_pos_cm", 0.0)) / 100.0
        x_cm[eid] = x_m * 100.0
        built = make(el, x_m, y_m, z_m)
        first = tag
        for w in built.wires:
            w.tag = tag
            tag += 1
        is_feed = bool(el.get("is_feed", False))
        if is_feed:
            if feed_tag is not None:
                raise GeometryError("more than one element has is_feed: true")
            if "feed_wire" in el:
                wi = int(el["feed_wire"])
                if not 0 <= wi < len(built.wires):
                    raise GeometryError(f"{eid}: feed_wire {wi} out of range")
                fs = built.wires[wi].segs // 2 + 1
            elif built.feed is not None:
                wi, fs = built.feed
            else:
                raise GeometryError(f"{eid} ({typ}) cannot carry the feed")
            feed_tag, feed_seg = first + wi, fs
        info = ElementInfo(eid, typ, x_m, dict(el), first, tag - 1, built, is_feed)
        infos.append(info)
        by_id[eid] = info
    if feed_tag is None:
        raise GeometryError("no element has is_feed: true")
    return Model(infos, feed_tag, feed_seg)
