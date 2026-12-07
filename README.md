# yagiopt

Design a wire Yagi (or another directional wire antenna) from a short YAML file: let an optimizer tune the
dimensions with a NEC simulator, then print a **blueprint** with every length, spacing and angle and build it.

* **Optimizer**: differential evolution on top of [nec2++](https://github.com/tmolteno/necpp), either through
  PyNEC or the `nec2++` command line.
* **Static outputs**: a blueprint PDF, a frequency-response plot with Smith chart, a radiation-pattern plot in
  the ARRL / `plot-antenna` style, a NEC deck and CSV files. Nothing interactive.
* **Blueprints for any size**: from a 1090 MHz Yagi at true size (1:1) to a 20 m band Yagi at 1:100. Drawings are
  never split over several sheets; each page states its scale in a large badge.

| side view (1:1) | element drawings (1:1) | 20 m band Yagi (reduced) |
|---|---|---|
| ![side view](docs/blueprint_side_1to1.png) | ![elements](docs/blueprint_elements_1to1.png) | ![20 m](docs/blueprint_20m_reduced.png) |

**Contents:** [Install](#1-install) · [Walkthrough](#2-walkthrough-from-idea-to-a-built-antenna) ·
[Recipes](#3-recipes) · [Reference](#4-reference) · [Troubleshooting](#5-troubleshooting) ·
[Development](#6-development)

---

## 1. Install

You need Python 3.9 or newer (developed with 3.12/3.13) and one of two simulators.

    pip install -r requirements.txt        # numpy, scipy, pyyaml, matplotlib

**Simulator** (either is enough; with both installed PyNEC is used):

* **PyNEC**: `pip install PyNEC`. Fastest, no temporary files.
* **nec2++ command line**: build it from [necpp](https://github.com/tmolteno/necpp) and make sure `nec2++` is on
  your `PATH`, or point to it with `--nec /path/to/nec2++` (or the environment variable `YAGIOPT_NEC`).

There is nothing to install for yagiopt itself: run it from the repository folder as `python -m yagiopt ...`.

Check that everything works:

    python -m yagiopt check examples/yagi4_rods.yaml

If you installed both simulators, also run `--compare` once. It simulates the same design on both and prints the
results side by side; they should agree to within a hair:

    python -m yagiopt check examples/yagi4_rods.yaml --compare

---

## 2. Walkthrough: from idea to a built antenna

### Step 1: describe the antenna in a YAML file

Copy an example from `examples/` and edit it. Here is the 1090 MHz example (`examples/yagi4_rods.yaml`):

```yaml
control:
  freq_mhz: 1090.0            # the frequency you design for
  z0_ohm: 50.0                # feed line impedance the SWR is measured against
  wire_radius_mm: 0.5         # RADIUS of your wire (1 mm wire = 0.5)
  conductivity: 58000000.0    # copper
  sweep: {start_mhz: 1000, stop_mhz: 1200, step_mhz: 1}   # only used for the plots

objective:                    # what "good" means, see step 4
  gain_weight: 2.0
  swr_goal: 1.0
  swr_weight: 2.0
  front_back_weight: 0.005
  front_back_goal_db: 16

blueprint:
  allowance_mm: 5             # extra wire drawn at open ends, "cut long, trim down"

model:                        # the antenna, front to back along the boom (all lengths in cm)
  - {id: reflector,  type: rod,           length_cm: 13.8, x_pos_cm: 0.0}
  - {id: driven,     type: folded_dipole, length_cm: 12.6, spacing_cm: 1.5,
     x_after: reflector, gap_cm: 5.5, is_feed: true}
  - {id: director1,  type: rod,           length_cm: 12.0, x_after: driven,    gap_cm: 3.0}
  - {id: director2,  type: rod,           length_cm: 11.6, x_after: director1, gap_cm: 8.0}

optimize:                     # what the optimizer may change, with its limits
  - {name: reflector.length_cm,  lo: 12.5, hi: 15.0}
  - {name: driven.length_cm,     lo: 11.0, hi: 14.0}
  - {name: driven.spacing_cm,    lo: 0.8,  hi: 3.0}
  - {name: driven.gap_cm,        lo: 3.5,  hi: 8.0}
  - {name: director1.length_cm,  lo: 10.5, hi: 13.5}
  - {name: director1.gap_cm,     lo: 2.0,  hi: 6.0}
  - {name: director2.length_cm,  lo: 10.0, hi: 13.0}
  - {name: director2.gap_cm,     lo: 4.0,  hi: 12.0}
```

Things worth knowing:

* **Geometry**: the boom runs along +x (the antenna points towards +x), elements stand in the y/z plane, z is up,
  so vertical rods give vertical polarisation. Turn an element with `rotation_deg: 90` for horizontal polarisation.
* **Exactly one element is fed** (`is_feed: true`).
* **Positions**: `x_after: <id>` with `gap_cm` is the distance to the previous element. Prefer this over absolute
  `x_pos_cm` when optimizing: the elements cannot swap places.
* **`wire_radius_mm` is a radius.** Use half the diameter of the wire or rod you will actually use.
* **Starting values**: you do not need good ones. As a rule of thumb the wavelength is `λ [m] = 299.8 / f [MHz]`
  (275 mm at 1090 MHz); a driven element is about 0.47 λ, the reflector about 5 % longer, directors about 5 %
  shorter, spacings 0.1 to 0.25 λ. The optimizer refines this.

### Step 2: check the model

    python -m yagiopt check my_antenna.yaml

You get the geometry as the simulator will see it, and one simulation of your starting values:

    design frequency 1090 MHz (wavelength 275.0 mm)
    id          type              x [mm]   w [mm]   h [mm]  wires   segs
    reflector   rod                  0.0      0.0    138.0      1     15
    driven      folded_dipole       55.0     15.0    126.0      4     32   <- feed
    director1   rod                 85.0      0.0    120.0      1     13
    director2   rod                165.0      0.0    116.0      1     13
    total: 7 wires, 73 segments
    simulation backend: pynec
    result with the default values:
      gain <dBi>  Z <R>+j<X>  SWR <ratio>  F/B <dB>  cost <value>

Look at the table first: are the sizes and positions what you meant? Mistakes in the YAML (a missing field, an
unknown shape, two fed elements) are reported here with a message that names the element.

### Step 3: decide what the optimizer may change

The `optimize:` list holds one line per value, `{name: <element id>.<field>, lo: ..., hi: ...}`.

* Start with **lengths and spacings only**. Every extra value makes the search slower.
* Choose limits of roughly ±10 to 15 % around your starting value. Too wide wastes time and can wander into
  strange designs; too narrow may hide the best one.
* Your YAML values are part of the first population, so the optimizer never ends up worse than where you started.
* You can optimize any number in the model, including list entries such as `tip.points_cm.1.2` (point 1, third
  coordinate of a polyline) or angles such as `vee1.angle_deg`.

### Step 4: run the optimizer

    python -m yagiopt optimize my_antenna.yaml -o out --workers -1

`--workers -1` uses all CPU cores. Each generation prints one line with the best design so far:

    gen   7  gain 9.31 dBi  Z 49.8-1.2j  SWR 1.03  F/B 14.1 dB  cost -18.65  [42s]

**What the optimizer is minimizing** (at `control.freq_mhz` only; the sweep is just for the plots):

    cost = - gain_weight * gain_dBi
           + swr_weight  * max(0, SWR - swr_goal)
           + front_back_weight * max(0, front_back_goal_db - F/B_dB)

With the default weights 1 dB of gain is worth 2 cost points, and every 0.1 of SWR above the goal costs 0.2, so
SWR 1.5 costs as much as 0.5 dB of gain. The front/back term is nearly switched off: a 16 dB shortfall costs only
0.08. Tune this to your taste:

| you want | change |
|---|---|
| a better match, even at some cost in gain | raise `swr_weight` (try 10 or 30) |
| a quieter back side | raise `front_back_weight` (try 0.5) |
| the maximum gain towards another direction | `objective: {theta_deg: ..., phi_deg: ...}` (default 90 / 0 = straight ahead) |

Useful options: `--maxiter` (default 40 generations), `--popsize` (default 15; the population is this number times
the number of values), `--seed`, `--backend`. A run cannot be resumed, but `out/progress.csv` keeps the best
values of every generation, so an interrupted run is not lost completely.

When it finishes, yagiopt writes the best design to `out/best.yaml` and produces the report (step 5) automatically.

### Step 5: read the results

| file in `out/` | what to look at |
|---|---|
| `best.yaml` | your model with the optimized values; this is the file to build from and to re-run |
| `frequency_response.png` | SWR and S11 (return loss) over the sweep, R and X, gain and front/back. The Smith chart on the right shows the impedance locus; it should pass close to the centre at the design frequency. |
| `pattern.png` | azimuth (left) and elevation (right) pattern in the `plot-antenna` / ARRL style: 0° is the boresight at the right, the outer ring is the peak gain, rings are −3, −6, −10, −20, −30 dB. |
| `blueprint.pdf` | see step 6 |
| `sweep.csv`, `cutlist.csv`, `progress.csv`, `model.nec` | the numbers behind the plots, the cut list, the optimizer history, and the NEC deck (a plain NEC-2 file for viewers such as xnec2c) |

The console summary at the end gives the gain, impedance and SWR at the design frequency, the −3 dB beamwidths,
and the bandwidth for SWR ≤ 1.1, 1.5 and 2.

Re-create the report for any YAML file, for example after editing `best.yaml` by hand:

    python -m yagiopt report out/best.yaml -o out

### Step 6: build it from the blueprint

`blueprint.pdf` is designed to be used at the workbench or on a screen:

* **Scale badge**: every drawing page shows its scale in a large badge. **Green "SCALE 1:1"** means true size:
  print at 100 % ("actual size", not "fit to page") and check the printed scale bar. **Orange** means the
  drawing is reduced: do not measure the paper, use the numbers.
* **Side view**: the boom with every element, the distance of each element from the first, and the spacings.
* **Element drawings**: each element with dimension lines and, for V shapes, the included angle and arm lengths.
  Non-flat elements get two views. Red dashed lines are the **cutting allowance**: cut the wire that much too
  long and trim it down.
* **Dimension sheet**: all lengths, angles and spacings as text (and the curve coordinates for horn shapes).
  If you have no printer, rebuild from these numbers with a ruler or tape measure.
* **Cut list**: wire length and cut length per element. The same numbers are in `cutlist.csv`.

Large antennas get a reduced scale automatically and the numbers switch from mm to cm (above 1 m). When the
overview is reduced, the dimension sheet is the first page.

### Step 7: measure and trim

A simulation is never exact. Expect the real antenna to be a little off. The model contains only the wires; it
does not know about the boom material, connectors, terminal blocks, clamps, solder joints, the feed cable
(common-mode currents) or what is around the antenna. Use a VNA (or an antenna analyzer) at the feed:

1. Find the frequency where the SWR is lowest (or the reactance is zero).
2. If it is too low, **shorten** the driven element a little; if too high, you cut too much. As a rule of thumb the
   relative length change is about equal to the relative frequency error: 1 % off means about 1 % of the length.
3. Trim in small steps and measure again. Shortening is easy, lengthening is not. That is why the blueprint
   draws a cutting allowance.

---

## 3. Recipes

**Another band (e.g. 20 m).** Copy `examples/yagi_20m.yaml` and change the numbers. For long elements set a bigger
`target_seg_len_cm` (about 1/20 of a wavelength is plenty), the real tube radius, the conductivity of the material,
a sweep around the design frequency and a bigger `blueprint.allowance_mm`. The blueprint chooses its own scale.

**Force the page, scale or units.**

```yaml
blueprint:
  page: A3          # A4 (default), A3 or LETTER
  scale: "1:5"      # default: the largest standard scale that fits
  units: cm         # default: mm for small antennas, cm above 1 m
```

**V-shaped elements** (arms bend along the boom; `angle_deg` above 180 bends the other way):

```yaml
- {id: director1, type: vee, arm_length_cm: 6.2, angle_deg: 140, x_after: driven, gap_cm: 4.0}
```

**Moxon-style elements.** The reflector's tails point forward, the driven element's tails point back, and
`tip_gap_cm` keeps the gap between the facing tail tips exact whatever the tail lengths are
(see `examples/moxon_yagi.yaml`):

```yaml
- {id: reflector, type: moxon, direction: forward,  width_cm: 11.0, tail_cm: 2.5, x_pos_cm: 0}
- {id: driven,    type: moxon, direction: backward, width_cm: 10.4, tail_cm: 2.3,
   x_after: reflector, tip_gap_cm: 0.5, is_feed: true}
```

**A horn-like element** (two exponentially flaring arms):

```yaml
- {id: horn1, type: horn, depth_cm: 5.0, flare_cm: 4.0, k: 2.0, x_after: driven, gap_cm: 5.0}
```

**Any shape with a polyline.** Give the points as `[y, z]` or `[x, y, z]` (cm). `at:` attaches an element
exactly to a named point of an earlier one, so the wires are connected:

```yaml
- {id: driven, type: rod, length_cm: 12, x_pos_cm: 0, is_feed: true}
- {id: tip, type: polyline, at: driven.top, points_cm: [[0, 0, 0], [1.0, 0, 1.5], [2.0, 0, 1.5]]}
```

More shapes are in `examples/shapes_demo.yaml` and `examples/shapes_3d.yaml`. Preview a design without any
simulator: `python -m yagiopt blueprint file.yaml`.

---

## 4. Reference

### Commands

| command | what it does |
|---|---|
| `python -m yagiopt check file.yaml` | validate, list the geometry, simulate the starting values. `--compare` compares the two simulators, `--deck out.nec` writes the NEC deck. |
| `python -m yagiopt optimize file.yaml -o out` | optimize, then write `best.yaml` and the full report. Options: `--maxiter`, `--popsize`, `--workers`, `--seed`, `--tol`, `--no-seed`, `--page`. |
| `python -m yagiopt report file.yaml -o out` | simulate and write plots, sweep and blueprint for the model as written |
| `python -m yagiopt blueprint file.yaml -o out` | blueprint and cut list only, no simulator needed |

All commands accept `--backend auto|pynec|cli` (default `auto`: PyNEC if it imports, else the command line) and
`--nec /path/to/nec2++`. `YAGIOPT_BACKEND` and `YAGIOPT_NEC` set these from the environment.

### Shapes

| type | key parameters |
|---|---|
| `rod` (aliases `vertical`, `dipole`) | `length_cm` |
| `folded_dipole` | `length_cm`, `spacing_cm` |
| `quad` | `height_cm`, `width_cm`, `feed_side` (left/right/top/bottom) |
| `loop` | `diam_cm` or `circumference_cm` [+`aspect`] or `diam_v_cm`+`diam_h_cm`; `num_roots`, `segs_per_edge` |
| `rods` | `n_rods`, `length_cm`, `pitch_cm` (parallel-rod screen reflector) |
| `grid_reflector` | `height_cm`, `width_cm`, `pitch_cm` or `num_cols`/`num_rows` |
| `polyline` | `points_cm: [[y, z], ...]` or `[[x, y, z], ...]`, `closed`; anchors `p0`, `p1`, ... `end` |
| `vee` (alias `v_dipole`) | `arm_length_cm`, `angle_deg` (10..350; up to 180 the included angle, above 180 the bend direction flips), `direction` forward/backward, `feed_gap_cm` |
| `moxon` | `width_cm` (straight section), `tail_cm` (both ends bent 90° along the boom), `direction` backward (default, driven) / forward (reflector) |
| `horn` (alias `curved_horn`) | `depth_cm`, `flare_cm`, `k` (curvature, 0 = straight V), `sections`, `direction`, `feed_gap_cm` |

`vee`, `horn` and `moxon` lie in the x/z plane (they bend along the boom). Rods have the anchors `top` and
`bottom`. New shapes are a small function with `@element(...)` in `yagiopt/elements.py`.

### Placement and common element keys

* `x_pos_cm` (+ `y_pos_cm`, `z_pos_cm`): absolute position; `position_cm: [x, y, z]` sets all three.
* `x_after: <id>` + `gap_cm`: distance between the two elements' reference positions. Do not confuse it with
  `feed_gap_cm`, the gap at the feed point of V and horn shapes.
* `x_after: <id>` + `tip_gap_cm`: clearance between the frontmost point of that element and the rearmost point of
  this one.
* `at: <id>.<anchor>` (+ `at_offset_cm: [dx, dy, dz]`): origin exactly on a named point of an earlier element.
* Only the first element may omit its position (it sits at x = 0).
* Also accepted by every shape: `rotation_deg` (about the boom), `radius_mm` (wire radius of this element),
  `is_feed`, `feed_wire` (index of the wire that carries the source).

### Defaults

Without a `control:` / `objective:` block the tool uses: `freq_mhz 1090`, `z0_ohm 50`, `wire_radius_mm 0.5`,
`conductivity 5.8e7`, sweep 1000 to 1200 MHz in 1 MHz steps; `gain_weight 2`, `swr_goal 1.0`, `swr_weight 2`,
`front_back_goal_db 16`, `front_back_weight 0.005`; blueprint page A4, scale and units automatic,
`allowance_mm 5`. `control.target_seg_len_cm` (default 1) sets the wire segment length; segment counts are
frozen after the first build and stored in `best.yaml` (`control.segment_plan`), so the cost surface has no jumps.

### What the model is, and is not

Free space, thin wires, one frequency per optimization, directional antennas. There is no ground, no boom, no
connectors and no cable. `sweep.csv` has an `s11_db` column (return loss, 0 dB = total reflection, floored at −80 dB).

---

## 5. Troubleshooting

| symptom | what to do |
|---|---|
| `NEC executable not found` | install PyNEC (`pip install PyNEC`), or pass `--nec /path/to/nec2++` / set `YAGIOPT_NEC` |
| `model error: ... exactly one element must have is_feed: true` | fed element missing or duplicated; the message names the problem |
| `unknown type '...'` | the message lists the known shapes; see the table above |
| `check --compare` says MISMATCH | the two simulators disagree, so do not trust either yet. Note the line that names the largest pattern difference and the angle; rerun with `--backend cli` and with `--backend pynec` and compare |
| a run dies without a message when using PyNEC | a crash inside the C++ library cannot be caught; use `--backend cli`, where a bad geometry only costs one subprocess |
| `FAILED (geometry: ...)` or a cost of 1000 in `progress.csv` | a combination of values produced an invalid shape (zero-length wire, bad angle); narrow the `lo`/`hi` limits |
| SWR 1.00 but the design looks odd | the optimizer exploits the model. Check segment length against wire radius and look at the element drawings; do not build designs with gaps or spacings smaller than a few wire diameters |
| frequency-response plot empty or wrong | open `out/sweep_raw.out` (CLI backend) and check that every frequency has an impedance block; the tool already falls back to one run per frequency and prints a warning |
| the blueprint is reduced although I expected 1:1 | an element (including its allowance and dimension lines) is taller or wider than the A4 page. Use `blueprint: {page: A3}` or accept the reduced scale; the numbers stay real |
| the optimizer is slow | fewer values to optimize, a larger `target_seg_len_cm`, `--workers -1`, and PyNEC instead of the command line |

---

## 6. Development

    python -m unittest discover -s tests

The tests use fake simulators (`tests/fake_nec2pp.py` and `tests/fakepynec/PyNEC.py`) that invent their physics.
They check the plumbing (deck writing, running, parsing, optimizing, plots, blueprint), **not** antenna results.
Always check a design with the real simulator (`check`) first.

| module | role |
|---|---|
| `elements.py` | shapes, segmentation, placement and anchors |
| `config.py` | YAML loading, validation, defaults |
| `necio.py`, `pynec_backend.py` | NEC deck, nec2++ command line, PyNEC, output parsing |
| `objective.py` | cost function |
| `report.py` | simulation, frequency-response and pattern plots, `run_report` |
| `blueprint.py` | blueprint PDF, scales, units, dimension sheet, cut list |
| `cli.py` | command line |

<details>
<summary>Changes compared to the original scripts</summary>

* The cost uses the SWR from the full complex impedance (old: `|50 - |Z||` plus the current phase).
* Each evaluation asks the simulator only for the boresight and back direction; the old deck computed a full
  37 x 73 pattern plus a near-field grid every time.
* Segment counts are frozen after the first build.
* Gradient polishing after the differential evolution is off: it wastes runs on a noisy simulator cost function.
* Tags are assigned centrally; the default grid pitch is 3 cm, not 1 cm.
* Loops start at the +y side, so the feed sits at the vertical side of the polygon.
* Worker processes no longer write to one shared CSV; progress is logged once per generation.
* PyNEC returns the radiation pattern as a flat array with theta running fastest; `check --compare` compares every
  point of the 37 x 73 pattern grid, so a layout mix-up shows up immediately.

</details>
