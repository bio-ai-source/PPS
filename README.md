# ppsdesign

**Design alias-free sampling schedules and cell budgets for cyclic single-cell time courses before sequencing begins.**

`ppsdesign` is a lightweight Python toolkit and command-line utility implementing **phase-profiled separation (PPS)** from *Phase-profiled separation resolves temporal aliasing and optimizes sampling design for cyclic single-cell time courses*. Because destructive assays such as scRNA-seq, snRNA-seq and fixed-cell imaging measure each cell only once, poorly chosen collection times can make distinct progression rates statistically indistinguishable at any cell count. `ppsdesign` diagnoses hidden aliases, establishes finite-sample cell-count lower bounds, and jointly optimizes harvest times and per-visit cell allocations across both **undirected covariance axes ($180^\circ$, e.g. cell cycle)** and **directed population means ($360^\circ$, e.g. circadian clocks)**.

---

## Which readout and workflow do I need?

| Biological system & readout | Periodicity | Flag / argument | Typical workflow |
| --- | --- | --- | --- |
| Cell-cycle reporters (FUCCI) or S–G2/M gene PCA cloud | $180^\circ$ (undirected axis) | `--readout axial` *(default)* | `pilot` → `check` / `cells` / `design` |
| Circadian clock-gene mean direction (SCN, liver, *Drosophila*) | $360^\circ$ (directed mean) | `--readout directed` | `pilot --readout directed` → `check` / `cells` / `design` |
| Composite finite-budget endpoints (retention + named rivals + localization) | $180^\circ$ or $360^\circ$ | Python API (`period=180` or `360`) | `pilot_arc_draws` → `forecast_joint_success` |
| Certifying a custom allocation against a specific rival | $180^\circ$ or $360^\circ$ | `certify` CLI or `allocation_certificate` | Minimax disk-duality bound |

---

## Installation

`ppsdesign` requires **Python 3.10+** and depends only on **NumPy ($\ge 1.24$)** and **SciPy ($\ge 1.10$)**. Installation takes under a minute on any standard laptop or desktop CPU.

```sh
git clone https://github.com/bio-ai-source/PPS.git
cd PPS
python -m pip install .
ppsdesign --version
```

Verify the installation with the two built-in demos (both run offline in a few seconds):

```sh
python examples/quickstart.py             # 180° axial cell-cycle workflow
python examples/circadian_quickstart.py   # 360° directed circadian workflow
```

---

## Quickstart: using `ppsdesign` from the command line

`ppsdesign` exposes five subcommands (`pilot`, `check`, `cells`, `design`, `certify`). Pass `--deg` to enter and report rates in degrees per time unit (radians are used by default), and `--json` for machine-readable output.

### 1. Audit a planned schedule for aliases and cell budgets (`check`)

Check whether a 3-harvest cell-cycle schedule at 0, 3 and 6 h aliases any rates in $[-90, 90]^\circ\,\mathrm{h}^{-1}$:

```sh
ppsdesign check --times 0,3,6 --anisotropy 0.6 --cells 100 \
    --domain=-90,90 --band 30,180 --deg
```

This immediately flags exact axial aliases at **60, 120 and 180°/h** (`smallest_kl_in_band: 0`, infinite required cells). Checking a 24-h circadian grid with `--readout directed`:

```sh
ppsdesign check --readout directed --times 0,24,48 --weights 1.0 \
    --cells 100 --domain=-7.5,37.5 --band 10,45 --deg
```

flags exact directed aliases at **15, 30 and 45°/h** (confounding a 24-h rhythm with constant expression and a 12-h rhythm).

### 2. Compute required cells per visit (`cells`)

Size a non-aliased schedule (middle harvest moved 25 min earlier, to 2 h 35 min) for 80% exclusion of a $60^\circ\,\mathrm{h}^{-1}$ rival at $\alpha = 0.05$:

```sh
ppsdesign cells --times 0,2.5833333333333335,6 --anisotropy 0.6 \
    --rival 60 --power 0.8 --alpha 0.05 --deg --json
```

Output gives three complementary budgets:
* **Closest-pair planning approximation (`most_powerful_test`)**: **69 cells total** (23 per visit)
* **Matched-spectrum reflection lower bound (`lower_bound_reflection`)**: **54 cells total** (18 per visit)
* **Total-variation lower bound (`lower_bound_any_valid_set`)**: **36 cells total** (12 per visit)

### 3. Estimate a precision profile from your own pilot cells (`pilot`)

Export one row per independent pilot cell as `time,x,y` (two consistent coordinates in a shared plane):

```sh
# Undirected covariance-axis anisotropy (writes time, anisotropy, n_pilot)
ppsdesign pilot --input examples/pilot-cells.csv --output pilot-profile.csv

# Directed mean precision (writes time, weight, n_pilot; optional --origin x,y)
ppsdesign pilot --readout directed --input your-circadian-cells.csv --output circadian-weights.csv
```

### 4. Optimize collection times and cell allocations (`design`)

**Cell-cycle (axial) optimization** from a pilot anisotropy table over a 6-h window (`--objective` supports `large-error`, `mse`, and `maximin`; pass `--allocation optimize` to allocate unequal cell counts):

```sh
ppsdesign design --start 0 --stop 6 --step 0.25 --visits 3 --total-cells 300 \
    --anisotropy-table examples/rpe1-pilot-anisotropy.csv --domain=-90,90 --deg \
    --large-error 30 --objective large-error --top 3
```

**Circadian (directed) optimization** across all 220 three-harvest triples on CT14–58 (using `--fixed none` to allow free endpoints and `--weights-table` for per-cell directional precision):

```sh
ppsdesign design --readout directed --start 14 --stop 58 --step 4 --visits 3 \
    --fixed none --total-cells 600 --weights-table examples/scn-pilot-weights.csv \
    --domain=-7.5,37.5 --band 2,22.6 --deg --objective maximin --top 3
```

This recovers the continuous-band mouse SCN optimum **CT 14, 42, 54** (200 neurons per visit, minimum band KL = 15.09 nats).

### 5. Certify a proposed cell allocation (`certify`)

Verify how close an integer cell allocation is to the minimax global optimum for a specified rival gap (works for both `--readout axial` and `--readout directed`):

```sh
ppsdesign certify --times 0.5,1.3333333333333333,1.5 \
    --weights 32.26046489047341,24.86782364763247,27.60606113635546 \
    --counts 34,0,38 --rival 60 --deg
```

---

## Python API overview

All CLI capabilities—plus finite-budget joint-success forecasting with curvature allowances and continuous whole-set localization—are available directly in Python:

```python
import numpy as np
import ppsdesign as pps

# 1. Axial (180°) separation and sample-size bounds
times = [0.0, 31 / 12, 6.0]
rho = [0.6, 0.6, 0.6]
q = pps.angular_information([100, 100, 100], rho)
h = np.deg2rad(60.0)
psi = float(pps.separation(h, times, q))
kl_nats = float(pps.closest_kl(h, times, q))
total_np, counts_np = pps.cells_needed(times, rho, h, power=0.8, alpha=0.05, method="np")
total_refl, _ = pps.cells_needed(times, rho, h, power=0.8, alpha=0.05, method="reflection")

# 2. Directed (360°) circadian schedule audit
w_dir = pps.directed_information([200, 200, 200], [0.5, 0.4, 0.6])
aliases_deg = np.rad2deg(pps.exact_aliases([0, 24, 48], w_dir, np.deg2rad(45.0), readout="directed"))

# 3. Finite-budget joint-success forecasting (retention + rivals + whole-set confinement)
# See docs/planning.md for pilot_arc_draws(...) and forecast_joint_success(...)
```

### Command & module reference

| Component | Purpose | Documentation |
| --- | --- | --- |
| `ppsdesign pilot` / `pilot_profile`, `directed_pilot_profile` | Estimate anisotropy or directional weights from pilot cells | [Planning guide](docs/planning.md#estimate-a-pilot-profile) |
| `ppsdesign check` / `separation`, `exact_aliases`, `ziv_zakai` | Audit aliases, worst-band KL, Fisher precision and Bayes risk | [Planning guide](docs/planning.md#audit-a-candidate-schedule) |
| `ppsdesign cells` / `cells_needed`, `psi_needed` | Compute normal, reflection and total-variation cell budgets | [Planning guide](docs/planning.md#size-an-experiment) |
| `ppsdesign design` / `search`, `evaluate`, `lattice_schedules` | Optimize collection times, unequal allocations and robust plans | [Planning guide](docs/planning.md#optimize-visit-times-cell-allocations-and-certificates) |
| `ppsdesign certify` / `allocation_certificate` | Compute minimax dual upper bounds on cell allocations | [Planning guide](docs/planning.md#optimize-visit-times-cell-allocations-and-certificates) |
| `pilot_arc_draws`, `forecast_joint_success`, `geometry_scores` | Forecast composite retention, exclusion and localization endpoints | [Planning guide](docs/planning.md#python-api-and-finite-budget-forecasting) |

---

## Reproducing the manuscript

The [publication figure guide](reproduction/publication/README.md) maps all eleven main and three supplementary figures to the archived inputs. The main figure driver renders every panel from data and includes the stand-alone period comparison distributed in Additional file 2. The companion CSV files for the expression, sampling and cross-cohort displays are in [publication/data](reproduction/publication/data/) and [publication/period/results](reproduction/publication/period/results/).

* **Source Data**: [`reproduction/Source-Data.xlsx`](reproduction/Source-Data.xlsx) contains 147 worksheets (including the index) covering Figs. 1–10, Table 1, Supplementary Figs. 1–3 and Supplementary Notes 1–12 (Supplementary Note 13 documents `ppsdesign` commands; standalone inputs, outputs and scripts for Fig. 11 reside in `reproduction/publication/period/` and are distributed as Additional file 2).
* **Datasets & preprocessing**: [docs/data.md](docs/data.md) lists all public accessions (Zenodo, Cell Cycle Browser and NCBI GEO), SHA-256 digests and optional raw-data regeneration scripts.
* **Figure & Note map**: [reproduction/README.md](reproduction/README.md) indexes every script by Figure and Supplementary Note.

To run the unit tests, full offline verification suite, figure rebuild and cell-by-cell workbook check (Python 3.13 recommended for the pinned analysis environment):

```sh
python -m pip install -r reproduction/requirements.txt
python -m pip install -e ".[test]"
python -m pytest -q
python tools/reproduce.py verify
python tools/reproduce.py figures --out reproduced/figures --svg
python tools/reproduce.py workbook --out reproduced
```

---

## Citation and licence

If you use `ppsdesign` in your research, please cite:

> Huang H, Zhang D, Peng X, Zhang M, Kang D, Zhou Y, Liang Y. Phase-profiled separation resolves temporal aliasing and optimizes sampling design for cyclic single-cell time courses (2026). Software repository: https://github.com/bio-ai-source/PPS.

`ppsdesign` is released under the MIT licence; reused public datasets retain their original licence terms. [Licence](LICENSE) · [Planning guide](docs/planning.md) · [Data guide](docs/data.md) · [Package overview](docs/availability.md)
