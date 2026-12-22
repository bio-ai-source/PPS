# Destructive single-cell sequencing time courses with a circadian reference rate

Mouse SCN Drop-seq at 12 circadian times (GEO GSE117295) and Drosophila clock neurons at six
times of day in light-dark cycles and constant darkness (GEO GSE157504). The mean-direction rate is evaluated against a circadian reference of approximately 15 degrees per hour. Axial rotation and sensitivity to count noise are analysed separately.

## Run order (from `reproduction/`, single-threaded BLAS)

| Step | Command | Time | Output |
| --- | --- | --- | --- |
| 1 | `python -I seq-circadian/fetch.py` | ~5 min (network) | `data/` (not bundled), verified against the archived manifest |
| 2 | `python -I seq-circadian/prepare.py` | ~4 min | `derived/scn-cells.csv.gz`, `derived/fly-cells.csv.gz` |
| 3 | `python -I seq-circadian/plane.py` | ~20 s | `derived/*-plane-*.csv.gz`, `results/planes.csv` |
| 4 | `python -I seq-circadian/rates.py` | ~1 min | `results/collections.csv`, `rates.csv`, `profiles.csv` |
| 5 | `python -I seq-circadian/designs.py` | ~3 min | `results/design-replays.csv.gz`, `design-pilot.csv` |
| 6 | `python -I seq-circadian/fly.py` | ~30 s | `results/fly-plate-dispersion.csv`, `fly-single-plate.csv` |
| 7 | `python -I seq-circadian/summarize.py` | ~10 s | `results/design-calibration.csv`, `design-named.csv`, `key-numbers.md` |
| 8 | `python -I seq-circadian/make_tables.py` | <1 s | `results/si-tables.tex` |
| 9 | `python -I seq-circadian/figures.py` | ~20 s | `figures/fig-seq-circadian.pdf/.png` |
| 10 | `python -I seq-circadian/compare_weighted_designs.py` | ~1 s | `results/planning-mean-information.csv`, `weighted-window-comparison.csv`, `weighted-window-paired-replays.csv` |
| check | `python -I seq-circadian/check_circadian.py` | ~1 min | asserts; offline (derived/ and results/ only) |

Steps 3-9 and the check need only `derived/` (a few MB), so the bundle runs without the raw
downloads. Seeds: `common.ROOT_SEED`; cells are split into pilot (20%) and destructive part
(80%) by a SHA-256 hash of sample and barcode.

`figures.py` draws every panel in its own function (`panel_plane`, `panel_angles`,
`panel_profiles`, `panel_schedules`, `panel_calibration`, `panel_offsets`) for recomposition.

The matched weighted-window comparison recomputes collection information from 3,038 pilot
neurons in the dynamic plane, ranks all 781 schedules using five prespecified objectives,
and recovers the paired replay indicators for the selected schedules from held-out cells.
The nominal reference midpoint is 15.1 degrees/h for ranking; the pilot fit is used to set
the tolerances. All four rivals and the five reference check points match `designs.py`.
Run step 10 before rebuilding main Fig. 6 to regenerate its planning-information table.
