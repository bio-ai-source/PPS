# Reproduce RPE1 analyses from fluorescent labels

Run the following commands from the parent article directory with the packages in `requirements.txt`.

```sh
OPENBLAS_NUM_THREADS=1 python rpe1-reproduction/replay.py --output check/rpe1-raw
OPENBLAS_NUM_THREADS=1 python rpe1-reproduction/branch_check.py --output check/rpe1-raw/branch-check.csv
OPENBLAS_NUM_THREADS=1 python rpe1-reproduction/bootstrap_check.py --output check/rpe1-bootstrap
OPENBLAS_NUM_THREADS=1 python rpe1-reproduction/transfer_check.py --output check/rpe1-transfer
python model-tolerance/tolerance.py --output check/tolerance-replay.csv
python model-tolerance/plot_figure5.py
```

The first command verifies the 358-track fingerprint in `source-data/rpe1/protocol.json`, the six empirical one-hour angle changes, dense covariance-axis angles and eigengaps, and four candidate outcomes in each sparse replay. It checks both reported cell budgets (50 and 100 draws per visit), both the observed and axis-aligned controls, the six angular tolerances, and all 13 overlapping six-hour windows using either split to define the reference. It writes four summary CSVs to the requested directory. The branch check enumerates compatible periodic lifts, merges overlapping rate intervals and verifies the reported empty and disconnected sets, width quantiles, hull widths and middle-visit diagnostics for all 16 three-visit schedule comparisons. The bootstrap check recovers the 292 framewise interval endpoints, both slope intervals and both bootstrap null tests from the 10,000-draw streams. For the six one-hour changes it compares the 12 archived interval endpoints with an independent 20,000-draw calculation. The maximum absolute difference was 0.071 degrees. The transfer command checks descriptive fits and fixed-rival event counts for each of the eight training filename prefixes, with the slopes supplied by reference half A. The figure command renders Supplementary Fig. 14 of Polished v2 from the supplied tables.

After centring each fluorescence channel across sampled cells, the complex second moment has real part equal to the difference of the diagonal covariances and imaginary part equal to twice the cross covariance. The tangent rays to its two-dimensional Wald ellipse give a periodic arc for the population axis. At a specified candidate slope one common phase must belong to the three arcs after subtracting slope times visit time. The computation tests all possible phase branches. Full-circle arcs allow every phase. The two schedules share the random indices at matching visit positions. Across both studies the replay generator is NumPy's default RNG with seed sequence `[2026112504, 1, start_frame, cells_per_visit]`.

## Source, attribution and integrity

Louis-Alexandre Leger, Maxine Leonardi, Andrea Salati, Felix Naef and Martin Weigert, *Time-Lapse Microscopy of Cycling RPE1 Cells with Brightfield and H2B Imaging, Annotated with Cell Cycle States from integrated FUCCI Intensities*, version 3 (2025). Dataset: <https://doi.org/10.5281/zenodo.14987478>. Licence: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The bundles retain the original filenames and byte-for-byte NumPy payloads of the FUCCI labels only. Images and operating-system metadata were omitted and a new ZIP container was written. Each label member was verified against the CRC in the upstream ZIP central directory during extraction. The original member path, CRC-32 and SHA-256 of each of the 5,546 payloads are recorded in `labels/label-checksums.csv`. `replay.py --test /path/to/test.zip` and `transfer_check.py --test /path/to/test.zip --train /path/to/train.zip --output check/rpe1-transfer` also accept the complete original archives.

| Included archive in `labels/` | Label members | Upstream ZIP and published MD5 | Included ZIP SHA-256 |
| --- | ---: | --- | --- |
| test-fucci-labels.zip | 358 | test.zip · 734352f2df732e3efce1b967110d506b | 91dd05cbfce1c387859e72992c4cfcfd793c4738f93ca7580ee4fd68855b1648 |
| train-fucci-labels.zip | 5,188 | train.zip · c9f44b10794bb796644838c27a35d820 | 40b4f0533bef82fdaa16fadce85b0f3269df96b98c0a4ecee761f21b74e33872 |

Test tracks are complete trajectories from the unperturbed cohort, aligned to the start of each archived cell cycle. The two native components are used in storage order. All training tracks are included, grouped by the original filename prefix. The unit of each replay is a draw from the finite set of tracks in the designated held-out cohort or filename group.
