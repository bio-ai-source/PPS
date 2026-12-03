# RPE1 biology: covariance-axis rotation, G1 and cycle duration, and a drug-treated design question

Run from the paper directory (Python with numpy, scipy, matplotlib; one BLAS thread):

```sh
python rpe1-drugged/fetch_drugged_labels.py --output rpe1-drugged/labels   # once; label arrays only
python rpe1-biology/biology.py        # B0-B2, about 3 min
python rpe1-biology/drug.py           # B3, about 4 min
python rpe1-biology/check_biology.py  # 18 independent checks
python rpe1-biology/figures.py        # fig-rpe1-biology and supp-biology-1..4 (PDF and 200-dpi PNG)
```

Inputs: `rpe1-reproduction/labels/{test,train}-fucci-labels.zip` (358 + 5,188 untreated tracks)
and `rpe1-drugged/labels/test-drugged-fucci-labels.zip` (73 drug-treated tracks; SHA-256
806ea9e7645bccbe27ab0fe07cd6081dae999e94515aedc80e10fb321c148732), all from Zenodo
10.5281/zenodo.14987478 (version 3, CC BY 4.0). Component 0 is Geminin and component 1 Cdt1
(verified in `biology.py`). Seeds: 20261201 (biology.py) and 20261202 (drug.py).

| Script | Content | Main outputs in `results/` |
|---|---|---|
| `common.py` | loading, dense axes, branch-free axial-regression rate, per-cell angular information, G1 markers | |
| `biology.py` | reporter identity; axis vs direction of mean progression; dense rates by acquisition and window; correlations with G1 and cycle duration (exact permutation tests, n = 9); within-acquisition G1 tertiles; common-path (pace-only) model and path x pace counterfactuals; exact time-rescaling calibration | channel-identity, track-markers, axis-tangent-*, dense-slopes, dense-axes, acquisition-summary, acquisition-correlations, within-acquisition-*, common-path-model, path-pace-counterfactuals, time-rescaling-calibration, biology-summary.json |
| `drug.py` | drug vs untreated markers; dense axis, anisotropy and rates; uniform-slowing prediction; per-cell information profiles; six three-visit designs (equal, shifted, unweighted window, targeted PPS with untreated or treated weights, sign-question PPS); oracle and simulated cell counts; destructive replays with disjoint draws (24 cells per visit); two-condition comparison | drug-markers, drug-dense-curves, drug-rates, drug-uniform-slowing, information-profiles, drug-span-rates, drug-designs, drug-design-achievable, drug-destructive-replay, drug-two-condition, drug-summary.json |
| `check_biology.py` | recomputes key numbers by independent routes (brute-force rates, raw-array alignment, Monte Carlo permutation p, track stretching, pps.separation) | |
| `figures.py` | main-figure candidate and four supplementary figures | |

Rates are in degrees per hour (negative = clockwise in the Geminin-Cdt1 plane); dense rates use
axial circular regression with eigengap weights, which agrees with least squares on unwrapped
angles within 0.25 deg/h where the anisotropy is high and avoids 180-degree branch jumps where it
is low. Rate sets in the replays use the projection of `rpe1-reproduction/replay.py` with either
its moment ellipses or delta-method arcs for the axis angle (`drug.angle_arcs`).

`si-note.tex` is a self-contained Supplementary section (input it from the paper directory);
`main-text.md` holds draft Results paragraphs.
