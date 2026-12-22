# Held-out RPE1 readout

From the `reproduction/` directory, run `OPENBLAS_NUM_THREADS=1 python -B extended-analyses/readout/assess.py`. Inputs are the archived cell metadata, cell-cycle genes and counts under `seq-rpe1/derived`. Twelve folds group the full archived plate identifier across protocols. Two additional folds hold out all pulse or all chase cells. Fluorescence calibration and the phase offset use training cells only. The gene-set mean comparator uses the same training-standardized genes as the PCA readout.

* `plate-phase.csv` gives fold-level cell counts, angular errors, Fisher–Lee correlations and fluorescence predictions relative to constant training means.
* `sector-geometry.csv` gives per-sector alignment and anisotropy within each fold.
* `plate-geometry.csv` gives sector counts and median geometry by held-out group. Anisotropy is the eigenvalue gap divided by trace. Angles are axial, from 0 to 90 degrees.
