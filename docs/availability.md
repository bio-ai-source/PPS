# Package and dataset overview

## Software package and reproduction archive

The standalone Python package and command-line interface `ppsdesign` (version 1.0.0, MIT licence), together with all simulation, empirical analysis, verification and figure-generation scripts for *Phase-profiled separation resolves temporal aliasing and optimizes sampling design for cyclic single-cell time courses*, is supplied in this repository. The MIT licence covers the software. The source datasets retain their respective terms.

* **Toolkit (`src/ppsdesign/`)**: depends only on NumPy and SciPy (Python 3.10+), exposing CLI subcommands (`pilot`, `check`, `cells`, `design`, `certify`) and Python APIs for both undirected covariance axes ($180^\circ$) and directed population means ($360^\circ$), including PPS, Ziv–Zakai bounds, allocation certificates and finite-budget joint-success forecasting.
* **[Reproduction directory](../reproduction/) (`reproduction/`)**: contains frozen inputs, trial-level summaries, deterministic verification checks, interval-arithmetic allocation certificates, figure generators for Figs. 1–11 and Supplementary Figs. 1–3 (with the standalone Fig. 11 workflow in `reproduction/publication/period/` also distributed as Additional file 2), and the indexed `Source-Data.xlsx` builder and verifier.

## Public datasets referenced

All empirical analyses reuse publicly archived datasets:

* **RPE1 live-cell FUCCI imaging** (untreated and 10 nM palbociclib-treated cohorts): Leger et al., Zenodo release 3, CC BY 4.0 ([doi:10.5281/zenodo.14987478](https://doi.org/10.5281/zenodo.14987478)). Extracted nuclear reporter subsets and SHA-256 checksums are under `reproduction/rpe1-reproduction/labels/` and `reproduction/rpe1-drugged/labels/`.
* **U2OS live-cell FUCCI trajectories** (Supplementary Fig. 1 and Supplementary Note 2): Cell Cycle Browser ([cellcycle.renci.org](https://cellcycle.renci.org/download_all_data/)).
* **Single-cell and single-nucleus circadian / cell-cycle transcriptomics**: NCBI GEO accessions [GSE117295](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE117295) (mouse SCN Drop-seq), [GSE157504](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157504) (*Drosophila* clock neurons CEL-seq2), [GSE128365](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE128365) (RPE1-FUCCI scEU-seq), [GSE145197](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE145197) (entrained mouse liver scRNA-seq), [GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579) (independent mouse liver 10x single-nucleus multiome) and [GSE292219](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE292219) (independent mouse liver Parse whole-cell scRNA-seq).

See [docs/data.md](data.md) for raw-data download URLs, SHA-256 digests and preprocessing commands.
