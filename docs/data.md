# Data access and preprocessing

All figures and offline verification checks run from compact processed inputs in [`reproduction/`](../reproduction/). Raw upstream archives are publicly hosted on Zenodo, the Cell Cycle Browser and NCBI GEO.

## RPE1 live imaging and CDK4/6 inhibition

Leger, Leonardi, Salati, Naef and Weigert (2025), *Time-Lapse Microscopy of Cycling RPE1 Cells with Brightfield and H2B Imaging, Annotated with Cell Cycle States from Integrated FUCCI Intensities*, release 3 ([doi:10.5281/zenodo.14987478](https://doi.org/10.5281/zenodo.14987478), CC BY 4.0).

| Cohort | Original archive | Upstream MD5 | Bundled nuclear-label subset |
| --- | --- | --- | --- |
| Untreated training | [train.zip, 16.59 GB](https://zenodo.org/api/records/14987478/files/train.zip/content) | `c9f44b10794bb796644838c27a35d820` | 5,188 tracks, `reproduction/rpe1-reproduction/labels/train-fucci-labels.zip` |
| Untreated test | [test.zip, 1.21 GB](https://zenodo.org/api/records/14987478/files/test.zip/content) | `734352f2df732e3efce1b967110d506b` | 358 tracks, `reproduction/rpe1-reproduction/labels/test-fucci-labels.zip` |
| Palbociclib treated | [test_drugged.zip, 460.91 MB](https://zenodo.org/api/records/14987478/files/test_drugged.zip/content) | `b64128abbdb155fadf362b68b2e0da5d` | 73 tracks, `reproduction/rpe1-drugged/labels/test-drugged-fucci-labels.zip` |

Verify all 5,619 bundled tracks offline or re-extract directly from the upstream Zenodo ZIPs:

```sh
python tools/fucci_labels.py verify
python tools/fucci_labels.py extract train train.zip --out reproduced/labels
python tools/fucci_labels.py extract test test.zip --out reproduced/labels
python tools/fucci_labels.py extract treated test_drugged.zip --out reproduced/labels
```

## Single-cell and single-nucleus transcriptomic cohorts

| Dataset | Platform & design | Compact bundled input | Source |
| --- | --- | --- | --- |
| Mouse SCN (Wen et al.) | Drop-seq, 12 CT14–58 collections (5 pooled mice/time) | `reproduction/seq-circadian/derived/scn-cells.csv.gz` | [GSE117295](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE117295) |
| *Drosophila* clock neurons (Ma et al.) | CEL-seq2, 6 phases in LD & DD (84 plates) | `reproduction/seq-circadian/derived/fly-cells.csv.gz` | [GSE157504](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157504) |
| RPE1-FUCCI (Battich et al.) | scEU-seq, 5,422 index-sorted cells across 12 plates | `reproduction/seq-rpe1/derived/` | [GSE128365](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE128365) |
| Mouse liver source (Droin et al.) | scRNA-seq, 18,378 hepatocytes across 10 mice (ZT0, 6, 12, 18) | `reproduction/extended-analyses/liver/liver-clock-cells.csv.gz` | [GSE145197](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE145197) |
| External mouse liver nuclei (Tong et al.) | 10x single-nucleus multiome RNA (ZT2, 6, 10, 14, 18, 22) | `reproduction/extended-analyses/cross-study/GSE288579-panel.csv.gz` | [GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579) |
| External mouse liver cells (Veltri et al.) | Parse Evercode whole-cell scRNA-seq (ZT3, 7, 11, 15, 19, 23) | `reproduction/extended-analyses/cross-study/GSE292219-panel.csv.gz` | [GSE292219](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE292219) |

### Optional regeneration from the upstream archives

For offline checks and plotting, use the bundled derived inputs. To regenerate the processed tables in a separate working copy, start at the repository root with the analysis dependencies installed. The external liver preparation also needs `h5py` for HDF5 files. The commands below require network access.

```sh
python -m pip install -r reproduction/requirements-raw.txt
python -I reproduction/seq-circadian/fetch.py
python -I reproduction/seq-circadian/prepare.py
python -I reproduction/seq-rpe1/fetch.py
python -I reproduction/seq-rpe1/prepare.py
python reproduction/extended-analyses/liver/prepare_liver.py
python reproduction/extended-analyses/cross-study/prepare.py reproduced/liver-raw --download
```

The immutable sequencing-file digests are listed in the circadian (`seq-circadian/data-checksums.csv`) and RPE1 (`seq-rpe1/data-checksums.csv`) manifests under `reproduction/`. The HGNC reference is updated by its provider. The archived RPE1 mapping (`seq-rpe1/derived/cell-cycle-genes.csv`) identifies the genes used in the analyses. Liver file digests are in the source (`extended-analyses/liver/liver-manifest.csv`) and external (`extended-analyses/cross-study/raw-manifest.csv`) manifests. See the [clock neuron](../reproduction/seq-circadian/README.md), [RPE1](../reproduction/seq-rpe1/README.md) and [liver](../reproduction/extended-analyses/cross-study/README.md) guides for downstream analyses.

## U2OS trajectories and GEO schedule survey

* **U2OS trajectories (Supplementary Fig. 1 and Supplementary Note 2)**: the bundled summary tables were derived from 25 Cell Cycle Browser trajectories. To download and verify the original CSV, run `python reproduction/external-check/check_u2os.py` ([data provider](https://cellcycle.renci.org/download_all_data/)).
* **GEO schedule survey (Fig. 1d and Supplementary Note 1)**: run `python reproduction/design-survey/assay_arms.py` from the repository root to reconstruct the census offline from the cached GEO series and sample records. Fig. 1d reads `arm-summary.csv`, and each included arm traces directly to `arms.csv`, `arm-samples.csv` and `arm-screen.csv`.

## Source Data workbook

[`reproduction/Source-Data.xlsx`](../reproduction/Source-Data.xlsx) contains 147 worksheets ordered sequentially across Figs. 1–10, Table 1, Supplementary Figs. 1–3 and Supplementary Notes 1–12 (Supplementary Note 13 documents `ppsdesign` commands; standalone inputs, outputs and scripts for Fig. 11 reside in `reproduction/publication/period/` and are distributed as Additional file 2) and verified cell-by-cell by [reproduction/source_data.py](../reproduction/source_data.py).

Full paired binary indicators for the 10,000-draw SCN precision check accompany the CSV source tables in [reproduction/schedule-audit/](../reproduction/schedule-audit/README.md).
