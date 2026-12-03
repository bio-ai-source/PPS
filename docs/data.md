# Data access and preprocessing

The figures and offline checks use compact inputs distributed with this release. The original imaging archives are downloadable from a versioned Zenodo record. Their approximate sizes below use decimal MB/GB. Nothing over 100,000,000 bytes is stored in the repository.

## RPE1 live imaging and palbociclib

Leger, Leonardi, Salati, Naef and Weigert (2025), *Time-Lapse Microscopy of Cycling RPE1 Cells with Brightfield and H2B Imaging, Annotated with Cell Cycle States from integrated FUCCI Intensities*, v3. The subset ZIPs retain the original nuclear FUCCI label payloads and member names. The selection and ZIP containers were made for this study. Attribution and the CC BY 4.0 data license apply to these labels. [Versioned dataset](https://doi.org/10.5281/zenodo.14987478) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Cohort | Original source and size | Upstream MD5 | Distributed subset and processing |
| --- | --- | --- | --- |
| Untreated training | [train.zip, 16.59 GB](https://zenodo.org/api/records/14987478/files/train.zip/content) | `c9f44b10794bb796644838c27a35d820` | 5,188 tracks, `rpe1-reproduction/labels/train-fucci-labels.zip` |
| Untreated test | [test.zip, 1.21 GB](https://zenodo.org/api/records/14987478/files/test.zip/content) | `734352f2df732e3efce1b967110d506b` | 358 tracks, `rpe1-reproduction/labels/test-fucci-labels.zip` |
| Treated test | [test_drugged.zip, 460.91 MB](https://zenodo.org/api/records/14987478/files/test_drugged.zip/content) | `b64128abbdb155fadf362b68b2e0da5d` | 73 tracks, `rpe1-drugged/labels/test-drugged-fucci-labels.zip` |

Subset paths in the table are relative to `reproduction/`. Verify the distributed subsets directly, or download an original ZIP from the table to extract its label members locally.

```sh
python tools/fucci_labels.py verify
python tools/fucci_labels.py extract train train.zip --out reproduced/labels
python tools/fucci_labels.py extract test test.zip --out reproduced/labels
python tools/fucci_labels.py extract treated test_drugged.zip --out reproduced/labels
```

The extractor checks the original archive's published MD5, then checks each selected member's CRC-32 and SHA-256 before writing a compact ZIP. The checks cover 5,619 label arrays. An alternative for the treated archive downloads just the required label payloads through HTTP range requests. [Untreated manifest](../reproduction/rpe1-reproduction/labels/label-checksums.csv) · [Treated manifest](../reproduction/rpe1-drugged/labels/label-checksums.csv) · [Range extractor](../reproduction/rpe1-drugged/fetch_drugged_labels.py)

## Single-cell sequencing

| Dataset | Raw inputs used | Compact restart point | Source |
| --- | --- | --- | --- |
| Mouse suprachiasmatic nucleus (Wen et al.) | 12 CT14–58 count matrices, 65.51 MB total | 47,745 QC-passing cells in `seq-circadian/derived/scn-cells.csv.gz`, with neuronal plane tables alongside | [GSE117295](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE117295) · [File URLs, sizes and SHA-256](../reproduction/seq-circadian/data-checksums.csv) |
| Fly clock neurons (Ma et al.) | One 27.04 MB tar containing 84 plate matrices | 6,503 QC-passing cells in `seq-circadian/derived/fly-cells.csv.gz` | [GSE157504](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157504) · [Direct tar download](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE157nnn/GSE157504/suppl/GSE157504_RAW.tar) |
| Sequenced RPE1-FUCCI (Battich et al.) | Metadata and four count matrices, 35.37 MB total | 5,422 cells, gene counts and plane coordinates in `seq-rpe1/derived/` | [GSE128365](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE128365) · [File URLs, sizes and SHA-256](../reproduction/seq-rpe1/data-checksums.csv) |

To rebuild from raw inputs, run from the repository root in the pinned analysis environment. These commands refresh the derived tables in the indicated analysis folder. Use a second checkout to keep a pristine release for comparison. Direct raw downloads go into the local `data/` subdirectories, which Git ignores.

```sh
python -I reproduction/seq-circadian/fetch.py
python -I reproduction/seq-circadian/fetch.py --verify
python -I reproduction/seq-circadian/prepare.py
python -I reproduction/seq-circadian/plane.py
python -I reproduction/seq-rpe1/fetch.py
python -I reproduction/seq-rpe1/fetch.py --verify
python -I reproduction/seq-rpe1/prepare.py
python -I reproduction/seq-rpe1/cycle_coordinate.py
python -I reproduction/seq-rpe1/plane.py
```

The fetchers check the submitted digests for existing and newly downloaded files. If a local file differs, move that file aside and rerun. The SCN/fly preprocessing implements the paper's cell-level QC, marker selection and clock-gene summaries. RPE1 preprocessing sums the four labeled/unlabeled and spliced/unspliced UMI matrices, then applies the supplied 97-gene mapping (94 genes present). The default uses that frozen table so the changing HGNC website cannot alter the gene selection. To regenerate the mapping itself, place the exact historical annotation files listed in the manifest in `seq-rpe1/data/`, run `fetch.py --annotations --verify`, and run `prepare.py --remap-annotations`. The manifest records the HGNC and cell-cycle vignette source URLs. [Frozen gene map](../reproduction/seq-rpe1/derived/cell-cycle-genes.csv) · [Mouse and fly pipeline](../reproduction/seq-circadian/README.md) · [RPE1 sequencing pipeline](../reproduction/seq-rpe1/README.md)

## U2OS measurements and the GEO schedule survey

Supplementary Fig. 21 uses 25 Cell Cycle Browser U2OS trajectories. The command below obtains the original download, extracts `datasets.zip/u2os_cdt1_gemenin.csv`, verifies its SHA-256 and computes the four numerical tables. An existing copy can be passed with `--csv`. The release includes the derived tables used for the figure. See the data provider for attribution and reuse terms. [Data provider and dataset list](https://cellcycle.renci.org/download_all_data/) · [Direct archive](https://cellcycle.renci.org/download/) · [Reporter study and processing](../reproduction/external-check/README.md)

```sh
python reproduction/external-check/check_u2os.py
```

Supplementary Fig. 24 and Note 9 use a frozen GEO metadata survey. The query, date, inclusion rules, cached records and manual adjudications are included. To replay that same survey use the `parse` and `summarize` stages. The `fetch` stage queries live GEO and can see later deposits. [Survey protocol](../reproduction/design-survey/protocol.json) · [Survey code](../reproduction/design-survey/survey.py)

```sh
python reproduction/design-survey/survey.py parse
python reproduction/design-survey/survey.py summarize
```

## Source Data

The submitted XLSX is included byte-for-byte. Its Index maps figures, panels and supplementary tables to worksheets and source files. The independent workbook checker reads the worksheets and compares the numerical cells against the underlying tables. [Submitted Source Data](../reproduction/Source-Data.xlsx) · [Builder and checker](../reproduction/source_data.py)
