# Release record and availability statements

## Provenance

This reader release is **ppsdesign 1.1.0**. The planning package inside the Polished v2 submission is **1.0.0**. The scientific analysis inputs, trial archives and the reference workbook came from that submission. The reader release adds CSV-to-pilot and certificate commands, explicit targeted bands, stricter input handling, geometric checks for aliases that fall between band-grid points, and a disposable reproduction runner. Historical sequencing downloads now verify fixed manifests. The RPE1 raw-count route uses the submitted gene map by default. The four analysis imports that previously referred to the nested package now resolve the repository-level library and examples.

| Polished v2 source item | SHA-256 |
| --- | --- |
| `PPS_Nature_Communications_Polished_v2.zip` | `051b07f68eb2ba932e535640893d42ea1705790ae9723ea6288944a823d52791` |
| `Source-code-and-data.zip` | `a06adbc687097a1d0f2ede628aab968dc8ce854ab94fd091ac91df0ccccfc47d` |
| `Source-Data.xlsx` | `bf3b533c3c71be898372927184cfe3a3967f73270dbef74b02d58262ce9bd1a9` |
| `Manuscript.pdf` | `5387f1a02fa3be1a2ed9d84e21c95b4981d915db593e3b752648a847c10b5809` |
| `Supplementary-Information.pdf` | `141dd53e9c4fcf8035c47e934a7d471a8ca490b969267b3d3901cc4876220ba6` |

## Code availability text for the review package

The PPS planning software, source code for the analyses and simulations, figure-generation scripts and verification routines accompany this submission. The standalone Python and command-line toolkit, ppsdesign v1.1.0, is available under the MIT license. The README gives installation instructions and a worked example. The reproduction directory provides the frozen analysis environment, trial-level results, Source Data and commands for regenerating the main and supplementary figures.

## Data availability text for the review package

The untreated and palbociclib-treated RPE1 FUCCI trajectories are available from Zenodo, version 3, under CC BY 4.0. The accompanying repository includes the nuclear-label subsets with attribution and member checksums. The U2OS FUCCI measurements are available from the Cell Cycle Browser. Single-cell RNA sequencing data are available from NCBI GEO under accessions GSE117295, GSE157504 and GSE128365. The repository includes derived per-cell tables, download links and raw-data preprocessing code. Source Data are provided with this paper. [Zenodo dataset](https://doi.org/10.5281/zenodo.14987478) · [Cell Cycle Browser](https://cellcycle.renci.org/download_all_data/) · [Sequencing accessions and checksum manifests](data.md)

## Public release

Nature Communications requests access to previously unreported custom code central to the claims at submission, and a Code Availability statement specifying access and licensing. Its submission instructions describe Source Data indexed by the figures and tables they support. Nature Portfolio recommends archiving the published code in a DOI-minting repository and citing that version. [Submission instructions](https://www.nature.com/ncomms/submit/how-to-submit) · [Policy guide](https://www.nature.com/ncomms/submit/policy) · [Code availability and archiving](https://www.nature.com/ncomms/editorial-policies/reporting-standards)

When the authors release the repository, add its actual GitHub tag URL and the **software release DOI** to the article's Code Availability statement, reference list and `CITATION.cff`. The Zenodo DOI in the data statement identifies the original imaging dataset. The supplied CFF uses the collective software credit “ppsdesign contributors” because the submission leaves the author list open. Update the credit to the authors' agreed names and ORCIDs for the public release.
