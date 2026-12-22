# Cross-study external validation (Fig. 10 and Supplementary Note 12)

This module evaluates transfer of frozen readout planes, tolerances and sampling schedules across independent single-nucleus and whole-cell circadian liver cohorts.

Run from the `reproduction/` directory:

```sh
python extended-analyses/reproduce.py cross-study
python extended-analyses/reproduce.py check
```

## External liver cohorts (GSE288579 and GSE292219)

* **Source training set**: Ten mice (18,378 hepatocytes, four phases) from Droin et al. (GSE145197).
* **External cohorts**: Tong et al. (GSE288579, 10x single-nucleus multiome RNA, ZT2, 6, 10, 14, 18, 22; four pooled mice per harvest) and Veltri et al. (GSE292219, Parse Evercode whole-cell scRNA-seq, ZT3, 7, 11, 15, 19, 23; one mouse per harvest).
* **Source-only planning**: The 18-gene clock loadings, handedness, shape allowances and three-visit plans are locked solely from GSE145197 and the target collection calendars before evaluating target expression matrices.
* **Compact inputs**: Preprocessed count panels are bundled for offline reproduction (`raw-manifest.csv` records accessions and SHA-256 digests). To rebuild from GEO (`h5py` required), run `python extended-analyses/cross-study/prepare.py path/to/GEO-files --download`. See `PROTOCOL.md`, `OFFSET-WALD.md`, `COUNT-DECODING.md`, `MISSING-MARKERS.md` and `LIBRARY-PREDICTION.md` for protocol, offset-profiled Wald calibration, Parse count decoding, marker-gate and withheld-harvest details.
