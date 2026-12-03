# Supplementary Note 12 verification

From the `reproduction/` directory, run the two verifiers against the submitted Source Data workbook.

```sh
python -m pip install openpyxl mpmath
python allocation-certificates/verify_allocation.py Source-Data.xlsx
python allocation-certificates/verify_rival_band.py Source-Data.xlsx
```

Both scripts read worksheet `Fig2f information` directly. The first script verifies the per-cell PPS, the integer optimum and the outside-support bound for the two specified weight profiles in §12.2. The second enumerates the 325 eligible allocations for §12.3 and encloses the minimum throughout the continuous rival band using interval arithmetic. The three-visit curvature calculation in §12.4 is analytic and uses collection times alone.

The `ppsdesign.allocation_certificate` Python API accepts another candidate grid, a proposed allocation and either fixed weights or rectangular bounds. [Supplementary Note 12 source](si-n12-allocation-curvature.tex)
