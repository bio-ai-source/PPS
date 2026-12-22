# Allocation certificate verification (Supplementary Notes 3 and 8)

From the `reproduction/` directory, run against the accompanying `Source-Data.xlsx` workbook:

```sh
python -m pip install openpyxl mpmath
python allocation-certificates/verify_allocation.py Source-Data.xlsx
python allocation-certificates/verify_rival_band.py Source-Data.xlsx
```

Both scripts read worksheet `Fig2f information` directly. `verify_allocation.py` verifies the per-cell PPS, integer optimum and outside-support dual bound for the single-gap allocation in Supplementary Table 4. `verify_rival_band.py` enumerates all 325 eligible three-visit integer allocations and encloses the minimum across $[30, 180]^\circ\,\mathrm{h}^{-1}$ via interval arithmetic.
