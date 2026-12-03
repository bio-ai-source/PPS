"""Step 2. A transcriptome-only cell-cycle plane and how well it tracks the FUCCI order.

The plane uses the expression of the Tirosh et al. (2016) cell-cycle genes only: no
FUCCI value, labeling condition or plate enters the fit. Pre-specified analyses:

* main: PCA of all 5,422 cells;
* split-sample: PCA fitted on one half of the cells (hashed identifiers) and applied to
  the other half, both ways, so that every cell has a held-out coordinate;
* sensitivity: (i) cells of the two longest pulses (120 and 180 min of 5-ethynyluridine)
  excluded; (ii) pulse-labeled plates only (the chase plates are enriched for G1 cells);
  (iii) every gene centred within plate before the fit; (iv) per-plate agreement with
  the main plane.

Agreement with the FUCCI order is measured against two cycle coordinates of every cell:
the published position (FUCCI order, 300 bins, used as a fraction of the cycle) and the
cycle fraction obtained from the same order through the steady-state age distribution
(ergodic rate analysis; cycle_coordinate.py). Measures: Fisher-Lee circular correlation, the
mean resultant length R of the angle difference after the best common rotation, and
the median absolute deviation (degrees) about that rotation; 95% intervals from 1,000
bootstrap resamples of cells.

    python -I plane.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import seqcommon as sc

BOOT = 1000
BINS = 30
LONG_PULSES = ("Pulse_120", "Pulse_180")


def agreement(theta, coordinate, rng=None, boot=BOOT):
    psi = 2 * np.pi * np.asarray(coordinate)
    corr = sc.circular_correlation(theta, psi)
    offset, r, mad = sc.concordance(theta, psi)
    out = dict(cells=len(theta), circular_correlation=corr, offset_deg=offset, resultant=r, median_abs_dev_deg=mad)
    if rng is not None:
        n = len(theta)
        cs, rs, ms = [], [], []
        for _ in range(boot):
            i = rng.integers(n, size=n)
            cs.append(sc.circular_correlation(theta[i], psi[i]))
            _, rr, mm = sc.concordance(theta[i], psi[i])
            rs.append(rr)
            ms.append(mm)
        out.update(circular_correlation_low=float(np.quantile(cs, .025)),
                   circular_correlation_high=float(np.quantile(cs, .975)),
                   resultant_low=float(np.quantile(rs, .025)), resultant_high=float(np.quantile(rs, .975)),
                   median_abs_dev_low=float(np.quantile(ms, .025)), median_abs_dev_high=float(np.quantile(ms, .975)))
    return out


def main():
    cells = sc.load_cells()
    counts, genes = sc.load_cc()
    if counts.cell.tolist() != cells.cell.tolist():
        raise ValueError("cell order differs between derived tables")
    logx = sc.log_expression(counts.iloc[:, 1:].to_numpy(), cells.umi.to_numpy())
    is_s = (genes.set == "S").to_numpy()
    coords = pd.read_csv(sc.DERIVED / "cycle-coordinates.csv.gz")
    if coords.cell.tolist() != cells.cell.tolist():
        raise ValueError("cycle coordinates out of order")
    era = coords.era_fraction.to_numpy()
    rel = cells.relative_position.to_numpy()

    main_plane = sc.Plane(logx, is_s)
    z_main = main_plane.project(logx)
    a = (cells.half == "A").to_numpy()
    z_split = np.empty(len(cells), complex)
    plane_a, plane_b = sc.Plane(logx[a], is_s), sc.Plane(logx[~a], is_s)
    z_split[~a] = plane_a.project(logx[~a])
    z_split[a] = plane_b.project(logx[a])
    keep = ~cells.condition.isin(LONG_PULSES).to_numpy()
    plane_np = sc.Plane(logx[keep], is_s)
    z_nolong = np.full(len(cells), np.nan + 0j)
    z_nolong[keep] = plane_np.project(logx[keep])
    pulse = sc.reference_mask(cells)
    plane_pulse = sc.Plane(logx[pulse], is_s)
    z_pulse = np.full(len(cells), np.nan + 0j)
    z_pulse[pulse] = plane_pulse.project(logx[pulse])
    plane_pc = sc.Plane(logx, is_s, centre_groups=cells.plate.to_numpy())
    z_platec = plane_pc.project(logx, centre_groups=cells.plate.to_numpy())

    pd.DataFrame({
        "cell": cells.cell, "x": z_main.real, "y": z_main.imag, "x_heldout": z_split.real, "y_heldout": z_split.imag,
        "x_plate_centred": z_platec.real, "y_plate_centred": z_platec.imag,
        "era_fraction": era, "relative_position": rel,
        "fucci_x": cells.rfp_log10, "fucci_y": cells.gfp_log10,
    }).to_csv(sc.DERIVED / "plane-coordinates.csv.gz", index=False, float_format="%.7g")

    rows = []
    variants = (("main", z_main, np.ones(len(cells), bool)), ("split-sample (held out)", z_split, np.ones(len(cells), bool)),
                ("without 120 and 180 min pulses", z_nolong, keep), ("pulse-labeled plates only", z_pulse, pulse),
                ("genes centred within plate", z_platec, np.ones(len(cells), bool)))
    for k, (name, z, sel) in enumerate(variants):
        theta = np.angle(z[sel])
        for label, coord in (("published position", rel[sel]), ("steady-state age fraction", era[sel])):
            rng = np.random.default_rng(sc.seed(2, k, label == "published position"))
            rows.append(dict(variant=name, coordinate=label, **agreement(theta, coord, rng)))
    for plate, part in cells.groupby("plate"):
        i = part.index.to_numpy()
        rows.append(dict(variant=f"per plate: {plate}", coordinate="steady-state age fraction",
                         **agreement(np.angle(z_main[i]), era[i])))
    sc.write_csv(sc.RESULTS / "plane-agreement.csv", rows)

    bins = np.minimum((cells.position.to_numpy() - 1) * BINS // 300, BINS - 1)
    curve = []
    unwrapped = {}
    for name, z in (("main", z_main), ("held out", z_split)):
        means = []
        for b in range(BINS):
            sel = bins == b
            mu, r = sc.circular_mean(np.angle(z[sel]))
            means.append(mu)
            curve.append(dict(plane=name, bin=b, position_low=b * 300 // BINS + 1, position_high=(b + 1) * 300 // BINS,
                              cells=int(sel.sum()), era_fraction_median=float(np.median(era[sel])),
                              mean_angle_deg=float(np.degrees(mu)), resultant=r,
                              mean_radius=float(np.mean(np.abs(z[sel])))))
        unwrapped[name] = np.degrees(np.unwrap(np.array(means)))
    for row in curve:
        row["mean_angle_unwrapped_deg"] = float(unwrapped[row["plane"]][row["bin"]])
    sc.write_csv(sc.RESULTS / "plane-angle-by-position.csv", curve)

    shares = []
    residual = z_main.copy()
    for b in range(BINS):
        residual[bins == b] -= z_main[bins == b].mean()
    for name, groups in (("plate", cells.plate), ("labeling condition", cells.condition),
                         ("position (30 bins)", bins)):
        shares.append(dict(grouping=name, groups=int(pd.Series(groups).nunique()),
                           eta_squared_expression_plane=sc.eta_squared(z_main, groups),
                           eta_squared_fucci_plane=sc.eta_squared(cells.rfp_log10 + 1j * cells.gfp_log10, groups),
                           eta_squared_within_position=(sc.eta_squared(residual, groups) if name != "position (30 bins)"
                                                        else 0.0)))
    sc.write_csv(sc.RESULTS / "plane-variance-shares.csv", shares)
    pd.DataFrame({"gene": genes.hgnc_symbol, "set": genes.set, "loading_x": main_plane.loadings[:, 0],
                  "loading_y": main_plane.loadings[:, 1]}).to_csv(sc.RESULTS / "plane-loadings.csv", index=False)
    sc.write_csv(sc.RESULTS / "plane-fits.csv", [
        dict(fit=name, cells=n, pc1_share=p.variance_share[0], pc2_share=p.variance_share[1],
             s_loading_angle_deg=p.s_angle, g2m_loading_angle_deg=p.g_angle)
        for name, p, n in (("main", main_plane, len(cells)), ("half A", plane_a, int(a.sum())),
                           ("half B", plane_b, int((~a).sum())), ("without long pulses", plane_np, int(keep.sum())),
                           ("pulse plates", plane_pulse, int(pulse.sum())),
                           ("plate-centred", plane_pc, len(cells)))])

    for r in rows[:10]:
        print(f"{r['variant']:32s} {r['coordinate']:26s} corr {r['circular_correlation']:.3f} "
              f"[{r.get('circular_correlation_low', np.nan):.3f}, {r.get('circular_correlation_high', np.nan):.3f}] "
              f"R {r['resultant']:.3f} MAD {r['median_abs_dev_deg']:.1f} deg offset {r['offset_deg']:.1f}")
    per_plate = [r for r in rows if r["variant"].startswith("per plate")]
    print("per-plate R (age fraction): min %.3f median %.3f max %.3f" % (
        min(r["resultant"] for r in per_plate), np.median([r["resultant"] for r in per_plate]),
        max(r["resultant"] for r in per_plate)))
    for s in shares:
        print(f"eta^2 {s['grouping']:20s} expression {s['eta_squared_expression_plane']:.3f} "
              f"FUCCI {s['eta_squared_fucci_plane']:.3f} within position {s['eta_squared_within_position']:.3f}")
    print("PC shares main:", np.round(main_plane.variance_share, 3), "S angle", round(main_plane.s_angle, 1),
          "G2M angle", round(main_plane.g_angle, 1))
    print("unwrapped mean angle over position bins (main):", np.round(unwrapped["main"][[0, 5, 10, 15, 20, 25, 29]], 0))


if __name__ == "__main__":
    main()
