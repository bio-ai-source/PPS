"""Clock planes and per-cell coordinates (writes derived/*-plane-*.csv.gz and results/planes.csv).

    python -I seq-circadian/plane.py

Every cell is assigned by a hash of (sample, barcode) to the pilot (20%) or the
destructive part (80%), and independently to half A or half B.

Planes (all fixed before any rate was estimated)
  * pca:      label-free; depth-regressed, standardized clock genes of ALL cells, top two
              principal components (a diagnostic of how much clock structure single
              cells carry).
  * pca-half: the same fitted on half A only; inference on half B (split-sample guard).
  * dynamic:  depth regression and standardization fitted on pilot cells; the plane is
              spanned by the top two principal directions of the pilot collection means
              (each collection weighted equally). It uses which cells were collected
              together, not the collection times or any period. Inference uses the
              destructive part only.
Handedness: the canonical order of mRNA peaks (common.CANONICAL_*) runs counterclockwise.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402

PILOT_FRACTION = 0.2


def orient(loadings, genes, canonical):
    idx = [genes.index(g) for g in canonical]
    lc = loadings[idx]
    nxt = np.roll(lc, -1)
    score = float(np.sum(np.abs(lc) * np.abs(nxt) * np.sin(np.angle(nxt) - np.angle(lc))))
    if score < 0:
        loadings, score = np.conj(loadings), -score
    loadings = loadings * np.exp(-1j * np.angle(loadings[idx[0]]))
    return loadings, score


class Standardizer:
    def __init__(self, X, depth):
        D = np.column_stack([np.ones(len(X)), depth])
        self.beta = np.linalg.lstsq(D, X, rcond=None)[0]
        R = X - D @ self.beta
        self.mu, self.sd = R.mean(axis=0), R.std(axis=0)
        self.sd[self.sd == 0] = 1.0

    def __call__(self, X, depth):
        D = np.column_stack([np.ones(len(X)), depth])
        return (X - D @ self.beta - self.mu) / self.sd


def dynamic_plane(S_pilot, groups, genes, canonical):
    labels = sorted(set(groups))
    means = np.stack([S_pilot[groups == g].mean(axis=0) for g in labels])
    centred = means - means.mean(axis=0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    loadings, score = orient(vt[0] + 1j * vt[1], genes, canonical)
    return loadings, score, (s ** 2)[:2] / np.sum(s ** 2)


def build(table, genes, canonical, time_column, group_column, label, stamp):
    keys = (table["sample"].astype(str) + ":" + table["barcode"].astype(str)).tolist()
    u_part = cm.hashed_fraction(keys)
    u_half = cm.hashed_fraction(["half:" + k for k in keys])
    pilot = u_part < PILOT_FRACTION
    half_a = u_half < 0.5
    X, depth = cm.log_expression(table, genes)
    groups = table[group_column].to_numpy()
    out = pd.DataFrame({"sample": table["sample"], "time": table[time_column], "group": groups,
                        "barcode": table["barcode"], "part": np.where(pilot, "pilot", "destructive"),
                        "half": np.where(half_a, "A", "B")})
    rows = []
    # label-free PCA on all cells
    plane = cm.Plane(X, depth, genes, canonical)
    z = plane.project(X, depth)
    out["pca_re"], out["pca_im"] = z.real, z.imag
    rows.append(dict(dataset=label, plane="pca", cells=len(X), eig1=plane.eigenvalues[0], eig2=plane.eigenvalues[1],
                     eig3=plane.eigenvalues[2], explained1=plane.explained[0], explained2=plane.explained[1],
                     handedness=plane.handedness_score,
                     loadings=";".join(f"{g}:{np.degrees(np.angle(l)):.0f}/{abs(l):.2f}" for g, l in zip(genes, plane.loadings))))
    # split-sample PCA: fitted on half A
    plane_a = cm.Plane(X[half_a], depth[half_a], genes, canonical)
    z = plane_a.project(X, depth)
    out["pcahalf_re"], out["pcahalf_im"] = z.real, z.imag
    rows.append(dict(dataset=label, plane="pca-half", cells=int(half_a.sum()), eig1=plane_a.eigenvalues[0],
                     eig2=plane_a.eigenvalues[1], eig3=plane_a.eigenvalues[2], explained1=plane_a.explained[0],
                     explained2=plane_a.explained[1], handedness=plane_a.handedness_score,
                     loadings=";".join(f"{g}:{np.degrees(np.angle(l)):.0f}/{abs(l):.2f}" for g, l in zip(genes, plane_a.loadings))))
    # dynamic plane from the pilot
    standardize = Standardizer(X[pilot], depth[pilot])
    S = standardize(X, depth)
    loadings, score, frac = dynamic_plane(S[pilot], groups[pilot], genes, canonical)
    z = S @ loadings
    out["dyn_re"], out["dyn_im"] = z.real, z.imag
    rows.append(dict(dataset=label, plane="dynamic", cells=int(pilot.sum()), eig1=np.nan, eig2=np.nan, eig3=np.nan,
                     explained1=frac[0], explained2=frac[1], handedness=score,
                     loadings=";".join(f"{g}:{np.degrees(np.angle(l)):.0f}/{abs(l):.2f}" for g, l in zip(genes, loadings))))
    for c in [c for c in out.columns if c.endswith(("_re", "_im"))]:
        out[c] = out[c].round(6)
    out.to_csv(cm.DERIVED / f"{stamp}.csv.gz", index=False, compression="gzip")
    print(f"{label}: {len(out)} cells, pilot {pilot.sum()}, handedness pca {plane.handedness_score:.3f} "
          f"dynamic {score:.3f}, dynamic plane captures {frac.sum():.2f} of between-collection variance")
    return rows


def main():
    rows = []
    for cls in ("neuron", "all"):
        table = cm.load_scn(cls)
        rows += build(table, cm.CLOCK_MOUSE, cm.CANONICAL_MOUSE, "ct", "ct", f"SCN {cls}", f"scn-plane-{cls}")
    for condition in ("LD", "DD"):
        table = cm.load_fly(condition)
        rows += build(table, cm.CLOCK_FLY, cm.CANONICAL_FLY, "time", "time", f"fly {condition}", f"fly-plane-{condition}")
    cm.write_csv(cm.RESULTS / "planes.csv", rows)


if __name__ == "__main__":
    main()
