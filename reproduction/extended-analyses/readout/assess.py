"""Leave-plate-ID-out and reciprocal protocol transfer of RNA-only phase to fluorescence."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "seq-rpe1"))
import seqcommon as sc


def features(theta):
    return np.column_stack([np.ones(len(theta)), np.cos(theta), np.sin(theta),
                            np.cos(2*theta), np.sin(2*theta)])


def crossfit(scheme, held_out, test, x, is_s, cells):
    train = ~test
    plane = sc.Plane(x[train], is_s)
    norm = (x-plane.mean) / plane.sd
    z = {"PCA":plane.project(x), "gene-set means": norm[:,is_s].mean(axis=1)+1j*norm[:,~is_s].mean(axis=1)}
    raw = cells[["rfp_log10","gfp_log10"]].to_numpy()
    fluor = (raw - raw[train].mean(axis=0))/raw[train].std(axis=0)
    truth = 2*np.pi*cells.relative_position.to_numpy()
    sectors = (cells.position.to_numpy()-1)*12//300
    folds, geom = [], []
    for key, value in z.items():
        ang = np.angle(value)
        offset = np.angle(np.mean(np.exp(1j*(truth[train]-ang[train]))))
        resid = np.abs(np.rad2deg(np.angle(np.exp(1j*(truth[test]-ang[test]-offset)))))
        basis = features(ang)
        coeff = np.linalg.lstsq(basis[train], fluor[train], rcond=None)[0]
        sse = np.sum((fluor[test]-basis[test]@coeff)**2,axis=0)
        baseline = np.sum(fluor[test]**2,axis=0)
        folds.append(dict(scheme=scheme, held_out=held_out, readout=key, training_cells=train.sum(),
                          held_out_cells=test.sum(), training_phase_offset_deg=np.degrees(offset),
                          fisher_lee_r=sc.circular_correlation(ang[test],truth[test]),
                          median_abs_error_deg=np.median(resid), within_45deg_fraction=np.mean(resid<=45),
                          two_channel_predictive_R2=1-sse.sum()/baseline.sum(),
                          rfp_predictive_R2=1-sse[0]/baseline[0], gfp_predictive_R2=1-sse[1]/baseline[1]))
    z["index-sort FUCCI"] = raw[:,0]+1j*raw[:,1]
    for key,value in z.items():
        for sector in range(12):
            left=train & (sectors==(sector-1)%12)
            right=train & (sectors==(sector+1)%12)
            group=test & (sectors==sector)
            if min(left.sum(),right.sum())<50 or group.sum()<15:
                continue
            centered=value[group]-value[group].mean()
            second=np.mean(centered**2)
            tangent=value[right].mean()-value[left].mean()
            axial_gap=np.abs(np.rad2deg(np.angle(np.exp(1j*(np.angle(second)-2*np.angle(tangent)))))/2)
            geom.append(dict(scheme=scheme,held_out=held_out,readout=key,sector=sector+1,test_cells=group.sum(),
                     axis_tangent_gap_deg=axial_gap,anisotropy=abs(second)/np.mean(abs(centered)**2)))
    return folds,geom


def main():
    cells=sc.load_cells()
    counts, genes=sc.load_cc()
    assert cells.cell.tolist()==counts.cell.tolist()
    x=sc.log_expression(counts.iloc[:,1:].to_numpy(), cells.umi.to_numpy())
    pulse=cells.condition.str.startswith("Pulse").to_numpy()
    assert pulse.sum()==3058 and len(cells)==5422
    splits=[("plate ID", p, cells.plate.to_numpy()==p) for p in sorted(cells.plate.unique())]
    splits += [("protocol transfer", "pulse", pulse),("protocol transfer", "chase", ~pulse)]
    results, geometry=[],[]
    for scheme, label, mask in splits:
        r,g=crossfit(scheme,label,mask,x,(genes.set=="S").to_numpy(),cells)
        results.extend(r); geometry.extend(g)
    folds=pd.DataFrame(results)
    sectors=pd.DataFrame(geometry)
    summary=sectors.groupby(["scheme","held_out","readout"],as_index=False).agg(
        eligible_sectors=("sector","count"), eligible_test_cells=("test_cells","sum"),
        median_axis_tangent_gap_deg=("axis_tangent_gap_deg","median"), median_anisotropy=("anisotropy","median"))
    for df,name in [(folds,"plate-phase"),(sectors,"sector-geometry"),(summary,"plate-geometry")]:
        df.to_csv(HERE/(name+".csv"),index=False,float_format="%.9g")
    print(folds.groupby(["scheme","readout"])[["two_channel_predictive_R2","median_abs_error_deg","fisher_lee_r"]].median())
    print(folds.query("scheme=='protocol transfer' and readout=='PCA'")[["held_out","two_channel_predictive_R2","median_abs_error_deg"]].to_string(index=False))

if __name__=="__main__":
    main()
