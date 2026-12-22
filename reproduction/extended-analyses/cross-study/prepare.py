"""Extract compact, auditable RNA panels from the deposited 10x HDF5 and Parse H5AD files."""
import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from transfer import ELIGIBLE, OTHER, HERE, cm

MULTI = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE288nnn/GSE288579/suppl/GSE288579_filtered_feature_bc_matrix.h5"
PARSE = {zt:f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8853nnn/GSM{gsm}/suppl/GSM{gsm}_ZT{zt}.h5ad"
         for zt,gsm in zip(range(3,24,4),range(8853297,8853303))}
# Tong et al., 01_Read_Data.R lines 50-58. Suffixes 2 and 8 indicate knockout.
MULTI_TIME = {1:22,3:10,4:14,5:2,6:18,7:6}
GENES = cm.CLOCK_MOUSE + ELIGIBLE + OTHER


def strings(node):
    if isinstance(node,h5py.Group):
        return strings(node["categories"])[node["codes"][:]]
    return node.asstr()[:].astype(str)


def panel_arrays(matrix, symbols, rna, n_cells, sd=None, recorded_depth=None, recorded_genes=None):
    matches = [np.flatnonzero((symbols==gene)&rna) for gene in GENES]
    missing = [gene for gene,rows in zip(GENES,matches) if len(rows)==0]
    if any(len(rows)>1 for rows in matches) or set(missing) & set(cm.CLOCK_MOUSE) or (missing and sd is None):
        raise ValueError({gene:len(ii) for gene,ii in zip(GENES,matches) if len(ii)!=1})
    positions = np.array([j for j,rows in enumerate(matches) if len(rows)])
    chosen = np.array([matches[j][0] for j in positions])
    counts, totals, clipped, ambiguous, depth_error, unexplained = [], [], [], [], [], []
    ptr = matrix["indptr"][:]
    assert len(ptr)==n_cells+1
    for start in range(0,n_cells,384):
        stop = min(n_cells,start+384)
        sub = slice(ptr[start],ptr[stop])
        data, index = matrix["data"][sub], matrix["indices"][sub]
        if not np.all(np.isfinite(data)) or data.min()<0:
            raise ValueError("Invalid expression entries")
        row_ptr = ptr[start:stop+1]-ptr[start]
        sparse = csr_matrix((data,index,row_ptr),shape=(stop-start,len(symbols)))
        selected = sparse[:,chosen].toarray()
        if sd is None:
            if not np.all(data==np.floor(data)): raise ValueError("Expected raw RNA counts")
            totals.extend(sparse @ rna.astype(np.int64)); parsed=selected.astype(np.int64)
            clipped.extend([False]*len(selected)); ambiguous.extend([False]*len(selected))
            unexplained.extend([0]*len(selected))
        else:
            # In the Parse deposit X contains log(CP10K+1)/gene_sd, capped at 10.
            # Recover the one-UMI step independently in every cell before rounding.
            expanded = np.expm1(data*sd[index])
            units = np.where((data>=10.-1e-8)|(data<=0),np.inf,expanded)
            steps = np.minimum.reduceat(units, row_ptr[:-1])
            if not np.all(np.isfinite(steps)) or np.min(steps)<=0: raise ValueError("Missing one-UMI step")
            depth_error.extend(abs(steps * recorded_depth[start:stop] / 10000 - 1))
            cap = selected>=10.-1e-8
            real = np.expm1(selected*sd[chosen]) / steps[:,None]
            nearest = np.rint(real)
            bad = (abs(real-nearest)>.025)&~cap
            parsed = np.where(cap,np.ceil(real-1e-5),nearest).astype(np.int64)
            residual = np.zeros(len(selected),dtype=np.int64)
            if set(missing) & set(OTHER):
                if not sparse.has_canonical_format: raise ValueError('Expected distinct sorted features in each cell')
                per_entry = np.repeat(steps,np.diff(row_ptr))
                lower = np.floor(expanded/per_entry + 1e-7).astype(np.int64)
                residual = recorded_depth[start:stop] - np.add.reduceat(lower,row_ptr[:-1])
                detected = np.add.reduceat((data>0).astype(np.int64),row_ptr[:-1])
                absent_detected = recorded_genes[start:stop] - detected
                if np.any(absent_detected < 0): raise ValueError('Detected feature count exceeds reported gene count')
                # If all expressed genes are represented, every omitted feature is known to be zero.
                residual = np.where((absent_detected==0)&(residual>=0),0,residual)
            unexplained.extend(np.maximum(0,residual))
            clipped.extend(cap.any(axis=1)); ambiguous.extend(bad.any(axis=1) | (residual<0))
            totals.extend(recorded_depth[start:stop])
        full = np.zeros((len(parsed),len(GENES)),dtype=np.int64)
        full[:,positions] = parsed
        counts.extend(full)
    return (np.asarray(totals,dtype=np.int64),np.asarray(counts),np.asarray(clipped),np.asarray(ambiguous),
            depth_error,np.asarray(unexplained),missing)


def extract(path,study,zt):
    with h5py.File(path,"r") as f:
        if study=="GSE288579":
            m=f["matrix"]; feats=m["features"]
            symbols=strings(feats["name"]); rna=strings(feats["feature_type"])=="Gene Expression"
            barcodes=strings(m["barcodes"])
            suffix=np.array([int(b.rsplit("-",1)[1]) for b in barcodes])
            assert set(MULTI_TIME).issubset(set(suffix)) and set(suffix)<=set(range(1,9))
            times=np.array([MULTI_TIME.get(n,-1) for n in suffix])
        else:
            m=f["X"]
            assert m.attrs["encoding-type"]=="csr_matrix"
            symbols=strings(f["var/gene_name"]); rna=np.ones(len(symbols),bool)
            gene_ids = strings(f["var/gene_id"])
            arntl = (symbols == "Bmal1") & (gene_ids == "ENSMUSG00000055116")
            symbols[arntl] = "Arntl"
            barcodes=np.array([str(zt)+":"+b for b in strings(f["obs/bc_wells"])])
            times=np.full(len(barcodes),zt)
        tscp=f["obs/tscp_count"][:] if study=="GSE292219" else None
        reported_genes=f["obs/gene_count"][:] if study=="GSE292219" else None
        sd=f["var/std"][:] if study=="GSE292219" else None
        total,counts,clipped,ambiguous,depth_error,unexplained,missing=panel_arrays(m,symbols,rna,len(barcodes),sd,tscp,reported_genes)
    tbl=pd.DataFrame(counts,columns=GENES)
    tbl["total"]=total;tbl["barcode"]=barcodes;tbl["zt"]=times;tbl["panel_capped"]=clipped
    tbl["unmeasured_marker_upper"]=unexplained
    for gene in missing: tbl[gene]=pd.array([pd.NA]*len(tbl),dtype="Int64")
    tbl=tbl.loc[(tbl.total>=500)&(tbl.zt>=0)&~ambiguous].copy()
    expressed=(tbl[ELIGIBLE]>0).sum(axis=1)>=2
    positives=tbl[ELIGIBLE].sum(axis=1); negatives=tbl[OTHER].sum(axis=1)
    zero_gate=expressed & (positives>=3*(1+negatives))
    tbl["hepatocyte"]=expressed & (positives>=3*(1+negatives+tbl.unmeasured_marker_upper))
    with path.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    audit=dict(study=study,file=path.name,source_url=MULTI if study=="GSE288579" else PARSE[zt],file_sha256=digest,
               raw_barcodes=len(total),depth_eligible=len(tbl),marker_eligible=int(tbl.hepatocyte.sum()),
               capped_panel=int(tbl.panel_capped.sum()), ambiguous_panel=int(ambiguous.sum()),
               marker_eligible_uncapped=int((tbl.hepatocyte & ~tbl.panel_capped).sum()),
               absent_marker_symbols=" ".join(missing) or "none",marker_eligible_if_missing_zero=int(zero_gate.sum()),
               unit_depth_relative_error_median=np.median(depth_error) if depth_error else None,
               unit_depth_relative_error_max=max(depth_error) if depth_error else None,
               depth_source="Reported transcripts" if tscp is not None else "RNA feature sum")
    return tbl[["barcode","zt","total","hepatocyte","panel_capped","unmeasured_marker_upper",*GENES]],audit


def main(directory,download,only):
    records=[]
    manifest=HERE/"raw-manifest.csv"
    previous = pd.read_csv(manifest, keep_default_na=False) if manifest.exists() else pd.DataFrame()
    expected = dict(zip(previous.file, previous.file_sha256)) if len(previous) else {}
    for study,files in (("GSE288579",[(None,MULTI)]),("GSE292219",list(PARSE.items()))):
        if only and only!=study: continue
        frames=[]
        for time,url in files:
            path=directory/url.rsplit("/",1)[-1]
            if not path.exists() and download:
                import tempfile,urllib.request,shutil
                with tempfile.TemporaryDirectory(dir=directory) as staging:
                    tmp=Path(staging)/path.name
                    with urllib.request.urlopen(url,timeout=180) as response, tmp.open('wb') as out:
                        shutil.copyfileobj(response,out)
                    if path.name in expected:
                        with tmp.open('rb') as source:
                            if hashlib.file_digest(source,'sha256').hexdigest()!=expected[path.name]:
                                raise ValueError(f'Download checksum mismatch for {path.name}')
                    tmp.replace(path)
            frame,audit=extract(path,study,time)
            if path.name in expected and expected[path.name]!=audit['file_sha256']:
                raise ValueError(f'Original GEO checksum mismatch for {path.name}')
            frames.append(frame);records.append(audit)
        table=pd.concat(frames).sort_values(["zt","barcode"],kind="stable")
        assert table.barcode.is_unique and table.zt.nunique()==6
        common_positive=[g for g in ELIGIBLE if table[g].notna().all()]
        common_negative=[g for g in OTHER if table[g].notna().all()]
        table["shared_marker_hepatocyte"] = ((table[common_positive]>0).sum(axis=1)>=2) & (
            table[common_positive].sum(axis=1)>=3*(1+table[common_negative].sum(axis=1)))
        table.to_csv(HERE/(study+"-panel.csv.gz"),index=False,compression={"method":"gzip","mtime":0})
        print(study,len(table),"depth eligible;",int(table.hepatocyte.sum()),"marker eligible",flush=True)
    out=pd.DataFrame(records)
    if only and len(previous):
        out=pd.concat([previous.loc[previous.study!=only],out])
    out.sort_values(["study","file"]).to_csv(manifest,index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_directory",type=Path)
    parser.add_argument("--download",action="store_true",help="download any missing public GEO files")
    parser.add_argument("--study",choices=["GSE288579","GSE292219"])
    args=parser.parse_args();args.raw_directory.mkdir(parents=True,exist_ok=True)
    main(args.raw_directory,args.download,args.study)

