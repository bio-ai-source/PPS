"""Check the sampling approximation at the boundary and under a constant mean."""
import json
import numpy as np
import pandas as pd
from transfer import HERE, compatible

def main():
    allowance = json.loads((HERE/"offset-wald-model.json").read_text())["relative_shape_allowance"]
    rng = np.random.default_rng(781295); nrep=10000; rows=[]
    for times in (np.array([2,10,18]),np.array([2,6,18])):
        wave = np.exp(1j*np.deg2rad(15)*times)
        wave -= wave.mean(); wave /= np.linalg.norm(wave)
        v = np.array([1.,-1.,0.],dtype=complex)
        v -= wave*np.vdot(wave,v); v /= np.linalg.norm(v)
        boundary = wave*np.sqrt(1-allowance**2) + allowance*v
        for budget in (300,600):
            for heterogeneous in (False,True):
                cov = np.broadcast_to(np.eye(2),(3,2,2)).copy()
                if heterogeneous:
                    cov[0] = [[.7,.2],[.2,1.6]];cov[2]=[[2.1,-.45],[-.45,.9]]
                n=np.full(3,budget//3)
                noise=np.einsum("kij,rkj->rki",np.linalg.cholesky(cov/n[:,None,None]),
                                rng.standard_normal((nrep,3,2)))
                err=noise[...,0]+1j*noise[...,1]
                for case, signal, rate in (("Shape boundary",boundary,15.),("Constant",np.zeros(3),0.)):
                    keep=compatible("Profiled origin, Wald",signal+err,cov,n,times,np.array([rate]),0,allowance)
                    rows.append(dict(times=" ".join(map(str,times)),budget=budget,heterogeneous=int(heterogeneous),
                                     case=case,draws=nrep,retention=keep.mean()))
    pd.DataFrame(rows).to_csv(HERE/"boundary-check.csv",index=False,float_format="%.12g")

if __name__=="__main__":
    main()

