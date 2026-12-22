"""Regression checks for finite-budget angular projection and rate aliasing."""
from itertools import product
import numpy as np

from ppsdesign import forecast_joint_success, pilot_arc_draws
from ppsdesign.finite_budget import PilotArcs


def test_full_rate_set_against_independent_lift_enumeration():
    rng = np.random.default_rng(409)
    times = np.array([0.,2.,7.])
    angles = rng.uniform(-.5,.5,(3,80))
    widths = rng.uniform(.005,.5,(3,80))
    widths[0,::3] = .5
    bank = PilotArcs(np.array([50]), angles[None], widths[None], np.ones(3))
    hits = 0
    for c,w in zip(angles.T,widths.T):
        pieces = []
        for j,k in product(range(-3,4),range(-6,7)):
            a=c+[0,j,k]
            lo,hi=-.5,.5
            for u,v in ((0,1),(0,2),(1,2)):
                lo=max(lo,(a[v]-a[u]-w[v]-w[u])/(times[v]-times[u]))
                hi=min(hi,(a[v]-a[u]+w[v]+w[u])/(times[v]-times[u]))
            if lo<=hi: pieces.append((lo,hi))
        contains=lambda rate:any(lo<=rate<=hi for lo,hi in pieces)
        hits+=int(contains(0) and not contains(1/3) and all(a>=-.32 and b<=.32 for a,b in pieces))
    actual=forecast_joint_success(bank,times,[[0,1,2]],[[50,50,50]],0.,[60.],180.,0.,
                                  domain=(-90.,90.),confinement=(-57.6,57.6))
    assert actual[0]==hits/len(angles.T)


def test_exact_alias_survives_an_arbitrary_fixed_shape():
    bank=pilot_arc_draws([1+1j,2-1j,-1+1j],np.tile(np.eye(2),(3,1,1)),[30],64,122)
    p=forecast_joint_success(bank,[0.,3.,6.],[[0,1,2]],[[30,30,30]],-12.,[48.],180.,7.,[1.,11.,-9.])
    assert p[0]==0.
