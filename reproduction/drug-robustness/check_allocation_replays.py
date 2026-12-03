"""Verify paired allocation outcomes against the original equal-count procedure."""
import pathlib,sys,numpy as np,csv,gzip
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import replay_allocations as a
from plr_bootstrap import plr_sets
z0=a.dr.load_groups()['drug'];z=a.dr.complex_matrix([z0[k] for k in sorted(z0)],a.dr.START+a.dr.SPAN+1)
ref=a.dr.span_rate(z,a.FRAMES)
r=np.random.default_rng(791342)
orders=np.argsort(r.random((8,len(z))),axis=1)[:,:72];u=r.random((8,199,3,32))
assert all(len(set(row))==72 for row in orders)
class FixedStream:
 def integers(self,n,size):
  assert size==(8,199,3,24)
  return np.floor(n*u[:,:,:,:n]).astype(int)
v=np.stack([z[orders[:,i*24:(i+1)*24],a.dr.START+t] for i,t in enumerate(a.FRAMES)],axis=1)
kept, both,_=plr_sets(v,a.TIMES,ref,FixedStream());new=a.evaluate(z,orders,u,a.COUNTS[0],ref)
assert np.array_equal(kept,new[:,0]) and np.array_equal(both,new[:,2])
with gzip.open(HERE/'results/allocation-replay-events.csv.gz','rt') as f: x=np.loadtxt(f,skiprows=1,delimiter=',')[:,1:].reshape(2000,3,3)
assert np.all((x[:,:,0]*x[:,:,1])==x[:,:,2])
assert np.array_equal(x.sum(axis=0),[[1964,1988,1952],[1984,1994,1978],[1979,1989,1968]])
print('Native equal allocation and generalized implementation agree event-by-event for identical draws and bootstrap uniforms. 6,000 stored replay outcomes reconcile.')
