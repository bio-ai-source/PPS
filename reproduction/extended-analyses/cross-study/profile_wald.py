"""Delta-method test of a normalized lack-of-fit with a nested common-mean check."""
import numpy as np
from scipy.stats import chi2

def accepts_shape(z, variance, times, rates, allowance):
    # Test the common mean by GLS before evaluating any nonzero-amplitude signal.
    xy = np.stack((z.real,z.imag),axis=-1)
    scale = np.maximum(np.trace(variance,axis1=-2,axis2=-1),np.finfo(float).tiny)
    stable = variance + (1e-12*scale)[...,None,None] * np.eye(2)
    precision = np.linalg.inv(stable)
    combined = precision.sum(axis=-3)
    rhs = np.einsum("...kij,...kj->...i",precision,xy)
    common = np.linalg.solve(combined, rhs[...,None])[...,0]
    deviation = xy-common[...,None,:]
    q = np.einsum("...ki,...kij,...kj->...",deviation,precision,deviation)
    constant = q <= chi2.ppf(.95, 2*(len(times)-1))
    centred = z-z.mean(axis=-1,keepdims=True)
    length = np.sqrt((abs(centred)**2).sum(axis=-1))
    unit_y = centred / np.maximum(length[...,None],1e-15)
    values = []
    for rate in rates:
        wave = np.exp(1j*np.deg2rad(rate)*times)
        wave -= wave.mean()
        norm = np.linalg.norm(wave)
        if norm<1e-8:
            values.append(constant)
            continue
        wave /= norm
        amplitude = np.einsum("...k,k->...",centred,wave.conj())
        residual = centred - amplitude[...,None]*wave
        norm_r = np.sqrt((abs(residual)**2).sum(axis=-1))
        margin = norm_r - allowance * length
        gradient = residual / np.maximum(norm_r[...,None],1e-15) - allowance*unit_y
        grad_xy = np.stack((gradient.real,gradient.imag),axis=-1)
        se = np.sqrt(np.maximum(np.einsum("...ki,...kij,...kj->...",grad_xy,variance,grad_xy),0))
        values.append(constant | (margin <= 1.95996398454 * se + 1e-10))
    return np.stack(values,axis=-1)

