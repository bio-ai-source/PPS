"""Plan visit times and cell budgets for destructive snapshot experiments.

The quantity behind every function is the phase-profiled separation (PPS): twice the
smallest Kullback-Leibler divergence between the snapshot laws of two rotation rates,
minimized over the unknown initial orientation. For Gaussian snapshots with matching spectra it gives universal
limits on rival exclusion and can be computed before an experiment from the
visit times, the cells per visit and a pilot estimate of the covariance anisotropy.
"""
from .allocation import AllocationCertificate, allocation_certificate
from .core import (RiskProxy, ZivZakai, angular_information, cells_needed, closest_kl,
                   directed_information, effective_information, exact_aliases, exclusion_cap,
                   local_minima, np_power, pair_certificate, psi_needed, risk_proxy, separation,
                   tv_bound, unambiguous_pairs, ziv_zakai)
from .design import (Design, evaluate, lattice_schedules, ou_anisotropy, search,
                     table_anisotropy, table_weights)
from .finite_budget import forecast_joint_success, geometry_scores, pilot_arc_draws
from .pilot import directed_pilot_profile, pilot_profile

__version__ = "1.0.0"
