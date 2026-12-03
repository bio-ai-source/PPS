"""Quick checks of the shared routines (run before the long computations)."""
import time

import numpy as np

import common as cm


def main():
    archived = cm.load_schedules()
    rebuilt = cm.reconstruct_schedules()
    assert len(archived) == len(rebuilt) == 88
    for (label_a, times_a, _), (label_b, times_b) in zip(archived, rebuilt):
        assert label_a == label_b and np.allclose(times_a, times_b, atol=1e-15), (label_a, times_a, times_b)
    print("88 schedules reconstructed exactly from seed 20261125.")

    rng = np.random.default_rng(1)
    worst = 0.0
    for label, times, _ in archived[:6] + archived[-3:]:
        t = np.array(times)
        n = [cm.N_CELLS] * 3
        c = cm.weights(t, n)
        z, _ = cm.eigenbasis_moments(cm.radii(t), n, rng, 300)
        wk = c * z
        coarse = cm.profile_max(wk, t)
        fine_lattice = np.linspace(-2 * cm.W, 2 * cm.W, 2**18 + 1)
        fine = np.abs(wk @ np.exp(-2j * np.outer(t, fine_lattice))).max(axis=1)
        # the refined coarse maximum must not exceed the true supremum (up to fine-grid error)
        rel = (fine - coarse) / fine
        worst = max(worst, np.max(np.abs(rel)))
        print(f"{label:10s} max |fine - refined| / fine = {np.max(np.abs(rel)):.2e}; "
              f"in T units: {2 * np.max(np.abs(fine - coarse)):.2e}")
    # pathwise invariance: T(v) from rotated data equals T(0) from the eigenbasis draw
    label, times, _ = archived[-1]
    t = np.array(times)
    n = [cm.N_CELLS] * 3
    c = cm.weights(t, n)
    z0, _ = cm.eigenbasis_moments(cm.radii(t), n, rng, 2000)
    reference = cm.plr_statistic(z0, t, c, 0.0)
    for v in (-np.pi, -0.25 * np.pi, 0.75 * np.pi, np.pi):
        for phi in (0.0, 0.23, 1.3):
            rotated = cm.rotate(z0, t, v, phi)
            value = cm.plr_statistic(rotated, t, c, v)
            assert np.max(np.abs(value - reference)) < 1e-8, (v, phi, np.max(np.abs(value - reference)))
    print("Pathwise invariance of T(v) verified at 12 (rate, phase) pairs (max deviation < 1e-8).")
    start = time.perf_counter()
    z, _ = cm.eigenbasis_moments(cm.radii(t), n, rng, 20000)
    cm.plr_statistic(z, t, c, 0.0)
    print(f"20,000 statistics in {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
