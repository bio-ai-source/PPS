"""The package must reproduce the values reported in the manuscript."""
import numpy as np
import pytest

import ppsdesign as pd


def fig2(times):
    times = np.array(times, float)
    rho = 0.2 * np.exp(-2 * times)               # lambda = 1, epsilon = 0.2, sigma^2 = 0
    return times, rho, pd.angular_information(np.full(3, 8000), rho)


def benchmark(times, n=1600):
    times = np.array(times, float)
    rho = 0.18 * np.exp(-2 * 0.9 * times)
    return times, rho, pd.angular_information(np.full(len(times), n), rho)


def test_local_information_and_alias_divergences():
    expected = {(0, .5, 1): 59.0, (0, 1, 1.01): 44.9, (0, .29, .73): 55.4}
    for times, value in expected.items():
        t, _, q = fig2(times)
        assert pd.effective_information(t, q) == pytest.approx(value, abs=0.05)
    t, _, q = fig2((0, 1, 1.01))
    assert pd.closest_kl(np.array([np.pi]), t, q)[0] == pytest.approx(0.011, abs=5e-4)
    t, _, q = fig2((0, .29, .73))
    assert pd.closest_kl(np.array([np.pi]), t, q)[0] == pytest.approx(135.7, abs=0.05)


def test_pair_certificate():
    t, _, q = fig2((0, .29, .73))
    assert pd.pair_certificate(t, q, 2 * np.pi) == pytest.approx(7.17, abs=0.005)


def test_timing_conflict_values():
    gap = np.array([3 * np.pi])
    for times, value in (((0, 1/6, 2/3, 1), 57.93), ((0, 1/3, 1/2, 1), 17.23),
                         ((0, 1/3, 5/6, 1), 5.17)):
        t, _, q = benchmark(times)
        assert pd.closest_kl(gap, t, q)[0] == pytest.approx(value, abs=0.005)


def test_equal_spacing_alias_and_quarter_floor():
    t, _, q = benchmark((0, 1/3, 2/3, 1))
    aliases = pd.exact_aliases(t, q, 4 * np.pi)
    assert np.any(np.isclose(aliases, 3 * np.pi, atol=1e-6))
    proxy = pd.risk_proxy(t, q, 4 * np.pi)
    assert proxy.large_error == pytest.approx(0.25, abs=1e-6)


def test_lattice_preserves_exact_thirds():
    times, = pd.lattice_schedules(0, 1, 1/24, 4, min_gap=1/3)
    _, rho, q = benchmark(times)
    np.testing.assert_allclose(pd.exact_aliases(times, q, 4*np.pi), [3*np.pi])
    assert pd.cells_needed(times, rho, 3*np.pi)[0] == np.inf


def test_alias_on_risk_threshold_is_counted_once():
    q = pd.angular_information([100]*3, [0.6]*3)
    for width in (np.pi, np.nextafter(np.pi, np.inf)):
        risk = pd.risk_proxy([0, 3, 6], q, width, large_error=np.pi/3)
        assert risk.large_error == pytest.approx(1.0)
        np.testing.assert_allclose(risk.minima[risk.minima_psi < 1e-9], np.arange(1, 4)*np.pi/3)


@pytest.mark.parametrize("rigorous", [True, False])
def test_off_grid_alias_sets_the_large_error_floor(rigorous):
    q = pd.angular_information([100]*3, [0.6]*3)
    risk = pd.ziv_zakai([0, 3, 6], q, np.pi, large_error=np.pi/6, rigorous=rigorous)
    assert risk.large_error == pytest.approx(2/3)


def test_cell_counts():
    t, rho, _ = fig2((0, .29, .73))
    total, per_visit = pd.cells_needed(t, rho, np.pi, power=0.8)
    assert per_visit.max() == 183                 # exact Neyman-Pearson count in the manuscript
    _, tv_visit = pd.cells_needed(t, rho, np.pi, power=0.8, method="cap")
    assert tv_visit.max() == 98                   # Theorem 2 total-variation bound
    _, refl_visit = pd.cells_needed(t, rho, np.pi, power=0.8, method="reflection")
    assert refl_visit.max() == 141                # Theorem 2 reflection bound
    t, rho, _ = fig2((0, 1, 1.01))
    total, per_visit = pd.cells_needed(t, rho, np.pi, power=0.8)
    assert 2.0e6 < per_visit.max() < 2.6e6       # manuscript: 2,260,916 (exact law)
    _, tv_visit = pd.cells_needed(t, rho, np.pi, power=0.8, method="cap")
    assert tv_visit.max() == 1_209_241
    _, refl_visit = pd.cells_needed(t, rho, np.pi, power=0.8, method="reflection")
    assert refl_visit.max() == 1_748_996
    t, rho, _ = benchmark((0, 1/3, 2/3, 1))
    total, _ = pd.cells_needed(t, rho, 3 * np.pi)
    assert total == np.inf


@pytest.mark.parametrize(("method", "counts"), [("np", [15, 2]), ("reflection", [12, 2]), ("cap", [8, 1])])
def test_unequal_budget_rounds_each_visit_once(method, counts):
    times, rho, gap = [0, 1], [0.7, 0.7], np.pi / 2
    total, per_visit = pd.cells_needed(times, rho, gap, fractions=[9, 1], method=method)
    assert (total, per_visit.tolist()) == (sum(counts), counts)
    assert pd.separation(gap, times, pd.angular_information(per_visit, rho)) >= pd.psi_needed(method=method)


def test_search_runs_and_ranks():
    candidates = pd.lattice_schedules(0, 1, 1 / 24, 4, min_gap=2 / 24)
    assert len(candidates) == 190
    found = pd.search(candidates, 6400, pd.ou_anisotropy(0.18, 0.9), 4 * np.pi,
                      objective="maximin", band=(np.pi / 2, 4 * np.pi), top=3)
    ticks = np.round(found[0].times * 24).astype(int).tolist()
    assert ticks == [0, 8, 12, 24]               # targeted PPS of the manuscript
