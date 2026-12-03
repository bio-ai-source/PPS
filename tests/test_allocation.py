import itertools

import numpy as np
import unittest

import ppsdesign as pd


class TestAllocation(unittest.TestCase):
    def test_certificate_bounds_every_allocation_and_its_outside_subset(self):
        times = [0.5, 4/3, 1.5]
        weights = [32.26046489047341, 24.86782364763247, 27.60606113635546]
        result = pd.allocation_certificate(times, weights, np.pi/3, [34, 0, 38])
        np.testing.assert_allclose(result.score, 7.4454440654, atol=1e-10)
        np.testing.assert_allclose(result.upper_bound, 7.4455950706, rtol=0, atol=1e-7)
        assert result.outside_support_upper_bound < result.score
        for i in range(73):
            for j in range(73-i):
                counts = np.array([i, j, 72-i-j])
                score = pd.separation(np.pi/3, times, counts*weights) / 72
                assert score <= result.upper_bound + 1e-12
                if j:
                    assert score <= result.outside_support_upper_bound + 1e-12


    def test_box_is_attained_at_its_lower_corner_and_three_visits_can_be_necessary(self):
        times = [0, 1, 2]
        lower = [1, 1, 1]
        upper = [2, 3, 4]
        result = pd.allocation_certificate(times, lower, np.pi/3, [4, 4, 4], upper_weights=upper)
        np.testing.assert_allclose(result.score, 0.5)
        np.testing.assert_allclose(result.upper_bound, 0.5)
        assert result.outside_support_upper_bound is None
        for corner in itertools.product(*zip(lower, upper)):
            assert pd.separation(np.pi/3, times, corner)/3 >= result.score - 1e-12


    def test_degenerate_inputs_and_user_supplied_witness(self):
        isotropic = pd.allocation_certificate([0, 1], [0, 0], 1., [2, 0])
        assert isotropic.score == isotropic.upper_bound == isotropic.outside_support_upper_bound == 0
        zero_gap = pd.allocation_certificate([0, 1], [5, 1], 0., [1, 1], dual=[1, 0])
        assert zero_gap.score == zero_gap.upper_bound == 0
        for args in [([1, -2], 0., [2, 0], {}), ([1, 2], [0., 1.], [2, 0], {}),
                     ([1, 2], 0., [0, 0], {}), ([1, 2], 0., [1.5, 2], {}),
                     ([1, 2], 0., [2, 0], {"upper_weights": [1, 1]}),
                     ([1, 2], 0., [2, 0], {"dual": [1, 1]})]:
            weights, gap, counts, keywords = args
            with self.assertRaises(ValueError):
                pd.allocation_certificate([0, 1], weights, gap, counts, **keywords)

    def test_search_apportions_the_budget_before_scoring(self):
        times = [0, 0.25, 1]
        rho = np.array([0.4, 0.3, 0.2])
        model = lambda t: rho
        gap = 0.9
        for mode in ("equal", "optimize"):
            result, = pd.search([times], 7, model, 1.0, objective="maximin", band=(gap, gap),
                                allocation=mode, min_fraction=0.2)
            assert sum(result.counts) == 7
            assert np.min(result.counts) >= 2
            expected = pd.separation(gap, times, pd.angular_information(result.counts, rho))
            np.testing.assert_allclose(result.loss, -expected)

    def test_weak_signals_and_near_aliases_have_finite_budgets(self):
        finite, counts = pd.cells_needed([0, 1], [1e-10, 1e-10], np.pi/2)
        assert finite > np.iinfo(np.int64).max
        assert finite == sum(counts) and all(x > 0 for x in counts)
        near, _ = pd.cells_needed([0, 1, 1+1e-7], [0.2]*3, np.pi)
        assert near < np.inf
        alias, _ = pd.cells_needed([0, 1], [0.2, 0.2], np.pi)
        assert alias == np.inf

    def test_isotropic_or_one_time_recovers_no_information_bayes_risk(self):
        for weights in ([0, 0, 0], [1, 0, 0]):
            risk = pd.risk_proxy([0, 1, 2], weights, 6., large_error=1.)
            assert risk.mse == 3.
            np.testing.assert_allclose(risk.large_error, 2/3)
            assert np.isinf(risk.local_mse)

    def test_aliases_use_geometry_and_rigorous_grid_evaluation_stays_below_truth(self):
        # The times are commensurate with first common alias above the range.
        assert len(pd.exact_aliases([0, 1, 1+1e-7], [1e-12]*3, 2*np.pi)) == 0
        np.testing.assert_allclose(pd.exact_aliases([0, 1, 2], [1e-12]*3, 2*np.pi),
                                   [np.pi, 2*np.pi])
        bound = pd.ziv_zakai([0, 1], [0, 0], 6., large_error=1.01, rigorous=True)
        assert 0 < bound.mse <= 3.
        assert 0 < bound.large_error <= 1-2*1.01/6.
