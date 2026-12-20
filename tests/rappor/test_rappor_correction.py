"""Bloom-filter RAPPOR, stage 2: compatibility matrix, the five second-moment matrices, randomized retention,
budget-matched controls, spectral measurements and the separation of ground truth from detector-visible data."""
import inspect
import itertools
import os
import tempfile
import unittest

import numpy as np

from attacker_detector.frequency_oracles.studies.rappor import correction_validation as rappor_correction_validation
from attacker_detector.frequency_oracles.studies.rappor import validation as rappor_validation
from attacker_detector.frequency_oracles.generation import rappor_correction as RC
from attacker_detector.frequency_oracles.generation import rappor_run
from attacker_detector.frequency_oracles.protocols import rappor, theory
from attacker_detector.frequency_oracles.protocols.rappor import PILOT, RapporConfig

SMALL = RapporConfig(d=12, B=16, h=2, C=3)           # every kind of pair occurs, small enough to loop over
TINY = RapporConfig(d=3, B=6, h=2, C=2)              # all 2^6 reports can be enumerated


def genuine_reports(config, n, seed=5, dataset='zipf'):
    population = rappor_run.simulate_population(config, n, rappor_run.synthetic_prior(dataset, config.d), seed)
    run = rappor_run.simulate_run(population)
    return run.visible.reports, run.visible.cohorts, run


def read_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


def report_probabilities(bloom, p1, p0):
    """Every report of len(bloom) bits with its exact probability given the Bloom bits."""
    reports = np.array(list(itertools.product((0, 1), repeat=len(bloom))))
    one = np.where(bloom == 1, p1, p0)
    return reports, np.prod(np.where(reports == 1, one, 1 - one), axis=1)


class CompatibilityMatrix(unittest.TestCase):
    def test_matches_a_direct_search_over_the_dictionary(self):
        comp, enc = RC.compatibility(SMALL), rappor.encoding(SMALL)
        for c in range(SMALL.C):
            for i in range(SMALL.B):
                for j in range(SMALL.B):
                    shared = sum(int(enc.A[c, x, i] and enc.A[c, x, j]) for x in range(SMALL.d))
                    self.assertEqual(comp.G[c, i, j], shared)
                    self.assertEqual(comp.M[c, i, j], int(i != j and shared == 0))

    def test_symmetric_binary_with_zero_diagonal(self):
        for config in (SMALL, PILOT):
            comp = RC.compatibility(config)
            self.assertTrue(np.issubdtype(comp.G.dtype, np.integer) and comp.G.dtype.itemsize >= 4)
            for c in range(config.C):
                np.testing.assert_array_equal(comp.M[c], comp.M[c].T)
                self.assertFalse(np.diag(comp.M[c]).any())
                self.assertTrue(np.isin(comp.M[c], (0, 1)).all())

    def test_no_genuine_encoding_survives_the_mask(self):
        comp, enc = RC.compatibility(PILOT), rappor.encoding(PILOT)
        for c in range(PILOT.C):
            for b in enc.A[c]:
                self.assertFalse((comp.M[c] * np.outer(b, b)).any())

    def test_pair_counts_reproduce_stage_one(self):
        for config in (SMALL, PILOT):
            checks = RC.check_compatibility(RC.compatibility(config))
            self.assertEqual(len(checks), config.C)
            for check in checks:
                self.assertTrue(check['symmetric'] and check['zero_diagonal'] and check['binary'])
                self.assertTrue(check['retained_pairs_incompatible_with_every_item'])
                self.assertTrue(check['matches_stage1'])
                self.assertEqual(check['eligible_pairs'] + check['compatible_pairs'],
                                 config.B * (config.B - 1) // 2)
        self.assertEqual(RC.check_compatibility(RC.compatibility(PILOT))[0]['eligible_pairs'], 7882)

    def test_cached_by_the_complete_configuration(self):
        self.assertIs(RC.compatibility(SMALL), RC.compatibility(RapporConfig(d=12, B=16, h=2, C=3)))
        other = RC.compatibility(RapporConfig(d=12, B=16, h=2, C=3, hash_key=1))
        self.assertIsNot(RC.compatibility(SMALL), other)
        self.assertFalse(np.array_equal(RC.compatibility(SMALL).M, other.M))
        with self.assertRaises(ValueError):
            RC.compatibility(SMALL).M[0, 0, 1] = 1            # shared cache entries are read-only

    def test_masking_is_elementwise(self):
        rng = np.random.default_rng(0)
        second = rng.normal(size=(SMALL.B, SMALL.B))
        mask = RC.compatibility(SMALL).M[1]
        corrected = RC.compatibility_corrected(second, mask)
        np.testing.assert_array_equal(corrected[mask == 1], second[mask == 1])
        self.assertFalse(corrected[mask == 0].any())
        self.assertFalse(np.allclose(corrected, mask.astype(float) @ second))     # not a matrix product


class GenuineExpectation(unittest.TestCase):
    def test_pair_moment_is_exact_for_every_item(self):
        """Enumerate all reports of every item: E[(Y_i - p0)(Y_j - p0) | item] = delta^2 b_i b_j."""
        eff, enc = TINY.effective, rappor.encoding(TINY)
        off_diagonal = ~np.eye(TINY.B, dtype=bool)
        for c in range(TINY.C):
            for bloom in enc.A[c]:
                reports, probability = report_probabilities(bloom, eff.p1, eff.p0)
                z = reports - eff.p0
                moment = np.einsum('r,ri,rj->ij', probability, z, z)
                expected = theory.rappor_pair_moment(bloom[:, None], bloom[None, :], eff.delta)
                np.testing.assert_allclose(moment[off_diagonal], expected[off_diagonal], atol=1e-14)

    def test_corrected_matrix_has_exact_zero_expectation_for_any_prior(self):
        eff, enc, comp = TINY.effective, rappor.encoding(TINY), RC.compatibility(TINY)
        for prior in (np.full(TINY.d, 1 / TINY.d), np.array([0.7, 0.2, 0.1])):
            for c in range(TINY.C):
                self.assertGreater(comp.eligible_pair_count(c), 0)
                second = np.zeros((TINY.B, TINY.B))
                mean = np.zeros(TINY.B)
                for x, bloom in enumerate(enc.A[c]):
                    reports, probability = report_probabilities(bloom, eff.p1, eff.p0)
                    z = reports - eff.p0
                    second += prior[x] * np.einsum('r,ri,rj->ij', probability, z, z)
                    mean += prior[x] * probability @ reports
                corrected = RC.compatibility_corrected(second, comp.M[c])
                np.testing.assert_allclose(corrected, 0.0, atol=1e-14)
                # the uncorrected moment is delta^2 A^T diag(prior) A off the diagonal: not zero
                a = enc.A[c].astype(float)
                expected = eff.delta ** 2 * a.T @ np.diag(prior) @ a
                off_diagonal = ~np.eye(TINY.B, dtype=bool)
                np.testing.assert_allclose(second[off_diagonal], expected[off_diagonal], atol=1e-14)
                self.assertGreater(np.abs(second[comp.compatible_mask(c)]).min(), 1e-4)
                # the ordinary covariance is not zero on eligible pairs: -delta^2 f_i f_j with f = A^T prior
                covariance = second - np.outer(mean - eff.p0, mean - eff.p0)
                frequency = a.T @ prior
                iu, ju = comp.pairs(c)
                np.testing.assert_allclose(covariance[iu, ju], -eff.delta ** 2 * frequency[iu] * frequency[ju],
                                           atol=1e-14)

    def test_centring_uses_the_theoretical_background(self):
        reports = np.array([[1, 0, 1, 1], [1, 1, 0, 1], [1, 0, 0, 1]], dtype=np.uint8)
        p0 = 0.375
        z = reports - p0
        np.testing.assert_allclose(RC.background_second_moment(reports, p0), z.T @ z / 3)
        # position 0 is one in every report: its empirical covariance vanishes, its background moment does not
        self.assertAlmostEqual(RC.empirical_covariance(reports)[0, 3], 0.0)
        self.assertAlmostEqual(RC.background_second_moment(reports, p0)[0, 3], (1 - p0) ** 2)

    def test_simulated_genuine_reports_average_to_zero_on_eligible_pairs(self):
        reports, cohorts, _ = genuine_reports(PILOT, 8192)
        matrices = RC.second_moment_matrices(reports, cohorts, PILOT, seed=1, methods=('E3',))
        comp = RC.compatibility(PILOT)
        second = PILOT.effective.p0 * (1 - PILOT.effective.p0)
        for c in range(PILOT.C):
            values = matrices['E3'][c][comp.pairs(c)]
            noise = second / np.sqrt((cohorts == c).sum())            # sd of one entry
            self.assertLess(abs(values.mean()), 6 * noise / np.sqrt(len(values)) * 3)
            self.assertAlmostEqual(np.sqrt((values ** 2).mean()) / noise, 1.0, delta=0.05)


class Matrices(unittest.TestCase):
    def setUp(self):
        self.reports, self.cohorts, _ = genuine_reports(SMALL, 90)
        self.comp = RC.compatibility(SMALL)
        self.p0 = SMALL.effective.p0

    def test_against_a_plain_loop(self):
        seed = 11
        got = RC.second_moment_matrices(self.reports, self.cohorts, SMALL, seed=seed, chunk_rows=7)
        for c in range(SMALL.C):
            y = self.reports[self.cohorts == c].astype(float)
            n, bits = y.shape
            mean = y.mean(axis=0)
            e1, e2 = np.zeros((bits, bits)), np.zeros((bits, bits))
            for u in range(n):
                for i in range(bits):
                    for j in range(bits):
                        e1[i, j] += (y[u, i] - mean[i]) * (y[u, j] - mean[j]) / (n - 1)
                        e2[i, j] += (y[u, i] - self.p0) * (y[u, j] - self.p0) / n
            np.testing.assert_allclose(got['E1'][c], e1, atol=1e-12)
            np.testing.assert_allclose(got['E2'][c], e2, atol=1e-12)
            np.testing.assert_allclose(got['E3'][c], e2 * self.comp.M[c], atol=1e-12)
            iu, ju = self.comp.pairs(c)
            for method, pi in RC.RETENTION.items():
                keep = RC.retention_stream(seed, method, c).random((n, len(iu)), dtype=np.float32) < pi
                reference = np.zeros((bits, bits))
                for u in range(n):
                    for k, (i, j) in enumerate(zip(iu, ju)):
                        if keep[u, k]:
                            reference[i, j] += (y[u, i] - self.p0) * (y[u, j] - self.p0) / pi / n
                            reference[j, i] = reference[i, j]
                np.testing.assert_allclose(got[method][c], reference, atol=1e-6)

    def test_randomized_matrices_are_symmetric_and_masked(self):
        got = RC.second_moment_matrices(self.reports, self.cohorts, SMALL, seed=2)
        for method in RC.RETENTION:
            for c in range(SMALL.C):
                np.testing.assert_array_equal(got[method][c], got[method][c].T)
                self.assertFalse(got[method][c][self.comp.M[c] == 0].any())

    def test_full_retention_is_the_deterministic_correction(self):
        y = self.reports[self.cohorts == 0]
        kept_all = RC.randomized_corrected(y, self.p0, self.comp.pairs(0), 1.0, np.random.default_rng(0))
        second = RC.background_second_moment(y, self.p0)
        np.testing.assert_allclose(kept_all, RC.compatibility_corrected(second, self.comp.M[0]), atol=1e-6)
        with self.assertRaises(ValueError):
            RC.randomized_corrected(y, self.p0, self.comp.pairs(0), 0.0, np.random.default_rng(0))

    def test_retention_acts_on_centred_products_and_ignores_the_reports(self):
        pairs = self.comp.pairs(0)
        zeros = np.zeros((1, SMALL.B), dtype=np.uint8)                 # centred product p0^2, never dropped as a bit
        values = RC.randomized_corrected(zeros, self.p0, pairs, 0.5, np.random.default_rng(3))[pairs]
        self.assertTrue(np.all(np.isclose(values, 0.0) | np.isclose(values, self.p0 ** 2 / 0.5, atol=1e-6)))
        self.assertTrue(0 < np.isclose(values, 0.0).sum() < len(values))
        # the same stream keeps the same (user, pair) cells whatever the reports are
        ones = np.ones((40, SMALL.B), dtype=np.uint8)
        kept_zero = RC.randomized_corrected(np.zeros_like(ones), self.p0, pairs, 0.5, np.random.default_rng(9))
        kept_one = RC.randomized_corrected(ones, self.p0, pairs, 0.5, np.random.default_rng(9))
        np.testing.assert_allclose(kept_one[pairs] / (1 - self.p0) ** 2, kept_zero[pairs] / self.p0 ** 2, rtol=1e-5)

    def test_randomized_correction_is_unbiased(self):
        y = self.reports[self.cohorts == 1]
        pairs = self.comp.pairs(1)
        target = RC.compatibility_corrected(RC.background_second_moment(y, self.p0), self.comp.M[1])[pairs]
        z = y.astype(float) - self.p0
        product_squares = ((z[:, pairs[0]] * z[:, pairs[1]]) ** 2).sum(axis=0) / len(y) ** 2
        for method, pi in RC.RETENTION.items():
            rng = np.random.default_rng(21)
            draws = np.stack([RC.randomized_corrected(y, self.p0, pairs, pi, rng)[pairs] for _ in range(600)])
            sd = np.sqrt(product_squares * (1 / pi - 1))                # of one draw, reports fixed
            z_scores = (draws.mean(axis=0) - target) / (sd / np.sqrt(len(draws)))
            self.assertLess(np.abs(z_scores).max(), 4.5)
            self.assertAlmostEqual(z_scores.std(), 1.0, delta=0.15)
            np.testing.assert_allclose(draws.var(axis=0, ddof=1).mean(), (sd ** 2).mean(), rtol=0.05)

    def test_variance_inflation(self):
        np.testing.assert_allclose(theory.rappor_retention_variance(1.0, 0.0, 1.0), 1.0)
        np.testing.assert_allclose(theory.rappor_retention_variance(1.0, 0.0, 0.75), 4 / 3)
        np.testing.assert_allclose(theory.rappor_retention_variance(1.0, 0.0, 0.5), 2.0)
        np.testing.assert_allclose(theory.rappor_retention_variance(2.0, 1.0, 0.5), 3.0)
        with self.assertRaises(ValueError):
            theory.rappor_retention_variance(1.0, 0.0, 0.0)
        # per-user variance of the kept, reweighted product on simulated genuine reports
        reports, cohorts, _ = genuine_reports(PILOT, 4096, seed=8)
        comp, p0 = RC.compatibility(PILOT), PILOT.effective.p0
        y = reports[cohorts == 0]
        z = y.astype(np.float32) - np.float32(p0)
        pairs = comp.pairs(0)
        everyone = np.ones((1, len(y)), dtype=bool)
        base = ((z[:, pairs[0]].astype(float) * z[:, pairs[1]]) ** 2).mean()
        for pi, expected in ((0.75, 4 / 3), (0.5, 2.0)):
            _, squares = RC.randomized_pair_sums([(z, everyone)], pairs, pi, np.random.default_rng(1), squares=True)
            self.assertAlmostEqual((squares[0][0] / len(y)).mean() / base, expected, delta=0.01)

    def test_chunk_size_does_not_change_the_result(self):
        a = RC.second_moment_matrices(self.reports, self.cohorts, SMALL, seed=4, chunk_rows=5)
        b = RC.second_moment_matrices(self.reports, self.cohorts, SMALL, seed=4, chunk_rows=1000)
        for method in RC.METHODS:
            np.testing.assert_allclose(a[method], b[method], atol=1e-7)

    def test_reproducible_from_the_seed_with_separate_streams(self):
        a = RC.second_moment_matrices(self.reports, self.cohorts, SMALL, seed=4)
        b = RC.second_moment_matrices(self.reports, self.cohorts, SMALL, seed=4)
        c = RC.second_moment_matrices(self.reports, self.cohorts, SMALL, seed=5)
        for method in RC.METHODS:
            np.testing.assert_array_equal(a[method], b[method])
        for method in RC.RETENTION:
            self.assertFalse(np.array_equal(a[method], c[method]))
        for method in ('E1', 'E2', 'E3'):
            np.testing.assert_array_equal(a[method], c[method])
        first = RC.retention_stream(4, 'E4', 0).random(8)
        self.assertFalse(np.array_equal(first, RC.retention_stream(4, 'E5', 0).random(8)))
        self.assertFalse(np.array_equal(first, RC.retention_stream(4, 'E4', 1).random(8)))

    def test_cohorts_are_isolated(self):
        base = RC.second_moment_matrices(self.reports, self.cohorts, SMALL, seed=6)
        changed = self.reports.copy()
        changed[self.cohorts != 1] = 1 - changed[self.cohorts != 1]           # every other cohort altered
        other = RC.second_moment_matrices(changed, self.cohorts, SMALL, seed=6)
        alone = RC.cohort_matrices(self.reports[self.cohorts == 1], self.p0, self.comp, 1, seed=6)
        for method in RC.METHODS:
            np.testing.assert_array_equal(base[method][1], other[method][1])
            np.testing.assert_array_equal(base[method][1], alone[method])
            self.assertFalse(np.array_equal(base[method][0], other[method][0]))
            self.assertEqual(base[method].shape, (SMALL.C, SMALL.B, SMALL.B))

    def test_row_order_does_not_matter_for_the_deterministic_matrices(self):
        order = np.random.default_rng(1).permutation(len(self.reports))
        a = RC.second_moment_matrices(self.reports, self.cohorts, SMALL, methods=('E1', 'E2', 'E3'))
        b = RC.second_moment_matrices(self.reports[order], self.cohorts[order], SMALL, methods=('E1', 'E2', 'E3'))
        for method in a:
            np.testing.assert_allclose(a[method], b[method], atol=1e-12)

    def test_small_and_empty_cohorts(self):
        empty = np.zeros((0, SMALL.B), dtype=np.uint8)
        for matrix in RC.cohort_matrices(empty, self.p0, self.comp, 0, seed=0).values():
            self.assertEqual(matrix.shape, (SMALL.B, SMALL.B))
            self.assertTrue(np.isnan(matrix).all())
        single = RC.cohort_matrices(self.reports[:1], self.p0, self.comp, 0, seed=0)
        self.assertTrue(np.isnan(single['E1']).all())                       # no covariance from one report
        for method in ('E2', 'E3', 'E4', 'E5'):
            self.assertTrue(np.isfinite(single[method]).all())
        # a population with an empty cohort: NaN there, finite elsewhere
        keep = self.cohorts != 2
        got = RC.second_moment_matrices(self.reports[keep], self.cohorts[keep], SMALL)
        self.assertTrue(np.isnan(got['E3'][2]).all())
        self.assertTrue(np.isfinite(got['E3'][[0, 1]]).all())
        with self.assertRaises(ValueError):
            RC.cohort_matrices(self.reports, self.p0, self.comp, 0, seed=0, methods=('E9',))


class Measurements(unittest.TestCase):
    def test_pair_set_metrics_use_the_selected_entries_only(self):
        matrix = np.array([[9.0, 0.3, -0.1], [0.3, 9.0, 0.0], [-0.1, 0.0, 9.0]])
        mask = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=bool)
        got = RC.pair_set_metrics(matrix, mask)
        self.assertAlmostEqual(got['mean'], 0.1)                             # (0.3 - 0.1) / 2, the masked 0 not counted
        self.assertAlmostEqual(got['mean_abs'], 0.2)
        self.assertAlmostEqual(got['rms'], np.sqrt(0.05))
        self.assertAlmostEqual(got['max_abs'], 0.3)
        self.assertAlmostEqual(got['frobenius'], np.sqrt(0.2))
        self.assertAlmostEqual(got['eig_max'], np.sqrt(0.1))
        self.assertAlmostEqual(got['spectral_radius'], np.sqrt(0.1))
        self.assertTrue(all(np.isnan(v) for v in RC.pair_set_metrics(matrix, np.zeros((3, 3), bool)).values()))
        self.assertTrue(all(np.isnan(v) for v in RC.pair_set_metrics(np.full((3, 3), np.nan), mask).values()))

    def test_spectrum_of_an_indefinite_matrix(self):
        matrix = np.diag([1.0, -3.0, 0.5])
        got = RC.spectral_summary(matrix, [0])
        self.assertEqual(got['status'], 'ok')
        self.assertAlmostEqual(got['eig_max'], 1.0)                          # largest algebraic eigenvalue
        self.assertAlmostEqual(got['eig_second'], 0.5)
        self.assertAlmostEqual(got['eigengap'], 0.5)
        self.assertAlmostEqual(got['spectral_radius'], 3.0)
        self.assertAlmostEqual(got['frobenius'], np.sqrt(10.25))
        self.assertAlmostEqual(got['alignment'], 1.0)
        self.assertAlmostEqual(got['target_energy'], 1.0)
        self.assertAlmostEqual(got['target_reference'], 1 / 3)

    def test_target_block_is_found_and_scored(self):
        positions = np.array([1, 4, 6])
        indicator = np.zeros(8)
        indicator[positions] = 1.0
        block = np.outer(indicator, indicator)
        np.fill_diagonal(block, 0.0)
        got = RC.spectral_summary(block, positions)
        self.assertAlmostEqual(got['eig_max'], 2.0)
        self.assertAlmostEqual(got['alignment'], 1.0)
        self.assertAlmostEqual(got['target_energy'], 1.0)
        elsewhere = RC.spectral_summary(block, [0, 2])
        self.assertAlmostEqual(elsewhere['target_energy'], 0.0)
        self.assertAlmostEqual(elsewhere['alignment'], 0.0)

    def test_undefined_zero_degenerate_and_empty_target(self):
        self.assertEqual(RC.spectral_summary(np.full((4, 4), np.nan), [1])['status'], 'undefined')
        zero = RC.spectral_summary(np.zeros((4, 4)), [1])
        self.assertEqual(zero['status'], 'zero_matrix')
        self.assertTrue(np.isnan(zero['alignment']) and np.isnan(zero['target_energy']))
        degenerate = RC.spectral_summary(np.diag([2.0, 2.0, 1.0]), [0])
        self.assertEqual(degenerate['status'], 'degenerate')                 # eigenvector of a 2-D eigenspace
        self.assertTrue(np.isnan(degenerate['alignment']) and np.isnan(degenerate['target_energy']))
        self.assertAlmostEqual(degenerate['eigengap'], 0.0)
        empty = RC.spectral_summary(np.diag([2.0, 1.0, 0.0]), [])
        self.assertEqual(empty['status'], 'empty_target')
        self.assertTrue(np.isnan(empty['target_energy']))
        self.assertEqual(empty['target_size'], 0)
        self.assertEqual(RC.spectral_summary(np.diag([2.0, 1.0]))['status'], 'ok')

    def test_residual_summary(self):
        got = RC.residual_summary([1.0, -1.0, 2.0])
        self.assertAlmostEqual(got['mean'], 2 / 3)
        self.assertAlmostEqual(got['mean_abs'], 4 / 3)
        self.assertAlmostEqual(got['rms'], np.sqrt(2.0))
        self.assertAlmostEqual(got['variance'], np.var([1.0, -1.0, 2.0]))
        self.assertTrue(np.isnan(RC.residual_summary([])['mean']))


class BudgetControls(unittest.TestCase):
    def test_same_number_of_one_bits_and_input_untouched(self):
        rng = np.random.default_rng(0)
        reports = (rng.random((500, 128)) < 0.4).astype(np.uint8)
        reports.setflags(write=False)
        before = reports.copy()
        control = RC.budget_matched_controls(reports, np.random.default_rng(1))
        np.testing.assert_array_equal(reports, before)
        np.testing.assert_array_equal(control.sum(axis=1), reports.sum(axis=1))
        self.assertTrue(np.isin(control, (0, 1)).all())
        self.assertFalse(np.array_equal(control, reports))
        np.testing.assert_array_equal(control, RC.budget_matched_controls(reports, np.random.default_rng(1)))

    def test_positions_are_uniform(self):
        reports = np.zeros((20000, 32), dtype=np.uint8)
        reports[:, :12] = 1                                                  # every report: the same 12 positions
        control = RC.budget_matched_controls(reports, np.random.default_rng(2))
        frequency = control.mean(axis=0)
        sd = np.sqrt(12 / 32 * (1 - 12 / 32) / len(reports))
        self.assertLess(np.abs(frequency - 12 / 32).max(), 5 * sd)
        pair = (control[:, 0] & control[:, 1]).mean()                        # no memory of the original positions
        self.assertAlmostEqual(pair, 12 * 11 / (32 * 31), delta=0.01)

    def test_analytic_moment_given_the_budget(self):
        bits, p0 = 6, 0.375
        for ones in range(bits + 1):
            placements = [np.isin(np.arange(bits), chosen).astype(float)
                          for chosen in itertools.combinations(range(bits), ones)]
            z = np.array(placements) - p0
            exact = (z[:, 0] * z[:, 1]).mean()                               # one fixed pair, all placements
            self.assertAlmostEqual(exact, float(theory.rappor_budget_pair_moment(ones, bits, p0)), places=14)
        # the mean over all pairs of any report depends on the report through K only
        rng = np.random.default_rng(3)
        report = (rng.random(128) < 0.3).astype(float)
        z = report - p0
        products = np.outer(z, z)[~np.eye(128, dtype=bool)]
        self.assertAlmostEqual(products.mean(),
                               float(theory.rappor_budget_pair_moment(report.sum(), 128, p0)), places=12)
        self.assertAlmostEqual(float(theory.rappor_budget_pair_moment(48, 128, 0.375)), -0.0018455, places=6)

    def test_controls_remove_the_target_block(self):
        population = rappor_run.simulate_population(PILOT, 4096, rappor_run.synthetic_prior('zipf', PILOT.d), 4)
        run = rappor_run.simulate_run(population, beta=0.2, attack='mga-a')
        fake = run.truth.labels == 1
        comp, p0 = RC.compatibility(PILOT), PILOT.effective.p0
        control = RC.budget_matched_controls(run.visible.reports[fake], np.random.default_rng(5))
        cohort = run.visible.cohorts[fake]
        for c in range(2):
            positions = RC.target_positions(PILOT, run.truth.targets, c)
            groups = RC.target_pair_groups(comp, c, positions)
            pairs = comp.pairs(c)
            attack = RC.background_second_moment(run.visible.reports[fake][cohort == c], p0)[pairs]
            matched = RC.background_second_moment(control[cohort == c], p0)[pairs]
            self.assertGreater(attack[groups['A']].mean(), 0.03)
            self.assertLess(abs(matched[groups['A']].mean()), 0.01)
            # with the budget fixed, every pair of the control has the analytic moment
            self.assertAlmostEqual(matched.mean(), float(theory.rappor_budget_pair_moment(48, PILOT.B, p0)),
                                   delta=0.0005)


class GroundTruthSeparation(unittest.TestCase):
    def setUp(self):
        population = rappor_run.simulate_population(PILOT, 2048, rappor_run.synthetic_prior('uniform', PILOT.d), 2)
        self.run = rappor_run.simulate_run(population, beta=0.1, attack='apa')

    def test_matrices_take_detector_visible_inputs_only(self):
        forbidden = ('target', 'label', 'truth', 'item', 'fake', 'malicious', 'budget', 'beta')
        for function in (RC.second_moment_matrices, RC.cohort_matrices, RC.empirical_covariance,
                         RC.background_second_moment, RC.compatibility_corrected, RC.randomized_corrected,
                         RC.randomized_pair_sums, RC.compatibility):
            for name in inspect.signature(function).parameters:
                self.assertFalse(any(word in name.lower() for word in forbidden), (function.__name__, name))
        # the compatibility matrix depends on the public configuration alone
        self.assertEqual(list(inspect.signature(RC.compatibility).parameters), ['config'])

    def test_result_is_the_same_with_and_without_ground_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            rappor_run.save_run(self.run, directory, 'run')
            visible = rappor_run.load_visible(directory, 'run')              # the truth file is never opened
            self.assertFalse(hasattr(visible, 'labels') or hasattr(visible, 'targets'))
            from_visible = RC.second_moment_matrices(visible.reports, visible.cohorts, PILOT, seed=3)
        direct = RC.second_moment_matrices(self.run.visible.reports, self.run.visible.cohorts, PILOT, seed=3)
        for method in RC.METHODS:
            np.testing.assert_array_equal(from_visible[method], direct[method])

    def test_permutation_moves_complete_rows(self):
        truth, visible = self.run.truth, self.run.visible
        before = visible.reports.copy()
        m = int(truth.labels.sum())
        self.assertTrue(truth.labels[-m:].all() and not truth.labels[:-m].any())     # stored: fake users last
        shuffled, rows = RC.permuted_run(self.run, rappor_run.stream(7, 'row_permutation'))
        np.testing.assert_array_equal(visible.reports, before)                       # the stored run is untouched
        np.testing.assert_array_equal(np.sort(rows.original_row), np.arange(len(truth.labels)))
        np.testing.assert_array_equal(shuffled.reports, visible.reports[rows.original_row])
        np.testing.assert_array_equal(shuffled.cohorts, visible.cohorts[rows.original_row])
        np.testing.assert_array_equal(rows.labels, truth.labels[rows.original_row])
        np.testing.assert_array_equal(rows.items, truth.items[rows.original_row])
        fake = rows.labels == 1
        self.assertFalse(fake[-m:].all())                                            # no longer the last rows
        self.assertLess(abs(np.flatnonzero(fake).mean() - len(fake) / 2), 5 * len(fake) / np.sqrt(12 * m))
        np.testing.assert_array_equal(rows.budgets[fake], truth.budgets[rows.fake_index[fake]])
        np.testing.assert_array_equal(rows.budgets[fake], shuffled.reports[fake].sum(axis=1))
        self.assertTrue((rows.fake_index[~fake] == -1).all() and (rows.budgets[~fake] == -1).all())
        self.assertFalse(any(hasattr(shuffled, name) for name in ('labels', 'items', 'targets', 'budgets')))
        again, rows_again = RC.permuted_run(self.run, rappor_run.stream(7, 'row_permutation'))
        np.testing.assert_array_equal(rows.original_row, rows_again.original_row)

    def test_target_groups_partition_the_eligible_pairs(self):
        comp, enc = RC.compatibility(PILOT), rappor.encoding(PILOT)
        targets = self.run.truth.targets
        for c in range(PILOT.C):
            positions = RC.target_positions(PILOT, targets, c)
            np.testing.assert_array_equal(positions, np.flatnonzero(enc.A[c, targets].sum(axis=0) > 0))
            groups = RC.target_pair_groups(comp, c, positions)
            together = np.sort(np.concatenate(list(groups.values())))
            np.testing.assert_array_equal(together, np.arange(comp.eligible_pair_count(c)))
            iu, ju = comp.pairs(c)
            inside = np.isin(iu, positions).astype(int) + np.isin(ju, positions)
            np.testing.assert_array_equal(np.flatnonzero(inside == 2), groups['A'])
            # the two positions of one target item are a compatible pair: masked, so never in group A
            for x in targets:
                i, j = enc.positions[c, x]
                if i != j:
                    self.assertEqual(comp.M[c, i, j], 0)
        self.assertEqual(len(RC.target_positions(PILOT, [], 0)), 0)


class CorrectionValidation(unittest.TestCase):
    def test_small_experiment_on_stored_runs(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            stage1 = os.path.join(directory, 'stage1')
            rappor_validation.main(['-o', stage1, '--n', '512', '1024', '--experiments', '3', '--ratios', '0.1',
                                    '0.2', '--processes', '1', '--save-runs', 'all'])
            runs = os.path.join(stage1, 'runs')
            stored = {name: os.path.getmtime(os.path.join(runs, name)) for name in os.listdir(runs)}
            digest = {name: read_bytes(os.path.join(runs, name)) for name in sorted(stored)[:4]}
            output = os.path.join(directory, 'correction')
            rappor_correction_validation.main(['--runs', runs, '-o', output, '--processes', '1',
                                               '--retention-draws', '3', '--retention-replicates', '1'])
            # the stored populations and attack reports are read, never rewritten
            self.assertEqual(stored, {name: os.path.getmtime(os.path.join(runs, name)) for name in os.listdir(runs)})
            for name, content in digest.items():
                self.assertEqual(content, read_bytes(os.path.join(runs, name)))
            tables = os.path.join(output, 'tables')
            for name in ('compatibility_check', 'run_metrics', 'cohort_attack_metrics', 'genuine_cohort_metrics',
                         'genuine_metrics_summary', 'pairwise_expectation', 'pairwise_expectation_histogram',
                         'e2_expectation_check', 'noise_scaling', 'variance_inflation', 'retention_draws',
                         'variance_decomposition', 'group_residuals', 'mixed_vs_prediction', 'budget_control',
                         'spectral_summary', 'method_comparisons', 'method_signal', 'separation', 'beta_trend'):
                self.assertTrue(os.path.getsize(os.path.join(tables, f'{name}.csv')) > 0, name)
            self.assertTrue(os.path.exists(os.path.join(output, 'validation_report.md')))
            metrics = pd.read_csv(os.path.join(tables, 'run_metrics.csv'))
            # one genuine-only run per population and replicate, shared by every attacked run (paired design)
            genuine = metrics[(metrics.kind == 'genuine') & (metrics.method == 'E3')]
            self.assertEqual(len(genuine), 2 * 2 * 3)
            mixed = metrics[(metrics.kind == 'mixed') & (metrics.method == 'E3')]
            self.assertEqual(len(mixed), 2 * 2 * 3 * 2 * 2)
            # the actual attacker share of the cohorts is recorded, not the nominal one
            self.assertTrue(np.allclose(mixed.beta_c, mixed.beta, atol=0.01))
            self.assertFalse(np.allclose(mixed.beta_c, mixed.beta, atol=1e-9))
            inflation = pd.read_csv(os.path.join(tables, 'variance_inflation.csv')).set_index('method')
            self.assertTrue(np.allclose(inflation.loc['E4', 'per_user_ratio'], 4 / 3, atol=0.01))
            self.assertTrue(np.allclose(inflation.loc['E5', 'per_user_ratio'], 2.0, atol=0.01))
            # no per-user B x B arrays on disk: the output stays small
            size = sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(output)
                       for name in names)
            self.assertLess(size, 20e6)


if __name__ == '__main__':
    unittest.main()
