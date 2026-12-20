"""Bloom-filter RAPPOR, stage 3: candidate selection, the target block of F1 to F7, the four per-report features,
cross-fitting, and the separation of ground truth from what the features are computed from."""
import inspect
import os
import tempfile
import unittest

import numpy as np

from attacker_detector.frequency_oracles.studies.rappor import feature_comparison as FC
from attacker_detector.frequency_oracles.studies.rappor import validation as rappor_validation
from attacker_detector.frequency_oracles.generation import rappor_correction as RC
from attacker_detector.frequency_oracles.generation import rappor_features as RF
from attacker_detector.frequency_oracles.generation import rappor_run
from attacker_detector.frequency_oracles.protocols import rappor
from attacker_detector.frequency_oracles.protocols.rappor import PILOT, RapporConfig

SMALL = RapporConfig(d=12, B=16, h=2, C=3)


def simulated(config, n, beta=0.0, attack='none', seed=5, dataset='zipf'):
    population = rappor_run.simulate_population(config, n, rappor_run.synthetic_prior(dataset, config.d), seed)
    return rappor_run.simulate_run(population, beta, attack)


def sums_of(run, rows=slice(None)):
    v = run.visible
    config = RapporConfig(**v.parameters)
    support = rappor.item_support(v.reports, v.cohorts, rappor.encoding(config))
    return RF.cohort_sums(v.reports[rows], v.cohorts[rows], support[rows], config)


def features_of(run, **kwargs):
    v = run.visible
    return RF.extract_features(v.reports, v.cohorts, RapporConfig(**v.parameters), v.bit_count_pmf,
                               v.bit_count_mean, v.bit_count_var, **kwargs)


def read_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


class Sums(unittest.TestCase):
    def test_equal_direct_sums_and_subtract_to_the_complement(self):
        run = simulated(SMALL, 600)
        v = run.visible
        total = sums_of(run)
        for c in range(SMALL.C):
            y = v.reports[v.cohorts == c].astype(np.int64)
            self.assertEqual(total.n[c], len(y))
            np.testing.assert_array_equal(total.ones[c], y.sum(axis=0))
            np.testing.assert_array_equal(total.pairs[c], y.T @ y)
        np.testing.assert_array_equal(total.support.sum(axis=0), v.item_support().sum(axis=0))
        np.testing.assert_array_equal(total.bit_counts, np.bincount(v.bit_support, minlength=SMALL.B + 1))
        held = np.arange(600) % 4 == 0
        rest = total - sums_of(run, held)
        direct = sums_of(run, ~held)
        for name in ('n', 'ones', 'pairs', 'support', 'bit_counts'):
            np.testing.assert_array_equal(getattr(rest, name), getattr(direct, name))

    def test_relation_matrices_equal_stage_2_off_the_diagonal(self):
        run = simulated(SMALL, 900, 0.2, 'apa')
        v, total = run.visible, sums_of(run)
        comp, p0 = RC.compatibility(SMALL), SMALL.effective.p0
        for c in range(SMALL.C):
            y = v.reports[v.cohorts == c]
            second = RC.background_second_moment(y, p0)
            expected = {'E1': RC.empirical_covariance(y), 'E2': second,
                        'E3': RC.compatibility_corrected(second, comp.M[c])}
            for relation, matrix in expected.items():
                got = RF.relation_matrix(total, c, relation, SMALL)
                np.testing.assert_allclose(got, RC.zero_diagonal(matrix), atol=1e-12)
                self.assertFalse(np.diag(got).any())
        with self.assertRaises(ValueError):
            RF.relation_matrix(total, 0, 'E9', SMALL)


class CandidateSelection(unittest.TestCase):
    def test_null_reference_is_the_uniform_prior_of_the_public_dictionary(self):
        enc, null = rappor.encoding(SMALL), RF.null_reference(SMALL)
        p1, p0, _ = SMALL.effective
        for c in range(SMALL.C):
            for i in range(SMALL.B):
                expected = np.mean([p1 if enc.A[c, x, i] else p0 for x in range(SMALL.d)])
                self.assertAlmostEqual(null.bit_mean[c, i], expected)
            for y in range(SMALL.d):
                expected = np.mean([np.prod([p1 if enc.A[c, x, i] else p0 for i in np.flatnonzero(enc.A[c, y])])
                                    for x in range(SMALL.d)])
                self.assertAlmostEqual(null.support_mean[c, y], expected)

    def test_excess_is_standard_normal_noise_for_uniform_genuine_reports(self):
        run = simulated(PILOT, 16384, dataset='uniform')
        total = sums_of(run)
        for z in (RF.bit_excess(total, PILOT), RF.item_excess(total, PILOT), RF.item_bit_excess(total, PILOT)):
            self.assertLess(abs(z.mean()), 0.2)
            self.assertTrue(0.8 < z.std() < 1.2, z.std())

    def test_top_candidates_keep_positive_excess_only(self):
        z = np.array([0.5, -1.0, 3.0, 0.0, 2.0, 1.0])
        np.testing.assert_array_equal(RF.top_candidates(z, 3), [2, 4, 5])
        np.testing.assert_array_equal(RF.top_candidates(z, 6), [2, 4, 5, 0])
        self.assertEqual(len(RF.top_candidates(-np.ones(5), 3)), 0)

    def test_item_excess_finds_the_targets_of_a_strong_attack(self):
        run = simulated(PILOT, 4096, 0.2, 'mga-a')
        fit = RF.Fit(sums_of(run), PILOT)
        _, items = fit.selected('item_excess')
        self.assertEqual(len(items), RF.ITEM_CANDIDATES)
        self.assertTrue(np.isin(run.truth.targets, items).all())
        _, positions = fit.selected('bit_excess')
        self.assertTrue(all(len(p) <= RF.ITEM_CANDIDATES * PILOT.h for p in positions))


class TargetBlock(unittest.TestCase):
    def test_leading_vector(self):
        v, largest, gap, status = RF.leading_vector(np.array([[0.0, -2.0], [-2.0, 0.0]]))
        self.assertEqual(status, 'ok')
        self.assertAlmostEqual(largest, 2.0)
        self.assertAlmostEqual(gap, 4.0)
        np.testing.assert_allclose(np.abs(v), np.sqrt(0.5))
        v, _, _, _ = RF.leading_vector(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -3.0]]))
        self.assertGreaterEqual(v.sum(), 0)                              # sign convention of features.py
        np.testing.assert_allclose(v, [np.sqrt(0.5), np.sqrt(0.5), 0.0], atol=1e-12)
        self.assertEqual(RF.leading_vector(np.zeros((3, 3)))[3], 'zero_matrix')
        self.assertEqual(RF.leading_vector(np.zeros((1, 1)))[3], 'empty')
        self.assertEqual(RF.leading_vector(np.eye(3))[3], 'degenerate')

    def test_weights_live_on_the_candidate_positions(self):
        run = simulated(PILOT, 4096, 0.1, 'apa')
        fit = RF.Fit(sums_of(run), PILOT)
        enc = rappor.encoding(PILOT)
        for method, (selection, relation, pooling) in RF.ALL_METHODS.items():
            block = fit.block(method)
            self.assertFalse(block.weights[~block.positions].any(), method)
            if selection == 'bit_excess':
                self.assertIsNone(block.items)
                for c in range(PILOT.C):
                    np.testing.assert_array_equal(np.flatnonzero(block.positions[c]),
                                                  np.sort(fit.selected('bit_excess')[1][c]))
            else:
                np.testing.assert_array_equal(block.items, fit.selected('item_excess')[1])
                np.testing.assert_array_equal(block.positions, enc.A[:, block.items, :].any(axis=1))
            if pooling == 'item':
                self.assertEqual(len(block.eig_max), 1)
                for c in range(PILOT.C):
                    np.testing.assert_allclose(block.weights[c], enc.A[c, block.items].T @ block.item_weights)
            else:
                self.assertEqual(len(block.eig_max), PILOT.C)
                for c in range(PILOT.C):
                    where = np.flatnonzero(block.positions[c])
                    sub = fit.matrix(relation, c)[np.ix_(where, where)]
                    v = block.weights[c, where]
                    np.testing.assert_allclose(sub @ v, block.eig_max[c] * v, atol=1e-9)

    def test_item_coordinates_never_mix_positions_of_two_cohorts(self):
        run = simulated(PILOT, 4096, 0.1, 'mga-a')
        total = sums_of(run)
        fit = RF.Fit(total, PILOT)
        enc = rappor.encoding(PILOT)
        for method, relation in (('F4', 'E2'), ('F5', 'E3'), ('F7', 'E1')):
            block = fit.block(method)
            a = enc.A[:, block.items, :].astype(np.float64)
            pooled = sum(total.n[c] / total.total * a[c] @ RF.relation_matrix(total, c, relation, PILOT) @ a[c].T
                         for c in range(PILOT.C))
            np.testing.assert_allclose(pooled @ block.item_weights, block.eig_max[0] * block.item_weights, atol=1e-9)
            if relation == 'E3':                 # the two positions of one item are a masked pair
                alone = [k for k, x in enumerate(block.items) if (enc.A[:, x].sum(axis=1) == PILOT.h).all()]
                self.assertTrue(len(alone) > 0)
                np.testing.assert_allclose(np.diag(pooled)[alone], 0.0, atol=1e-15)

    def test_marginal_block_uses_the_excess_and_no_second_moment(self):
        run = simulated(PILOT, 4096, 0.1, 'apa')
        fit = RF.Fit(sums_of(run), PILOT)
        block = fit.block('F6')
        z, items = fit.selected('item_excess')
        np.testing.assert_allclose(block.item_weights, z[items] / np.linalg.norm(z[items]))
        self.assertEqual(fit._matrices, {})

    def test_no_candidates_gives_an_empty_block(self):
        run = simulated(SMALL, 300)
        fit = RF.Fit(sums_of(run), SMALL, item_candidates=0)
        for method in RF.ALL_METHODS:
            block = fit.block(method)
            self.assertFalse(block.weights.any())
            scores = RF.score_reports(run.visible.reports, run.visible.cohorts, RF.fit_scorer(fit.sums, block))
            self.assertFalse(scores.any())


class ReportFeatures(unittest.TestCase):
    def test_projection_is_standardised_within_the_cohort_and_overlap_is_a_share(self):
        run = simulated(PILOT, 4096, 0.1, 'mga-a')
        v, total = run.visible, sums_of(run)
        fit = RF.Fit(total, PILOT)
        for method in RF.ALL_METHODS:
            block = fit.block(method)
            scores = RF.score_reports(v.reports, v.cohorts, RF.fit_scorer(total, block))
            self.assertTrue((scores[:, 1] >= 0).all() and (scores[:, 1] <= 1 + 1e-12).all(), method)
            for c in range(PILOT.C):
                rows = v.cohorts == c
                y = v.reports[rows].astype(np.float64)
                projection = (y - y.mean(axis=0)) @ block.weights[c]
                np.testing.assert_allclose(scores[rows, 0], projection / projection.std(), atol=1e-9)
                positive = np.clip(block.weights[c], 0, None)
                np.testing.assert_allclose(scores[rows, 1], y @ positive / positive.sum(), atol=1e-12)

    def test_count_features(self):
        run = simulated(PILOT, 2048, 0.1, 'mga-a')
        v = run.visible
        in_sample, _ = features_of(run)
        k = v.bit_support
        np.testing.assert_allclose(in_sample.one_deviation,
                                   np.abs(k - v.bit_count_mean) / np.sqrt(v.bit_count_var))
        share = np.bincount(k, minlength=PILOT.B + 1) / len(k)
        np.testing.assert_allclose(in_sample.excess_share, share[k] - v.bit_count_pmf[k])
        # fake reports of this attack all carry the same one-count: their bin exceeds the reference by about beta
        fake = run.truth.labels == 1
        self.assertGreater(in_sample.excess_share[fake].mean(), 0.08)
        self.assertEqual(in_sample.matrix('F4').shape, (2048, len(RF.FEATURES)))

    def test_features_do_not_depend_on_the_row_order(self):
        run = simulated(PILOT, 2048, 0.1, 'apa')
        v = run.visible
        order = np.random.default_rng(3).permutation(2048)
        first, _ = features_of(run)
        second, _ = RF.extract_features(v.reports[order], v.cohorts[order], PILOT, v.bit_count_pmf,
                                        v.bit_count_mean, v.bit_count_var)
        for method in RF.METHODS:
            np.testing.assert_allclose(second.block[method], first.block[method][order], atol=1e-9)
        np.testing.assert_allclose(second.excess_share, first.excess_share[order])


class CrossFitting(unittest.TestCase):
    def test_folds_spread_every_cohort_evenly_and_follow_the_seed(self):
        cohorts = np.random.default_rng(1).integers(0, 5, size=1003)
        fold = RF.assign_folds(cohorts, 4, rappor_run.stream(7, 'cross_fit_folds'))
        for c in range(5):
            sizes = np.bincount(fold[cohorts == c], minlength=4)
            self.assertLessEqual(sizes.max() - sizes.min(), 1)
        np.testing.assert_array_equal(fold, RF.assign_folds(cohorts, 4, rappor_run.stream(7, 'cross_fit_folds')))
        self.assertFalse((fold == RF.assign_folds(cohorts, 4, rappor_run.stream(8, 'cross_fit_folds'))).all())

    def test_a_fold_is_scored_from_the_other_folds_only(self):
        run = simulated(PILOT, 2048, 0.1, 'mga-a')
        v = run.visible
        _, crossed = features_of(run, folds=4, seed=11)
        support = v.item_support()
        k = v.bit_support
        for f in range(4):
            rows = crossed.fold == f
            others = RF.cohort_sums(v.reports[~rows], v.cohorts[~rows], support[~rows], PILOT)
            fit = RF.Fit(others, PILOT)
            for method in RF.METHODS:
                expected = RF.score_reports(v.reports[rows], v.cohorts[rows],
                                            RF.fit_scorer(others, fit.block(method)))
                np.testing.assert_allclose(crossed.block[method][rows], expected, atol=1e-9)
            np.testing.assert_allclose(crossed.excess_share[rows],
                                       RF.excess_share(k[rows], others.bit_counts, v.bit_count_pmf))

    def test_changing_a_fold_does_not_change_the_pattern_it_is_scored_with(self):
        run = simulated(PILOT, 2048, 0.1, 'apa')
        v = run.visible
        _, crossed = features_of(run, folds=4, seed=11)
        changed = v.reports.copy()
        rows = crossed.fold == 2
        changed[rows] = 1 - changed[rows]
        _, again = RF.extract_features(changed, v.cohorts, PILOT, v.bit_count_pmf, v.bit_count_mean,
                                       v.bit_count_var, folds=4, seed=11)
        np.testing.assert_array_equal(again.fold, crossed.fold)
        for method in RF.METHODS:
            before, after = crossed.fits[2].block(method), again.fits[2].block(method)
            np.testing.assert_array_equal(after.weights, before.weights)
            self.assertFalse(np.array_equal(again.fits[0].block(method).weights, crossed.fits[0].block(method).weights))

    def test_no_folds_no_cross_fitted_features(self):
        self.assertIsNone(features_of(simulated(SMALL, 300), folds=0)[1])


class GroundTruthSeparation(unittest.TestCase):
    def test_feature_code_takes_no_ground_truth(self):
        hidden = {'labels', 'targets', 'target_set', 'truth', 'prior', 'run'}
        for function in (RF.extract_features, RF.cohort_sums, RF.Fit.__init__, RF.Fit.block, RF.score_reports,
                         RF.fit_scorer, RF.bit_excess, RF.item_excess, RF.relation_matrix):
            self.assertFalse(hidden & set(inspect.signature(function).parameters), function.__name__)
        source = inspect.getsource(RF)
        for name in ('GroundTruth', 'RapporRun', 'load_truth', 'load_run', '.truth'):
            self.assertNotIn(name, source)

    def test_features_are_the_same_whatever_the_ground_truth_says(self):
        run = simulated(PILOT, 2048, 0.1, 'mga-a')
        key = dict(dataset='zipf', n=2048, replicate=0, attack='mga-a', beta=0.1)
        first = FC.evaluate_run(run, key, 9, 3)
        others = np.setdiff1d(np.arange(PILOT.d), run.truth.targets)[:len(run.truth.targets)]
        run.truth.targets = others                       # the measurements change, the features do not
        second = FC.evaluate_run(run, key, 9, 3)
        for a, b in zip(first['methods'], second['methods']):
            if a['method'] == FC.REFERENCE:
                self.assertNotEqual(a['auroc_block_projection'], b['auroc_block_projection'])
                continue
            for name in ('eig_max', 'auroc_block_projection', 'auroc_block_overlap', 'spearman_projection_overlap'):
                np.testing.assert_equal(a[name], b[name])           # NaN (F6 has no eigenvalue) equals NaN
        recall = [[r['item_recall'] for r in result['candidates'] if r['selection'] == 'item_excess']
                  for result in (first, second)]
        self.assertGreater(min(recall[0]), max(recall[1]))


class Measurements(unittest.TestCase):
    def test_auroc(self):
        rng = np.random.default_rng(2)
        values, labels = rng.integers(0, 6, size=200).astype(float), rng.integers(0, 2, size=200)
        fake, genuine = values[labels == 1], values[labels == 0]
        direct = ((fake[:, None] > genuine[None, :]).mean() + 0.5 * (fake[:, None] == genuine[None, :]).mean())
        self.assertAlmostEqual(FC.auroc(values, labels), direct)
        self.assertTrue(np.isnan(FC.auroc(values, np.zeros(200))))
        self.assertAlmostEqual(FC.auroc(np.zeros(200), labels), 0.5)

    def test_histogram_auroc_and_statistics(self):
        rng = np.random.default_rng(4)
        genuine, fake = rng.normal(0, 1, 20000), rng.normal(1, 1, 5000)
        values, labels = np.concatenate([genuine, fake]), np.concatenate([np.zeros(20000), np.ones(5000)])
        pooled = FC.histogram_auroc(FC.histogram(fake, 'block_projection'), FC.histogram(genuine, 'block_projection'))
        self.assertAlmostEqual(pooled, FC.auroc(values, labels), places=2)
        summary = FC.histogram_statistics(FC.histogram(fake, 'block_projection'), 'block_projection')
        self.assertEqual(summary['reports'], 5000)
        self.assertAlmostEqual(summary['mean'], fake.mean(), places=1)
        self.assertAlmostEqual(summary['q50'], np.median(fake), delta=0.1)

    def test_candidate_metrics_against_a_known_selection(self):
        run = simulated(PILOT, 4096, 0.2, 'mga-a')
        fit = RF.Fit(sums_of(run), PILOT)
        rows = {r['selection']: r for r in FC.candidate_metrics(fit, run.truth.targets, PILOT)}
        items = fit.selected('item_excess')[1]
        hits = np.isin(items, run.truth.targets).sum()
        self.assertAlmostEqual(rows['item_excess']['item_recall'], hits / len(run.truth.targets))
        self.assertAlmostEqual(rows['item_excess']['item_precision'], hits / len(items))
        self.assertEqual(rows['item_excess']['item_recall'], 1.0)
        self.assertEqual(rows['item_excess']['position_recall'], 1.0)
        self.assertLessEqual(rows['item_excess']['target_rank'], len(run.truth.targets))
        target_position = FC.target_bits(PILOT, run.truth.targets)
        picked = fit.selected('bit_excess')[1]
        recall = np.mean([np.isin(np.flatnonzero(target_position[c]), picked[c]).mean() for c in range(PILOT.C)])
        self.assertAlmostEqual(rows['bit_excess']['position_recall'], recall)

    def test_block_energy(self):
        positions = np.zeros((2, 6), dtype=bool)
        positions[:, :4] = True
        target_position = np.zeros((2, 6), dtype=bool)
        target_position[:, :2] = True
        weights = np.array([[3.0, 0, 4.0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        block = RF.Block(weights, positions, eig_max=np.array([1.0, np.nan]), eigengap=np.array([0.5, np.nan]),
                         status=('ok', 'empty'))
        energy = FC.block_energy(block, target_position, np.array([0]))
        self.assertAlmostEqual(energy['target_energy'], 9 / 25)            # the cohort without a block is left out
        self.assertAlmostEqual(energy['energy_reference'], 0.5)
        block.status = ('degenerate', 'empty')
        self.assertTrue(np.isnan(FC.block_energy(block, target_position, np.array([0]))['target_energy']))


class FeatureComparison(unittest.TestCase):
    def test_small_experiment_on_stored_runs(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            stage1 = os.path.join(directory, 'stage1')
            rappor_validation.main(['-o', stage1, '--n', '1024', '2048', '--experiments', '3', '--ratios', '0.1',
                                    '0.2', '--processes', '1', '--save-runs', 'all'])
            runs = os.path.join(stage1, 'runs')
            stored = {name: os.path.getmtime(os.path.join(runs, name)) for name in os.listdir(runs)}
            digest = {name: read_bytes(os.path.join(runs, name)) for name in sorted(stored)[:4]}
            output = os.path.join(directory, 'features')
            FC.main(['--runs', runs, '-o', output, '--processes', '1', '--folds', '3'])
            # the stored populations and attack reports are read, never rewritten
            self.assertEqual(stored, {name: os.path.getmtime(os.path.join(runs, name)) for name in os.listdir(runs)})
            for name, content in digest.items():
                self.assertEqual(content, read_bytes(os.path.join(runs, name)))
            tables = os.path.join(output, 'tables')
            for name in ('candidate_selection', 'candidate_summary', 'method_metrics', 'method_summary',
                         'count_feature_metrics', 'count_feature_summary', 'method_comparisons', 'cross_fit_gap',
                         'feature_distributions', 'feature_correlation', 'beta_0.05_by_population_size'):
                self.assertTrue(os.path.getsize(os.path.join(tables, f'{name}.csv')) > 0, name)
            self.assertTrue(os.path.exists(os.path.join(output, 'comparison_report.md')))
            metrics = pd.read_csv(os.path.join(tables, 'method_metrics.csv'))
            methods = metrics[metrics.method != FC.REFERENCE]
            # one row per run, method and fit; the genuine-only run of a population has no AUROC
            self.assertEqual(len(methods), 2 * 2 * 3 * (1 + 2 * 2) * len(RF.ALL_METHODS) * 2)
            self.assertTrue(methods[methods.attack == 'none'].auroc_block_projection.isna().all())
            self.assertTrue(methods[methods.attack != 'none'].auroc_block_projection.notna().all())
            # the reference with the true targets is in sample only and never compared as a method
            reference = metrics[metrics.method == FC.REFERENCE]
            self.assertEqual(set(reference.fit), {'in_sample'})
            comparisons = pd.read_csv(os.path.join(tables, 'method_comparisons.csv'))
            self.assertNotIn(FC.REFERENCE, set(comparisons.method_a) | set(comparisons.method_b))
            self.assertEqual(set(comparisons.replicates), {3})
            # per-report features are not stored
            size = sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(output)
                       for name in names)
            self.assertLess(size, 20e6)


if __name__ == '__main__':
    unittest.main()
