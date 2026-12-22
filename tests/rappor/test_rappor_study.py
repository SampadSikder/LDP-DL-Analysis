"""Bloom-filter RAPPOR in the training pipeline: epsilon -> native parameters, the run simulator, the frequency
decoder and a miniature of the threshold and MSE studies on RAPPOR roots.

    python -m unittest tests.rappor.test_rappor_study
"""
import json
import math
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from attacker_detector.frequency_oracles import config as fo_config
from attacker_detector.frequency_oracles.baselines import rappor_inputs
from attacker_detector.frequency_oracles.baselines.diffstats import diffstats_detect
from attacker_detector.frequency_oracles.baselines.fiad import fiad_detect
from attacker_detector.frequency_oracles.dataset import FEATURE_NAMES_V3
from attacker_detector.frequency_oracles.generation import rappor_features as RF
from attacker_detector.frequency_oracles.generation import rappor_simulate as rs
from attacker_detector.frequency_oracles.generation.rappor_run import stream
from attacker_detector.frequency_oracles.generation.simulate import get_distribution_generator
from attacker_detector.frequency_oracles.protocols import rappor, theory
from attacker_detector.frequency_oracles.studies.cross_section_high_eps import study as xh
from attacker_detector.frequency_oracles.studies.high_beta_sweep import study as hb
from attacker_detector.frequency_oracles.studies.mse_threshold import study as ms
from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st


def _run(**kw):
    run = dict(dataset_type='zipf', epsilon=1.0, attacker_ratio=0.05, target_set_size=10, splits=4, n=20_000,
               seed=5, attack='apa', protocol='RAPPOR')
    run.update(kw)
    return run


class PrivacyBudget(unittest.TestCase):
    def test_native_parameters_of_an_epsilon(self):
        for eps in (0.1, 0.4, 1.0, 2.0, 4.0):
            s = rappor.setting(eps)
            c = s.require()
            p0 = 1 / (1 + math.exp(eps / (2 * c.h)))
            self.assertAlmostEqual(c.effective.p0, p0, places=12)
            self.assertAlmostEqual(c.effective.p1, 1 - p0, places=12)
            self.assertAlmostEqual(c.p, (p0 - c.f / 2) / (1 - c.f), places=12)
            self.assertAlmostEqual(c.q, 1 - c.p, places=12)
            self.assertEqual((c.d, c.B, c.h, c.C, c.f), (256, 128, 2, 8, 0.5))
            self.assertEqual(s.epsilon_requested, eps)
            self.assertAlmostEqual(s.epsilon_actual, eps, delta=fo_config.RAPPOR_EPSILON_TOLERANCE)

    def test_achieved_epsilon_is_recomputed_from_the_native_parameters(self):
        c = rappor.setting(2.0).config
        p1, p0, _ = theory.rappor_params(c.f, c.p, c.q)
        self.assertAlmostEqual(theory.rappor_epsilon(c.f, c.p, c.q, c.h),
                               c.h * math.log(p1 * (1 - p0) / (p0 * (1 - p1))), places=12)

    def test_an_epsilon_above_the_bound_is_infeasible_not_clipped(self):
        self.assertAlmostEqual(theory.rappor_max_epsilon(0.5, 2), 4 * math.log(3), places=12)
        s = rappor.setting(6.0)
        self.assertFalse(s.feasible)
        self.assertIsNone(s.config)
        self.assertIsNone(s.epsilon_actual)
        self.assertIn('at most epsilon = 4.3944', s.reason)
        with self.assertRaises(theory.InfeasibleEpsilon):
            s.require()
        with self.assertRaises(theory.InfeasibleEpsilon):
            theory.rappor_irr_for_epsilon(6.0, 0.5, 2)
        with self.assertRaises(theory.InfeasibleEpsilon):
            rs.simulate(_run(epsilon=6.0))
        # just below the bound the IRR is almost the identity; nothing is clipped
        p, q = theory.rappor_irr_for_epsilon(4.39, 0.5, 2)
        self.assertTrue(0 < p < 0.001 and 0.999 < q < 1)

    def test_table_covers_the_grid_and_is_resolved_once(self):
        self.assertIs(rappor.settings(), rappor.settings())
        self.assertEqual(list(rappor.settings()), [float(e) for e in fo_config.RAPPOR_EPSILONS])
        self.assertEqual([e for e, s in rappor.settings().items() if not s.feasible], [6.0])
        rows = rappor.parameter_table()
        self.assertEqual(rows[-1]['label'], 'pilot')
        for row in rows:
            self.assertIn('epsilon_requested', row)
            self.assertIn('epsilon_actual', row)

    def test_pilot_keeps_its_parameters_and_its_own_epsilon(self):
        s = rappor.pilot_setting()
        self.assertEqual((s.config.f, s.config.p, s.config.q), (0.5, 0.25, 0.75))
        self.assertIsNone(s.epsilon_requested)
        self.assertAlmostEqual(s.epsilon_actual, 2.0433, places=4)
        self.assertNotAlmostEqual(s.epsilon_actual, 2.0, places=2)
        self.assertNotEqual(rappor.setting(2.0).config, rappor.PILOT)


class Simulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = _run()
        cls.sim = rs.simulate(cls.spec)

    def test_items_and_targets_are_drawn_like_the_other_protocols(self):
        run = self.spec
        np.random.seed(run['seed'])
        items, _ = get_distribution_generator(run['dataset_type'])(run['n'], 256, seed=run['seed'])
        targets = np.sort(np.random.choice(256, size=10, replace=False))
        np.testing.assert_array_equal(self.sim.items, items)
        np.testing.assert_array_equal(self.sim.targets, targets)
        self.assertLess(self.sim.items.max(), 256)

    def test_fake_users_are_the_last_rows(self):
        n, beta = self.spec['n'], self.spec['attacker_ratio']
        genuine = int(n * (1 - beta))
        self.assertEqual(int(self.sim.labels.sum()), n - genuine)
        self.assertTrue((self.sim.labels[:genuine] == 0).all() and (self.sim.labels[genuine:] == 1).all())
        self.assertEqual(self.sim.reports.shape, (n, 128))

    def test_same_seed_same_reports_other_epsilon_other_reports(self):
        again = rs.simulate(self.spec)
        np.testing.assert_array_equal(again.reports, self.sim.reports)
        other = rs.simulate(_run(epsilon=2.0))
        np.testing.assert_array_equal(other.items, self.sim.items)          # same users and targets
        np.testing.assert_array_equal(other.targets, self.sim.targets)
        # other parameters, other reports (the same uniform draws against other rates here; in a study the
        # run seed depends on epsilon as well, so the draws differ too)
        self.assertGreater((other.reports != self.sim.reports).mean(), 0.05)
        self.assertNotEqual(other.config, self.sim.config)

    def test_genuine_reports_follow_prr_and_irr_of_the_setting(self):
        config, enc = self.sim.config, self.sim.enc
        n = 200_000
        rng = np.random.default_rng(3)
        items, cohorts = rng.integers(0, config.d, n), rng.integers(0, config.C, n)
        bloom = rappor.bloom_encode(enc, items, cohorts).astype(bool)
        permanent = rappor.permanent_response(bloom, config.f, stream(9, 'prr')).astype(bool)
        for value, expected in ((True, 1 - config.f / 2), (False, config.f / 2)):
            rate, size = permanent[bloom == value].mean(), (bloom == value).sum()
            self.assertLess(abs(rate - expected), 5 * math.sqrt(expected * (1 - expected) / size))
        reports = rs.genuine_reports(enc, items, cohorts, seed=9).astype(bool)
        p1, p0, _ = config.effective
        for value, expected in ((True, p1), (False, p0)):
            rate, size = reports[bloom == value].mean(), (bloom == value).sum()
            self.assertLess(abs(rate - expected), 5 * math.sqrt(expected * (1 - expected) / size))

    def test_mga_a_reports_share_one_bit_count(self):
        sim = rs.simulate(_run(attack='mga-a'))
        k = sim.reports[sim.labels == 1].sum(axis=1)
        self.assertEqual(len(np.unique(k)), 1)
        self.assertEqual(int(k[0]), rappor.mga_a_budget(sim.enc))

    def test_a_run_recorded_under_other_parameters_is_refused(self):
        record = rappor.setting(2.0).record()
        with self.assertRaises(ValueError):
            rs.simulate(_run(rappor=record))
        with self.assertRaises(ValueError):
            rs.simulate(_run(domain=1024))


class Features(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = rs.simulate(_run())

    def test_feature_order_is_the_pipelines(self):
        self.assertEqual(rs.FEATURES, list(FEATURE_NAMES_V3))
        self.assertEqual(rs.FEATURES, list(st.V3))
        self.assertEqual(rs.FEATURES, ['block_projection', 'block_overlap', 'one_deviation', 'excess_share'])

    def test_variants_are_the_item_candidate_methods(self):
        self.assertEqual(fo_config.RAPPOR_VARIANTS, ('F4', 'F5', 'F6', 'F7'))
        self.assertEqual(fo_config.RAPPOR_DEFAULT_VARIANT, 'F5')
        expected = {'F4': ('item_excess', 'E2', 'item'), 'F5': ('item_excess', 'E3', 'item'),
                    'F6': ('item_excess', 'marginal', 'item'), 'F7': ('item_excess', 'E1', 'item')}
        self.assertEqual({v: RF.METHODS[v] for v in fo_config.RAPPOR_VARIANTS}, expected)
        with self.assertRaises(ValueError):
            rs.features(self.sim, 'F1')

    def test_features_equal_the_validated_extractor(self):
        sim = self.sim
        pmf, mean, var = rappor.bit_count_reference(sim.enc)
        for variant in fo_config.RAPPOR_VARIANTS:
            got = rs.features(sim, variant)
            want, _ = RF.extract_features(sim.reports, sim.cohorts, sim.config, pmf, mean, var, methods=(variant,))
            np.testing.assert_array_equal(got, want.matrix(variant))
            self.assertEqual(got.shape, (sim.n, 4))
            self.assertTrue(np.isfinite(got).all())
        # the two count features do not depend on the variant
        np.testing.assert_array_equal(rs.features(sim, 'F4')[:, 2:], rs.features(sim, 'F6')[:, 2:])

    def test_cross_fitted_features_differ_from_in_sample_ones(self):
        a, b = rs.features(self.sim, 'F4'), rs.features(self.sim, 'F4', folds=5)
        self.assertEqual(a.shape, b.shape)
        self.assertFalse(np.array_equal(a[:, 0], b[:, 0]))
        np.testing.assert_array_equal(a[:, 2], b[:, 2])           # one_deviation needs no fit


class Decoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = rs.simulate(_run(n=200_000))

    def test_contributions_reproduce_the_decoded_frequencies(self):
        sim = self.sim
        values, true = rs.target_contributions(sim)
        full = rappor.decode(sim.reports, sim.cohorts, sim.enc)
        np.testing.assert_allclose(values.mean(axis=0), full[sim.targets], atol=1e-10)
        np.testing.assert_allclose(true, sim.f_true[sim.targets])

    def test_estimate_of_the_genuine_users_is_unbiased(self):
        sim = self.sim
        genuine = sim.labels == 0
        estimate = rappor.decode(sim.reports[genuine], sim.cohorts[genuine], sim.enc)
        contributions = rappor.report_contributions(sim.reports[genuine], sim.cohorts[genuine], sim.enc)
        se = contributions.std(axis=0, ddof=1) / math.sqrt(genuine.sum())
        z = (estimate - sim.f_true) / se
        self.assertLess(np.abs(z).max(), 4.5)
        self.assertLess(abs(z.mean()), 0.3)
        self.assertAlmostEqual(estimate.sum(), 1.0, delta=0.2)

    def test_removal_is_the_mean_of_the_contributions_left(self):
        sim = self.sim
        share = rappor.cohort_shares(sim.cohorts, sim.config.C)
        values = rappor.report_contributions(sim.reports, sim.cohorts, sim.enc, items=sim.targets, cohort_share=share)
        keep = sim.labels == 0
        kept = rappor.decode(sim.reports[keep], sim.cohorts[keep], sim.enc, cohort_share=share)
        np.testing.assert_allclose(values[keep].mean(axis=0), kept[sim.targets], atol=1e-10)
        gain = values.mean(axis=0).sum() - sim.f_true[sim.targets].sum()
        self.assertGreater(gain, 5 * abs(values[keep].mean(axis=0).sum() - sim.f_true[sim.targets].sum()))


class TargetValues(unittest.TestCase):
    """The MSE study's per-target error on real-valued contributions (stored as float32)."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        n, r = 500, 4
        values = rng.normal(0.01, 2.0, size=(n, r)).astype(np.float32)
        true = np.array([0.01, 0.02, 0.0, 0.03])
        run = {'attacker_ratio': 0.05, 'target_set_size': r, 'seed': 1, 'role': 'utility_validation'}
        labels = (rng.random(n) < 0.05).astype(np.int8)
        cls.u = st.StudyRun(run, np.zeros((n, 4)), labels, values.astype(np.float64).sum(axis=1), 1.0, 0.0,
                            true.sum(), np.zeros((n, 3)), {}, {'values': values, 'true': true})
        cls.values, cls.true, cls.rng = values, true, rng

    def test_estimate_after_removal(self):
        flagged = self.rng.random(self.u.n) < 0.3
        want = self.values[~flagged].astype(np.float64).mean(axis=0)
        np.testing.assert_allclose(ms.target_estimate(self.u, flagged), want, atol=1e-9)
        self.assertAlmostEqual(ms.mse_target(self.u, flagged), float(np.mean((want - self.true) ** 2)), places=12)
        self.assertAlmostEqual(self.u.igr(flagged), (want.sum() - self.true.sum()) / (0.05 * 4), places=9)

    def test_prefix_objectives_match_the_direct_computation(self):
        order = self.rng.permutation(self.u.n)
        objectives = ms.prefix_objectives(self.u, order)
        for k in (0, 1, 57, 499):
            flagged = np.zeros(self.u.n, dtype=bool)
            flagged[order[:k]] = True
            self.assertAlmostEqual(objectives['mse'][k], ms.mse_target(self.u, flagged), places=9)
            self.assertAlmostEqual(objectives['igr'][k], self.u.igr(flagged) ** 2, places=6)
        self.assertTrue(np.isnan(objectives['mse'][-1]))

    def test_stored_run_keeps_the_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'run.npz')
            self.u.save(path)
            again = st.StudyRun.load(path)
        np.testing.assert_array_equal(again.targets['values'], self.values)
        np.testing.assert_array_equal(again.targets['true'], self.true)
        self.assertNotIn('bits', again.targets)


class PublishedBaselines(unittest.TestCase):
    """FIAD and Diffstats on RAPPOR reports (baselines/rappor_inputs.py)."""

    @staticmethod
    def _detect(detector, **kw):
        run = _run(**kw)
        sim = rs.simulate(run)
        support, ones = rappor_inputs.inputs(sim.reports, sim.cohorts, sim.enc)
        flagged = np.zeros(sim.n, dtype=bool)
        flagged[fiad_detect(support, run['epsilon'], 'RAPPOR') if detector == 'fiad' else
                diffstats_detect(support, ones, run['epsilon'], 256, 'RAPPOR')] = True
        fake = sim.labels == 1
        return flagged[fake].mean(), flagged[~fake].mean()          # share of the fake / genuine users flagged

    def test_reference_rates_match_genuine_reports(self):
        for eps in (0.4, 1.0, 4.0):
            sim = rs.simulate(_run(epsilon=eps, dataset_type='emoji', n=60_000))
            genuine = np.flatnonzero(sim.labels == 0)
            support, ones = rappor_inputs.inputs(sim.reports[genuine], sim.cohorts[genuine], sim.enc)
            self.assertEqual((support.shape, support.dtype), ((len(genuine), 256), np.dtype(bool)))
            other = np.ones_like(support)
            other[np.arange(len(genuine)), sim.items[genuine]] = False
            q = rappor_inputs.fiad_support_rate(eps)
            self.assertLess(abs(support[other].mean() / q - 1), 0.03)
            trials, p1, p0, rate = rappor_inputs.diffstats_rates(eps)
            self.assertEqual(trials, 128)
            self.assertGreater(p1, p0)
            self.assertLess(abs(ones.mean() / (trials * rate) - 1), 0.005)

    def test_diffstats_finds_the_count_spike_of_mga_a_and_not_apa(self):
        fake, genuine = self._detect('diffstats', attack='mga-a', attacker_ratio=0.1, n=40_000)
        self.assertGreater(fake, 0.8)
        self.assertLess(genuine, 0.15)
        fake, _ = self._detect('diffstats', attack='apa', attacker_ratio=0.1, n=40_000)
        self.assertLess(fake, 0.3)

    def test_fiad_finds_targets_only_above_its_minimum_support(self):
        # all 10 targets in every fake report, epsilon 4: their joint support 0.3 is above q = 0.078
        fake, genuine = self._detect('fiad', attack='mga-a', epsilon=4.0, attacker_ratio=0.3, splits=10, n=20_000)
        self.assertGreater(fake, 0.9)
        self.assertLess(genuine, 0.05)
        # the study's default setting: 4 of 10 targets, 5 % fake users; no itemset of 4 items reaches q
        fake, genuine = self._detect('fiad', attack='mga-a')
        self.assertEqual((fake, genuine), (0.0, 0.0))

    def test_flags_at_simulation_time_equal_the_later_baselines_stage(self):
        run = _run(attack='mga-a', attacker_ratio=0.1, domain=256, protocol='RAPPOR')
        u = st.simulate_run(run, {'block_candidates': 16}, processors=1, baselines=('fiad', 'diffstats'))
        rows = {r['model']: r for r in st.baseline_run(run, ['fiad', 'diffstats'], 1)}
        self.assertEqual(set(rows), {'no_defense', 'oracle', 'fiad', 'diffstats'})
        masks = {'no_defense': np.zeros(u.n, dtype=bool), 'oracle': u.labels == 1, **u.flags}
        for name, mask in masks.items():
            m = u.metrics(mask)
            self.assertEqual((rows[name]['TP'], rows[name]['FP']), (m['TP'], m['FP']))
            self.assertAlmostEqual(rows[name]['igr'], m['igr'], places=10)
            self.assertAlmostEqual(rows[name]['mse_target'], ms.mse_target(u, mask), places=12)


N, ROOT_NAME = 4000, 'mini_rappor'
VARIANTS = ['fixed_beta__four_features_unscaled', 'pooled_beta__four_features_unscaled']
FIXED_EPS = 'fixed_eps__four_features_unscaled'


def _design(epsilons=((1.0, 0.05), (1.0, 0.1), (2.0, 0.05), (2.0, 0.1))):
    runs = [{'dataset_type': d, 'protocol': 'RAPPOR', 'epsilon': e, 'attacker_ratio': b, 'target_set_size': 10,
             'splits': 4, 'train': 1, 'holdout': 1} for d in st.DATASETS for e, b in epsilons]
    return {'design': 'oat', 'attack': 'apa', 'feature_set': 'rappor', 'block_candidates': 16,
            'protocols': ['RAPPOR'], 'datasets': list(st.DATASETS), 'n': N, 'domain': 256, 'runs': runs,
            'defaults': {'epsilon': 2.0, 'attacker_ratio': 0.05, 'target_set_size': 10, 'splits': 4}}


class StudyPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.res, cls.ref = os.path.join(cls.tmp, 'results'), os.path.join(cls.tmp, 'reference')
        os.makedirs(os.path.join(cls.ref, 'designs', ROOT_NAME))
        os.makedirs(cls.res)
        with open(os.path.join(cls.ref, 'designs', ROOT_NAME, 'design_RAPPOR.json'), 'w') as f:
            json.dump(_design(), f)
        cls.override = {'roots': {ROOT_NAME: {'attack': 'apa', 'source_beta': 0.05, 'protocols': ['RAPPOR'],
                                              'reused_models': False}},
                        'reference_dir': cls.ref, 'heldout_baselines': [], 'trained_variants': VARIANTS,
                        'train': {'train_samples': 600, 'epochs': 2, 'patience': 2, 'batch_size': 64}}
        cls.cfg_path = cls._write('override.json', cls.override)
        cls.t_dir, cls.m_dir = os.path.join(cls.res, 'threshold'), os.path.join(cls.res, 'mse')
        t, m = ['--run-dir', cls.t_dir, '--processors', '1'], ['--run-dir', cls.m_dir, '--processors', '1']
        cls.rc = st.main(['init', '--results', cls.res, '--config', cls.cfg_path] + t)
        for cmd in ('simulate', 'train', 'select', 'score', 'table'):
            cls.rc |= st.main([cmd] + t)
        cls.rc |= ms.main(['init', '--results', cls.res, '--source', cls.t_dir, '--baselines'] + m)
        for cmd in ('simulate', 'select', 'score', 'table'):
            cls.rc |= ms.main([cmd] + m)
        cls.first_scores = pd.concat(pd.read_csv(os.path.join(cls.m_dir, 'scores', ROOT_NAME, 'cells', f), keep_default_na=False)
                                     for f in sorted(os.listdir(os.path.join(cls.m_dir, 'scores', ROOT_NAME, 'cells'))))
        # the model trained at epsilon 1 only, added to both finished run directories (run_rappor_study.sh main)
        cls.rc |= st.main(['extend', '--variants', FIXED_EPS] + t)
        for cmd in ('simulate', 'train', 'select'):
            cls.rc |= st.main([cmd] + t)
        cls.rc |= ms.main(['extend'] + m)
        for cmd in ('select', 'score', 'table'):
            cls.rc |= ms.main([cmd] + m)
        cls.cfg, cls.mcfg = st.load_cfg(cls.t_dir), ms.load_cfg(cls.m_dir)
        cls.scores = pd.concat(pd.read_csv(os.path.join(cls.m_dir, 'scores', ROOT_NAME, 'cells', f), keep_default_na=False)
                               for f in sorted(os.listdir(os.path.join(cls.m_dir, 'scores', ROOT_NAME, 'cells'))))
        # the cross-section models on the held-out runs of a higher-epsilon study (here: the same study)
        cls.x_dir = os.path.join(cls.res, 'cross_section')
        x = ['--run-dir', cls.x_dir]
        cls.rc |= xh.main(['init', '--results', cls.res, '--heldout', cls.m_dir, '--sources', cls.m_dir] + x)
        for cmd in ('score', 'table'):
            cls.rc |= xh.main([cmd] + x)
        # the higher-beta sweep from the MSE run directory, a small grid
        grid = {'grid': {'betas': [0.1], 'epsilons': [1.0, 1.5], 'splits': [4], 'default_splits': 4,
                         'default_epsilon': 1.0, 'high_epsilon_beta': 0.05, 'high_epsilons': [1.5]}, 'roots': {}}
        cls.h_dir = os.path.join(cls.res, 'high_beta')
        h = ['--run-dir', cls.h_dir, '--processors', '1']
        cls.rc |= hb.main(['init', '--results', cls.res, '--config', cls._write('grid.json', grid), '--sources', cls.m_dir,
                           '--baselines'] + h)
        for cmd in ('simulate', 'score', 'table'):
            cls.rc |= hb.main([cmd] + h)
        # FIAD and Diffstats on the held-out runs of both (run_rappor_study.sh baselines)
        cls.rc |= st.main(['baselines', '--methods', 'fiad', 'diffstats'] + t)
        cls.rc |= hb.main(['baselines', '--methods', 'fiad', 'diffstats'] + h)

    @classmethod
    def _write(cls, name, payload):
        path = os.path.join(cls.tmp, name)
        with open(path, 'w') as f:
            json.dump(payload, f)
        return path

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_every_stage_of_both_studies_succeeds(self):
        self.assertEqual(self.rc, 0)

    def test_epsilon_one_model_added_to_finished_run_directories(self):
        self.assertIn(FIXED_EPS, self.cfg['trained_variants'])
        self.assertEqual(self.mcfg['mse_models'][FIXED_EPS], ['all_beta'])
        self.assertTrue(any(k.startswith(FIXED_EPS + '/') for k in self.mcfg['models_sha256']))
        rows = self.scores[self.scores.model == 'fixed_eps_4f_unscaled']
        self.assertEqual(set(rows.threshold_rule) & {'fixed_p0.5', 'mse_all_beta'}, {'fixed_p0.5', 'mse_all_beta'})
        self.assertEqual(len(self.first_scores[self.first_scores.model == 'fixed_eps_4f_unscaled']), 0)
        # the models that were there before are scored again with the same values
        key = ['dataset_type', 'epsilon', 'attacker_ratio', 'kind', 'model', 'threshold_rule']
        old = self.first_scores.sort_values(key).reset_index(drop=True)
        new = self.scores[self.scores.model != 'fixed_eps_4f_unscaled'].sort_values(key).reset_index(drop=True)
        pd.testing.assert_frame_equal(old[key + ['f1', 'igr']], new[key + ['f1', 'igr']])
        self.assertEqual(ms.main(['extend', '--run-dir', self.m_dir]), 0)          # nothing more to add

    def test_cross_section_and_higher_beta_on_rappor(self):
        x = pd.read_csv(os.path.join(self.x_dir, 'scores', 'mse', ROOT_NAME, 'scored_runs.csv'), keep_default_na=False)
        self.assertTrue({'fixed_eps_4f_unscaled', 'fixed_beta_4f_unscaled', 'pooled_beta_4f_unscaled', 'no_defense',
                         'oracle'} <= set(x.model))
        self.assertTrue((x.protocol == 'RAPPOR').all())
        h = pd.read_csv(os.path.join(self.h_dir, 'scores', ROOT_NAME, 'scored_runs.csv'), keep_default_na=False)
        self.assertEqual(set(h.model), {'pooled_beta_4f_unscaled', 'no_defense', 'oracle'})
        self.assertEqual(sorted(set(h.epsilon.astype(float))), [1.0, 1.5])
        self.assertFalse({'fiad', 'diffstats'} & set(h.model))
        hcfg = hb.load_cfg(self.h_dir)
        self.assertEqual(hcfg['rappor']['variant'], self.cfg['rappor']['variant'])
        self.assertEqual(hcfg['heldout_baselines'], [])
        run = next(r for r in hb.plan(hcfg) if float(r['epsilon']) == 1.5)
        u = st.StudyRun.load(st.run_path(hcfg, run))
        self.assertAlmostEqual(u.run['epsilon_actual'], 1.5, places=9)       # resolved on demand, outside the grid
        self.assertEqual(u.run['rappor_variant'], self.cfg['rappor']['variant'])

    def test_configuration_records_requested_and_achieved_epsilon(self):
        for cfg in (self.cfg, self.mcfg):
            block = cfg['rappor']
            self.assertEqual(block['variant'], fo_config.RAPPOR_DEFAULT_VARIANT)
            self.assertEqual(block['fixed'], {'d': 256, 'B': 128, 'h': 2, 'C': 8, 'f': 0.5})
            self.assertEqual([s['epsilon_requested'] for s in block['settings']], [1.0, 2.0])
            for s in block['settings']:
                self.assertAlmostEqual(s['epsilon_actual'], s['epsilon_requested'], places=9)
                self.assertAlmostEqual(s['q'], 1 - s['p'], places=12)

    def test_stored_runs_carry_their_own_parameters(self):
        seen = set()
        for run in st.plan(self.cfg):
            u = st.StudyRun.load(st.run_path(self.cfg, run))
            record = u.run['rappor']
            self.assertEqual(record['epsilon_requested'], float(run['epsilon']))
            self.assertAlmostEqual(u.run['epsilon_actual'], float(run['epsilon']), places=9)
            self.assertAlmostEqual(record['p'], rappor.setting(run['epsilon']).config.p, places=12)
            self.assertEqual(u.run['rappor_variant'], fo_config.RAPPOR_DEFAULT_VARIANT)
            self.assertEqual((u.A, u.B), (1.0, 0.0))
            self.assertEqual(u.targets['values'].shape, (N, 10))
            self.assertEqual(u.feats.shape, (N, 4))
            self.assertEqual(u.raw3.shape, (N, 3))
            np.testing.assert_allclose(u.feats[:, 3], u.inputs('raw', st.V3)[:, 3])      # excess_share, unscaled
            seen.add((run['dataset_type'], float(run['epsilon']), run['role'], int(run['seed'])))
        self.assertEqual(len(seen), len(st.plan(self.cfg)))                # no seed shared between roles

    def test_scores_carry_the_privacy_columns_and_both_threshold_rules(self):
        s = self.scores
        for col in ('epsilon', 'epsilon_actual', 'rappor_f', 'rappor_p', 'rappor_q', 'rappor_h', 'rappor_variant'):
            self.assertIn(col, s.columns)
        self.assertTrue((s.protocol == 'RAPPOR').all())
        self.assertTrue(np.allclose(s.epsilon_actual.astype(float), s.epsilon.astype(float), atol=1e-9))
        rules = set(zip(s.model, s.threshold_rule))
        for want in (('pooled_beta_4f_unscaled', 'fixed_p0.5'), ('pooled_beta_4f_unscaled', 'mse_all_beta'),
                     ('fixed_beta_4f_unscaled', 'f1'), ('fixed_beta_4f_unscaled', 'mse'),
                     ('no_defense', ''), ('oracle', '')):
            self.assertIn(want, rules)
        self.assertFalse({'diffstats', 'fiad'} & set(s.model))
        none = s[s.model == 'no_defense']
        self.assertTrue((none.igr.astype(float) > 0.3).all())                       # the attack gains
        oracle = s[s.model == 'oracle']
        self.assertLess(oracle.mse_target.astype(float).mean(), none.mse_target.astype(float).mean())

    def test_baselines_stage_is_on_the_population_the_models_were_scored_on(self):
        key = ['dataset_type', 'epsilon', 'attacker_ratio', 'splits', 'seed']
        high_beta = pd.read_csv(os.path.join(self.h_dir, 'scores', ROOT_NAME, 'scored_runs.csv'), keep_default_na=False)
        for run_dir, scores in ((self.t_dir, self.scores), (self.h_dir, high_beta)):
            files = [os.path.join(d, f) for d, _, fs in os.walk(os.path.join(run_dir, 'baseline_runs')) for f in fs]
            rows = pd.concat(pd.read_csv(f, keep_default_na=False) for f in files)
            self.assertEqual(set(rows.model), {'no_defense', 'oracle', 'fiad', 'diffstats'})
            for reference in ('no_defense', 'oracle'):
                a = rows[rows.model == reference].set_index(key)[['igr', 'mse_target']].astype(float).sort_index()
                b = scores[scores.model == reference].astype({k: a.index.dtypes[k] for k in key}).set_index(key)[
                    ['igr', 'mse_target']].astype(float).sort_index()
                self.assertEqual(len(a), len(files))
                self.assertEqual(list(a.index), list(b.index))
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)

    def test_init_reports_an_infeasible_epsilon(self):
        ref = os.path.join(self.tmp, 'reference_eps6')
        os.makedirs(os.path.join(ref, 'designs', ROOT_NAME))
        with open(os.path.join(ref, 'designs', ROOT_NAME, 'design_RAPPOR.json'), 'w') as f:
            json.dump(_design(((2.0, 0.05), (6.0, 0.05))), f)
        path = self._write('eps6.json', {**self.override, 'reference_dir': ref})
        with self.assertRaises(SystemExit) as error:
            st.main(['init', '--results', self.res, '--config', path, '--run-dir', os.path.join(self.res, 'y')])
        self.assertIn('Infeasible RAPPOR setting', str(error.exception))
        self.assertIn('epsilon 6', str(error.exception))
        self.assertFalse(os.path.exists(os.path.join(self.res, 'y')))

    def test_the_feature_variant_changes_features_not_reports(self):
        run = next(r for r in st.plan(self.cfg) if r['role'] == 'heldout_test')
        design = st._read(self.cfg['roots'][ROOT_NAME]['design']['RAPPOR'])
        a = st.simulate_run({**run, 'rappor_variant': 'F4'}, design)
        b = st.simulate_run({**run, 'rappor_variant': 'F6'}, design)
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_array_equal(a.targets['values'], b.targets['values'])
        np.testing.assert_array_equal(a.raw3[:, 2], b.raw3[:, 2])
        self.assertFalse(np.array_equal(a.raw3[:, 0], b.raw3[:, 0]))

    def test_shipped_designs_resolve(self):
        for root, spec in st.KNOWN_ROOTS.items():
            if spec['protocols'] != ['RAPPOR']:
                continue
            design = st._read(os.path.join(st.REFERENCE, 'designs', root, 'design_RAPPOR.json'))
            self.assertEqual((design['attack'], design['feature_set'], design['domain'], design['n']),
                             (spec['attack'], 'rappor', 256, 500_000))
            eps = sorted({g['epsilon'] for g in design['runs']})
            self.assertTrue(all(rappor.setting(e).feasible for e in eps))
            self.assertEqual(eps, [s['epsilon_requested'] for s in design['rappor']['settings']])
            if 'eps_1_2_4' in root:
                self.assertEqual(eps, [1.0, 2.0, 4.0])
                self.assertEqual([x['epsilon'] for x in design['infeasible_epsilons']], [6.0])
            else:
                self.assertEqual(eps, [0.1, 0.2, 0.4, 0.6, 0.8, 1.0])


if __name__ == '__main__':
    unittest.main()
