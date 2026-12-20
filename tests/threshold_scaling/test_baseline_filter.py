"""A slow baseline can be limited to some held-out runs (cfg['baselines_only_at']); the higher-epsilon study's
configuration and designs agree with each other."""
import json
import os
import unittest

from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st

HERE = os.path.join(st.ROOT, 'scripts', 'threshold_scaling_study')


def run(role='heldout_test', epsilon=1.0, beta=0.05, splits=4):
    return {'role': role, 'epsilon': epsilon, 'attacker_ratio': beta, 'splits': splits}


class BaselineFilter(unittest.TestCase):
    def test_no_filter_gives_every_baseline_on_held_out_runs_only(self):
        cfg = {'heldout_baselines': ['diffstats', 'fiad']}
        self.assertEqual(st.heldout_baselines(cfg, run()), ['diffstats', 'fiad'])
        self.assertEqual(st.heldout_baselines(cfg, run(beta=0.2, splits=8)), ['diffstats', 'fiad'])
        for role in ('train_source', 'validation', 'utility_validation', 'train_other', 'validation_other'):
            self.assertEqual(st.heldout_baselines(cfg, run(role)), [])

    def test_a_filtered_method_is_kept_only_where_the_settings_match(self):
        cfg = {'heldout_baselines': ['diffstats', 'fiad'],
               'baselines_only_at': {'fiad': {'attacker_ratio': 0.05, 'splits': 4}}}
        for eps in (1.0, 2.0, 4.0, 6.0):
            self.assertEqual(st.heldout_baselines(cfg, run(epsilon=eps)), ['diffstats', 'fiad'])
        self.assertEqual(st.heldout_baselines(cfg, run(beta=0.2)), ['diffstats'])
        self.assertEqual(st.heldout_baselines(cfg, run(splits=8)), ['diffstats'])
        self.assertEqual(st.heldout_baselines(cfg, run('utility_validation')), [])


class HighEpsilonStudy(unittest.TestCase):
    def setUp(self):
        self.cfg = json.load(open(os.path.join(HERE, 'high_eps.json')))

    def test_only_the_two_four_feature_unscaled_models_are_trained(self):
        self.assertEqual(sorted(self.cfg['trained_variants']),
                         ['fixed_beta__four_features_unscaled', 'pooled_beta__four_features_unscaled'])
        for v in self.cfg['trained_variants']:
            self.assertIn(v, st.TRAINED)

    def test_designs_hold_the_epsilon_sweep_and_every_beta(self):
        for root, rc in self.cfg['roots'].items():
            self.assertFalse(rc['reused_models'])
            for P in rc['protocols']:
                d = json.load(open(os.path.join(HERE, 'reference', 'designs', root, f'design_{P}.json')))
                self.assertEqual((d['attack'], d['protocols'], d['n']), (rc['attack'], [P], 500000))
                for D in st.DATASETS:
                    runs = [g for g in d['runs'] if g['dataset_type'] == D]
                    sweep = sorted(g['epsilon'] for g in runs if g['attacker_ratio'] == 0.05 and g['splits'] == 4)
                    self.assertEqual(sweep, [1.0, 2.0, 4.0, 6.0])
                    self.assertEqual(sorted({g['attacker_ratio'] for g in runs}), [0.01, 0.05, 0.06, 0.08, 0.1, 0.2])
                    self.assertEqual(sorted({g['splits'] for g in runs}), [2, 4, 6, 8])
                    self.assertEqual(len(runs), 12)
                    # everything off the epsilon sweep is at epsilon 1, as in the main design
                    self.assertTrue(all(g['epsilon'] == 1.0 for g in runs
                                        if g['attacker_ratio'] != 0.05 or g['splits'] != 4))

    def test_hst_server_only_under_mga_a(self):
        for root, rc in self.cfg['roots'].items():
            self.assertEqual('HST_Server' in rc['protocols'], rc['attack'] == 'mga-a')

    def test_fiad_is_limited_to_the_epsilon_sweep(self):
        self.assertEqual(self.cfg['baselines_only_at'], {'fiad': {'attacker_ratio': 0.05, 'splits': 4}})


if __name__ == '__main__':
    unittest.main()


class FittingBudget(unittest.TestCase):
    """Few settings at the source beta (7 in the high-epsilon study): 500,000 rows would ask one run for more
    fake users than it holds, so the budget is lowered; with 9 settings or more it is unchanged."""

    @staticmethod
    def frame(k, fakes=250, n=5000):
        import numpy as np
        import pandas as pd
        y = np.r_[np.ones(fakes, int), np.zeros(n - fakes, int)]
        f = pd.concat([pd.DataFrame({'dataset_type': 'fire', 'protocol': 'OUE', 'epsilon': float(c),
                                     'attacker_ratio': 0.05, 'target_set_size': 10, 'splits': 4, 'run': c, 'y': y})
                       for c in range(k)], ignore_index=True)
        f['idx'] = range(len(f))
        return f

    def test_budget_is_lowered_to_what_the_runs_hold(self):
        from attacker_detector import reference_beta as rb
        f = self.frame(7)
        with self.assertRaises(ValueError):
            rb.sample_development_rows(f, f, 5000, 0.1, 42)
        ts = st.fitting_budget(f, f, 5000, 0.1)
        self.assertLess(ts, 5000)
        self.assertGreater(ts, 3800)                     # close to 7 settings x 250 x 2 classes / 0.9
        tr, va, rows = rb.sample_development_rows(f, f, ts, 0.1, 42)
        self.assertEqual(len(tr) + len(va), ts)
        self.assertTrue(all(r['optimization_rows_per_class'] <= 250 for r in rows))

    def test_enough_settings_keep_the_budget(self):
        f = self.frame(9)
        self.assertEqual(st.fitting_budget(f, f, 5000, 0.1), 5000)
