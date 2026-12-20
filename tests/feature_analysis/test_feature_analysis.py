"""Feature analysis (attacker_detector/frequency_oracles/studies/feature_analysis/study.py): plan seeds, stored columns, rollout, permutation
importance, and a miniature of the whole pipeline with random checkpoints.

    python -m unittest discover -s tests/feature_analysis -t .
"""
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from attacker_detector.frequency_oracles.studies.feature_analysis import study as fa
from attacker_detector.frequency_oracles.analysis import igr as igr
from attacker_detector import reference_beta as refbeta
from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st
from attacker_detector.frequency_oracles.generation.features import extract_user_level_features_diffstats_style

N = 6000
PROTOCOLS = ['OUE', 'HST_User']
SMALL = {'d_token': 16, 'n_heads': 2, 'n_layers': 2, 'ffn_d_multiplier': 1.33,
         'attention_dropout': 0.1, 'residual_dropout': 0.0}


def _fake_ft(path, n_features, spec, seed):
    torch.manual_seed(seed)
    model = igr.build_ft(n_features, spec)
    os.makedirs(path, exist_ok=True)
    torch.save({'model_state_dict': model.state_dict()}, os.path.join(path, 'model.pt'))


class PlanSeeds(unittest.TestCase):
    def test_same_seeds_as_threshold_scaling_study(self):
        root, design = fa.design_of({}, 'mga-a', 'OUE')
        tcfg = {'roots': {root: {'attack': 'mga-a', 'source_beta': 0.05, 'protocols': ['OUE'],
                                 'design': {'OUE': design}}},
                'base_seed': 42, 'pooled_all_beta_calibration': False, 'trained_variants': {}}
        ts = {(r['role'], r['dataset_type'], float(r['epsilon']), float(r['attacker_ratio']), int(r['splits']),
               int(r['replicate'])): r['seed'] for r in st.plan(tcfg)}
        cfg = {'attacks': ['mga-a'], 'protocols': {'mga-a': ['OUE']}, 'datasets': list(fa.DATASETS),
               'train_grid': 'source_beta', 'n': None}
        runs = fa.plan(cfg)
        self.assertEqual(sum(r['role'] == 'heldout_test' for r in runs), 3)
        self.assertEqual(sum(r['role'] == 'train_source' for r in runs), 27)     # nine source-beta configs each
        for r in runs:
            k = (r['role'], r['dataset_type'], float(r['epsilon']), float(r['attacker_ratio']), int(r['splits']),
                 int(r['replicate']))
            self.assertEqual(ts[k], r['seed'], k)
        held = [r for r in runs if r['role'] == 'heldout_test']
        self.assertTrue(all(r['default_point'] and float(r['epsilon']) == 1.0 for r in held))

    def test_hst_server_only_under_mga_a(self):
        self.assertIn('HST_Server', fa.PROTOCOLS['mga-a'])
        self.assertNotIn('HST_Server', fa.PROTOCOLS['apa'])
        self.assertIn('OLH_User', fa.PROTOCOLS['apa'])


class StoredColumns(unittest.TestCase):
    def test_columns_are_the_extractor_columns(self):
        """The sixteen initial columns are the extractor's v1 output on the same reports; the block features
        and the overlap ratio are reproduced by the diagnostics."""
        cfg = {'attacks': ['mga-a'], 'protocols': {'mga-a': ['HST_User']}, 'datasets': ['fire'],
               'train_grid': 'default', 'n': 4000}
        run = [r for r in fa.plan(cfg) if r['role'] == 'heldout_test'][0]
        X, targets, support, labels, _, one_list = igr.simulate(run, 1)
        v1 = extract_user_level_features_diffstats_style(support_list=support, one_list=one_list,
                                                         epsilon=run['epsilon'], protocol=run['protocol'],
                                                         domain=run['domain'], n=len(labels), feature_set='v1')
        v2 = np.asarray(extract_user_level_features_diffstats_style(
            support_list=support, one_list=one_list, epsilon=run['epsilon'], protocol=run['protocol'],
            domain=run['domain'], n=len(labels), feature_set='v2'))
        cols = {n: v2[:, j] for j, n in enumerate(fa.V2)}
        cols.update(fa.analytic_columns(one_list, run))
        np.testing.assert_array_equal(np.column_stack([cols[c] for c in fa.INITIAL]), v1)
        count, diag = fa.item_diagnostics(support, run, targets, X, labels, 16, cols)
        self.assertLess(diag['block_check_max_abs_diff'], 1e-9)
        self.assertEqual(diag['r'], 10)
        self.assertTrue(np.all(count >= 0))


class Attention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = igr.build_ft(5, SMALL)
        self.x = torch.randn(64, 5)

    def test_forward_is_the_model(self):
        lg, atts = fa.forward_with_attention(self.model, self.x)
        with torch.no_grad():
            np.testing.assert_allclose(lg.detach().numpy(), self.model(self.x).reshape(-1).numpy(), atol=1e-5)
        self.assertEqual(len(atts), SMALL['n_layers'])
        self.assertEqual(tuple(atts[0].shape), (64, 6, 6))

    def test_rollout_is_a_distribution(self):
        with torch.no_grad():
            _, atts = fa.forward_with_attention(self.model, self.x)
            r = fa.rollout(atts).numpy()
        self.assertEqual(r.shape, (64, 5))
        self.assertTrue((r >= 0).all())
        np.testing.assert_allclose(r.sum(axis=1), 1.0, atol=1e-5)

    def test_rollout_of_one_layer(self):
        A = torch.softmax(torch.randn(3, 4, 4), dim=-1)
        expect = (0.5 * A + 0.5 * torch.eye(4))[:, 0, 1:]
        np.testing.assert_allclose(fa.rollout([A]).numpy(), (expect / expect.sum(-1, keepdim=True)).numpy(),
                                   atol=1e-6)


class Permutation(unittest.TestCase):
    def test_only_the_used_feature_matters(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(4000, 3))
        y = (X[:, 0] + 0.3 * rng.normal(size=4000) > 1).astype(int)
        base, single, grouped = fa.permutation_importance(lambda Z: Z[:, 0], X, y, ['a', 'b', 'c'],
                                                          {'bc': ['b', 'c']}, 3, 0)
        self.assertGreater(base, 0.9)
        self.assertGreater(single['a'][0], 0.3)
        self.assertEqual(single['b'][0], 0.0)
        self.assertEqual(grouped['bc'][0], 0.0)

    def test_groups_of(self):
        self.assertEqual(fa.groups_of(fa.CURRENT), {'count': ['one_deviation', 'excess_share'],
                                                    'block': ['block_projection', 'block_overlap']})
        self.assertNotIn('target_items', fa.groups_of(fa.FEATURE_SETS['block_pair']))


class Pipeline(unittest.TestCase):
    """init -> simulate -> correlation -> xgboost -> attention -> table on runs of N users, OUE and HST-User,
    MGA-A, with random 14-feature and four-feature checkpoints."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        res = os.path.join(cls.tmp, 'results')
        ts, v2root, v2data = (os.path.join(res, 'ts'), os.path.join(res, 'v2'), os.path.join(cls.tmp, 'output'))
        variant = 'fixed_beta__four_features_unscaled'
        refbeta._write_json(os.path.join(os.makedirs(ts) or ts, 'study_config.json'), {
            'roots': {'oat_v3_n500k': {'attack': 'mga-a', 'protocols': PROTOCOLS}},
            'trained_variants': {variant: {'model': 'x', 'source': 'raw', 'features': fa.CURRENT, 'train': SMALL}}})
        for i, P in enumerate(PROTOCOLS):
            os.makedirs(os.path.join(v2data, P))
            refbeta._write_json(os.path.join(v2data, P, 'norm_stats.json'),
                                {'feature_names': fa.V2, 'mean': [0.0] * 14, 'std': [1.0] * 14})
            for D in fa.DATASETS:
                for kind in fa.KINDS:
                    c = fa.cell(D, P, kind)
                    _fake_ft(os.path.join(v2root, kind, c), 14, igr.FT_SPEC, i)
                    d = os.path.join(ts, 'variants', variant, 'oat_v3_n500k', kind, c)
                    _fake_ft(d, 4, {**igr.FT_SPEC, **SMALL}, i)
                    refbeta._write_json(os.path.join(d, 'scaler.json'), {'feature_names': fa.CURRENT,
                                                                         'mean': [0.0] * 4, 'std': [1.0] * 4})
        cls.run_dir = os.path.join(res, 'feature_analysis')
        common = ['--run-dir', cls.run_dir]
        assert fa.main(['init', *common, '--ts-run', ts, '--v2-root', f'mga-a={v2root}', '--v2-data',
                        f'mga-a={v2data}', '--attacks', 'mga-a', '--protocols', *PROTOCOLS, '--n', str(N),
                        '--perm-repeats', '2', '--perm-cap', '3000', '--xgb-estimators', '20']) == 0
        for stage in ('simulate', 'correlation', 'xgboost', 'attention', 'table'):
            extra = ['--processors', '1'] if stage == 'simulate' else ['--threads', '2'] if stage == 'xgboost' else []
            if stage == 'correlation':
                extra = ['--shift-sample', '2000']
            assert fa.main([stage, *common, *extra]) == 0, stage
        cls.tables = os.path.join(cls.run_dir, 'tables')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_models_found(self):
        cfg = fa.load_cfg(self.run_dir)
        fams = pd.DataFrame(cfg['models']).groupby('family').size().to_dict()
        self.assertEqual(fams, {'v2': 12, 'current': 12})

    def test_runs_stored(self):
        cfg = fa.load_cfg(self.run_dir)
        for r in fa.plan(cfg):
            u = fa.load_run(cfg, r)
            self.assertEqual(u['X'].shape, (N, len(fa.COLUMNS)))
            self.assertEqual(int(u['labels'].sum()), round(0.05 * N))

    def test_tables(self):
        met = pd.read_csv(os.path.join(self.tables, 'xgb_metrics.csv'))
        self.assertEqual(len(met), len(PROTOCOLS) * 3 * 2 * len(fa.FEATURE_SETS))
        self.assertTrue(met.auc.between(0, 1).all())
        imp = pd.read_csv(os.path.join(self.tables, 'xgb_importance.csv'))
        tot = imp[imp.total_gain > 0].groupby(['protocol', 'dataset', 'kind', 'feature_set']).total_gain.sum()
        np.testing.assert_allclose(tot.values, 1.0, atol=1e-9)
        ft = pd.read_csv(os.path.join(self.tables, 'ft_importance.csv'))
        roll = ft.groupby(['variant', 'protocol', 'dataset', 'kind']).rollout_all.sum()
        np.testing.assert_allclose(roll.values, 1.0, atol=1e-4)
        self.assertEqual(len(pd.read_csv(os.path.join(self.tables, 'ft_metrics.csv'))), 24)
        sig = pd.read_csv(os.path.join(self.tables, 'label_signal.csv'))
        self.assertEqual(set(sig.feature), set(fa.CORR_FEATURES))
        diag = pd.read_csv(os.path.join(self.tables, 'block_diagnostics.csv'))
        self.assertEqual(len(diag), len(PROTOCOLS) * 3 * 2)
        corr = pd.read_csv(os.path.join(self.tables, 'correlation.csv'))
        self.assertEqual(set(corr.method), {'pearson', 'spearman'})

    def test_resume_skips_finished_work(self):
        self.assertEqual(fa.main(['xgboost', '--run-dir', self.run_dir]), 0)
        self.assertEqual(fa.main(['attention', '--run-dir', self.run_dir]), 0)


if __name__ == '__main__':
    unittest.main()
