"""MLP baseline (attacker_detector/frequency_oracles/studies/mlp_baseline/study.py): the whole pipeline on a miniature
threshold and scaling study, its MSE threshold study and a miniature higher-beta sweep.

    python -m unittest discover -s tests/mlp_baseline -t .
"""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

from attacker_detector import reference_beta as refbeta
from attacker_detector.frequency_oracles.studies.high_beta_sweep import study as hb
from attacker_detector.frequency_oracles.studies.mlp_baseline import study as mb
from attacker_detector.frequency_oracles.studies.mse_threshold import study as ms
from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st
from attacker_detector.models import RobustAttackerDetector
from tests.threshold_scaling import test_study as base

ROOT_NAME, P = base.ROOT_NAME, base.P
VARIANTS = [mb.POOLED, mb.FIXED_BETA, mb.FIXED_EPS]
UNITS = {'mini': (['mse_run'], {v: None for v in VARIANTS})}
SETS = {'high_beta': ('high_beta', 'hb_run', ['mini']), 'cross_section_high_eps': ('high_eps', 'mini', ['mini'])}


def _listing(d):
    return sorted((os.path.join(r, f), os.path.getsize(os.path.join(r, f)), os.path.getmtime(os.path.join(r, f)))
                  for r, _, fs in os.walk(d) for f in fs)


class MlpBaselinePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.res, ref = os.path.join(cls.tmp, 'results'), os.path.join(cls.tmp, 'reference')
        os.makedirs(os.path.join(ref, 'designs', ROOT_NAME))
        refbeta._write_json(os.path.join(ref, 'designs', ROOT_NAME, f'design_{P}.json'), base._design())
        override, grid = os.path.join(cls.tmp, 'override.json'), os.path.join(cls.tmp, 'grid.json')
        with open(override, 'w') as f:
            json.dump({'roots': {ROOT_NAME: {'attack': 'mga-a', 'source_beta': 0.05, 'protocols': [P], 'reused_models': False}},
                       'reference_dir': ref, 'trained_variants': VARIANTS,
                       'train': {'train_samples': 600, 'epochs': 2, 'patience': 2, 'batch_size': 64}}, f)
        with open(grid, 'w') as f:
            json.dump({'grid': {'betas': [0.2], 'epsilons': [0.5, 1.0], 'splits': [4], 'default_splits': 4,
                                'default_epsilon': 1.0, 'high_epsilons': [2.0], 'high_epsilon_beta': 0.05}, 'roots': {}}, f)
        cls.source, cls.mse, cls.hb = (os.path.join(cls.res, d) for d in ('source_run', 'mse_run', 'hb_run'))
        one = ['--processors', '1']
        cls.rc = st.main(['init', '--results', cls.res, '--config', override, '--run-dir', cls.source, '--baselines'] + one)
        for cmd in ('simulate', 'train', 'select'):
            cls.rc |= st.main([cmd, '--run-dir', cls.source] + one)
        cls.rc |= ms.main(['init', '--results', cls.res, '--source', cls.source, '--run-dir', cls.mse, '--baselines'] + one)
        for cmd in ('simulate', 'select', 'score', 'table'):
            cls.rc |= ms.main([cmd, '--run-dir', cls.mse] + one)
        cls.rc |= hb.main(['init', '--results', cls.res, '--config', grid, '--sources', cls.mse, '--run-dir', cls.hb, '--baselines'])
        cls.rc |= hb.main(['simulate', '--run-dir', cls.hb] + one)
        # one training run and one held-out run are gone from the existing directories
        cls.lost = []
        s, m = st.load_cfg(cls.source), ms.load_cfg(cls.mse)
        for c, role in ((s, 'train_source'), (m, 'heldout_test')):
            p = st.run_path(c, next(r for r in st.plan(c) if r['role'] == role))
            cls.lost.append((p, st.StudyRun.load(p)))
            os.remove(p)
        cls.before = [x for d in (cls.source, cls.mse, cls.hb) for x in _listing(d)]
        cls.patches = [mock.patch.object(mb, 'UNITS', UNITS), mock.patch.object(mb, 'SETS', SETS)]
        for p in cls.patches:
            p.start()
            cls.addClassCleanup(p.stop)
        cls.run_dir = os.path.join(cls.res, 'mlp_run')
        cls.base = ['--run-dir', cls.run_dir] + one
        cls.rc |= mb.main(['init', '--results', cls.res] + cls.base)
        for cmd in ('plan', 'simulate', 'train', 'select', 'score', 'table'):
            cls.rc |= mb.main([cmd] + cls.base)
        cls.cfg = mb.load_cfg(cls.run_dir)
        cls.scored = pd.read_csv(os.path.join(cls.run_dir, 'scores', 'scored_runs.csv'), keep_default_na=False, na_values=['nan'])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_every_stage_succeeds_and_the_existing_directories_are_untouched(self):
        self.assertEqual(self.rc, 0)
        self.assertEqual(self.before, [x for d in (self.source, self.mse, self.hb) for x in _listing(d)])

    def test_the_models_are_mlps_on_the_rows_of_their_ft_transformer(self):
        jobs = mb.train_jobs(self.cfg)
        self.assertEqual(len(jobs), len(VARIANTS) * len(st.DATASETS) * 2)
        t = mb.train_cfg(self.cfg, 'mini')
        for _, variant, root, p, kind, D in jobs:
            d = st.variant_dir(t, variant, root, kind, D, p)
            self.assertTrue(d.startswith(self.run_dir))
            state = torch.load(os.path.join(d, 'model.pt'), map_location='cpu')
            RobustAttackerDetector(4, hidden_sizes=mb.HIDDEN_SIZES).load_state_dict(state.get('model_state_dict', state))
            rec = st._read(os.path.join(d, 'threshold.json'))
            self.assertEqual((rec['model']['type'], rec['features']), ('mlp', st.V3))
        twin = mb.twin_check(self.cfg)
        self.assertEqual(len(twin), len(jobs))
        kept = twin[twin.runs_simulated_again == 0]
        self.assertEqual(len(kept), 12)         # the lost run (epsilon 0.5) is in 3 cells of the pooled and fixed-beta models
        self.assertTrue(kept.same_rows.astype(bool).all() and kept.same_scaler.astype(bool).all())
        self.assertFalse(twin[twin.runs_simulated_again > 0].same_scaler.astype(bool).any())     # OUE: other noise, noticed

    def test_other_training_rows_without_a_lost_run_are_an_error(self):
        t = mb.train_cfg(self.cfg, 'mini')
        row = mb.twin_check(self.cfg).query('runs_simulated_again == 0').iloc[0]
        p = os.path.join(st.variant_dir(t, row.variant, row.root, row.kind, row.dataset, row.protocol), 'scaler.json')
        good = st._read(p)
        try:
            refbeta._write_json(p, {**good, 'mean': [m + 1 for m in good['mean']]})
            self.assertEqual(mb.main(['table'] + self.base), 1)
        finally:
            refbeta._write_json(p, good)
        self.assertEqual(mb.main(['table'] + self.base), 0)

    def test_a_lost_run_is_simulated_again_with_the_same_users(self):
        t, e = mb.train_cfg(self.cfg, 'mini'), mb.eval_cfg(self.cfg, 'mini')
        for (path, old), c in zip(self.lost, (t, e)):
            self.assertFalse(os.path.exists(path))
            new = st.StudyRun.load(st.run_path(c, old.run))
            self.assertTrue(st.run_path(c, old.run).startswith(self.run_dir))
            np.testing.assert_array_equal(new.labels, old.labels)
            np.testing.assert_array_equal(new.targets['true'], old.targets['true'])      # items and target set
        made = [f for _, _, fs in os.walk(os.path.join(self.run_dir, 'simulated_runs')) for f in fs]
        self.assertEqual(len(made), 2)

    def test_scores_are_on_the_users_the_ft_transformer_was_scored_on(self):
        ft = pd.read_csv(os.path.join(self.mse, 'scores', ROOT_NAME, 'scored_runs.csv'), keep_default_na=False)
        key = ['dataset_type', 'epsilon', 'attacker_ratio', 'splits', 'seed', 'model']
        own = self.scored[self.scored.evaluation_set == mb.OWN]
        refs = own[own.kind == 'both'].merge(ft[ft.kind == 'both'], on=key, suffixes=('', '_ft'))
        self.assertEqual(len(refs), 2 * 9)
        refs = refs[~((refs.seed == self.lost[1][1].run['seed']) & (refs.dataset_type == self.lost[1][1].run['dataset_type']))]
        self.assertEqual(len(refs), 2 * 8)
        np.testing.assert_allclose(refs.igr.astype(float), refs.igr_ft.astype(float), atol=1e-12)

    def test_every_model_is_scored_at_the_threshold_the_figures_draw(self):
        rule = {'mlp_pooled_beta': 'mse_all_beta', 'mlp_fixed_eps': 'mse_all_beta', 'mlp_fixed_beta': 'mse'}
        s = self.scored
        for name, runs, models in ((mb.OWN, 9, rule), ('cross_section_high_eps', 9, rule), ('high_beta', 9, ['mlp_pooled_beta'])):
            x = s[s.evaluation_set == name]
            self.assertEqual(set(x.model) - {'no_defense', 'oracle'}, set(models))
            for m in models:
                for kind in ('in_dist', 'cross'):
                    y = x[(x.model == m) & (x.kind == kind) & (x.threshold_rule == rule[m])]
                    self.assertEqual(len(y), runs, (name, m, kind))
                    self.assertTrue(np.isfinite(y.f1.astype(float)).all())

    def test_the_stored_score_is_the_network_at_its_threshold(self):
        t, e = mb.train_cfg(self.cfg, 'mini'), mb.eval_cfg(self.cfg, 'mini')
        det = next(d for d in ms.detectors(e, t, ROOT_NAME, P, 'cross', 'fire') if d['model'] == 'mlp_pooled_beta')
        u = st.load_runs(e, ROOT_NAME, 'heldout_test', P, ['fire'])[0]
        net = RobustAttackerDetector(4, hidden_sizes=mb.HIDDEN_SIZES)
        net.load_state_dict(torch.load(os.path.join(det['dir'], 'model.pt'), map_location='cpu')['model_state_dict'])
        x = (u.inputs('raw', st.V3) - np.array(det['norm']['mean'])) / np.array(det['norm']['std'])
        with torch.no_grad():
            z = net.eval()(torch.from_numpy(x.astype(np.float32))).reshape(-1).numpy().astype(float)
        got = u.metrics(z > det['thresholds']['mse_all_beta'])
        s = self.scored
        row = s[(s.evaluation_set == mb.OWN) & (s.model == 'mlp_pooled_beta') & (s.kind == 'cross') & (s.seed == u.run['seed'])
                & (s.dataset_type == 'fire') & (s.threshold_rule == 'mse_all_beta')].iloc[0]
        self.assertLessEqual(abs(int(row.flagged) - got['flagged']), 1)

    def test_a_second_call_trains_and_scores_nothing(self):
        before = _listing(os.path.join(self.run_dir, 'variants')) + _listing(os.path.join(self.run_dir, 'thresholds'))
        for cmd in ('simulate', 'train', 'select', 'score'):
            self.assertEqual(mb.main([cmd] + self.base), 0)
        self.assertEqual(before, _listing(os.path.join(self.run_dir, 'variants')) + _listing(os.path.join(self.run_dir, 'thresholds')))

    def test_init_creates_nothing_when_a_run_directory_is_missing(self):
        new = os.path.join(self.res, 'mlp_run2')
        with mock.patch.object(mb, 'UNITS', {**UNITS, 'gone': (['not_there'], {mb.POOLED: None})}):
            with self.assertRaises(SystemExit) as e:
                mb.main(['init', '--results', self.res, '--run-dir', new])
        self.assertIn('unit gone', str(e.exception))
        self.assertFalse(os.path.exists(new))


class Units(unittest.TestCase):
    def test_the_units_cover_every_pair_once_per_model_version(self):
        """Each attack-protocol pair the figures draw has each version from the run directory the figures take it from."""
        import sys
        sys.path.insert(0, os.path.join(st.ROOT, 'scripts', 'plots'))
        import mse_study_data as D
        for unit in mb.UNITS:
            self.assertIn(unit, ['main', *D.RUNS])
        self.assertEqual({os.path.basename(p) for u, p in D.RUNS.items()}, {mb.UNITS[u][0][0] for u in mb.UNITS if u != 'main'})


if __name__ == '__main__':
    unittest.main()
