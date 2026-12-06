"""Correction target for the set models (standard estimate + learned correction, penalty gamma chosen on
validation), the 'relative' feature view, the ratio-to-standard validation score and the train / validate on
another source split."""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

from attacker_detector.mean_variance.features import standard_moments
from attacker_detector.mean_variance.methods import StandardMethod, make_method
from attacker_detector.mean_variance.methods.checkpoint import load_checkpoint, save_checkpoint
from attacker_detector.mean_variance.methods.set_models import (
    SetRecovery, feature_names, ratio_to_standard, tokens_and_context,
)
from tests.mean_variance.test_features_methods import make_obs, training_rounds

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'scripts', 'mean_variance'))
from run import training_plan, training_sets  # noqa: E402

LOCATION_CUES = ('report_norm', 'standard_mean', 'standard_variance', 'boundary_dist', 'y_over_s')


def fitted(arch, protocol, view, epochs=1, grid=(0.0, 1.0), k=10, **kw):
    tr, va = training_rounds(protocol, k), training_rounds(protocol, 4)
    return SetRecovery(arch, feature_view=view, target='correction', gamma_grid=grid, epochs=epochs,
                       token_cap=256, device='cpu', val_metric='ratio_to_standard', **kw).fit(tr, va)


class TestCorrectionTarget(unittest.TestCase):
    def test_untrained_model_is_standard_aggregation(self):
        for protocol in ('PM', 'SR'):
            obs, *_ = make_obs(protocol, fake=150, seed=3)
            std = StandardMethod().predict(obs)
            for arch in ('deepsets', 'settransformer'):
                for view in ('minimal', 'context', 'relative'):
                    m = fitted(arch, protocol, view, epochs=0)          # zero-initialised last layer only
                    out = m.predict(obs)
                    self.assertEqual((out.mean_raw, out.var_raw), (std.mean_raw, std.var_raw), (protocol, arch, view))
                    self.assertEqual((out.mean, out.var), (std.mean, std.var))

    def test_gamma_chosen_on_validation(self):
        m = fitted('deepsets', 'PM', 'relative', epochs=2, grid=(0.0, 0.3, 3.0))
        scores = [g['best_val'] for g in m.gamma_scores_]
        self.assertEqual([g['gamma'] for g in m.gamma_scores_], [0.0, 0.3, 3.0])
        self.assertEqual(m.gamma_, m.gamma_scores_[int(np.argmin(scores))]['gamma'])
        self.assertEqual(m.best_val_utility_, min(scores))
        st = m.state()
        self.assertEqual((st['target'], st['val_metric'], st['gamma_grid']), ('correction', 'ratio_to_standard',
                                                                               [0.0, 0.3, 3.0]))

    def test_checkpoint_round_trip(self):
        for protocol, view in (('PM', 'relative'), ('SR', 'relative'), ('PM', 'context')):
            m = fitted('settransformer', protocol, view)
            d = tempfile.mkdtemp()
            try:
                save_checkpoint(m, d)
                m2 = load_checkpoint(d)
            finally:
                shutil.rmtree(d)
            obs, *_ = make_obs(protocol, fake=90, seed=11)
            a, b = m.predict(obs), m2.predict(obs)
            self.assertEqual((m2.name, m2.target, m2.gamma_), (m.name, 'correction', m.gamma_))
            self.assertAlmostEqual(a.mean_raw, b.mean_raw, places=6)
            self.assertAlmostEqual(a.var_raw, b.var_raw, places=6)

    def test_ratio_to_standard(self):
        rng = np.random.default_rng(0)
        tm, tv = rng.uniform(-0.5, 0.5, 50), rng.uniform(0.01, 0.2, 50)
        sm, sv = tm + rng.normal(0, 0.05, 50), tv + rng.normal(0, 0.02, 50)
        self.assertAlmostEqual(ratio_to_standard(sm, sv, tm, tv, sm, sv, 1.0), 2.0)
        self.assertAlmostEqual(ratio_to_standard(tm, tv, tm, tv, sm, sv, 1.0), 0.0)


class TestNames(unittest.TestCase):
    def test_target_and_view_from_name(self):
        cfg = {'neural': {'epochs': 1, 'gamma_grid': [0.0, 2.0], 'val_metric': 'ratio_to_standard'}}
        for name, target, view in (('deepsets_correction_relative', 'correction', 'relative'),
                                   ('settransformer_correction', 'correction', 'minimal'),
                                   ('settransformer_correction_context', 'correction', 'context'),
                                   ('deepsets_recovery_context', 'absolute', 'context'),
                                   ('deepsets_recovery', 'absolute', 'minimal')):
            m = make_method(name, cfg=cfg)
            self.assertEqual((m.name, m.target, m.feature_view), (name, target, view))
            self.assertEqual(m.gamma_grid, (0.0, 2.0) if target == 'correction' else (0.0,))
            self.assertEqual(m.val_metric, 'ratio_to_standard')
        self.assertEqual(make_method('deepsets_recovery').target, 'absolute')       # default unchanged
        self.assertEqual(make_method('deepsets_recovery').val_metric, 'utility')
        with self.assertRaises(ValueError):
            make_method('deepsets_recovery', cfg={'neural': {'target': 'correction'}})
        with self.assertRaises(ValueError):
            SetRecovery('deepsets', target='correction', gamma_grid=[-1.0])


class TestRelativeView(unittest.TestCase):
    def test_no_location_cues(self):
        for protocol, dims in (('PM', (11, 8)), ('SR', (2, 2))):
            tn, cn = feature_names('relative', protocol)
            self.assertFalse(set(tn + cn) & set(LOCATION_CUES), protocol)
            self.assertFalse([c for c in cn if c.split('_')[-1].startswith(('q', 'hist'))], protocol)
            obs, *_ = make_obs(protocol, fake=120)
            tok, ctx = tokens_and_context(obs, 'relative')
            self.assertEqual((tok.shape[1], len(ctx)), dims)
            self.assertEqual((len(tn), len(cn)), dims)
            self.assertTrue(np.isfinite(tok).all() and np.isfinite(ctx).all())
            np.testing.assert_array_equal(tok[:, 1], (obs['groups'] == 1).astype(np.float32))
            if protocol == 'PM':                                  # each group centred on its own median
                for grp in (1, 2):
                    self.assertAlmostEqual(float(np.median(tok[obs['groups'] == grp, 0])), 0.0, places=5)
            else:
                self.assertTrue(set(np.unique(tok[:, 0])) <= {-1.0, 1.0})

    def test_relative_view_does_not_see_the_standard_estimate(self):
        obs, *_ = make_obs('PM', fake=0)
        m_std = standard_moments(obs)[0]
        _, ctx = tokens_and_context(obs, 'relative')
        self.assertFalse(np.isclose(ctx, m_std).any())


class TestTrainingPlan(unittest.TestCase):
    SRC = ['taxi', 'income', 'retirement']

    def test_other_source_validation(self):
        plan = training_plan({'sources': self.SRC, 'validation': 'other_source', 'multi_source': True})
        self.assertEqual(len(plan), 6)
        self.assertEqual(len({(tag, tr) for tag, tr, _, _ in plan}), 6)            # distinct unit keys
        for tag, tr, va, te in plan:
            self.assertEqual((len(tr), len(va)), (1, 1))
            self.assertNotEqual(tr, va)
            self.assertEqual(tag, f'val-{va[0]}')
            self.assertEqual(te, tuple(self.SRC))

    def test_default_unchanged(self):
        cfg = {'sources': self.SRC, 'multi_source': True}
        self.assertEqual(training_sets(cfg),
                         [('single-source', (s,), tuple(self.SRC)) for s in self.SRC]
                         + [('multi-source', tuple(x for x in self.SRC if x != t), (t,)) for t in self.SRC])
        for tag, tr, va, te in training_plan(cfg):
            self.assertEqual(tr, va)


if __name__ == '__main__':
    unittest.main()
