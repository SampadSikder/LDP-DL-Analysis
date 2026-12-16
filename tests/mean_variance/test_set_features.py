"""Feature-view ablation for the set models (Deep Sets, Set Transformer): schema, observation-only
construction, preprocessing, invariances, persistence and a train / validate / infer smoke run."""
import inspect
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import torch

from attacker_detector.mean_variance.estimator import G1
from attacker_detector.mean_variance.mechanisms import get_mechanism
from attacker_detector.mean_variance.methods import TrainingRound, make_method
from attacker_detector.mean_variance.methods.checkpoint import load_checkpoint, save_checkpoint
from attacker_detector.mean_variance.methods.set_models import (
    FEATURE_VIEWS, N_BASE_CTX, N_BASE_TOK, SetRecovery, effective_view, feature_names, tokens_and_context,
)
from tests.mean_variance.test_features_methods import FORBIDDEN, make_obs, shuffled, training_rounds

EXPECTED = {('minimal', 'PM'): (2, 4), ('context', 'PM'): (2, 36), ('context_report', 'PM'): (12, 36),
            ('minimal', 'SR'): (2, 4), ('context', 'SR'): (2, 8), ('context_report', 'SR'): (2, 8)}
# distinct (protocol, view) pairs: SR context_report is an alias of SR context
DISTINCT = [('PM', 'minimal'), ('PM', 'context'), ('PM', 'context_report'), ('SR', 'minimal'), ('SR', 'context')]


def fitted(arch, protocol, view, k=10, epochs=1, cap=256, **kw):
    tr, va = training_rounds(protocol, k), training_rounds(protocol, 4)
    return SetRecovery(arch, feature_view=view, epochs=epochs, token_cap=cap, device='cpu', **kw).fit(tr, va)


class TestSchema(unittest.TestCase):
    def test_minimal_is_the_original_input(self):
        for protocol in ('PM', 'SR'):
            obs, *_ = make_obs(protocol, fake=80)
            mech = get_mechanism(protocol, obs['epsilon'])
            scale = mech.s if protocol == 'PM' else 1.0
            tok, ctx = tokens_and_context(obs)                          # default view
            np.testing.assert_array_equal(tok[:, 0], np.asarray(obs['reports'], np.float32) / scale)
            np.testing.assert_array_equal(tok[:, 1], (obs['groups'] == G1).astype(np.float32))
            self.assertEqual(ctx.shape, (4,))
        self.assertEqual(SetRecovery('deepsets').feature_view, 'minimal')
        for name in ('deepsets_recovery', 'settransformer_recovery', 'deepsets_recovery[utility]'):
            m = make_method(name, cfg={'neural': {'epochs': 1}})
            self.assertEqual((m.feature_view, m.name), ('minimal', name))

    def test_dimensions_order_finite_deterministic(self):
        for (view, protocol), (dt, dc) in EXPECTED.items():
            obs, *_ = make_obs(protocol, fake=120)
            tok, ctx = tokens_and_context(obs, view)
            tn, cn = feature_names(view, protocol)
            self.assertEqual((tok.shape[1], len(ctx), len(tn), len(cn)), (dt, dc, dt, dc), (view, protocol))
            self.assertEqual(tn[:N_BASE_TOK], ['report_norm', 'is_g1'])
            self.assertEqual(cn[:N_BASE_CTX], ['log_n_g1', 'log_n_g2', 'standard_mean', 'standard_variance'])
            self.assertEqual(len(set(tn)), dt)
            self.assertEqual(len(set(cn)), dc)
            self.assertTrue(np.isfinite(tok).all() and np.isfinite(ctx).all())
            tok2, ctx2 = tokens_and_context(obs, view)
            np.testing.assert_array_equal(tok, tok2)
            np.testing.assert_array_equal(ctx, ctx2)
            base_t, base_c = tokens_and_context(obs, 'minimal')     # added columns only append
            np.testing.assert_array_equal(tok[:, :N_BASE_TOK], base_t)
            np.testing.assert_array_equal(ctx[:N_BASE_CTX], base_c)
        self.assertEqual(effective_view('context_report', 'SR'), 'context')
        self.assertEqual(effective_view('context_report', 'PM'), 'context_report')
        with self.assertRaises(ValueError):
            effective_view('rich', 'PM')

    def test_method_names_select_the_view(self):
        for arch in ('deepsets', 'settransformer'):
            for view in FEATURE_VIEWS:
                name = f'{arch}_recovery' + ('' if view == 'minimal' else f'_{view}')
                m = make_method(name)
                self.assertEqual((m.feature_view, m.name), (view, name))
            m = make_method(f'{arch}_recovery_context[utility]')
            self.assertEqual((m.feature_view, m.loss_variant), ('context', 'utility'))
        with self.assertRaises(ValueError):          # config view under the baseline's name would overwrite it
            make_method('deepsets_recovery', cfg={'neural': {'feature_view': 'context'}})


class TestObservationOnly(unittest.TestCase):
    def test_no_hidden_inputs(self):
        self.assertEqual(list(inspect.signature(tokens_and_context).parameters), ['obs', 'view'])
        for (view, protocol) in EXPECTED:
            tn, cn = feature_names(view, protocol)
            self.assertFalse(any(any(f in n for f in FORBIDDEN) for n in tn + cn), (view, protocol))

    def test_labels_and_metadata_do_not_change_features(self):
        for protocol, view in DISTINCT:
            obs, is_fake, labels = make_obs(protocol, fake=150, seed=3)
            tok, ctx = tokens_and_context(obs, view)
            hidden = dict(obs, is_fake=~is_fake, genuine_mean=0.9, genuine_variance=0.01, target_mean=-0.5,
                          target_variance=0.2, beta=0.4, attack='OPA', source='taxi', population_id='p9',
                          round_id='r42', knowledge={'n_e': 5})
            tok2, ctx2 = tokens_and_context(hidden, view)
            np.testing.assert_array_equal(tok, tok2)
            np.testing.assert_array_equal(ctx, ctx2)
            m = SetRecovery('deepsets', feature_view=view, device='cpu')
            m._set_schema(protocol)
            a = TrainingRound('a', obs, is_fake, labels, {'n_fake': 150})
            b = TrainingRound('b', obs, ~is_fake, {'genuine_mean': 0.3, 'genuine_variance': 0.05}, {'n_fake': 0})
            (ta, ca, *_), (tb, cb, *_) = m._prep([a, b])
            np.testing.assert_array_equal(ta, tb)
            np.testing.assert_array_equal(ca, cb)


class TestPreprocessing(unittest.TestCase):
    def test_group_indicator_and_base_columns_stay_raw(self):
        m = fitted('deepsets', 'PM', 'context_report')
        obs, *_ = make_obs('PM', fake=100, seed=12)
        raw_t, raw_c = tokens_and_context(obs, 'context_report')
        tok, ctx = m.features(obs)
        np.testing.assert_array_equal(tok[:, :N_BASE_TOK], raw_t[:, :N_BASE_TOK])
        np.testing.assert_array_equal(np.unique(tok[:, 1]), [0.0, 1.0])
        np.testing.assert_array_equal(tok[:, 1], (obs['groups'] == G1).astype(np.float32))
        np.testing.assert_array_equal(ctx[:N_BASE_CTX], raw_c[:N_BASE_CTX])
        self.assertFalse(np.allclose(tok[:, N_BASE_TOK:], raw_t[:, N_BASE_TOK:]))   # added columns scaled

    def test_scaler_is_fitted_on_training_rounds_only(self):
        tr = training_rounds('PM', 8)
        va1 = training_rounds('PM', 3)
        va2 = [TrainingRound(r.round_id, make_obs('PM', n=900, eps=1.0, seed=500 + i, fake=400)[0], r.is_fake[:0],
                             r.labels, r.meta) for i, r in enumerate(va1)]
        for r in va2:
            r.is_fake = np.zeros(len(r.observation['reports']), bool)
        a = SetRecovery('deepsets', feature_view='context_report', epochs=1, token_cap=128, device='cpu').fit(tr, va1)
        b = SetRecovery('deepsets', feature_view='context_report', epochs=1, token_cap=128, device='cpu').fit(tr, va2)
        for k in ('tok_mu_', 'tok_sd_', 'ctx_mu_', 'ctx_sd_'):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
        raw = [tokens_and_context(r.observation, 'context_report') for r in tr]
        T = np.concatenate([t[:, N_BASE_TOK:] for t, _ in raw]).astype(np.float64)
        C = np.stack([c[N_BASE_CTX:] for _, c in raw]).astype(np.float64)
        np.testing.assert_allclose(a.tok_mu_, T.mean(0), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(a.tok_sd_, T.std(0), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(a.ctx_mu_, C.mean(0), rtol=1e-5, atol=1e-6)
        self.assertEqual(a.scaler_rows_, {'token_rows': len(T), 'rounds': len(tr)})

    def test_constant_column_is_safe(self):
        m = SetRecovery('deepsets', feature_view='context', device='cpu')
        m._set_schema('SR')
        items = [(np.zeros((5, 2), np.float32), np.r_[np.zeros(4), [0.5, 0.5, 0.2, 0.8]].astype(np.float32))
                 for _ in range(3)]
        m._fit_scaler(items)
        np.testing.assert_array_equal(m.ctx_sd_, np.ones(4, np.float32))
        tok, ctx = m._scale(*items[0])
        self.assertTrue(np.isfinite(ctx).all())
        np.testing.assert_array_equal(ctx[N_BASE_CTX:], np.zeros(4))


class TestInvariances(unittest.TestCase):
    def test_permutation_padding_and_scores(self):
        for arch in ('deepsets', 'settransformer'):
            for protocol, view in (('PM', 'context_report'), ('SR', 'context')):
                m = fitted(arch, protocol, view)
                obs, *_ = make_obs(protocol, fake=120, seed=9)
                perm = np.random.default_rng(3).permutation(len(obs['reports']))
                a, b = m.predict(obs), m.predict(shuffled(obs, perm))
                self.assertAlmostEqual(a.mean_raw, b.mean_raw, places=5)
                self.assertAlmostEqual(a.var_raw, b.var_raw, places=5)
                np.testing.assert_allclose(b.scores, a.scores[perm], rtol=1e-4, atol=1e-5)
                # padding: same reports plus masked rows of junk give the same outputs
                tok, ctx = m.features(obs)
                n, pad = len(tok), 37
                t = torch.from_numpy(np.r_[tok, np.full((pad, tok.shape[1]), 5.0, np.float32)]).unsqueeze(0)
                t[0, n:, 1] = 1.0
                mask = torch.cat([torch.ones(1, n), torch.zeros(1, pad)], 1)
                m.model.eval()
                with torch.no_grad():
                    (mp, vp), lp = m.model(t, mask, torch.from_numpy(ctx).unsqueeze(0))
                self.assertAlmostEqual(float(mp), a.mean_raw, places=5)
                self.assertAlmostEqual(float(vp), a.var_raw, places=5)
                np.testing.assert_allclose(torch.sigmoid(lp[0, :n]).numpy(), a.scores, rtol=1e-4, atol=1e-5)

    def test_subsampled_tokens_are_aligned_rows_of_the_full_round(self):
        obs, is_fake, labels = make_obs('PM', n=1500, fake=300, seed=4)
        m = SetRecovery('deepsets', feature_view='context_report', device='cpu')
        m._set_schema('PM')
        item = m._prep([TrainingRound('r', obs, is_fake, labels, {'n_fake': 300})])[0]
        full_tok = item[0].copy()
        cap = 200
        tok, mask, _, lab, *_ = m._batch([item], np.random.default_rng(5), cap)
        idx = np.random.default_rng(5).choice(len(full_tok), cap, replace=False)
        self.assertEqual(int(mask.sum()), cap)
        np.testing.assert_array_equal(tok[0].numpy(), full_tok[idx])
        np.testing.assert_array_equal(lab[0].numpy(), is_fake[idx].astype(np.float32))
        # the sample's features are full-round values, not recomputed on the subset
        sub = dict(obs, reports=obs['reports'][idx], groups=obs['groups'][idx],
                   n_g1=int(np.sum(obs['groups'][idx] == G1)), n_g2=int(np.sum(obs['groups'][idx] != G1)))
        self.assertFalse(np.allclose(tokens_and_context(sub, 'context_report')[0], full_tok[idx]))


class TestTraining(unittest.TestCase):
    def test_utility_loss_reaches_encoder_and_head(self):
        for arch in ('deepsets', 'settransformer'):
            m = SetRecovery(arch, feature_view='context_report', loss='utility+clean', device='cpu')
            tr = training_rounds('PM', 6)
            m._set_schema('PM')
            m.scales_ = __import__('attacker_detector.mean_variance.metrics', fromlist=['UtilityScales']) \
                .UtilityScales.from_rounds(tr)
            items = m._prep(tr)
            m._fit_scaler(items)
            for it in items:
                m._scale(it[0], it[1])
            m.model = m._net()
            loss, _ = m._loss(m._batch(items, np.random.default_rng(0), 128), m.scales_)
            loss.backward()
            enc = m.model.phi[0].weight if arch == 'deepsets' else m.model.embed.weight
            head = m.model.rho[-1].weight if arch == 'deepsets' else m.model.head[-1].weight
            self.assertEqual(enc.shape[1], 12)
            for p in (enc, head):
                self.assertTrue(p.grad is not None and float(p.grad.abs().sum()) > 0, arch)
            g = m.model.aux[-1].weight.grad                       # aux loss off: the aux head gets nothing
            self.assertTrue(g is None or float(g.abs().sum()) == 0.0)

    def test_smoke_train_validate_infer(self):
        for arch in ('deepsets', 'settransformer'):
            for protocol, view in DISTINCT:
                m = fitted(arch, protocol, view, k=8, epochs=2, cap=256)
                st = m.state()
                self.assertEqual((st['d_tok'], st['d_ctx']), EXPECTED[(view, protocol)])
                self.assertEqual(st['train_tokens_max'], 256)           # training keeps the cap
                self.assertTrue(st['n_params'] > 0 and len(st['history']) >= 1)
                obs, *_ = make_obs(protocol, n=1700, fake=200, seed=31)
                out = m.predict(obs)
                self.assertEqual(out.info['n_tokens'], 1900)            # inference uses every report
                self.assertEqual(len(out.scores), 1900)
                self.assertTrue(-1 <= out.mean_raw <= 1 and 0 <= out.var_raw <= 1 - out.mean_raw ** 2 + 1e-7)
                self.assertTrue(out.info['t_features'] > 0 and out.info['t_network'] > 0)
        sr = fitted('deepsets', 'SR', 'context_report', k=6)
        self.assertEqual((sr.state()['feature_view'], sr.state()['feature_view_effective']),
                         ('context_report', 'context'))
        with self.assertRaises(ValueError):                              # one protocol per model
            sr.predict(make_obs('PM')[0])


class TestCheckpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _state(self, path):
        with open(os.path.join(path, 'state.json')) as f:
            return json.load(f)

    def _write(self, path, st):
        with open(os.path.join(path, 'state.json'), 'w') as f:
            json.dump(st, f)

    def test_round_trip_restores_schema_and_scaler(self):
        obs, *_ = make_obs('PM', fake=100, seed=13)
        for arch in ('deepsets', 'settransformer'):
            m = fitted(arch, 'PM', 'context_report')
            p = os.path.join(self.tmp, m.name)
            save_checkpoint(m, p)
            back = load_checkpoint(p)
            self.assertEqual((back.feature_view, back.d_tok, back.d_ctx), ('context_report', 12, 36))
            for k in ('tok_mu_', 'tok_sd_', 'ctx_mu_', 'ctx_sd_'):
                np.testing.assert_array_equal(getattr(back, k), getattr(m, k))
            a, b = m.predict(obs), back.predict(obs)
            self.assertAlmostEqual(a.mean_raw, b.mean_raw, places=6)
            self.assertAlmostEqual(a.var_raw, b.var_raw, places=6)

    def test_old_checkpoints_load_as_minimal_and_bad_schemas_are_rejected(self):
        obs, *_ = make_obs('PM', fake=100, seed=13)
        m = fitted('deepsets', 'PM', 'minimal')
        p = os.path.join(self.tmp, 'old')
        save_checkpoint(m, p)
        st = self._state(p)
        legacy = {k: v for k, v in st.items() if k in ('name', 'arch', 'loss', 'lambda_clean', 'lambda_aux',
                                                        'lambda_var', 'scales', 'token_cap_train', 'inference',
                                                        'history', 'best_val_utility', 'seed')}
        self._write(p, legacy)                                          # state.json as written before views
        back = load_checkpoint(p)
        self.assertEqual((back.feature_view, back.d_tok, back.d_ctx), ('minimal', 2, 4))
        self.assertAlmostEqual(back.predict(obs).mean_raw, m.predict(obs).mean_raw, places=6)

        rich = fitted('deepsets', 'PM', 'context')
        q = os.path.join(self.tmp, 'rich')
        save_checkpoint(rich, q)
        good = self._state(q)
        for bad in ({**good, 'context_names': good['context_names'][:-1] + ['g2_dens_var']},
                    {**good, 'feature_schema_version': 99},
                    {**good, 'feature_constants': {**good['feature_constants'], 'HIST_BINS': 16}},
                    {**good, 'protocol': 'SR'}):
            self._write(q, bad)
            with self.assertRaises(ValueError):
                load_checkpoint(q)


if __name__ == '__main__':
    unittest.main()
