"""MSE threshold study (attacker_detector/frequency_oracles/studies/mse_threshold/study.py): a miniature of the whole pipeline. The
source is a miniature threshold and scaling study (tests/threshold_scaling), built here first.

    python -m unittest discover -s tests/mse_threshold -t .
"""
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from attacker_detector.frequency_oracles.studies.cross_section_high_eps import study as xh
from attacker_detector.frequency_oracles.studies.mse_threshold import study as ms
from attacker_detector.frequency_oracles.studies.mse_threshold import table as mt
from attacker_detector import reference_beta as refbeta
from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st
from tests.threshold_scaling import test_study as base

N, ROOT_NAME, P = base.N, base.ROOT_NAME, base.P


class MseStudyPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        res, ref = os.path.join(cls.tmp, 'results'), os.path.join(cls.tmp, 'reference')
        os.makedirs(os.path.join(ref, 'designs', ROOT_NAME))
        with open(os.path.join(ref, 'designs', ROOT_NAME, f'design_{P}.json'), 'w') as f:
            json.dump(base._design(), f)
        pooled, bfix = os.path.join(res, 'archive', f'{ROOT_NAME}_v3f'), os.path.join(res, f'{ROOT_NAME}_bfix')
        for D in st.DATASETS:
            for kind in ('in_dist', 'cross'):
                base._fake_model(os.path.join(pooled, kind, st.cell(D, P, kind)), False)
                base._fake_model(os.path.join(bfix, kind, st.cell(D, P, kind)), True)
        os.makedirs(os.path.join(pooled, 'igr'))
        refbeta._write_json(os.path.join(pooled, 'igr', f'v3_norm_{P}.json'),
                            {'feature_names': st.V3, 'mean': [0.0] * 4, 'std': [1.0] * 4})
        override = os.path.join(cls.tmp, 'override.json')
        with open(override, 'w') as f:
            json.dump({'roots': {ROOT_NAME: {'attack': 'mga-a', 'source_beta': 0.05, 'protocols': [P]}},
                       'reference_dir': ref,
                       'train': {'train_samples': 600, 'epochs': 2, 'patience': 2, 'batch_size': 64}}, f)
        # the source: a finished threshold and scaling study with every trained variant
        cls.res, cls.source = res, os.path.join(res, 'source_study')
        sbase = ['--run-dir', cls.source, '--processors', '1']
        cls.rc = st.main(['init', '--results', res, '--config', override] + sbase)
        for cmd in ('simulate', 'train', 'select'):
            cls.rc |= st.main([cmd] + sbase)
        cls.before = cls._listing(cls.source) + cls._listing(pooled) + cls._listing(bfix)
        cls.run_dir = os.path.join(res, 'mse_run')
        cls.base = ['--run-dir', cls.run_dir, '--processors', '1']
        cls.rc |= ms.main(['init', '--results', res, '--source', cls.source] + cls.base)
        for cmd in ('simulate', 'select', 'score', 'table'):
            cls.rc |= ms.main([cmd] + cls.base)
        cls.after = cls._listing(cls.source) + cls._listing(pooled) + cls._listing(bfix)
        cls.cfg = ms.load_cfg(cls.run_dir)
        cls.src = ms.source_cfg(cls.cfg)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _close(self, got, want, rel=1e-9):
        # relative: a cut-off that leaves few users gives large estimates, so the rounding error is not tiny
        self.assertLessEqual(abs(got - want), rel * max(abs(want), 1e-12), (got, want))

    @staticmethod
    def _listing(d):
        return sorted((os.path.join(r, f), os.path.getsize(os.path.join(r, f)), os.path.getmtime(os.path.join(r, f)))
                      for r, _, fs in os.walk(d) for f in fs)

    def test_all_stages_succeed_and_the_source_is_untouched(self):
        self.assertEqual(self.rc, 0)
        self.assertEqual(self.before, self.after)

    def test_init_refuses_an_existing_directory_and_an_unfinished_source(self):
        with self.assertRaises(SystemExit):
            ms.main(['init', '--results', self.res, '--source', self.source] + self.base)
        v = os.path.join(st.variant_dir(self.src, 'pooled_beta__four_features_unscaled', ROOT_NAME, 'cross', 'fire', P),
                         'variant.json')
        os.rename(v, v + '.hidden')
        try:
            with self.assertRaises(SystemExit):
                ms.main(['init', '--results', self.res, '--source', self.source,
                         '--run-dir', os.path.join(self.res, 'mse_run2')])
            self.assertFalse(os.path.exists(os.path.join(self.res, 'mse_run2')))
        finally:
            os.rename(v + '.hidden', v)

    def test_plan_has_calibration_and_held_out_runs_only(self):
        df = pd.DataFrame(ms.plan(self.cfg))
        self.assertEqual(df.groupby('role').size().to_dict(), {'heldout_test': 9, 'utility_validation': 9})
        # the same runs (seeds) as the source study planned for these roles
        src = pd.DataFrame(st.plan(self.src))
        src = src[src.role.isin(ms.ROLES)]
        self.assertEqual(sorted(df.seed), sorted(src.seed))
        self.assertTrue((df[df.role == 'utility_validation'].replicate == 2000).all())

    def test_target_item_error(self):
        u = st.load_runs(self.cfg, ROOT_NAME, 'heldout_test', P, ['zipf'])[0]
        rng = np.random.default_rng(0)
        for flagged in (np.zeros(u.n, bool), u.labels == 1, rng.random(u.n) < 0.3):
            est = ms.target_estimate(u, flagged)
            # the summed estimate is what IGR is made of
            self.assertAlmostEqual((est.sum() - u.targets['true'].sum()) / (u.beta * u.r), u.igr(flagged), places=7)
            vals = u.targets['lo'] + (u.targets['hi'] - u.targets['lo']) * u.targets['bits'][~flagged]
            want = np.mean((u.A * vals.sum(axis=0) / (~flagged).sum() - u.B - u.targets['true']) ** 2)
            self._close(ms.mse_target(u, flagged), want)
        self.assertTrue(np.isnan(ms.mse_target(u, np.ones(u.n, bool))))
        # removing exactly the fake users leaves less error on the targets than removing nobody
        self.assertLess(ms.mse_target(u, u.labels == 1), ms.mse_target(u, np.zeros(u.n, bool)))

    def test_selection_is_the_exact_minimum_over_all_candidates(self):
        det = next(d for d in ms.detectors(self.cfg, self.src, ROOT_NAME, P, 'in_dist', 'fire')
                   if d.get('variant') == 'fixed_beta__four_features_unscaled')
        runs = st.load_runs(self.cfg, ROOT_NAME, 'utility_validation', P, ['fire'], betas=[0.05])
        scorer = st.Scorer(st._device(None))        # the device of the select stage: its thresholds are compared
        scores = [scorer.logits(det, u) for u in runs]
        thr, obj, cand = ms.select(scores, runs)
        for i in list(range(0, len(cand), 37)) + [len(cand) - 1]:
            flags = [refbeta.decide(s, cand[i]) for s in scores]
            if any(f.all() for f in flags):      # a cut-off that empties a run can never be selected
                self.assertEqual((obj['mse'][i], obj['igr'][i]), (np.inf, np.inf))
                continue
            self._close(obj['mse'][i], np.mean([ms.mse_target(u, f) for u, f in zip(runs, flags)]))
            self._close(obj['igr'][i], np.mean([u.igr(f) ** 2 for u, f in zip(runs, flags)]), rel=1e-6)
        self.assertEqual(thr['mse'], cand[int(np.argmin(obj['mse']))])
        self.assertEqual(thr['igr'], cand[int(np.argmin(obj['igr']))])
        self.assertEqual(det['thresholds']['mse'], thr['mse'])           # what the select stage froze
        self.assertEqual(det['thresholds']['igr'], thr['igr'])
        # equal weight per beta: the objective is the mean over betas of the mean within each beta
        pooled = next(d for d in ms.detectors(self.cfg, self.src, ROOT_NAME, P, 'in_dist', 'fire')
                      if d.get('variant') == 'pooled_beta__four_features_unscaled')
        every = st.load_runs(self.cfg, ROOT_NAME, 'utility_validation', P, ['fire'])
        betas = sorted({round(u.beta, 9) for u in every})
        self.assertGreater(len(betas), 1)
        w = ms.run_weights(every, 'beta')
        self.assertAlmostEqual(float(w.sum()), 1.0)
        for b in betas:
            self.assertAlmostEqual(float(sum(x for x, u in zip(w, every) if round(u.beta, 9) == b)), 1 / len(betas))
        escores = [scorer.logits(pooled, u) for u in every]
        thr_b, obj_b, cand_b = ms.select(escores, every, 'beta')
        thr_r, obj_r, _ = ms.select(escores, every, 'run')
        for i in list(range(0, len(cand_b), 53)) + [len(cand_b) - 1]:
            flags = [refbeta.decide(s, cand_b[i]) for s in escores]
            if any(f.all() for f in flags):
                continue
            per_beta = [np.mean([ms.mse_target(u, f) for u, f in zip(every, flags) if round(u.beta, 9) == b])
                        for b in betas]
            self._close(obj_b['mse'][i], np.mean(per_beta))
            self._close(obj_r['mse'][i], np.mean([ms.mse_target(u, f) for u, f in zip(every, flags)]))
        self.assertEqual(thr_b['mse'], cand_b[int(np.argmin(obj_b['mse']))])
        self.assertEqual(pooled['thresholds']['mse_beta_equal'], thr_b['mse'])
        self.assertEqual(pooled['thresholds']['mse_all_beta'], thr_r['mse'])
        with self.assertRaises(RuntimeError):                            # a test run cannot select a threshold
            held = st.load_runs(self.cfg, ROOT_NAME, 'heldout_test', P, ['fire'])[:1]
            ms._select(det, held, scorer, os.path.join(self.tmp, 'nope'), {'variant': 'x'})

    def test_thresholds_use_calibration_runs_only(self):
        held = {int(r['seed']) for r in ms.plan(self.cfg) if r['role'] == 'heldout_test'}
        for variant, cals in ms.MSE_MODELS.items():
            for kind in ('in_dist', 'cross'):
                for cal in ms.CALIBRATIONS:
                    d = ms.threshold_dir(self.cfg, variant, ROOT_NAME, kind, 'emoji', P, cal)
                    for objective in ms.OBJECTIVES:
                        path = os.path.join(d, f'threshold_{objective}.json')
                        self.assertEqual(os.path.exists(path), cal in cals, path)
                        if cal not in cals:
                            continue
                        rec = st._read(path)
                        self.assertEqual(rec['calibration_betas'], [0.05] if cal == 'source_beta' else [0.05, 0.1])
                        self.assertFalse(rec['uses_test_information'])
                        self.assertFalse(held & {int(r['seed']) for r in rec['utility_validation_runs']})
                        self.assertTrue(all(r['replicate'] == 2000 for r in rec['utility_validation_runs']))
                        if kind == 'cross':
                            self.assertNotIn('emoji', {r['dataset_type'] for r in rec['utility_validation_runs']})
                        self.assertIn('source_study', rec['model']['checkpoint'])
                        # the MSE threshold is at least as good on its own objective as the IGR threshold,
                        # weighted as the calibration weights the runs
                        other = st._read(os.path.join(d, 'threshold_igr.json'))
                        mine = st._read(os.path.join(d, 'threshold_mse.json'))
                        self.assertLessEqual(mine['validation_objective']['mse'], other['validation_objective']['mse'])
                        self.assertLessEqual(other['validation_objective']['igr'], mine['validation_objective']['igr'])
                        self.assertEqual(rec['calibration_weighting'], ms.WEIGHTING[ms.CALIBRATIONS[cal][2]])
                        if cal != 'beta_equal':
                            self._close(mine['validation_objective']['mse'], mine['validation_mean_mse_target'])

    def test_the_epsilon_1_model_is_calibrated_on_its_own_settings(self):
        v = 'fixed_eps__four_features_unscaled'
        self.assertEqual(self.cfg['mse_models'][v], ['all_beta'])
        for kind in ('in_dist', 'cross'):
            rec = st._read(os.path.join(ms.threshold_dir(self.cfg, v, ROOT_NAME, kind, 'fire', P, 'all_beta'),
                                        'threshold_mse.json'))
            self.assertEqual({r['epsilon'] for r in rec['utility_validation_runs']}, {1.0})
            self.assertEqual(rec['calibration_betas'], [0.05, 0.1])
            self.assertEqual('fire' in {r['dataset_type'] for r in rec['utility_validation_runs']}, kind == 'in_dist')
        df = pd.read_csv(os.path.join(self.run_dir, 'scores', ROOT_NAME, 'scored_runs.csv'), keep_default_na=False)
        self.assertEqual(set(df[df.model == 'fixed_eps_4f_unscaled'].threshold_rule),
                         {'fixed_p0.5', 'f1', 'utility', 'utility_all_beta', 'mse_all_beta', 'igr_all_beta'})
        self.assertEqual(set(df[df.model == 'fixed_eps_4f_unscaled'].epsilon), {0.5, 1.0})     # tested at every epsilon

    def test_cross_section_models_scored_on_another_run_directory(self):
        # the MSE run as its own held-out study: the rows must equal the ones it scored itself
        run = os.path.join(self.res, 'xsec_high_eps')
        base_args = ['--run-dir', run]
        rc = xh.main(['init', '--results', self.res, '--heldout', self.run_dir, '--sources', self.run_dir,
                      '--variants', 'fixed_eps__four_features_unscaled', 'fixed_beta__four_features_unscaled'] + base_args)
        rc |= xh.main(['score'] + base_args)
        rc |= xh.main(['table'] + base_args)
        self.assertEqual(rc, 0)
        with self.assertRaises(SystemExit):
            xh.main(['init', '--results', self.res, '--heldout', self.run_dir, '--sources', self.run_dir] + base_args)
        got = pd.read_csv(os.path.join(run, 'scores', 'mse_run', ROOT_NAME, 'scored_runs.csv'), keep_default_na=False,
                          na_values=['nan'])
        self.assertEqual(set(got.source), {'mse_run'})
        self.assertEqual(set(got.model), {'no_defense', 'oracle', 'diffstats', 'fixed_eps_4f_unscaled', 'fixed_beta_4f_unscaled'})
        want = pd.read_csv(os.path.join(self.run_dir, 'scores', ROOT_NAME, 'scored_runs.csv'), keep_default_na=False,
                           na_values=['nan'])
        key = ['seed', 'kind', 'model', 'threshold_rule']
        want = want[want.model.isin(set(got.model))].sort_values(key).reset_index(drop=True)
        got = got.sort_values(key).reset_index(drop=True)
        num = ['flagged', 'TP', 'FP', 'precision', 'recall', 'f1', 'igr', 'mse_target']
        self.assertEqual(got[key].values.tolist(), want[key].values.tolist())
        for c in num:                       # '' (every user flagged, no estimate) reads as nan on both sides
            np.testing.assert_allclose(pd.to_numeric(got[c], errors='coerce'), pd.to_numeric(want[c], errors='coerce'),
                                       rtol=1e-12, err_msg=c)
        # a held-out run the source trained on is refused
        src = ms.source_cfg(ms.load_cfg(self.run_dir))
        used = [r for r in st.plan(src) if r['role'] != 'heldout_test']
        xh._check_no_overlap([r for r in st.plan(src) if r['role'] == 'heldout_test'], used)
        with self.assertRaises(RuntimeError):
            xh._check_no_overlap(used[:1], used)

    def test_scores_and_tables(self):
        df = pd.read_csv(os.path.join(self.run_dir, 'scores', ROOT_NAME, 'scored_runs.csv'), keep_default_na=False)
        self.assertEqual(len(df.groupby(['dataset_type', 'epsilon', 'attacker_ratio'])), 9)
        for model, rules in (('fixed_beta_4f_unscaled', {'f1', 'utility', 'mse', 'igr'}),
                             ('fixed_beta_3f_unscaled', {'f1', 'utility', 'mse', 'igr'}),
                             ('pooled_beta_4f_unscaled', {'fixed_p0.5', 'f1', 'utility', 'utility_all_beta', 'mse', 'igr',
                                                          'mse_all_beta', 'igr_all_beta', 'mse_beta_equal',
                                                          'igr_beta_equal'}),
                             ('pooled_beta', {'fixed_p0.5', 'fixed_prior', 'utility', 'utility_all_beta'})):
            for kind in ('in_dist', 'cross'):
                self.assertEqual(set(df[(df.model == model) & (df.kind == kind)].threshold_rule), rules, model)
        u = st.load_runs(self.cfg, ROOT_NAME, 'heldout_test', P, ['zipf'])[0]
        row = df[(df.dataset_type == 'zipf') & (df.model == 'oracle') & (df.seed == u.run['seed'])].iloc[0]
        self._close(float(row.mse_target), ms.mse_target(u, u.labels == 1))
        self.assertEqual(int(row.FP), 0)
        side = os.path.join(self.run_dir, 'comparison', 'side_by_side')
        tab = pd.read_csv(os.path.join(side, 'side_by_side_by_test_beta.csv'))
        self.assertEqual(sorted(tab.test_beta.unique()), [0.05, 0.1])
        best = pd.read_csv(os.path.join(side, 'best_igr_reference.csv'))
        self.assertEqual(len(best), 2)                                    # one per kind (one attack, one protocol)
        self.assertTrue(best.variant.str.endswith(mt.SOURCE).all())
        for kind in ('in_dist', 'cross'):
            got = tab[(tab.kind == kind) & (tab.test_beta == 0.1)]
            self.assertTrue(set(mt.MAIN + [mt.BEST, 'Diffstats', 'No removal']) <= set(got.variant))
            # the reference row repeats the chosen version of the source study
            name = best[best.kind == kind].variant.iloc[0]
            self.assertEqual(got[got.variant == mt.BEST].reference_version.iloc[0], name)
            self._close(got[got.variant == mt.BEST].mse_target.iloc[0], got[got.variant == name].mse_target.iloc[0])
            self.assertTrue(os.path.exists(os.path.join(self.run_dir, 'comparison', kind, 'sweep_test_beta.csv')))
        pc = pd.read_csv(os.path.join(side, 'paired_comparisons.csv'))
        self.assertEqual(pc.comparison.nunique(), len(mt.PAIRS))
        self.assertEqual(len(pc), len(mt.PAIRS) * 2 * 2)                 # comparisons x kinds x test betas
        for f in ('limitations.md', 'paired_comparisons.md', 'side_by_side_by_test_beta.md'):
            self.assertTrue(os.path.exists(os.path.join(side, f)), f)


if __name__ == '__main__':
    unittest.main()
