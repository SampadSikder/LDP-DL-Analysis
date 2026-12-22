"""MSE threshold study on the frequency oracles: the cut-off of a detector is chosen on the squared error of
the target items instead of on IGR.

The threshold and scaling study (attacker_detector/frequency_oracles/studies/threshold_scaling/study.py) picks its dynamic threshold
by the lowest mean IGR^2 on utility-validation runs. IGR sums the error over the r target items and divides
it by beta * r. Here the objective is the per-item error, with nothing divided out:

    MSE of a run = mean over its r target items t of (f_hat_t - f_t)^2        (igr.RunData 'mse_target')
    threshold    = lowest mean of that MSE over the utility-validation runs

  f_t    true frequency of t among the genuine users
  f_hat  the protocol's frequency estimate from the reports left after removing the flagged users

Nothing is trained. The models are the ones of a finished threshold and scaling study (the source run
directory), read only and identified by their sha256. Every model here has NO per-run median/IQR scaling:
  fixed_beta__four_features_unscaled     block_projection, block_overlap, one_deviation, excess_share
  fixed_beta__three_features_unscaled    the same without excess_share
  pooled_beta__four_features_unscaled    four features, trained on every beta of the sweep
Each gets two new frozen thresholds, selected on the same utility-validation runs (source beta; the pooled
model also on every config of the sweep, once with every run counting once and once with every beta
counting once, CALIBRATIONS):
  threshold_mse.json   lowest mean target-item MSE
  threshold_igr.json   lowest mean IGR^2 (the earlier objective, as the like-for-like partner)

A per-item error needs each user's support on every target item, which the earlier simulations did not
keep (they kept the sum over the targets, all IGR needs). So the utility-validation and held-out runs are
simulated again here from the same designs and seeds (same true items and targets, fresh LDP noise) and
stored with those bits. Every model of the source study is scored on these held-out users too, at the
thresholds that study froze, so that its best IGR-cut-off version can be shown as a reference on the same
users. A source whose runs were stored with the per-target support (every threshold and scaling run since
this study, e.g. the OLH-User run) lends them instead: they are linked, not simulated again
(link_source_runs; run directories created since then).

Nothing of a test run (labels, beta, targets, MSE, IGR) enters a threshold. Everything is written below
one new run directory; the source run directory and older result folders are only read.
Driver: scripts/frequency_oracles/run_mse_threshold_study.sh.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd

from attacker_detector import reference_beta as refbeta
from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st
from attacker_detector import utility_threshold as ut

ROOT = st.ROOT
MARKER = 'study_config.json'
ROLES = ('utility_validation', 'heldout_test')
ALL = st.ALL_BETA_DIR
# calibration name -> (threshold subdirectory, suffix of the rule name, how the runs are weighted, population)
CALIBRATIONS = {
    'source_beta': ('', '', 'run', 'utility-validation runs at the source beta'),
    'all_beta': (ALL, '_all_beta', 'run',
                 'one utility-validation run of every config of the sweep (every beta); every run counts once'),
    'beta_equal': ('beta_equal_calibration', '_beta_equal', 'beta',
                   'one utility-validation run of every config of the sweep (every beta); the objective is averaged '
                   'within each beta first, then every beta counts once'),
}
WEIGHTING = {
    'run': 'every utility-validation run counts once. The target-item MSE is in frequency units and is not '
           'divided by beta: a run with more leftover gain or more LDP noise weighs more. IGR is divided by '
           'beta * r, so a run at a small beta weighs more there.',
    'beta': 'mean of the objective within each beta first, then every beta counts once, whatever its number of '
            'runs (nine of the fourteen runs of a sweep are at the source beta). The target-item MSE is in '
            'frequency units and is not divided by beta; IGR is divided by beta * r.',
}
# source-study variant -> calibration populations of its new thresholds
MSE_MODELS = {
    'fixed_beta__four_features_unscaled': ['source_beta'],
    'fixed_beta__three_features_unscaled': ['source_beta'],
    'pooled_beta__four_features_unscaled': ['source_beta', 'all_beta', 'beta_equal'],
    # trained at one epsilon (every beta there): validation runs of its own training settings, every run once
    'fixed_eps__four_features_unscaled': ['all_beta'],
}
RULES = [o + CALIBRATIONS[c][1] for c in CALIBRATIONS for o in ('mse', 'igr')]
OBJECTIVES = {
    'mse': 'mean over utility-validation runs of the mean squared error of the r target items, '
           '(f_hat_t - f_t)^2, after removing the flagged users',
    'igr': ut.OBJECTIVE,
}
say = st.say


# ------------------------------------------------------------------------------------------
# target-item error of a stored run
# ------------------------------------------------------------------------------------------

def _targets(u):
    if u.targets is None:
        raise RuntimeError(f"run {u.run.get('seed')} was stored without its per-target support; simulate it with "
                           f"this study")
    return u.targets


def target_estimate(u, flagged):
    """(r,) frequency estimates of the target items after removing the flagged users; nan if nobody is left."""
    t = _targets(u)
    f = np.asarray(flagged, dtype=bool)
    kept = u.n - int(f.sum())
    if kept == 0:
        return np.full(len(t['true']), np.nan)
    if 'values' in t:           # one real contribution per user and target (Bloom-filter RAPPOR)
        v = t['values']
        return u.A * (v.sum(axis=0, dtype=np.float64) - v[f].sum(axis=0, dtype=np.float64)) / kept - u.B
    cnt = t['bits'].sum(axis=0) - t['bits'][f].sum(axis=0)
    return u.A * (t['lo'] * kept + (t['hi'] - t['lo']) * cnt) / kept - u.B


def mse_target(u, flagged):
    """Mean squared error of the target items after removing the flagged users."""
    return float(np.mean((target_estimate(u, flagged) - _targets(u)['true']) ** 2))


def prefix_objectives(u, order):
    """Both objectives of one run for every prefix of `order` being flagged: entry k = the first k users of
    `order` removed (k = 0 .. n; the last, everyone removed, is nan). Returns {'mse': .., 'igr': IGR^2}."""
    t = _targets(u)
    r = len(t['true'])
    kept = (u.n - np.arange(u.n + 1)).astype(np.float64)
    if 'values' in t:
        removed = np.zeros((u.n + 1, r), dtype=np.float64)
        np.cumsum(t['values'][order], axis=0, dtype=np.float64, out=removed[1:])
        with np.errstate(divide='ignore', invalid='ignore'):
            est = u.A * (removed[-1] - removed) / kept[:, None] - u.B
    else:
        cnt = np.zeros((u.n + 1, r), dtype=np.int64)
        np.cumsum(t['bits'][order], axis=0, out=cnt[1:])
        with np.errstate(divide='ignore', invalid='ignore'):
            est = u.A * (t['lo'] * kept[:, None] + (t['hi'] - t['lo']) * (cnt[-1] - cnt)) / kept[:, None] - u.B
    with np.errstate(divide='ignore', invalid='ignore'):
        mse = np.mean((est - t['true']) ** 2, axis=1)
        igr = (est.sum(axis=1) - t['true'].sum()) / (u.beta * u.r)
    mse[-1] = igr[-1] = np.nan
    return {'mse': mse, 'igr': igr * igr}


def run_weights(runs, weighting='run'):
    """Weight of each run in the objective: 'run' = every run counts once; 'beta' = the runs of one beta share
    one unit, so every beta counts once. The weights sum to 1."""
    if weighting == 'run':
        return np.full(len(runs), 1.0 / len(runs))
    if weighting != 'beta':
        raise ValueError(f'unknown weighting {weighting!r}')
    betas = [round(float(u.beta), 9) for u in runs]
    per_beta = {b: betas.count(b) for b in set(betas)}
    return np.array([1.0 / (len(per_beta) * per_beta[b]) for b in betas])


def select(score_list, runs, weighting='run'):
    """Thresholds with the lowest weighted mean target-item MSE and with the lowest weighted mean IGR^2 over
    the runs (run_weights), from the same candidates as attacker_detector.utility_threshold (every distinct
    pooled score boundary plus flag-none; flag-all excluded; ties -> the higher threshold). Returns
    {'mse': thr, 'igr': thr}, the objective arrays and the candidates."""
    if not runs or len(score_list) != len(runs):
        raise ValueError('need one score array per utility-validation run')
    for s, u in zip(score_list, runs):
        if len(s) != u.n or not np.isfinite(s).all():
            raise ValueError('scores must be finite and one per user of the run')
    cand = ut.candidate_thresholds(score_list)
    w = run_weights(runs, weighting)
    obj = {k: np.zeros(len(cand)) for k in OBJECTIVES}
    for s, u, wi in zip(score_list, runs, w):
        s = np.asarray(s, dtype=np.float64)
        order = np.argsort(-s, kind='stable')
        k = np.searchsorted(-s[order], -cand, side='left')         # users with score > threshold
        for name, v in prefix_objectives(u, order).items():
            v = v[k]
            obj[name] += wi * np.where(np.isnan(v), np.inf, v)
    return {name: float(cand[int(np.argmin(v))]) for name, v in obj.items()}, obj, cand


def summarize(threshold, score_list, runs):
    """Detection, IGR and target-item MSE of one threshold on utility-validation runs."""
    out = {k: v for k, v in ut.summarize(threshold, score_list, runs).items() if k != 'per_run_igr'}
    mse = np.asarray([mse_target(u, refbeta.decide(s, threshold)) for s, u in zip(score_list, runs)])
    out['mean_mse_target'] = float('inf') if np.isnan(mse).any() else float(mse.mean())
    return out


# ------------------------------------------------------------------------------------------
# configuration
# ------------------------------------------------------------------------------------------

def load_cfg(run_dir):
    path = os.path.join(run_dir, MARKER)
    if not os.path.exists(path) or st._read(path).get('study') != 'mse_threshold_study':
        raise SystemExit(f'{run_dir} is not a run directory of the MSE threshold study; run init first')
    cfg = st._read(path)
    cfg['run_dir'] = run_dir
    return cfg


def source_cfg(cfg):
    """Config of the source study; its models and frozen thresholds are read through it."""
    return st.load_cfg(cfg['source_run_dir'])


def _model_key(variant, root, kind, dataset, protocol):
    return f'{variant}/{root}/{kind}/{st.cell(dataset, protocol, kind)}'


def verify_models(src, variants):
    """({model key: sha256}, problems) of every model of `variants` in the source study: finished, its checkpoint
    the one its variant.json names, its scaler and thresholds there."""
    models, problems = {}, []
    for variant in variants:
        for root, rc in src['roots'].items():
            for P in rc['protocols']:
                for D in st.DATASETS:
                    for kind in ('in_dist', 'cross'):
                        if not st.in_scope(src['trained_variants'][variant], P, D, kind):
                            continue
                        d = st.variant_dir(src, variant, root, kind, D, P)
                        vpath = os.path.join(d, 'variant.json')
                        if not os.path.exists(vpath) or st._read(vpath).get('status') != 'complete':
                            problems.append(f'{d}: model not finished')
                            continue
                        sha = refbeta.file_sha256(os.path.join(d, 'model.pt'))
                        if sha != st._read(vpath).get('model_sha256'):
                            problems.append(f'{d}/model.pt is not the checkpoint of its variant.json')
                        for name in ('scaler.json', 'threshold.json', 'threshold_utility.json'):
                            if not os.path.exists(os.path.join(d, name)):
                                problems.append(f'missing {d}/{name}')
                        models[_model_key(variant, root, kind, D, P)] = sha
    return models, problems


def cmd_extend(args):
    """Add to an existing run directory the models of MSE_MODELS that its source study has trained since init
    (e.g. the model trained at epsilon 1 only). Only study_config.json changes; select then writes only the missing
    thresholds and score and table redo every cell."""
    cfg = load_cfg(args.run_dir)
    src = source_cfg(cfg)
    have = cfg.setdefault('mse_models', {})
    new = {v: c for v, c in MSE_MODELS.items() if v in src['trained_variants'] and v not in have}
    if not new:
        say(f'extend: nothing to add; {args.run_dir} has {list(have)}')
        return 0
    models, problems = verify_models(src, new)
    if problems:
        raise SystemExit('extend: nothing was changed.\n  ' + '\n  '.join(problems[:40]))
    have.update(new)
    cfg['models_sha256'].update(models)
    cfg['variants_not_in_source'] = [v for v in MSE_MODELS if v not in have]
    cfg.setdefault('extensions', []).append({'added': time.strftime('%F %T'), 'git': st._git(), 'variants': list(new),
                                             'command': ' '.join(sys.argv)})
    refbeta._write_json(os.path.join(args.run_dir, MARKER), {k: v for k, v in cfg.items() if k != 'run_dir'})
    say(f'extend: added {list(new)} ({len(models)} models verified); run select, score and table next')
    return 0


def cmd_init(args):
    """Create the run directory (refused if it exists) after checking that the source study holds every model
    this study needs."""
    run_dir = args.run_dir
    if os.path.exists(run_dir):
        raise SystemExit(f'{run_dir} already exists; every invocation writes to a new directory')
    results = os.path.abspath(args.results)
    if os.path.commonpath([os.path.abspath(run_dir), results]) != results:
        raise SystemExit(f'the run directory must be below {results}')
    source = os.path.abspath(args.source)
    if os.path.commonpath([os.path.abspath(run_dir), source]) == source:
        raise SystemExit('the run directory must not lie inside the source run directory')
    src = st.load_cfg(source)
    problems, models = [], {}
    # a source trained for a subset (e.g. the OLH-User run: four-feature models only) gives that subset;
    # one of the four-feature models must be there
    mse_models = {v: c for v, c in MSE_MODELS.items() if v in src['trained_variants']}
    skipped = [v for v in MSE_MODELS if v not in mse_models]
    if not set(mse_models) & {'fixed_beta__four_features_unscaled', 'pooled_beta__four_features_unscaled',
                              'fixed_eps__four_features_unscaled'}:
        problems.append(f'{source} has no four-feature unscaled variant; add one there first (scripts/'
                        f'run_threshold_scaling_study.sh extend ...)')
    models, found = verify_models(src, mse_models)
    problems += found
    for root, rc in src['roots'].items():
        for P, dpath in rc['design'].items():
            if not os.path.exists(dpath):
                problems.append(f'{root} {P}: design {dpath} is missing')
        if st.RAPPOR in rc['protocols'] and args.baselines:
            problems.append(f'{root}: FIAD and Diffstats are not defined on Bloom-filter RAPPOR reports; pass '
                            f'--baselines without a value')
    if problems:
        raise SystemExit('init: nothing was created.\n  ' + '\n  '.join(problems[:40])
                         + (f'\n  ... and {len(problems) - 40} more' if len(problems) > 40 else ''))
    cfg = {'study': 'mse_threshold_study', 'created': time.strftime('%F %T'), 'git': st._git(),
           'command': ' '.join(sys.argv), 'results': results, 'source_run_dir': source,
           'source_study': {'created': src.get('created'), 'git': src.get('git'),
                            'extensions': src.get('extensions', []),
                            'trained_variants': list(src['trained_variants'])},
           'roots': src['roots'], 'mse_models': mse_models, 'variants_not_in_source': skipped,
           'models_sha256': models,
           # st.plan reads these three; no model is trained here, so no training run is planned
           'trained_variants': {}, 'pooled_all_beta_calibration': True, 'base_seed': src.get('base_seed', 42),
           'heldout_baselines': list(args.baselines), 'baselines_only_at': src.get('baselines_only_at', {}),
           **({'rappor': src['rappor']} if src.get('rappor') else {}),      # st.plan reads the feature variant
           'objectives': OBJECTIVES, 'search': ut.SEARCH,
           'reuse_source_runs': True,
           'write_paths': {k: os.path.join(run_dir, k) for k in
                           ('simulated_runs', 'thresholds', 'scores', 'comparison', 'logs')}}
    os.makedirs(run_dir)
    for p in cfg['write_paths'].values():
        os.makedirs(p)
    refbeta._write_json(os.path.join(run_dir, MARKER), cfg)
    say(f'init: {run_dir} created; {len(models)} models of {source} verified (read only); writes go to')
    if skipped:
        say(f'    not in the source, left out: {skipped}')
    for k, p in cfg['write_paths'].items():
        say(f'    {k}: {p}')
    return 0


# ------------------------------------------------------------------------------------------
# plan and simulation: utility-validation and held-out runs only
# ------------------------------------------------------------------------------------------

def plan(cfg):
    return [r for r in st.plan(cfg) if r['role'] in ROLES]


def cmd_plan(args):
    cfg = load_cfg(args.run_dir)
    df = pd.DataFrame(plan(cfg))
    print(df.groupby(['root', 'role', 'protocol']).size().unstack('role').fillna(0).astype(int).to_string())
    print(f'{len(df)} runs; calibration betas: '
          f"{sorted(df[df.role == 'utility_validation'].attacker_ratio.unique())}; test betas: "
          f"{sorted(df[df.role == 'heldout_test'].attacker_ratio.unique())}")
    return 0


def link_source_runs(cfg, runs):
    """Runs the source study already stored with every user's per-target support (and, on held-out runs, the
    baselines' flags this study needs) are linked here instead of simulated again: same design, seed and
    users. Only for run directories created with reuse_source_runs (the earlier ones re-simulated)."""
    if not cfg.get('reuse_source_runs'):
        return 0
    src = source_cfg(cfg)
    linked = 0
    for run in runs:
        dst, path = st.run_path(cfg, run), st.run_path(src, run)
        if os.path.exists(dst) or not os.path.exists(path):
            continue
        u = st.StudyRun.load(path)
        need = set(st.heldout_baselines(cfg, run))
        if u.targets is None or int(u.run['seed']) != int(run['seed']) or u.run['role'] != run['role'] \
                or not need <= set(u.flags):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(path, dst)
        except OSError:
            import shutil
            shutil.copy2(path, dst)
        linked += 1
    return linked


def cmd_simulate(args):
    cfg = load_cfg(args.run_dir)
    runs = plan(cfg)
    n = link_source_runs(cfg, runs[args.shard::args.num_shards])
    if n:
        say(f"simulate shard {args.shard}: {n} runs linked from the source study {cfg['source_run_dir']}")
    return st.simulate_runs(cfg, runs, args)


# ------------------------------------------------------------------------------------------
# detectors: the source study's models, with its frozen thresholds and the ones selected here
# ------------------------------------------------------------------------------------------

def threshold_dir(cfg, variant, root, kind, dataset, protocol, calibration='source_beta'):
    d = os.path.join(cfg['run_dir'], 'thresholds', variant, root, kind, st.cell(dataset, protocol, kind))
    sub = CALIBRATIONS[calibration][0]
    return os.path.join(d, sub) if sub else d


def rule_name(objective, calibration):
    return objective + CALIBRATIONS[calibration][1]


def calibrations(cfg):
    """variant -> calibrations of its new thresholds: the run directory's list plus any the code gained since
    init (a finished run gets them with the select, score and table stages). Records an extension in cfg
    and in study_config.json when something was added."""
    have = cfg.setdefault('mse_models', {})
    added = {}
    for variant, cals in MSE_MODELS.items():
        new = [c for c in cals if c not in have.get(variant, [])]
        if new and variant in have:
            have[variant] = have[variant] + new
            added[variant] = new
    if added:
        cfg.setdefault('extensions', []).append({'added': time.strftime('%F %T'), 'git': st._git(),
                                                 'calibrations': added})
        refbeta._write_json(os.path.join(cfg['run_dir'], MARKER), {k: v for k, v in cfg.items() if k != 'run_dir'})
        say(f"calibrations added to {cfg['run_dir']}: {added}")
    return have


def detectors(cfg, src, root, protocol, kind, dataset):
    """Every model of the source study on a cell. Thresholds: the ones that study froze (its rule names) and,
    for the models of this study, 'mse' / 'igr' per calibration (rule_name: 'mse', 'mse_all_beta',
    'mse_beta_equal', ...)."""
    out = []
    for det in st.detectors(src, root, protocol, kind, dataset):
        thr = dict(det['thresholds'])
        for calibration in cfg.get('mse_models', {}).get(det.get('variant'), []):
            d = threshold_dir(cfg, det['variant'], root, kind, dataset, protocol, calibration)
            for objective in OBJECTIVES:
                t = st._thr(d, f'threshold_{objective}.json')
                if t is not None:
                    thr[rule_name(objective, calibration)] = t
        out.append(dict(det, thresholds=thr))
    return out


def _check_sha(cfg, det, root, kind, dataset, protocol, scorer):
    want = cfg['models_sha256'].get(_model_key(det.get('variant'), root, kind, dataset, protocol))
    if want and scorer.sha(det) != want:
        raise RuntimeError(f"{det['dir']}/model.pt changed since init (sha256 {scorer.sha(det)[:12]}, "
                           f"expected {want[:12]})")


# ------------------------------------------------------------------------------------------
# threshold selection (utility-validation runs only)
# ------------------------------------------------------------------------------------------

def _select(det, runs, scorer, out_dir, extra, weighting='run'):
    """Both thresholds of one model on one calibration population -> threshold_mse.json, threshold_igr.json."""
    for u in runs:      # the selection never sees a test run
        if u.run['role'] != 'utility_validation' or int(u.run['replicate']) < ut.REPLICATE_OFFSET:
            raise RuntimeError('only utility-validation runs may select a threshold')
    scores = [scorer.logits(det, u) for u in runs]
    thr, obj, cand = select(scores, runs, weighting)
    ref = {name: summarize(t, scores, runs)
           for name, t in [('no_defense', np.inf)] + [(f'at_{k}', v) for k, v in det['thresholds'].items()
                                                      if k not in RULES]}
    betas = sorted({round(u.beta, 9) for u in runs})
    recs = {}
    for objective, t in thr.items():
        i = int(np.argmin(obj[objective]))                     # the chosen candidate
        rec = {'variant': extra['variant'], 'threshold_kind': objective,
               'model': {'type': 'ft_transformer', 'checkpoint': os.path.relpath(os.path.join(det['dir'], 'model.pt'), ROOT),
                         'checkpoint_sha256': scorer.sha(det), 'features': det['features'],
                         'feature_source': det['source'], 'global_scaling': det['norm']},
               **extra, 'objective': OBJECTIVES[objective], 'search': ut.SEARCH,
               'score_scale': refbeta.SCORE_SCALE, 'decision_operator': refbeta.DECISION_OPERATOR,
               'threshold': t if math.isfinite(t) else ('inf' if t > 0 else '-inf'),
               'threshold_probability': refbeta._sigmoid(t),
               'operating_point': 'flag_none' if t == np.inf else 'interior', 'candidates': int(len(cand)),
               'calibration_betas': betas,
               'calibration_runs_per_beta': {f'{b:g}': int(sum(math.isclose(u.beta, b, abs_tol=1e-9) for u in runs))
                                             for b in betas},
               'calibration_weighting': WEIGHTING[weighting], 'run_weights': [float(x) for x in run_weights(runs, weighting)],
               # both objectives at this threshold, weighted as the selection weighted them
               'validation_objective': {name: float(v[i]) for name, v in obj.items()},
               'uses_test_information': False,
               'utility_validation_runs': [{'dataset_type': u.run['dataset_type'], 'epsilon': u.run['epsilon'],
                                            'attacker_ratio': u.beta, 'splits': u.run['splits'],
                                            'replicate': u.run['replicate'], 'seed': u.run['seed'], 'n': u.n}
                                           for u in runs],
               'validation_runs': len(runs),
               **{f'validation_{k}': v for k, v in summarize(t, scores, runs).items()}, 'reference': ref}
        os.makedirs(out_dir, exist_ok=True)
        refbeta._write_json(os.path.join(out_dir, f'threshold_{objective}.json'), rec)
        recs[objective] = rec
    return recs


def cmd_select(args):
    cfg = load_cfg(args.run_dir)
    src = source_cfg(cfg)
    scorer, failed = st.Scorer(st._device(args)), 0
    cals = calibrations(cfg)
    mine = st.cells(cfg)[args.shard::args.num_shards]
    say(f'select shard {args.shard}/{args.num_shards}: {len(mine)} cells')
    for root, P, D in mine:
        rc = cfg['roots'][root]
        for kind in ('in_dist', 'cross'):
            tds = st.train_datasets(kind, D)
            try:
                at_source = st.load_runs(cfg, root, 'utility_validation', P, tds, betas=[rc['source_beta']])
                every = st.load_runs(cfg, root, 'utility_validation', P, tds)
                pops = {c: (at_source if c == 'source_beta' else every, CALIBRATIONS[c][3]) for c in CALIBRATIONS}
                base = {'root': root, 'attack': rc['attack'], 'protocol': P,
                        'training_method': 'none' if kind == 'in_dist' else 'cross', 'train_datasets': tds,
                        'test_dataset': D, 'source_beta': rc['source_beta']}
                for det in detectors(cfg, src, root, P, kind, D):
                    for calibration in cals.get(det.get('variant'), []):
                        out = threshold_dir(cfg, det['variant'], root, kind, D, P, calibration)
                        if all(os.path.exists(os.path.join(out, f'threshold_{o}.json')) for o in OBJECTIVES):
                            continue
                        runs, pop = pops[calibration]
                        if det.get('training_epsilons'):      # a model of one epsilon: its own settings only
                            runs = st.own_settings(det, runs)
                            pop += f", at the model's training epsilon {det['training_epsilons']} only"
                        recs = _select(det, runs, scorer, out, {**base, 'variant': det['variant'],
                                                                'calibration': calibration,
                                                                'calibration_population': pop},
                                       CALIBRATIONS[calibration][2])
                        _check_sha(cfg, det, root, kind, D, P, scorer)
                        m, g = recs['mse'], recs['igr']
                        say(f"{os.path.relpath(out, cfg['run_dir'])}: MSE cut-off logit > {m['threshold']} "
                            f"(MSE {m['validation_mean_mse_target']:.3e}, none "
                            f"{m['reference']['no_defense']['mean_mse_target']:.3e}, flagged "
                            f"{100 * m['validation_flagged_share']:.1f}%)  IGR cut-off logit > {g['threshold']} "
                            f"(MSE {g['validation_mean_mse_target']:.3e})  {len(runs)} runs")
            except Exception as e:
                import traceback
                failed += 1
                say(f'{root} {P} {D} {kind}  FAILED: {e}\n{traceback.format_exc()}')
    say(f'select shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


# ------------------------------------------------------------------------------------------
# scoring on the held-out runs (every row of a run is on the same users)
# ------------------------------------------------------------------------------------------

def cmd_score(args):
    cfg = load_cfg(args.run_dir)
    src = source_cfg(cfg)
    scorer, failed = st.Scorer(st._device(args)), 0
    mine = st.cells(cfg)[args.shard::args.num_shards]
    say(f'score shard {args.shard}/{args.num_shards}: {len(mine)} cells')
    for root, P, D in mine:
        out = os.path.join(cfg['run_dir'], 'scores', root, 'cells', st.cell(D, P) + '.csv')
        try:
            rows = []
            dets = {kind: detectors(cfg, src, root, P, kind, D) for kind in ('in_dist', 'cross')}
            for kind, lst in dets.items():
                have = {d.get('variant'): d['thresholds'] for d in lst}
                for variant, vcals in calibrations(cfg).items():
                    need = {rule_name(o, c) for c in vcals for o in OBJECTIVES}
                    if not need <= set(have.get(variant, {})):
                        raise RuntimeError(f'{variant} {kind}: thresholds {sorted(need - set(have.get(variant, {})))} '
                                           f'are missing; run the select stage first')
            for u in st.load_runs(cfg, root, 'heldout_test', P, [D]):
                key = st.run_key(u.run)

                def row(flagged):
                    return {**u.metrics(flagged), 'mse_target': mse_target(u, flagged)}

                none = np.zeros(u.n, dtype=bool)
                for name, mask in [('no_defense', none), ('oracle', u.labels == 1)] + sorted(u.flags.items()):
                    rows.append({**key, 'kind': 'both', 'model': name, 'threshold_rule': '', 'threshold': '',
                                 'model_sha': '', **row(mask)})
                for kind, lst in dets.items():
                    for det in lst:
                        logit = scorer.logits(det, u)
                        _check_sha(cfg, det, root, kind, D, P, scorer)
                        for rule, thr in det['thresholds'].items():
                            rows.append({**key, 'kind': kind, 'model': det['model'], 'threshold_rule': rule,
                                         'threshold': thr, 'model_sha': scorer.sha(det)[:16],
                                         **row(refbeta.decide(logit, thr))})
            os.makedirs(os.path.dirname(out), exist_ok=True)
            pd.DataFrame(rows).to_csv(f'{out}.{os.getpid()}.tmp', index=False)
            os.replace(f'{out}.{os.getpid()}.tmp', out)
            say(f'{root} {st.cell(D, P)}: {len(rows)} rows')
        except Exception as e:
            import traceback
            failed += 1
            say(f'{root} {st.cell(D, P)}  FAILED: {e}\n{traceback.format_exc()}')
    say(f'score shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('cmd', choices=['init', 'extend', 'plan', 'simulate', 'select', 'score', 'table'])
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--source', help='init: finished run directory of the threshold and scaling study (read only)')
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'), help='init: the run directory must be below it')
    ap.add_argument('--baselines', nargs='*', default=['diffstats'], choices=['diffstats', 'fiad'],
                    help='init: baselines flagged on the held-out runs (FIAD is slow)')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--processors', type=int, default=4)
    args = ap.parse_args(argv)
    if args.cmd == 'init':
        if not args.source:
            ap.error('init needs --source <run directory of the threshold and scaling study>')
        return cmd_init(args)
    if args.cmd == 'table':
        from attacker_detector.frequency_oracles.studies.mse_threshold.table import build
        return build(load_cfg(args.run_dir))
    return {'extend': cmd_extend, 'plan': cmd_plan, 'simulate': cmd_simulate, 'select': cmd_select,
            'score': cmd_score}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
