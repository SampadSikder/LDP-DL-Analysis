"""Higher-beta sweeps for the MSE threshold study: the pooled-beta models of finished MSE threshold studies, at the
thresholds those froze (probability 0.5 and the MSE threshold), scored on new held-out runs. Nothing is trained and no
threshold is selected.

Grid (per attack, protocol and dataset; one held-out run per point, the target set size r = 10):
  beta 0.10, 0.15, 0.20   epsilon 0.1 ... 3.0 at r' = 4, and r' = 2, 4, 6, 8 at epsilon = 1
  beta 0.05               epsilon 1.5 ... 3.0 at r' = 4 (the main study's epsilon sweep ends at 1; the same points
                          as the higher-epsilon models trained by scripts/frequency_oracles/run_high_eps_study.sh)
The pooled models were trained on beta 0.01 ... 0.20 at epsilon <= 1 (beta 0.10 and 0.20 only at epsilon 1, r' 4):
the question is how they and the baselines behave with a fixed larger attacker share along epsilon and r'.

Sources (config JSON, scripts/threshold_scaling_study/high_beta_sweep.json): per root (attack, protocols) the MSE
threshold study run directory that holds its models and thresholds, and the design the new grid takes its
users, datasets and seeds from. --sources replaces the roots of the JSON (its grid is kept): every root of the given
MSE run directories, with the design it was simulated from (Bloom-filter RAPPOR: scripts/frequency_oracles/
run_rappor_study.sh high_beta, its target block taken from the source). A source that is not finished yet (the OLH-User run) only delays the score stage
of its roots: simulate needs no model.

Seeds: the held-out replicate of every point is 1, as in the main designs, so a point the main grid has (beta 0.10
and 0.20 at epsilon 1, r' 4) is its held-out run again; score checks that no run here was a training,
validation or calibration run of the source.

Diffstats and FIAD are flagged on every held-out run while it is simulated (init --baselines), or later by the
baselines stage on a new simulation -> <run dir>/baseline_runs/<root>/<cell>/<run>.csv (Bloom-filter RAPPOR).
Driver: scripts/frequency_oracles/run_high_beta_study.sh.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

from attacker_detector.frequency_oracles.studies.mse_threshold import study as ms
from attacker_detector import reference_beta as refbeta
from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st

ROOT = st.ROOT
MARKER = 'study_config.json'
CONFIG = os.path.join(ROOT, 'scripts', 'threshold_scaling_study', 'high_beta_sweep.json')
STUDY = 'high_beta_sweep'
VARIANTS = ('pooled_beta__four_features_unscaled',)
say = st.say


def grid(spec, base):
    """Design rows of the new grid, from the base design's datasets and target set size."""
    g, rows = spec['grid'], []
    r = int(base['defaults']['target_set_size'])
    for D in base['datasets']:
        def add(eps, beta, splits):
            rows.append({'dataset_type': D, 'epsilon': float(eps), 'attacker_ratio': float(beta), 'target_set_size': r,
                         'splits': int(splits), 'train': 1, 'holdout': 1})
        for beta in g['betas']:
            for eps in g['epsilons']:
                add(eps, beta, g['default_splits'])
            for s in g['splits']:
                if s != g['default_splits']:
                    add(g['default_epsilon'], beta, s)
        for eps in g['high_epsilons']:
            add(eps, g['high_epsilon_beta'], g['default_splits'])
    return rows


def load_cfg(run_dir):
    path = os.path.join(run_dir, MARKER)
    if not os.path.exists(path) or st._read(path).get('study') != STUDY:
        raise SystemExit(f'{run_dir} is not a run directory of the higher-beta sweep; run init first')
    cfg = st._read(path)
    cfg['run_dir'] = run_dir
    return cfg


def cmd_init(args):
    run_dir = args.run_dir
    if os.path.exists(run_dir):
        raise SystemExit(f'{run_dir} already exists; continue it with its own stages, not init')
    results = os.path.abspath(args.results)
    if os.path.commonpath([os.path.abspath(run_dir), results]) != results:
        raise SystemExit(f'the run directory must be below {results}')
    spec = st._read(args.config)
    rappor_block = None
    if args.sources:
        spec, rappor_block = {'grid': spec['grid'], 'roots': {}}, []
        for s in args.sources:
            m = ms.load_cfg(os.path.abspath(s.rstrip('/')))
            for name, rc in m['roots'].items():
                if name in spec['roots']:
                    raise SystemExit(f'init: root {name} is in two sources')
                dirs = {os.path.dirname(p) for p in rc['design'].values()}
                if len(dirs) != 1:
                    raise SystemExit(f'init: the designs of {name} lie in {len(dirs)} folders')
                spec['roots'][name] = {'attack': rc['attack'], 'protocols': list(rc['protocols']), 'mse_run_dir': s.rstrip('/'),
                                       'base_design_dir': dirs.pop()}
            if m.get('rappor'):
                rappor_block.append(m['rappor'])
        if len({json.dumps(b, sort_keys=True) for b in rappor_block}) > 1:
            raise SystemExit('init: the sources use different RAPPOR feature settings')
        rappor_block = rappor_block[0] if rappor_block else None
    os.makedirs(os.path.join(run_dir, 'designs'))
    roots = {}
    for name, rc in spec['roots'].items():
        designs = {}
        for P in rc['protocols']:
            base = st._read(os.path.join(ROOT, rc['base_design_dir'], f'design_{P}.json'))
            d = {k: v for k, v in base.items() if k not in ('runs', 'sweeps', 'note')}
            d['runs'] = [dict(row, protocol=P) for row in grid(spec, base)]
            d['base_design'] = os.path.join(rc['base_design_dir'], f'design_{P}.json')
            path = os.path.join(run_dir, 'designs', name, f'design_{P}.json')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            refbeta._write_json(path, d)
            designs[P] = path
        roots[name] = {'attack': rc['attack'], 'source_beta': 0.05, 'protocols': list(rc['protocols']),
                       'design': designs, 'mse_run_dir': rc['mse_run_dir']}
    cfg = {'study': STUDY, 'created': time.strftime('%F %T'), 'git': st._git(),
           'command': ' '.join(sys.argv), 'results': results, 'grid': spec['grid'], 'roots': roots,
           'variants': list(VARIANTS), 'heldout_baselines': list(args.baselines),
           # st.plan reads these; only held-out runs are used here
           'trained_variants': {}, 'pooled_all_beta_calibration': False, 'base_seed': 42,
           # the target block and fixed parameters of the source's RAPPOR models (st.plan reads the variant)
           **({'rappor': rappor_block} if rappor_block else {})}
    for k in ('simulated_runs', 'scores', 'logs'):
        os.makedirs(os.path.join(run_dir, k))
    refbeta._write_json(os.path.join(run_dir, MARKER), cfg)
    say(f'init: {run_dir} created; {len(plan(cfg))} held-out runs planned')
    return 0


def plan(cfg):
    return [r for r in st.plan(cfg) if r['role'] == 'heldout_test']


def cmd_plan(args):
    cfg = load_cfg(args.run_dir)
    df = pd.DataFrame(plan(cfg))
    df['point'] = np.where(np.isclose(df.attacker_ratio, cfg['grid']['high_epsilon_beta']), 'high epsilon',
                           'beta ' + df.attacker_ratio.map('{:g}'.format))
    print(df.groupby(['root', 'protocol', 'point']).size().unstack('point').fillna(0).astype(int).to_string())
    print(f'{len(df)} held-out runs')
    return 0


def cmd_simulate(args):
    cfg = load_cfg(args.run_dir)
    return st.simulate_runs(cfg, plan(cfg), args)


def cmd_baselines(args):
    cfg = load_cfg(args.run_dir)
    return st.run_baselines(cfg, plan(cfg), args)


def _sources(cfg, root):
    """(MSE run cfg, its source threshold-study cfg) of a root, or None while that run is not finished."""
    mse_dir = cfg['roots'][root]['mse_run_dir']
    mse_dir = mse_dir if os.path.isabs(mse_dir) else os.path.join(ROOT, mse_dir)
    if not os.path.exists(os.path.join(mse_dir, MARKER)):
        return None
    m = ms.load_cfg(mse_dir)
    return m, ms.source_cfg(m)


def _check_no_overlap(cfg, root, src):
    """No held-out run here may be a run the source study trained, validated or calibrated on."""
    used = {(r['root'], r['protocol'], r['dataset_type'], int(r['seed'])) for r in st.plan(src)
            if r['role'] != 'heldout_test'}
    clash = [r for r in plan(cfg) if r['root'] == root
             and (r['root'], r['protocol'], r['dataset_type'], int(r['seed'])) in used]
    if clash:
        raise RuntimeError(f'{len(clash)} planned held-out runs of {root} were used by the source study (first: '
                           f'{igr_tag(clash[0])})')


def igr_tag(run):
    from attacker_detector.frequency_oracles.analysis import igr
    return igr.run_tag(run)


def cmd_score(args):
    cfg = load_cfg(args.run_dir)
    scorer, failed, waiting = st.Scorer(st._device(args)), 0, set()
    mine = st.cells(cfg)[args.shard::args.num_shards]
    say(f'score shard {args.shard}/{args.num_shards}: {len(mine)} cells')
    checked = set()
    for root, P, D in mine:
        out = os.path.join(cfg['run_dir'], 'scores', root, 'cells', st.cell(D, P) + '.csv')
        if os.path.exists(out):
            continue
        srcs = _sources(cfg, root)
        if srcs is None:
            waiting.add(root)
            continue
        mcfg, src = srcs
        try:
            if root not in checked:
                _check_no_overlap(cfg, root, src)
                checked.add(root)
            dets = {kind: [d for d in ms.detectors(mcfg, src, root, P, kind, D) if d.get('variant') in VARIANTS]
                    for kind in ('in_dist', 'cross')}
            rows = []
            for u in st.load_runs(cfg, root, 'heldout_test', P, [D]):
                key = {k: u.run.get(k) for k in st.KEYS}

                def row(flagged):
                    return {**u.metrics(flagged), 'mse_target': ms.mse_target(u, flagged)}

                none = np.zeros(u.n, dtype=bool)
                for name, mask in [('no_defense', none), ('oracle', u.labels == 1)] + sorted(u.flags.items()):
                    rows.append({**key, 'kind': 'both', 'model': name, 'threshold_rule': '', 'threshold': '',
                                 'model_sha': '', **row(mask)})
                for kind, lst in dets.items():
                    for det in lst:
                        logit = scorer.logits(det, u)
                        ms._check_sha(mcfg, det, root, kind, D, P, scorer)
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
    for root in sorted(waiting):
        say(f"{root}: models not there yet ({cfg['roots'][root]['mse_run_dir']} unfinished); run the score stage "
            f"again once it is")
    say(f'score shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


def cmd_table(args):
    """scores/<root>/scored_runs.csv from the finished cells; reports what is still missing."""
    cfg = load_cfg(args.run_dir)
    for root in cfg['roots']:
        cells = [os.path.join(cfg['run_dir'], 'scores', root, 'cells', st.cell(D, P) + '.csv')
                 for P in cfg['roots'][root]['protocols'] for D in st.DATASETS]
        have = [c for c in cells if os.path.exists(c)]
        if have:
            df = pd.concat([pd.read_csv(c, keep_default_na=False, na_values=['nan']) for c in have], ignore_index=True)
            df.to_csv(os.path.join(cfg['run_dir'], 'scores', root, 'scored_runs.csv'), index=False)
        say(f'{root}: {len(have)} of {len(cells)} cells scored')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('cmd', choices=['init', 'plan', 'simulate', 'baselines', 'score', 'table'])
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--config', default=CONFIG, help='init: roots, sources and grid')
    ap.add_argument('--sources', nargs='+', help='init: MSE threshold study run directories; their roots replace the '
                                                 "config's roots (the config's grid is kept)")
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'), help='init: the run directory must be below it')
    ap.add_argument('--baselines', nargs='*', default=['diffstats', 'fiad'], choices=['diffstats', 'fiad'])
    ap.add_argument('--methods', nargs='+', choices=['fiad', 'diffstats'], default=['fiad', 'diffstats'],
                    help='baselines: detectors run on the held-out runs simulated again')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--processors', type=int, default=4)
    args = ap.parse_args(argv)
    return {'init': cmd_init, 'plan': cmd_plan, 'simulate': cmd_simulate, 'baselines': cmd_baselines, 'score': cmd_score,
            'table': cmd_table}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
