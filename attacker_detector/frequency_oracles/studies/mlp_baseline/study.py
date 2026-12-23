"""MLP baseline of the MSE threshold study: for every FT-Transformer drawn in a baseline/ figure, a multi-layer
perceptron trained and scored the same way. Only the network differs.

The same as for the FT-Transformer: the four unscaled features (block_projection, block_overlap, one_deviation,
excess_share; Bloom-filter RAPPOR: target block F5), the training runs, the rows drawn from them (same seed and
budget), the z-score, the training settings (50/50 batches, learning rate, batch size, dropout, early stopping on the
same validation rows), the threshold rules and their validation runs, and the held-out users.
Different: the network (models/mlp.py, hidden layers HIDDEN_SIZES) and with it the optimizer training/trainer.py gives
an MLP (Adam at a constant rate; the FT-Transformer has AdamW with a cosine schedule).

A unit is one finished pair of run directories (threshold and scaling study -> MSE threshold study) that supplies
FT-Transformers to the figures; UNITS lists them and the model versions needed from each:
  pooled beta   every setting of the design          (main, higher-epsilon and higher-beta figures)
  fixed beta    the settings at beta 0.05            (cross-section over beta)
  fixed eps     the settings at epsilon 1            (cross-section over epsilon)
SETS lists the held-out runs a unit's models are scored on besides its own: the higher-beta sweeps and the
higher-epsilon runs.

Existing run directories are only read. A simulated run they no longer hold is simulated again from its design and
seed into <run dir>/simulated_runs/<unit>/ (stage simulate; none if they are complete). It has the same items, targets
and fake users; the perturbation noise is the same for Bloom-filter RAPPOR, but OUE draws it in worker processes the
seed does not fix, so a lost OUE run comes back with other noise. The table stage compares the rows and the z-score of
every MLP with its FT-Transformer's (twin_check.csv): a difference is an error unless one of the MLP's training runs
was simulated again.

Stages: init, plan, simulate, train, select, score, table.
Output: <run dir>/scores/scored_runs.csv, one row per held-out run, model and threshold rule, with the columns unit and
evaluation_set. Driver: scripts/frequency_oracles/run_mlp_baseline.sh.
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from attacker_detector import reference_beta as refbeta
from attacker_detector.frequency_oracles.studies.cross_section_high_eps import study as xh
from attacker_detector.frequency_oracles.studies.high_beta_sweep import study as hb
from attacker_detector.frequency_oracles.studies.mse_threshold import study as ms
from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st

MARKER = 'study_config.json'
STUDY = 'mlp_baseline'
HIDDEN_SIZES = [64, 32, 16]
POOLED, FIXED_BETA, FIXED_EPS = ('pooled_beta__four_features_unscaled', 'fixed_beta__four_features_unscaled',
                                 'fixed_eps__four_features_unscaled')
MODEL = {POOLED: 'mlp_pooled_beta', FIXED_BETA: 'mlp_fixed_beta', FIXED_EPS: 'mlp_fixed_eps'}
CALIBRATIONS = {POOLED: ['all_beta'], FIXED_BETA: ['source_beta'], FIXED_EPS: ['all_beta']}     # those the figures draw
# unit -> its MSE threshold study run directory (the first that exists) and variant -> protocols (None: all it has)
UNITS = {
    'main': (['mse_threshold_study', 'mse_threshold_scaling_study'], {POOLED: None, FIXED_BETA: ['HST_Server']}),
    'olh_user': (['olh_user_mse_threshold_study'], {POOLED: None, FIXED_BETA: None}),
    'resim': (['hst_user_olh_server_apa_mse_threshold_study'], {POOLED: None, FIXED_BETA: None, FIXED_EPS: None}),
    'resim_oue': (['oue_olh_server_resim_mse_threshold_study'], {POOLED: None, FIXED_BETA: None, FIXED_EPS: None}),
    'fixed_eps': (['fixed_eps_mse_threshold_study'], {FIXED_EPS: ['OLH_User', 'HST_Server']}),
    'rappor': (['rappor_f5_mse_threshold_study'], {POOLED: None, FIXED_BETA: None, FIXED_EPS: None}),
    'higheps': (['eps_1_2_4_6_mse_threshold_study'], {POOLED: None}),
    'rappor_higheps': (['rappor_f5_eps_1_2_4_mse_threshold_study'], {POOLED: None}),
}
# held-out set -> (kind, run directory of a higher-beta sweep or unit of a higher-epsilon study, units scored on it)
SETS = {
    'high_beta': ('high_beta', 'high_beta_sweep', ['main', 'olh_user']),
    'high_beta_rappor': ('high_beta', 'rappor_f5_high_beta_sweep', ['rappor']),
    'cross_section_high_eps': ('high_eps', 'higheps', ['main', 'olh_user', 'resim', 'resim_oue', 'fixed_eps']),
    'cross_section_high_eps_rappor': ('high_eps', 'rappor_higheps', ['rappor']),
}
OWN = 'own'
TRAIN_ROLES = ('train_source', 'validation', 'train_other', 'validation_other')
say = st.say


def variant_name(ft):
    return f'{ft}__mlp'


def mlp_spec(ft, protocols, hidden):
    """The FT-Transformer's variant with the network replaced, limited to `protocols`."""
    return {**st.TRAINED[ft], 'model': MODEL[ft], 'network': 'mlp', 'train': {'hidden_sizes': list(hidden)}, 'twin_of': ft,
            'scope': {'protocols': list(protocols), 'datasets': list(st.DATASETS), 'kinds': ['in_dist', 'cross']}}


# ------------------------------------------------------------------------------------------
# configuration
# ------------------------------------------------------------------------------------------

def load_cfg(run_dir):
    path = os.path.join(run_dir, MARKER)
    if not os.path.exists(path) or st._read(path).get('study') != STUDY:
        raise SystemExit(f'{run_dir} is not a run directory of the MLP baseline; run init first')
    cfg = st._read(path)
    cfg['run_dir'] = run_dir
    return cfg


def cmd_init(args):
    """Create the run directory after finding every run directory the units and sets need; nothing is created if one
    is missing."""
    run_dir = args.run_dir
    if os.path.exists(run_dir):
        raise SystemExit(f'{run_dir} already exists; continue it with its own stages, not init')
    results = os.path.abspath(args.results)
    if os.path.commonpath([os.path.abspath(run_dir), results]) != results:
        raise SystemExit(f'the run directory must be below {results}')
    names, problems, units = args.units or list(UNITS), [], {}
    for name in names:
        dirs, want = UNITS[name]
        found = [d for d in dirs if os.path.exists(os.path.join(results, d, MARKER))]
        if not found:
            problems.append(f'unit {name}: no {" or ".join(dirs)} in {results}')
            continue
        m = ms.load_cfg(os.path.join(results, found[0]))
        has = {P for rc in m['roots'].values() for P in rc['protocols']}
        source = m['source_run_dir']
        if not os.path.exists(os.path.join(source, MARKER)):       # moved with the results, or gone
            moved = os.path.join(results, os.path.basename(source))
            source = moved if os.path.exists(os.path.join(moved, MARKER)) else None
        for rc in m['roots'].values():
            problems += [f'unit {name}: design {p} is missing' for p in rc['design'].values() if not os.path.exists(p)]
        units[name] = {'mse_run_dir': os.path.join(results, found[0]), 'source_run_dir': source,
                       'variants': {v: [P for P in (ps or sorted(has)) if P in has] for v, ps in want.items()}}
    sets = {}
    for name, (kind, where, users) in SETS.items():
        users = [u for u in users if u in units]
        if not users or (kind == 'high_eps' and where not in names):      # left out by --units
            continue
        path = os.path.join(results, where) if kind == 'high_beta' else (units.get(where) or {}).get('mse_run_dir')
        if not path or not os.path.exists(os.path.join(path, MARKER)):
            problems.append(f'held-out set {name}: {where} is not there')
            continue
        sets[name] = {'kind': kind, 'run_dir': path, 'unit': where if kind == 'high_eps' else None, 'units': users}
    if problems:
        raise SystemExit('init: nothing was created.\n  ' + '\n  '.join(problems)
                         + '\n  (--units limits the study to the units that are there)')
    cfg = {'study': STUDY, 'created': time.strftime('%F %T'), 'git': st._git(), 'command': ' '.join(sys.argv),
           'results': results, 'hidden_sizes': list(args.hidden_sizes), 'units': units, 'sets': sets}
    for k in ('variants', 'thresholds', 'scores', 'simulated_runs', 'logs'):
        os.makedirs(os.path.join(run_dir, k))
    refbeta._write_json(os.path.join(run_dir, MARKER), cfg)
    say(f'init: {run_dir} created; {len(train_jobs(load_cfg(run_dir)))} MLPs (hidden layers {args.hidden_sizes}) for {len(units)} units; '
        f'existing run directories are only read')
    return 0


def _specs(cfg, unit):
    return {variant_name(ft): mlp_spec(ft, ps, cfg['hidden_sizes']) for ft, ps in cfg['units'][unit]['variants'].items()}


def _own_roots(cfg, unit, roots):
    """The unit's roots with the protocols an MLP is needed for, without the root's earlier checkpoints."""
    want = {P for ps in cfg['units'][unit]['variants'].values() for P in ps}
    out = {}
    for name, rc in roots.items():
        ps = [P for P in rc['protocols'] if P in want]
        if ps:
            out[name] = {**rc, 'protocols': ps, 'pooled_dir': None, 'pooled_dirs': {}, 'fixed_beta_dir': None}
    return out


def train_cfg(cfg, unit):
    """The unit's threshold and scaling study as st reads it, with the MLP variants; models go to this run directory.
    If that directory is gone, its roots come from the MSE study and every training run is simulated again."""
    u = cfg['units'][unit]
    m = ms.load_cfg(u['mse_run_dir'])
    if u['source_run_dir']:
        base = st.load_cfg(u['source_run_dir'])
    else:
        base = {**{k: m[k] for k in ('base_seed', 'rappor') if k in m}, 'study': 'threshold_and_scaling_study',
                'roots': m['roots'], 'train': dict(st.TRAIN), 'run_dir': m['source_run_dir']}
    return {**base, 'roots': _own_roots(cfg, unit, base['roots']), 'trained_variants': _specs(cfg, unit),
            'heldout_baselines': [], 'pooled_all_beta_calibration': True,
            'models_dir': os.path.join(cfg['run_dir'], 'variants', unit),
            'fallback_runs': os.path.join(cfg['run_dir'], 'simulated_runs', unit)}


def eval_cfg(cfg, unit):
    """The unit's MSE threshold study as ms reads it (validation and held-out runs); thresholds go to this run
    directory."""
    m = ms.load_cfg(cfg['units'][unit]['mse_run_dir'])
    return {**m, 'roots': _own_roots(cfg, unit, m['roots']), 'heldout_baselines': [], 'models_sha256': {},
            'mse_models': {variant_name(ft): CALIBRATIONS[ft] for ft in cfg['units'][unit]['variants']},
            'thresholds_dir': os.path.join(cfg['run_dir'], 'thresholds', unit),
            'fallback_runs': os.path.join(cfg['run_dir'], 'simulated_runs', unit)}


def set_cfg(cfg, name):
    """The study that holds a held-out set's runs."""
    s = cfg['sets'][name]
    c = hb.load_cfg(s['run_dir']) if s['kind'] == 'high_beta' else ms.load_cfg(s['run_dir'])
    return {**c, 'heldout_baselines': [],
            'fallback_runs': os.path.join(cfg['run_dir'], 'simulated_runs', s['unit'] or name)}


# ------------------------------------------------------------------------------------------
# plan and simulation
# ------------------------------------------------------------------------------------------

def training_runs(tcfg):
    """The runs the unit's MLPs are trained and early-stopped on."""
    out = []
    for r in st.plan(tcfg):
        if r['role'] not in TRAIN_ROLES:
            continue
        if any(r['protocol'] in s['scope']['protocols'] and _trains_on(s, r, r['protocol'], st.DATASETS)
               for s in tcfg['trained_variants'].values()):
            out.append(r)
    return out


def _trains_on(spec, run, protocol, datasets):
    """True when a training or validation run is one of the variant's."""
    eps = spec.get('training_epsilons')
    return (run['protocol'] == protocol and run['dataset_type'] in datasets
            and (spec.get('training_betas') == 'all' or run['role'] in ('train_source', 'validation'))
            and (not eps or any(np.isclose(float(run['epsilon']), e) for e in eps)))


def needed_runs(cfg):
    """[(study configuration, run, what for)] of every simulated run the study reads, each file once."""
    out, seen = [], set()

    def add(c, runs, what):
        for r in runs:
            p = os.path.abspath(st.run_path(c, r))
            if p not in seen:
                seen.add(p)
                out.append((c, r, what))
    for unit in cfg['units']:
        t, e = train_cfg(cfg, unit), eval_cfg(cfg, unit)
        add(t, training_runs(t), f'{unit}: training and validation')
        add(e, ms.plan(e), f'{unit}: threshold selection and held-out')
    for name, s in cfg['sets'].items():
        c = set_cfg(cfg, name)
        attacks = {rc['attack'] for u in s['units'] for rc in eval_cfg(cfg, u)['roots'].values()}
        have = {P for u in s['units'] for rc in eval_cfg(cfg, u)['roots'].values() for P in rc['protocols']}
        add(c, [r for r in st.plan(c) if r['role'] == 'heldout_test' and r['attack'] in attacks and r['protocol'] in have],
            f'held-out set {name}')
    return out


def cmd_plan(args):
    cfg = load_cfg(args.run_dir)
    jobs = pd.DataFrame(train_jobs(cfg), columns=['unit', 'variant', 'root', 'protocol', 'kind', 'dataset'])
    print(jobs.groupby(['unit', 'variant']).size().unstack('variant').fillna(0).astype(int).to_string())
    done = sum(_trained(cfg, j) for j in map(tuple, jobs.values))
    print(f'{len(jobs)} MLPs, {done} trained\n')
    runs = pd.DataFrame([{'runs': what, 'stored': os.path.exists(st.run_path(c, r))} for c, r, what in needed_runs(cfg)])
    t = runs.groupby('runs', sort=False).stored.agg(['size', 'sum'])
    t.columns = ['needed', 'stored']
    print(t.assign(to_simulate=t.needed - t.stored).to_string())
    print(f'{len(runs)} simulated runs needed, {int((~runs.stored).sum())} to simulate again')
    return 0


def cmd_simulate(args):
    """The needed runs no run directory holds any more -> <run dir>/simulated_runs/<unit>/."""
    cfg = load_cfg(args.run_dir)
    todo = [(c, r) for c, r, _ in needed_runs(cfg)]
    mine = [(c, r) for c, r in todo[args.shard::args.num_shards] if not os.path.exists(st.run_path(c, r))]
    say(f'simulate shard {args.shard}/{args.num_shards}: {len(mine)} runs to simulate again')
    one, bad = argparse.Namespace(shard=0, num_shards=1, processors=args.processors), 0
    for c, r in mine:
        bad |= st.simulate_runs(c, [r], one)
    return bad


# ------------------------------------------------------------------------------------------
# training
# ------------------------------------------------------------------------------------------

def train_jobs(cfg):
    return [(unit, *j) for unit in cfg['units'] for j in st.train_jobs(train_cfg(cfg, unit))]


def _trained(cfg, job):
    unit, variant, root, P, kind, D = job
    p = os.path.join(cfg['run_dir'], 'variants', unit, variant, root, kind, st.cell(D, P, kind), 'variant.json')
    return os.path.exists(p) and st._read(p).get('status') == 'complete'


def cmd_train(args):
    cfg = load_cfg(args.run_dir)
    device, failed, cfgs = st._device(args), 0, {}
    jobs = train_jobs(cfg)[args.shard::args.num_shards]
    say(f'train shard {args.shard}/{args.num_shards}: {len(jobs)} MLPs on {device}')
    for i, (unit, *job) in enumerate(jobs, 1):
        desc = f'[{i}/{len(jobs)}] {unit} {job[0]} {job[1]} {job[3]} {st.cell(job[4], job[2], job[3])}'
        try:
            t0 = time.time()
            if unit not in cfgs:
                cfgs[unit] = train_cfg(cfg, unit)
            say(f'{desc}  {st.train_model(cfgs[unit], *job, device)}  ({time.time() - t0:.0f}s)')
        except Exception as e:
            import traceback
            failed += 1
            say(f'{desc}  FAILED: {e}\n{traceback.format_exc()}')
    say(f'train shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


def twin_check(cfg):
    """One row per trained MLP: were its rows and its z-score those of the FT-Transformer it stands next to, and was one
    of its training runs simulated again (the reason they may differ)?"""
    rows = []
    for unit in cfg['units']:
        t, src = train_cfg(cfg, unit), cfg['units'][unit]['source_run_dir']
        again = [r for r in training_runs(t) if os.path.exists(st.run_path(t, r))
                 and os.path.abspath(st.run_path(t, r)).startswith(os.path.abspath(t['fallback_runs']) + os.sep)]
        for variant, root, P, kind, D in st.train_jobs(t):
            mdir = st.variant_dir(t, variant, root, kind, D, P)
            if not os.path.exists(os.path.join(mdir, 'split_manifest.json')):
                continue
            spec = t['trained_variants'][variant]
            row = {'unit': unit, 'variant': variant, 'root': root, 'protocol': P, 'kind': kind, 'dataset': D,
                   'runs_simulated_again': sum(r['root'] == root and _trains_on(spec, r, P, st.train_datasets(kind, D)) for r in again)}
            ft = os.path.join(src, 'variants', t['trained_variants'][variant]['twin_of'], root, kind, st.cell(D, P, kind)) if src else ''
            if not os.path.exists(os.path.join(ft, 'split_manifest.json')):
                rows.append({**row, 'same_rows': None, 'same_scaler': None})
                continue
            a, b = (st._read(os.path.join(d, 'split_manifest.json')) for d in (mdir, ft))
            sa, sb = (st._read(os.path.join(d, 'scaler.json')) for d in (mdir, ft))
            rows.append({**row, 'same_rows': all(a[k] == b[k] for k in ('budget', 'eligible_configs', 'seed', 'train_datasets')),
                         'same_scaler': bool(np.allclose(sa['mean'], sb['mean'], rtol=1e-6, atol=1e-9)
                                             and np.allclose(sa['std'], sb['std'], rtol=1e-6, atol=1e-9))})
    return pd.DataFrame(rows, columns=['unit', 'variant', 'root', 'protocol', 'kind', 'dataset', 'runs_simulated_again', 'same_rows',
                                       'same_scaler'])


# ------------------------------------------------------------------------------------------
# thresholds and scoring
# ------------------------------------------------------------------------------------------

def cells(cfg):
    """(unit, root, protocol, dataset)"""
    return [(unit, root, P, D) for unit in cfg['units'] for root, P, D in st.cells(eval_cfg(cfg, unit))]


def cmd_select(args):
    cfg = load_cfg(args.run_dir)
    scorer, failed = st.Scorer(st._device(args)), 0
    mine = cells(cfg)[args.shard::args.num_shards]
    say(f'select shard {args.shard}/{args.num_shards}: {len(mine)} cells')
    for unit, root, P, D in mine:
        t, e = train_cfg(cfg, unit), eval_cfg(cfg, unit)
        rc = e['roots'][root]
        for kind in ('in_dist', 'cross'):
            tds = st.train_datasets(kind, D)
            try:
                runs = None
                for det in ms.detectors(e, t, root, P, kind, D):
                    for cal in e['mse_models'][det['variant']]:
                        out = ms.threshold_dir(e, det['variant'], root, kind, D, P, cal)
                        if all(os.path.exists(os.path.join(out, f'threshold_{o}.json')) for o in ms.OBJECTIVES):
                            continue
                        if runs is None:
                            runs = st.load_runs(e, root, 'utility_validation', P, tds)
                        use = st.own_settings(det, runs)
                        if cal == 'source_beta':
                            use = [u for u in use if np.isclose(u.beta, rc['source_beta'], atol=1e-9)]
                        rec = ms._select(det, use, scorer, out, {
                            'variant': det['variant'], 'unit': unit, 'root': root, 'attack': rc['attack'], 'protocol': P,
                            'training_method': 'none' if kind == 'in_dist' else 'cross', 'train_datasets': tds,
                            'test_dataset': D, 'source_beta': rc['source_beta'], 'calibration': cal,
                            'calibration_population': ms.CALIBRATIONS[cal][3]}, ms.CALIBRATIONS[cal][2])['mse']
                        say(f"{os.path.relpath(out, cfg['run_dir'])}: MSE cut-off logit > {rec['threshold']} (MSE "
                            f"{rec['validation_mean_mse_target']:.3e}, none {rec['reference']['no_defense']['mean_mse_target']:.3e}, "
                            f"flagged {100 * rec['validation_flagged_share']:.1f}%)  {len(use)} runs")
            except Exception as ex:
                import traceback
                failed += 1
                say(f'{unit} {root} {P} {D} {kind}  FAILED: {ex}\n{traceback.format_exc()}')
    say(f'select shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


def score_jobs(cfg):
    """(held-out set, unit, root, protocol, dataset); OWN = the unit's own held-out runs."""
    out = [(OWN, *c) for c in cells(cfg)]
    for name, s in cfg['sets'].items():
        held = set_cfg(cfg, name)
        for unit, root, P, D in cells(cfg):
            if unit not in s['units']:
                continue
            hroot = _held_root(cfg, name, held, unit, root)
            if hroot in held['roots'] and P in held['roots'][hroot]['protocols']:
                out.append((name, unit, root, P, D))
    return out


def _held_root(cfg, name, held, unit, root):
    """The held-out study's name of a unit's root: the same for the higher-beta sweeps, by attack otherwise."""
    if name == OWN or cfg['sets'][name]['kind'] == 'high_beta':
        return root
    return xh.heldout_root(held, eval_cfg(cfg, unit)['roots'][root]['attack'])


def score_path(cfg, job):
    name, unit, root, P, D = job
    return os.path.join(cfg['run_dir'], 'scores', name, unit, root, 'cells', st.cell(D, P) + '.csv')


def cmd_score(args):
    cfg = load_cfg(args.run_dir)
    scorer, failed = st.Scorer(st._device(args)), 0
    mine = score_jobs(cfg)[args.shard::args.num_shards]
    say(f'score shard {args.shard}/{args.num_shards}: {len(mine)} cells')
    for job in mine:
        name, unit, root, P, D = job
        out = score_path(cfg, job)
        if os.path.exists(out):
            continue
        try:
            t, e = train_cfg(cfg, unit), eval_cfg(cfg, unit)
            held = e if name == OWN else set_cfg(cfg, name)
            hroot = _held_root(cfg, name, held, unit, root)
            xh._check_no_overlap([r for r in st.plan(held) if r['root'] == hroot and r['role'] == 'heldout_test' and r['protocol'] == P],
                                 [r for r in st.plan(t) if r['root'] == root and r['role'] != 'heldout_test'])
            dets = {kind: ms.detectors(e, t, root, P, kind, D) for kind in ('in_dist', 'cross')}
            if name != OWN and cfg['sets'][name]['kind'] == 'high_beta':        # as in that sweep: the pooled model only
                dets = {k: [d for d in v if d['variant'] == variant_name(POOLED)] for k, v in dets.items()}
            for kind, lst in dets.items():
                want = {v for v, s in t['trained_variants'].items() if st.in_scope(s, P, D, kind)}
                if name != OWN and cfg['sets'][name]['kind'] == 'high_beta':
                    want &= {variant_name(POOLED)}
                need = {v: {ms.rule_name('mse', c) for c in e['mse_models'][v]} for v in want}
                have = {d['variant']: set(d['thresholds']) for d in lst}
                lost = [v for v in want if not need[v] <= have.get(v, set())]
                if lost:
                    raise RuntimeError(f'{lost} {kind}: model or MSE threshold missing; run the train and select stages first')
            rows = []
            for u in st.load_runs(held, hroot, 'heldout_test', P, [D]):
                key = {**{k: u.run.get(k) for k in st.KEYS}, 'root': root, 'unit': unit, 'evaluation_set': name}

                def row(flagged):
                    return {**u.metrics(flagged), 'mse_target': ms.mse_target(u, flagged)}

                for mname, mask in (('no_defense', np.zeros(u.n, dtype=bool)), ('oracle', u.labels == 1)):
                    rows.append({**key, 'kind': 'both', 'model': mname, 'threshold_rule': '', 'threshold': '', 'model_sha': '',
                                 **row(mask)})
                for kind, lst in dets.items():
                    for det in lst:
                        logit = scorer.logits(det, u)
                        for rule, thr in det['thresholds'].items():
                            rows.append({**key, 'kind': kind, 'model': det['model'], 'threshold_rule': rule, 'threshold': thr,
                                         'model_sha': scorer.sha(det)[:16], **row(refbeta.decide(logit, thr))})
            os.makedirs(os.path.dirname(out), exist_ok=True)
            pd.DataFrame(rows).to_csv(f'{out}.{os.getpid()}.tmp', index=False)
            os.replace(f'{out}.{os.getpid()}.tmp', out)
            say(f'{name} {unit} {root} {st.cell(D, P)}: {len(rows)} rows')
        except (Exception, SystemExit) as ex:
            import traceback
            failed += 1
            say(f'{name} {unit} {root} {st.cell(D, P)}  FAILED: {ex}\n{traceback.format_exc()}')
    say(f'score shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


def cmd_table(args):
    """scores/scored_runs.csv from the finished cells, and twin_check.csv; non-zero while something is missing."""
    cfg = load_cfg(args.run_dir)
    jobs = score_jobs(cfg)
    have = [score_path(cfg, j) for j in jobs if os.path.exists(score_path(cfg, j))]
    if have:
        df = pd.concat([pd.read_csv(p, keep_default_na=False, na_values=['nan']) for p in have], ignore_index=True)
        df.to_csv(os.path.join(cfg['run_dir'], 'scores', 'scored_runs.csv'), index=False)
        drawn = df[df.threshold_rule.isin(['mse', 'mse_all_beta'])]
        print(drawn.groupby(['evaluation_set', 'attack', 'protocol', 'model', 'kind'])[['f1', 'precision', 'recall', 'mse_target']]
              .mean().to_string(float_format=lambda x: f'{x:.4g}'))
    twin = twin_check(cfg)
    twin.to_csv(os.path.join(cfg['run_dir'], 'twin_check.csv'), index=False)
    n = len(train_jobs(cfg))
    known = twin[twin.same_rows.notna()]
    bad = known[~(known.same_rows.astype(bool) & known.same_scaler.astype(bool))]
    say(f'{len(have)} of {len(jobs)} cells scored; {len(twin)} of {n} MLPs trained')
    say(f'check: {len(known) - len(bad)} of {len(twin)} MLPs on the training rows and z-score of their FT-Transformer'
        + (f'; {len(twin) - len(known)} without an FT-Transformer directory to compare' if len(twin) > len(known) else ''))
    noise, wrong = bad[bad.runs_simulated_again > 0], bad[bad.runs_simulated_again == 0]
    if len(noise):
        say(f'WARNING: {len(noise)} MLPs had a training run simulated again with other perturbation noise (same users and '
            f'targets); see twin_check.csv')
    if len(wrong):
        say('ERROR: other training rows or z-score than the FT-Transformer, with no run simulated again:\n'
            + wrong.to_string(index=False))
    return 1 if len(have) < len(jobs) or len(twin) < n or len(wrong) else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('cmd', choices=['init', 'plan', 'simulate', 'train', 'select', 'score', 'table'])
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--results', default=os.path.join(st.ROOT, 'results'), help='init: folder of the existing run directories')
    ap.add_argument('--units', nargs='+', choices=list(UNITS), help='init: only these units (default: all)')
    ap.add_argument('--hidden-sizes', nargs='+', type=int, default=HIDDEN_SIZES, help='init: widths of the hidden layers')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--processors', type=int, default=4)
    args = ap.parse_args(argv)
    return {'init': cmd_init, 'plan': cmd_plan, 'simulate': cmd_simulate, 'train': cmd_train, 'select': cmd_select,
            'score': cmd_score, 'table': cmd_table}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
