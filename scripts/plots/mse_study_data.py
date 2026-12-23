"""Data of the MSE threshold and scaling study figures: where every result lives, which rows a figure may use
together, and the means behind the curves. No plotting here.

Sources (run directories under results/, read only; a missing one is skipped):

  main            mse_threshold_scaling_study                    OUE, HST-User, OLH-Server, HST-Server: models, Diffstats
  main_fiad       threshold_and_scaling_study/baseline_runs      FIAD on the same held-out runs
  olh_user        olh_user_mse_threshold_study                   OLH-User: models, Diffstats, FIAD
  resim           hst_user_olh_server_apa_mse_threshold_study    HST-User (both attacks), OLH-Server (APA), simulated and
                                                                 trained again: models, the epsilon-1 model, both baselines
  fixed_eps       fixed_eps_mse_threshold_study                  the epsilon-1 model of the other pairs + Diffstats
  higheps         eps_1_2_4_6_mse_threshold_study                models trained on the epsilon 1, 2, 4, 6 design + baselines
  xh:<source>     cross_section_high_eps                         the epsilon<=1 models on the higher-epsilon held-out runs
  high_beta       high_beta_sweep                                the pooled model at beta 0.10, 0.15, 0.20
  <name>_fiad     <threshold study>/baseline_runs                baselines flagged later on a new simulation of the
                                                                 held-out runs (threshold study's fiad stage)
  main_fiad_redo  threshold_and_scaling_study/baseline_runs_shuffled   FIAD at r' = 8 again, mining chunks shuffled
  resim_oue       oue_olh_server_resim_mse_threshold_study       optional: OUE, OLH-Server (MGA-A) simulated again with FIAD
  rappor          rappor_f5_mse_threshold_study                  Bloom-filter RAPPOR, target block F5, main design: models only
  rappor_higheps  rappor_f5_eps_1_2_4_mse_threshold_study        the same at epsilon 1, 2, 4 (6 is infeasible for RAPPOR)
  xh:rappor       rappor_f5_cross_section_high_eps               its epsilon-1, fixed-beta and pooled models at epsilon 1, 2, 4
  high_beta_rappor  rappor_f5_high_beta_sweep                    its pooled model at beta 0.10, 0.15, 0.20
  rappor_*baselines  <the three RAPPOR run directories>/baseline_runs   FIAD and Diffstats on RAPPOR reports
                                                                 (frequency_oracles/baselines/rappor_inputs.py); the reports
                                                                 come from the runs' seeds: the models' population
  mlp:<source>    mlp_baseline                                   the MLP trained and scored next to the models of <source>
                                                                 (studies/mlp_baseline): same features, rows, thresholds, runs

Populations. Two rows describe the SAME held-out population when their source directories hold the same simulated
run: same configuration key and seed, and the same no-removal IGR to 1e-9 (the estimate of the unfiltered reports;
equal only if the reports are equal). A baseline row is used for a model when it is on the model's population
(pop = 'identical'). When a baseline exists only on another simulation of the same configuration and seed
(the simulator was restructured between runs, which changed the noise of OUE and of OLH-Server under MGA-A), it is
kept with pop = 'separate simulation' so figures can label it and the audit can list it; it is never averaged with
rows of another population.

view(...) returns, for one figure category, the rows of its models and of the baselines / references that go with
its primary model, with the columns variant, pop, src.
"""
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(RES, 'figures', 'frequency_oracle', 'mse_threshold_scaling_study')

MAIN_RUN = os.path.join(RES, 'mse_threshold_scaling_study')
RUNS = {
    'olh_user': os.path.join(RES, 'olh_user_mse_threshold_study'),
    'resim': os.path.join(RES, 'hst_user_olh_server_apa_mse_threshold_study'),
    'resim_oue': os.path.join(RES, 'oue_olh_server_resim_mse_threshold_study'),     # optional (run_mse_study_missing.sh exact_fiad)
    'fixed_eps': os.path.join(RES, 'fixed_eps_mse_threshold_study'),
    'higheps': os.path.join(RES, 'eps_1_2_4_6_mse_threshold_study'),
    'rappor': os.path.join(RES, 'rappor_f5_mse_threshold_study'),                 # target block F5 (the primary one)
    'rappor_higheps': os.path.join(RES, 'rappor_f5_eps_1_2_4_mse_threshold_study'),
}
XSEC_HE_RUN = os.path.join(RES, 'cross_section_high_eps')
# further scorings of the same higher-epsilon held-out runs with models of later sources (optional; same layout)
XSEC_HE_EXTRA = [os.path.join(RES, 'cross_section_high_eps_resim_oue'), os.path.join(RES, 'rappor_f5_cross_section_high_eps')]
HIGH_BETA_RUN = os.path.join(RES, 'high_beta_sweep')
HIGH_BETA_EXTRA = {'high_beta_rappor': os.path.join(RES, 'rappor_f5_high_beta_sweep')}     # name -> run directory
# baselines of a later fiad stage: <threshold study>/baseline_runs/<root>/<cell>/<run>.csv, filed under the source
# whose held-out runs they simulate again. Second entry: the setting(s) the rows belong to; BY_BETA = the higher-beta
# setting of the row's attacker share
BY_BETA = 'by_beta'
MLP_RUN = os.path.join(RES, 'mlp_baseline')
BASELINE_RUNS = {
    'main_fiad': (os.path.join(RES, 'threshold_and_scaling_study', 'baseline_runs'), 'main'),
    'main_fiad_redo': (os.path.join(RES, 'threshold_and_scaling_study', 'baseline_runs_shuffled'), 'main'),
    'olh_user_fiad': (os.path.join(RES, 'olh_user_threshold_study', 'baseline_runs'), 'main'),
    'resim_fiad': (os.path.join(RES, 'hst_user_olh_server_apa_threshold_study', 'baseline_runs'), 'main'),
    'fixed_eps_fiad': (os.path.join(RES, 'fixed_eps_threshold_study', 'baseline_runs'), 'main'),
    'higheps_fiad': (os.path.join(RES, 'eps_1_2_4_6_threshold_study', 'baseline_runs'), 'higheps'),
    'rappor_baselines': (os.path.join(RES, 'rappor_f5_threshold_study', 'baseline_runs'), 'main'),
    # the RAPPOR cross-section at higher epsilon is scored on the same held-out runs
    'rappor_higheps_baselines': (os.path.join(RES, 'rappor_f5_eps_1_2_4_threshold_study', 'baseline_runs'),
                                 ('higheps', 'xsec_higheps')),
    'rappor_high_beta_baselines': (os.path.join(RES, 'rappor_f5_high_beta_sweep', 'baseline_runs'), BY_BETA),
}
# a later FIAD run that corrects an earlier one (mining chunks shuffled): its row replaces the earlier source's FIAD
# row of the same run
REDO = {'main_fiad_redo': 'main_fiad', 'olh_user_fiad': 'olh_user'}
XH_SOURCE = {'mse_threshold_study': 'main', 'olh_user_mse_threshold_study': 'olh_user',
             'hst_user_olh_server_apa_mse_threshold_study': 'resim', 'fixed_eps_mse_threshold_study': 'fixed_eps',
             'oue_olh_server_resim_mse_threshold_study': 'resim_oue', 'rappor_f5_mse_threshold_study': 'rappor'}

ATTACKS = ['mga-a', 'apa']
ALL_PROTOCOLS = ['OUE', 'HST_User', 'OLH_User', 'OLH_Server', 'HST_Server', 'RAPPOR']
UNSUPPORTED = {('apa', 'HST_Server'): 'the generator has no APA for HST-Server (it always produces MGA-A reports)'}
# protocols run in some figure categories only (none at present: every protocol is expected in every category)
PROTOCOL_CATEGORIES = {}
# (protocol, epsilon) that cannot be run
INFEASIBLE = {('RAPPOR', 6.0): 'epsilon 6 is above the bound Bloom-filter RAPPOR reaches with f = 0.5 and h = 2 (4.39)'}
DATASETS = ['zipf', 'emoji', 'fire']
KINDS = ['in_dist', 'cross']
KEY = ['attack', 'dataset_type', 'protocol', 'epsilon', 'attacker_ratio', 'target_set_size', 'splits']
PARS = ['epsilon', 'attacker_ratio', 'splits']
DEFAULTS = {'epsilon': 1.0, 'attacker_ratio': 0.05, 'splits': 4}
METRICS = ['f1', 'precision', 'recall', 'flagged_pct', 'gain', 'igr', 'mse']

FIXED_EPS_MODEL, FIXED_BETA_MODEL, POOLED_MODEL = 'fixed_eps_4f_unscaled', 'fixed_beta_4f_unscaled', 'pooled_beta_4f_unscaled'
# (model, threshold rule) -> version. The pooled model's MSE cutoff is calibrated on validation runs of all its
# training settings ('mse_all_beta'); the higher-epsilon study stores the same calibration under 'mse'.
VERSION_OF = {
    (FIXED_BETA_MODEL, 'f1'): 'Fixed beta + fixed threshold',
    (FIXED_BETA_MODEL, 'mse'): 'Fixed beta + MSE threshold',
    (POOLED_MODEL, 'fixed_p0.5'): 'Pooled beta + fixed threshold',
    (POOLED_MODEL, 'mse_all_beta'): 'Pooled beta + MSE threshold',
    (FIXED_EPS_MODEL, 'fixed_p0.5'): 'Fixed eps + fixed threshold',
    (FIXED_EPS_MODEL, 'mse_all_beta'): 'Fixed eps + MSE threshold',
}
# the MLP trained like a model of ours -> its name in the raw rows; a category shows the one of its primary model as 'MLP'
MLP = 'MLP'
MLP_OF = {'Pooled beta + MSE threshold': 'MLP pooled beta', 'Fixed beta + MSE threshold': 'MLP fixed beta',
          'Fixed eps + MSE threshold': 'MLP fixed eps'}
VERSION_OF.update({('mlp_pooled_beta', 'mse_all_beta'): 'MLP pooled beta', ('mlp_fixed_beta', 'mse'): 'MLP fixed beta',
                   ('mlp_fixed_eps', 'mse_all_beta'): 'MLP fixed eps'})
REF_OF = {'diffstats': 'Diffstats', 'fiad': 'FIAD', 'no_defense': 'No removal', 'oracle': 'Perfect removal'}
VERSIONS = ['Fixed beta + fixed threshold', 'Pooled beta + fixed threshold', 'Fixed beta + MSE threshold',
            'Pooled beta + MSE threshold']
OURS = 'Pooled beta + MSE threshold'
BASELINES, REFERENCES = ['Diffstats', 'FIAD'], ['No removal', 'Perfect removal']
FIXED_EPS = ['Fixed eps + fixed threshold', 'Fixed eps + MSE threshold']
FIXED_BETA = ['Fixed beta + fixed threshold', 'Fixed beta + MSE threshold']

# figure categories: (setting of the rows, model versions, primary model = the one whose population the baselines
# must share and the one drawn in the baseline figures)
CATEGORIES = {
    'main':               dict(setting='main', models=VERSIONS, primary=OURS),
    'fixed_eps':          dict(setting='main', models=FIXED_EPS + [OURS], primary='Fixed eps + MSE threshold'),
    'fixed_beta':         dict(setting='main', models=FIXED_BETA + [OURS], primary='Fixed beta + MSE threshold'),
    'high_eps':           dict(setting='higheps', models=VERSIONS, primary=OURS),
    'fixed_eps_high_eps':  dict(setting='xsec_higheps', models=FIXED_EPS + [OURS], primary='Fixed eps + MSE threshold'),
    'fixed_beta_high_eps': dict(setting='xsec_higheps', models=FIXED_BETA + [OURS], primary='Fixed beta + MSE threshold'),
}
HIGH_BETAS = [0.10, 0.15, 0.20]
for _b in [0.05] + HIGH_BETAS:
    CATEGORIES[f'high_beta_b{_b:.2f}'] = dict(setting=f'b{_b:.2f}', models=['Pooled beta + fixed threshold', OURS],
                                              primary=OURS)
# model sources in order of preference per setting: the re-simulation supersedes the earlier run of its pairs; the
# fixed-epsilon run supplies only the epsilon-1 model
MODEL_SRC = {'main': ['resim', 'resim_oue', 'fixed_eps', 'olh_user', 'rappor', 'main'], 'higheps': ['higheps', 'rappor_higheps'],
             'xsec_higheps': ['xh:resim', 'xh:resim_oue', 'xh:fixed_eps', 'xh:olh_user', 'xh:rappor', 'xh:main']}


def setting_of(root):
    return 'higheps' if re.match(r'(oat_eps_1_2_4_6_|rappor_eps_1_2_4_)', str(root)) else 'main'


def in_scope(category, protocol):
    """True when the protocol was run for this figure category."""
    return protocol not in PROTOCOL_CATEGORIES or category in PROTOCOL_CATEGORIES[protocol]


def _read(files):
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def _scored(run, depth=1):
    return _read(sorted(glob.glob(os.path.join(run, 'scores', *['*'] * depth, 'scored_runs.csv'))))


def available_sources(main_run=MAIN_RUN):
    """name -> (path, present) of every source the study can read."""
    out = {'main': main_run, **RUNS, 'xsec_he': XSEC_HE_RUN, 'xsec_he_resim_oue': XSEC_HE_EXTRA[0],
           'xsec_he_rappor': XSEC_HE_EXTRA[1], 'high_beta': HIGH_BETA_RUN, **HIGH_BETA_EXTRA,
           'mlp': MLP_RUN, **{k: p for k, (p, _) in BASELINE_RUNS.items()}}
    def has(name, p):
        if name in BASELINE_RUNS:
            return bool(glob.glob(os.path.join(p, '*', '*', '*.csv')))
        if name == 'mlp':
            return os.path.exists(os.path.join(p, 'scores', 'scored_runs.csv'))
        return bool(glob.glob(os.path.join(p, 'scores', '*', 'scored_runs.csv'))
                    or glob.glob(os.path.join(p, 'scores', '*', '*', 'scored_runs.csv')))
    return {k: (p, has(k, p)) for k, p in out.items()}


def mlp_rows(path=None):
    """Scored rows of the MLP baseline with the src and setting of the models each MLP stands next to (src with the prefix
    'mlp:'), or None."""
    path = os.path.join(path or MLP_RUN, 'scores', 'scored_runs.csv')
    if not os.path.exists(path):
        return None
    x = pd.read_csv(path)
    src, setting = [], []
    for s, unit, root, b in zip(x.evaluation_set, x.unit, x.root, x.attacker_ratio):
        high_beta, high_eps = s.startswith('high_beta'), s.startswith('cross_section_high_eps')
        src.append('mlp:' + (s if high_beta else f'xh:{unit}' if high_eps else unit))
        setting.append('b%.2f' % b if high_beta else 'xsec_higheps' if high_eps else setting_of(root))
    return x.assign(src=src, setting=setting)


def load_raw(main_run=MAIN_RUN, log=print):
    """Every scored row of the study's versions, baselines and references, from every source, with the columns
    src, setting, variant, nd (no-removal IGR of the row's run in its own source: the population fingerprint),
    gain, flagged_pct, mse."""
    frames = []
    d = _scored(main_run)
    if d is None:
        raise SystemExit(f'no scored runs in {main_run}')
    frames.append(d.assign(src='main', setting=d.root.map(setting_of)))
    for name, path in RUNS.items():
        x = _scored(path)
        if x is None:
            log(f'source {name}: {path} has no scored runs, skipped')
            continue
        frames.append(x.assign(src=name, setting=x.root.map(setting_of)))
    for path in [XSEC_HE_RUN] + XSEC_HE_EXTRA:
        x = _scored(path, 2)
        if x is not None:
            frames.append(x.assign(src='xh:' + x.source.map(XH_SOURCE).fillna(x.source), setting='xsec_higheps'))
        else:
            log(f'source xsec_he: {path} has no scored runs, skipped')
    for name, path in [('high_beta', HIGH_BETA_RUN)] + list(HIGH_BETA_EXTRA.items()):
        x = _scored(path)
        if x is not None:
            frames.append(x.assign(src=name, setting=['b%.2f' % b for b in x.attacker_ratio]))
        else:
            log(f'source {name}: {path} has no scored runs, skipped')
    for name, (path, setting) in BASELINE_RUNS.items():
        x = _read(sorted(glob.glob(os.path.join(path, '*', '*', '*.csv'))))
        if x is None:
            continue
        for one in (setting,) if isinstance(setting, str) else setting:
            where = ['b%.2f' % b for b in x.attacker_ratio] if one == BY_BETA else one
            frames.append(x.assign(src=name, setting=where, kind='both'))
    x = mlp_rows()
    if x is None:
        log(f'source mlp: {MLP_RUN} has no scored runs, skipped')
    else:
        frames.append(x)
    d = label_rows(pd.concat(frames, ignore_index=True), log)
    # the MLP study's own no-removal rows were only needed for nd, the population fingerprint of its runs
    return d[~(d.src.str.startswith('mlp:') & d.variant.isin(REF_OF.values()))].reset_index(drop=True)


def label_rows(d, log=print):
    """Scored rows (with src and setting) -> the rows of the study's versions, baselines and references, with the
    columns variant, nd, gain, flagged_pct, mse. Shared with figure builders of other run directories
    (make_rappor_study_figures.py)."""
    rule = d.threshold_rule.where(d.threshold_rule.notna(), '')
    # the higher-epsilon study calibrates the pooled cutoff on all its settings under the name 'mse' when it has no
    # 'mse_all_beta' rows; the main sources always carry 'mse_all_beta'
    variant = [VERSION_OF.get((m, r)) or REF_OF.get(m) for m, r in zip(d.model, rule)]
    d['variant'] = variant
    he = (d.setting == 'higheps') & (d.model == POOLED_MODEL)
    for src in sorted(set(d.src[he])):          # per run directory: a later one may store both names
        mine = he & (d.src == src)
        if not (mine & (rule == 'mse_all_beta')).any():
            d.loc[mine & (rule == 'mse'), 'variant'] = OURS
    d = d[d.variant.notna()].copy()
    for c in ('epsilon', 'attacker_ratio'):
        d[c] = d[c].astype(float).round(6)
    nd = d[d.variant == 'No removal'].drop_duplicates(['src', 'setting'] + KEY + ['seed'])
    d = d.merge(nd[['src', 'setting'] + KEY + ['seed', 'igr']].rename(columns={'igr': 'nd'}),
                on=['src', 'setting'] + KEY + ['seed'], how='left')
    d['gain'] = d.igr * d.attacker_ratio * d.target_set_size
    d['flagged_pct'] = 100.0 * d.flagged / d.n
    d['mse'] = d.mse_target if 'mse_target' in d else np.nan
    # a corrected FIAD run replaces the earlier FIAD row of the same held-out run (REDO)
    fiad = d.variant == 'FIAD'
    for redo, base in REDO.items():
        r = d[fiad & (d.src == redo)]
        if not len(r):
            continue
        keys = set(zip(r.setting, *[r[c] for c in KEY], r.seed))
        stale = fiad & (d.src == base) & pd.Series([k in keys for k in zip(d.setting, *[d[c] for c in KEY], d.seed)], index=d.index)
        log(f'FIAD: {int(stale.sum())} rows of {base} replaced by the corrected run {redo} ({len(r)} rows)')
        d, fiad = d[~stale], fiad[~stale]
    return d.reset_index(drop=True)


def _fingerprint(rows):
    """{(key..., seed): nd} of some rows."""
    x = rows.drop_duplicates(KEY + ['seed'])
    return dict(zip(zip(*[x[c] for c in KEY], x.seed), x.nd))


def same_population(a, b):
    """True if every run the two row sets share (configuration key and seed) has the same no-removal IGR; None if
    they share no run."""
    fa, fb = _fingerprint(a), _fingerprint(b)
    common = set(fa) & set(fb)
    if not common:
        return None
    return all(np.isfinite(fa[k]) and np.isfinite(fb[k]) and abs(fa[k] - fb[k]) < 1e-9 for k in common)


def model_source(raw, setting, attack, protocol, variant):
    """The source that supplies a model version for a pair (None if no source has it)."""
    here = raw[(raw.setting == setting) & (raw.attack == attack) & (raw.protocol == protocol) & (raw.variant == variant)]
    have = set(here.src)
    for src in MODEL_SRC.get(setting, []) + sorted(have):
        if src in have:
            if src.endswith('fixed_eps') and not variant.startswith('Fixed eps'):
                continue
            return src
    return None


def pair_view(raw, category, attack, protocol):
    """Rows of one attack-protocol pair for a figure category: every model version from its source, and each
    baseline / reference from the source that is on the primary model's population (pop 'identical'), else from a
    separate simulation of the same configuration (pop 'separate simulation'). Empty if the primary model has no rows."""
    cat = CATEGORIES[category]
    setting = cat['setting']
    here = raw[(raw.setting == setting) & (raw.attack == attack) & (raw.protocol == protocol)]
    psrc = model_source(raw, setting, attack, protocol, cat['primary'])
    if psrc is None:
        return here.iloc[0:0].assign(pop=[])
    prim = here[(here.src == psrc) & (here.variant == cat['primary'])]
    parts = []
    for v in cat['models']:
        src = psrc if v == cat['primary'] else model_source(raw, setting, attack, protocol, v)
        if src is None:
            continue
        x = here[(here.src == src) & (here.variant == v)]
        same = True if src == psrc else same_population(x, prim)
        parts.append(x.assign(pop='identical' if same or same is None else 'separate simulation'))
    fp = _fingerprint(prim)
    x = here[(here.src == f'mlp:{psrc}') & (here.variant == MLP_OF[cat['primary']])]
    x = x[[k in fp for k in zip(*[x[c] for c in KEY], x.seed)]]
    if len(x):
        same = [abs(nd - fp[k]) < 1e-9 for k, nd in zip(zip(*[x[c] for c in KEY], x.seed), x.nd)]
        parts.append(x.assign(variant=MLP, pop=np.where(same, 'identical', 'separate simulation')))
    for v in BASELINES + REFERENCES:
        x = here[here.variant == v]
        x = x[[k in fp for k in zip(*[x[c] for c in KEY], x.seed)]]           # runs the primary model was scored on
        if not len(x):
            continue
        same = np.array([abs(nd - fp[k]) < 1e-9 for k, nd in zip(zip(*[x[c] for c in KEY], x.seed), x.nd)])
        x = x.assign(pop=np.where(same, 'identical', 'separate simulation'), _rank=(~same).astype(int) * 2 + (x.src != psrc).astype(int))
        # per held-out run: the row on the model's own population if there is one, else one of a separate simulation
        parts.append(x.sort_values(['_rank', 'src']).drop_duplicates(KEY + ['seed']).drop(columns='_rank'))
    return pd.concat(parts, ignore_index=True) if parts else here.iloc[0:0].assign(pop=[])


def view(raw, category, datasets=None):
    """pair_view of every pair with data, one frame."""
    parts = [pair_view(raw, category, a, P) for a in ATTACKS for P in ALL_PROTOCOLS if in_scope(category, P)]
    v = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else raw.iloc[0:0].assign(pop=[])
    if datasets:
        v = v[v.dataset_type.isin(datasets)]
    return v


def pairs(v, variants=None, setting_rows=None):
    """(attack, protocol) with rows of any of `variants` (default: any model), in the fixed order."""
    x = v if variants is None else v[v.variant.isin(variants)]
    have = set(zip(x.attack, x.protocol))
    return [(a, P) for a in ATTACKS for P in ALL_PROTOCOLS if (a, P) in have]


def sweep(v, kind, attack, protocol, par, defaults=None):
    """Mean per value of `par` and version, the other sweep parameters at their default (mean over the datasets;
    one held-out run per dataset and setting)."""
    defaults = defaults or DEFAULTS
    s = v[(v.attack == attack) & (v.protocol == protocol) & v.kind.isin([kind, 'both'])]
    for p, default in defaults.items():
        if p != par:
            s = s[np.isclose(s[p], default)]
    if not len(s):
        return pd.DataFrame(columns=[par, 'variant'] + METRICS + ['runs', 'pop'])
    g = s.groupby([par, 'variant'])
    out = g[METRICS].mean()
    out['runs'] = g.size()
    out['pop'] = g['pop'].agg(lambda x: 'identical' if (x == 'identical').all() else 'separate simulation')
    return out.reset_index()


def overall(v, kind):
    """Mean over the held-out runs per attack, protocol, dataset and version."""
    s = v[v.kind.isin([kind, 'both'])]
    return s.groupby(['attack', 'protocol', 'dataset_type', 'variant'])[METRICS].mean().reset_index()


def separate(v, attack, protocol):
    """Versions of a pair whose rows are on a separate simulation of the primary model's runs."""
    x = v[(v.attack == attack) & (v.protocol == protocol) & (v['pop'] != 'identical')]
    return sorted(set(x.variant))
