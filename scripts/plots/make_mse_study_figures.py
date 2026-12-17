"""Figures, tables and README of the MSE threshold and scaling study (the baseline study of the frequency-oracle
detector), made locally from an unpacked run directory:

    python scripts/plots/make_mse_study_figures.py results/mse_threshold_scaling_study [results/olh_user_mse_threshold_study]

The second run directory (default results/olh_user_mse_threshold_study, used when it has scored runs) adds OLH-User
under both attacks; its FIAD rows are flagged on its own held-out runs, except where the threshold study's
baselines stage on results/olh_user_threshold_study redid them (r' = 8 after the FIAD chunk-order fix).

Output: results/figures/frequency_oracle/mse_threshold_scaling_study/

  README.md                          what every figure shows, with the comparison tables
  in_dist/versions/<attack>_<protocol>.png   the four versions along the epsilon, beta and r' sweeps
  in_dist/baseline/<attack>_<protocol>.png   pooled beta, MSE threshold against FIAD and Diffstats
  cross/versions/..., cross/baseline/...     the same for the cross-dataset models
  transfer/bars_<version>_<attack>.png       overall F1 and gain G per protocol and dataset, in-distribution
                                             model next to the cross-dataset model
  transfer/paired_<version>_<attack>.png     paired dot plot: F1 and gain G, in-distribution -> cross-dataset,
                                             one row per protocol and dataset
  cross_sec_eps_beta/fixed_eps/<kind>/       cross-section over epsilon: the model trained at epsilon 1 only
  cross_sec_eps_beta/fixed_beta/<kind>/      cross-section over beta: the model trained at beta 0.05 only
  tables/*.csv                               the numbers behind the README tables

Four versions: fixed beta / pooled beta x fixed threshold / MSE threshold (four unscaled features). Metrics: F1,
precision, recall, % of all users flagged, gain G and IGR, each along the three sweeps. G = sum over the 10 target items of (estimated
frequency after removal - true frequency among the genuine users) = IGR x beta x r; IGR = G / (beta x r).
The MSE threshold is calibrated on validation runs of the model's own training settings: beta 0.05 for the fixed-beta
model, all 14 settings (every beta) for the pooled model (POOLED_MSE_RULE).
Every value is the mean of the per-run values (a run where nobody is flagged counts precision 0). "Overall" = the
14 held-out runs of a dataset (9 at beta 0.05, one each at 0.01, 0.06, 0.08, 0.10, 0.20). Colours: matplotlib's
default cycle (style.TAB).
"""
import glob
import os
import sys
import re
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import style  # noqa: E402
import make_threshold_scaling_figures as TS  # noqa: E402
from attacker_detector.mse_threshold_table import VARIANTS  # noqa: E402

T_RUN = os.path.join(ROOT, 'results', 'threshold_and_scaling_study')      # FIAD rows (same settings and seeds)
# OLH-User: its own run pair (threshold and scaling study -> MSE threshold study), FIAD flagged on its held-out runs
OLH_USER_RUN = os.path.join(ROOT, 'results', 'olh_user_mse_threshold_study')
# FIAD re-run on OLH-User held-out runs with shuffled chunks (fiad stage, FIAD_SPLITS=8, of the OLH-User threshold
# study): where it has a run, its row replaces the FIAD row of the MSE run above
OLH_USER_T_RUN = os.path.join(ROOT, 'results', 'olh_user_threshold_study')
FIAD_KEY = ['attack', 'dataset_type', 'protocol', 'epsilon', 'attacker_ratio', 'target_set_size', 'splits']
# FIAD redone on new simulations of OLH-User held-out runs (threshold study's baselines stage, after FIAD's mining
# chunks were shuffled): these rows replace the flags stored with the run, setting by setting
OLH_USER_FIAD = os.path.join(ROOT, 'results', 'olh_user_threshold_study', 'baseline_runs')   # <root>/<cell>/<run>.csv
FIAD_KEY = ['attack', 'dataset_type', 'protocol', 'epsilon', 'attacker_ratio', 'target_set_size', 'splits']
# higher-beta sweeps (scripts/run_high_beta_study.sh): the pooled-beta models scored at beta 0.10, 0.15, 0.20 (and at
# beta 0.05, epsilon > 1); rows get setting 'b<beta>'
HIGH_RUN = os.path.join(ROOT, 'results', 'high_beta_sweep')
# higher-epsilon study (scripts/run_high_eps_study.sh): both models trained on epsilon 1, 2, 4, 6 (and every beta at
# epsilon 1); setting 'higheps'. The unpacked run directory, or a copy of it placed in the figure folder's high_eps/.
HE_RUNS = [os.path.join(ROOT, 'results', 'eps_1_2_4_6_mse_threshold_study'),
           os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', 'mse_threshold_scaling_study', 'high_eps'),
           os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', 'mse_threshold_scaling_study', 'high_eps',
                        'eps_1_2_4_6_mse_threshold_study')]
HE_RUN = next((x for x in HE_RUNS if glob.glob(os.path.join(x, 'scores', '*', 'scored_runs.csv'))), HE_RUNS[0])
# re-simulation (scripts/run_cross_section_study.sh resim): HST-User under both attacks and OLH-Server under APA,
# every run simulated again and the models trained again; where it has scored runs, its rows replace the main run's
# rows of those attack-protocol pairs (FIAD included: flagged on its own held-out runs)
RESIM_RUN = os.path.join(ROOT, 'results', 'hst_user_olh_server_apa_mse_threshold_study')
# cross-section over epsilon (same script, part fixed_eps): the model trained at epsilon 1 only, for the other pairs
# (the re-simulation run trains it for its own pairs). Only that model's rows are read from this run.
FIXED_EPS_RUN = os.path.join(ROOT, 'results', 'fixed_eps_mse_threshold_study')
FIXED_EPS_MODEL = 'fixed_eps_4f_unscaled'
XSEC = 'cross_sec_eps_beta'
# the cross-section models scored on the held-out runs of the higher-epsilon study (scripts/run_cross_section_high_eps.sh):
# setting 'xsec_higheps'; the re-simulation source wins for its pairs, the fixed-epsilon source gives only its model
XSEC_HE_RUN = os.path.join(ROOT, 'results', 'cross_section_high_eps')
RESIM_SOURCE, FIXED_EPS_SOURCE = 'hst_user_olh_server_apa_mse_threshold_study', 'fixed_eps_mse_threshold_study'
HIGH_BETAS = [0.10, 0.15, 0.20]
HB_PARS = [('epsilon', r'privacy budget $\varepsilon$', 1.0), ('splits', "targets per fake user $r'$", 4)]
HE_PARS = [('epsilon', r'privacy budget $\varepsilon$', 1.0)]


def setting_of(root):
    """'higheps' for the higher-epsilon roots, else 'main' (main study, OLH-User)."""
    return 'higheps' if re.match(r'oat_eps_1_2_4_6_', str(root)) else 'main'


def beta_settings(b):
    """Settings holding the pooled model's runs at beta b: the main study (epsilon <= 1) and the higher-beta sweep."""
    return ('main', 'b0.05') if np.isclose(b, 0.05) else (f'b{b:.2f}',)
OUT = os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', 'mse_threshold_scaling_study')
ALL_PROTOCOLS = {'mga-a': ['OUE', 'HST_User', 'OLH_User', 'OLH_Server', 'HST_Server'],
                 'apa': ['OUE', 'HST_User', 'OLH_User', 'OLH_Server']}
PROTOCOLS = {a: [P for P in ps if P != 'OLH_User'] for a, ps in ALL_PROTOCOLS.items()}   # set by load()
DATASETS = ['zipf', 'emoji', 'fire']
PLABEL, ALABEL = style.PROTOCOL_LABEL, {'mga-a': 'MGA-A', 'apa': 'APA'}
PARS = [('epsilon', r'privacy budget $\varepsilon$', 1.0), ('attacker_ratio', r'test fake-user share $\beta$', 0.05),
        ('splits', "targets per fake user $r'$", 4)]
METRICS = [('f1', 'F1', (0, 1)), ('precision', 'precision', (0, 1)), ('recall', 'recall', (0, 1)),
           ('flagged_pct', '% of all users flagged', (0, 100)),
           ('gain', 'gain G of the target items', None), ('igr', 'IGR', None)]
LIM = {'gain': 3.0, 'igr': 3.0}                    # symmetric axis limits; values beyond are drawn at the edge
# (variant name in the run, folder stem, label, colour, marker, line style, filled)
VERSIONS = [
    ('Fixed beta + fixed threshold', 'fixed_beta_fixed_threshold', 'Fixed β, fixed threshold', style.TAB[0], 'o', '--', False),
    ('Pooled beta + fixed threshold', 'pooled_beta_fixed_threshold', 'Pooled β, fixed threshold', style.TAB[1], 's', '--', False),
    ('Fixed beta + MSE threshold', 'fixed_beta_mse_threshold', 'Fixed β, MSE threshold', style.TAB[2], '^', '-', True),
    ('Pooled beta + MSE threshold', 'pooled_beta_mse_threshold', 'Pooled β, MSE threshold', style.TAB[3], 'D', '-', True),
]
OURS = 'Pooled beta + MSE threshold'              # the version compared with the published baselines
# MSE cutoff of the pooled model: calibrated on one validation run of each of its 14 training settings (all six beta),
# every run counting once. 'mse' = validation runs at beta 0.05 only (the earlier figures); 'mse_beta_equal' = every
# beta counting once (needs the select + score stages of the MSE study with that calibration).
POOLED_MODEL, POOLED_MSE_RULE = 'pooled_beta_4f_unscaled', 'mse_all_beta'
# cross-section studies: (folder, held-out parameter, training value, what it trained on, the two versions)
XSECS = [
    ('fixed_eps', 'epsilon', 1.0, 'ε = 1',
     'the 9 settings at ε = 1 (β 0.01 to 0.20 at r′ = 4; r′ 2 to 8 at β = 0.05)',
     [('Fixed eps + fixed threshold', 'Trained at ε = 1 only, fixed threshold', style.TAB[0], 'o', '--', False),
      ('Fixed eps + MSE threshold', 'Trained at ε = 1 only, MSE threshold', style.TAB[2], '^', '-', True)]),
    ('fixed_beta', 'attacker_ratio', 0.05, 'β = 0.05',
     'the 9 settings at β = 0.05 (ε 0.1 to 1 at r′ = 4; r′ 2 to 8 at ε = 1)',
     [('Fixed beta + fixed threshold', 'Trained at β = 0.05 only, fixed threshold', style.TAB[0], 'o', '--', False),
      ('Fixed beta + MSE threshold', 'Trained at β = 0.05 only, MSE threshold', style.TAB[2], '^', '-', True)]),
]
X_REF = ('Pooled beta + MSE threshold', 'Trained on all 14 settings, MSE threshold', style.TAB[3], 'D', '-.', True)
BASES = [('Diffstats', 'Diffstats', TS.C_DIFF, 's', ':', False), ('FIAD', 'FIAD', TS.C_FIAD, 'v', '--', False)]
C_NONE, C_ORACLE, C_IN, C_CROSS = TS.C_NONE, style.MUTED, style.TAB_LIGHT[0], style.TAB[0]


# ------------------------------------------------------------------ data
def _scored(run):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(run, 'scores', '*', 'scored_runs.csv')))],
                     ignore_index=True)


def load_xsec_high_eps(run):
    """Rows of the cross-section models at epsilon 1, 2, 4, 6 (setting 'xsec_higheps'): one source per attack-protocol
    pair and model; the baselines' rows once per held-out run."""
    files = sorted(glob.glob(os.path.join(run, 'scores', '*', '*', 'scored_runs.csv')))
    x = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    x['setting'], x['resim'] = 'xsec_higheps', x.source == RESIM_SOURCE
    keep = x.kind == 'both'
    keep &= ~x.duplicated(['attack', 'protocol', 'dataset_type', 'seed', 'model'])      # the same flags under every source
    models = x[x.kind != 'both']
    fe = models.source == FIXED_EPS_SOURCE
    models = models[~fe | (models.model == FIXED_EPS_MODEL)]
    resim_pairs = set(zip(models.attack[models.source == RESIM_SOURCE], models.protocol[models.source == RESIM_SOURCE]))
    in_resim = pd.Series([k in resim_pairs for k in zip(models.attack, models.protocol)], index=models.index)
    models = models[~in_resim | (models.source == RESIM_SOURCE)]
    return pd.concat([x[keep], models], ignore_index=True)


def load(run_dir, extra_dirs=(), high_run=None, resim_run=None, fixed_eps_run=None, xsec_he_run=None):
    """Every scored run of the four versions, the three references and FIAD, with the gain G. extra_dirs: further
    MSE-study run directories (the OLH-User run, the higher-epsilon run), whose held-out runs carry FIAD's flags
    (model 'fiad'). high_run: the higher-beta sweep (pooled model only). resim_run: the re-simulation run; its rows
    replace the main run's rows of its attack-protocol pairs (column resim). fixed_eps_run: only the rows of the
    model trained at epsilon 1. Column setting: 'main', 'higheps' (setting_of the root) or 'b<beta>' (every row of the
    higher-beta sweep)."""
    d = _scored(run_dir).assign(resim=False)
    resim_pairs = set()
    if resim_run:
        r = _scored(resim_run).assign(resim=True)
        resim_pairs = set(zip(r.attack, r.protocol))
        old = pd.Series([k in resim_pairs for k in zip(d.attack, d.protocol)], index=d.index)
        print(f're-simulation: {int(old.sum())} rows of {sorted(resim_pairs)} replaced by {len(r)} from {resim_run}')
        d = pd.concat([d[~old], r], ignore_index=True)
    frames = [d] + [_scored(x).assign(resim=False) for x in extra_dirs]
    if fixed_eps_run:
        e = _scored(fixed_eps_run).assign(resim=False)
        frames.append(e[e.model == FIXED_EPS_MODEL])
    if xsec_he_run:
        frames.append(load_xsec_high_eps(xsec_he_run))
    d = pd.concat(frames, ignore_index=True)
    redo_files = sorted(glob.glob(os.path.join(OLH_USER_FIAD, '*', '*', '*.csv')))
    if redo_files:
        redo = pd.concat([pd.read_csv(f) for f in redo_files], ignore_index=True)
        redo = redo[redo.model == 'fiad']
        stale = (d.model == 'fiad') & pd.MultiIndex.from_frame(d[FIAD_KEY]).isin(pd.MultiIndex.from_frame(redo[FIAD_KEY]))
        print(f'FIAD: {int(stale.sum())} OLH-User rows replaced by {len(redo)} from {OLH_USER_FIAD}')
        d = pd.concat([d[~stale], redo], ignore_index=True)
    d['setting'] = d.setting.where(d.setting.notna(), d.root.map(setting_of)) if 'setting' in d else d.root.map(setting_of)
    if high_run:
        h = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(high_run, 'scores', '*', 'scored_runs.csv')))],
                      ignore_index=True)
        h['setting'] = ['b%.2f' % b for b in h.attacker_ratio]
        d = pd.concat([d, h], ignore_index=True)
    names = {(m, r): v for v, m, r in VARIANTS if v in [x[0] for x in VERSIONS] and v != OURS}
    names[(POOLED_MODEL, POOLED_MSE_RULE)] = OURS
    # the model trained at epsilon 1: probability 0.5, and the MSE cutoff from validation runs of its 9 settings
    names[(FIXED_EPS_MODEL, 'fixed_p0.5')] = 'Fixed eps + fixed threshold'
    names[(FIXED_EPS_MODEL, 'mse_all_beta')] = 'Fixed eps + MSE threshold'
    pooled = d[d.model == POOLED_MODEL]
    lacking = sorted(set(pooled.root) - set(pooled.root[pooled.threshold_rule == POOLED_MSE_RULE]))
    if lacking:
        sys.exit(f'no {POOLED_MSE_RULE!r} rows of the pooled model for {lacking}: run the select and score stages '
                 'of the MSE study (and the score stage of the higher-beta sweep) with that calibration')
    names.update({('diffstats', None): 'Diffstats', ('no_defense', None): 'No removal', ('oracle', None): 'Perfect removal',
                  ('fiad', None): 'FIAD'})
    d['variant'] = [names.get((m, r if isinstance(r, str) else None)) for m, r in zip(d.model, d.threshold_rule)]
    d = d.dropna(subset=['variant'])
    rows = [d]
    for a in PROTOCOLS:
        f = TS.fiad_runs(a, T_RUN)
        if f is not None:
            f = f[~f.protocol.isin([P for aa, P in resim_pairs if aa == a])].copy()   # those carry their own FIAD rows
            f['variant'], f['kind'], f['setting'], f['resim'] = 'FIAD', 'both', 'main', False
            rows.append(f[['resim', 'setting', 'attack', 'dataset_type', 'protocol', 'epsilon', 'attacker_ratio', 'target_set_size',
                           'splits', 'kind', 'variant', 'f1', 'precision', 'recall', 'igr', 'flagged', 'n']])
    d = pd.concat(rows, ignore_index=True)
    d = replace_fiad(d, os.path.join(OLH_USER_T_RUN, 'baseline_runs', 'baseline_runs.csv'))
    d['gain'] = d.igr * d.attacker_ratio * d.target_set_size
    d['flagged_pct'] = 100.0 * d.flagged / d.n           # share of the whole user base removed
    for a, ps in ALL_PROTOCOLS.items():                  # the protocols with data, in the fixed order
        PROTOCOLS[a] = [P for P in ps if ((d.attack == a) & (d.protocol == P)).any()]
    return d


def replace_fiad(d, path):
    """FIAD rows of a later re-run (shuffled chunks) replace the main-setting FIAD rows with the same settings."""
    if not os.path.exists(path):
        return d
    f = pd.read_csv(path)
    f = f[f.model == 'fiad'].copy()
    if not len(f):
        return d
    f['variant'], f['kind'], f['setting'] = 'FIAD', 'both', 'main'
    key = lambda x: list(zip(*[x[c].round(6) if x[c].dtype.kind == 'f' else x[c] for c in FIAD_KEY]))
    new = set(key(f))
    old = (d.variant == 'FIAD') & (d.setting == 'main')
    drop = old & pd.Series([k in new for k in key(d)], index=d.index)
    print(f'FIAD: {int(drop.sum())} rows replaced by {len(f)} re-run rows ({path})')
    return pd.concat([d[~drop], f[[c for c in d.columns if c in f.columns]]], ignore_index=True)


def sweep(d, kind, attack, protocol, par, defaults=None, setting='main'):
    """Mean per value of `par` and version, the other parameters at their default (3 datasets x replicates).
    defaults: {parameter: value} (default: epsilon 1, beta 0.05, r' 4); setting: the runs of one sweep."""
    defaults = defaults or {p: v for p, _, v in PARS}
    settings = [setting] if isinstance(setting, str) else list(setting)
    s = d[(d.attack == attack) & (d.protocol == protocol) & d.kind.isin([kind, 'both']) & d.setting.isin(settings)]
    for p, default in defaults.items():
        if p != par:
            s = s[np.isclose(s[p], default)]
    return s.groupby([par, 'variant'])[[m for m, *_ in METRICS]].mean().reset_index()


def overall(d, kind):
    """Mean over the 14 held-out runs per attack, protocol, dataset and version."""
    s = d[d.kind.isin([kind, 'both']) & (d.setting == 'main')]
    return s.groupby(['attack', 'protocol', 'dataset_type', 'variant'])[[m for m, *_ in METRICS]].mean().reset_index()


def ov_value(ov, attack, protocol, dataset, variant, col):
    r = ov[(ov.attack == attack) & (ov.protocol == protocol) & (ov.dataset_type == dataset) & (ov.variant == variant)]
    return float(r[col].iloc[0]) if len(r) else np.nan


# ------------------------------------------------------------------ sweep figures
def _grid(title, sub, ncols=len(PARS)):
    style.apply()
    width = max(4.2 * ncols, 8.4)                        # one-column figures (higher epsilon) need room for title and legend
    fig, axes = plt.subplots(len(METRICS), ncols, figsize=(width, 15.6), sharey='row', squeeze=False)
    fig.suptitle('\n'.join(textwrap.wrap(title, int(11.2 * width))), fontsize=11.5, fontweight='bold', x=0.01, y=0.995,
                 ha='left', va='top')
    lines = textwrap.wrap(sub, int(13.3 * width))
    fig.text(0.01, 0.975, '\n'.join(lines), fontsize=8.5, color=style.INK_SECONDARY, va='top', linespacing=1.3)
    fig._sub_lines = len(lines)
    return fig, axes


def _refs(ax, s, par, col):
    none = s[s.variant == 'No removal'].sort_values(par)
    orc = s[s.variant == 'Perfect removal'].sort_values(par)
    if len(none):
        ax.plot(none[par], np.clip(none[col], -LIM[col], LIM[col]), color=C_NONE, lw=5, alpha=0.55,
                solid_capstyle='round', zorder=1, label='no removal (the attack itself)')
    if len(orc):
        ax.plot(orc[par], orc[col], color=C_ORACLE, lw=1.0, ls=':', zorder=1, label='perfect removal')
    ax.axhline(0, color=style.INK_SECONDARY, lw=0.8, zorder=0)


def _finish(fig, axes, path, pars=PARS):
    for j, (par, xlabel, _) in enumerate(pars):
        axes[-1, j].set_xlabel(xlabel)
        xmax = max((max(l.get_xdata(), default=0) for ax in axes[:, j] for l in ax.get_lines()), default=1)
        xmin = min((min(l.get_xdata(), default=9) for ax in axes[:, j] for l in ax.get_lines()
                    if not l.get_label().startswith('_')), default=0)   # labelled = data lines, not the zero line
        eps_ticks = [1.0, 2.0, 4.0, 6.0] if xmax > 3.01 else \
            ([1.0, 1.5, 2.0, 2.5, 3.0] if xmin > 0.99 else [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) if xmax > 1.01 \
            else [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
        ticks = {'epsilon': eps_ticks, 'attacker_ratio': [0.01, 0.05, 0.1, 0.2], 'splits': [2, 4, 6, 8]}[par]
        for ax in axes[:, j]:
            ax.set_xticks(ticks)
            ax.set_xticklabels([f'{t:g}' for t in ticks])
    for i, (col, label, lim) in enumerate(METRICS):
        axes[i, 0].set_ylabel(label + ('' if col in LIM else ''), fontsize=9.5)
        if lim == 'auto':
            ys = [np.nanmax(l.get_ydata()) for ax in axes[i] for l in ax.get_lines() if len(l.get_ydata())]
            top = max([y for y in ys if np.isfinite(y)], default=1.0)
            axes[i, 0].set_ylim(0, max(float(top) * 1.08, 1.0))
        elif lim:
            span = lim[1] - lim[0]
            axes[i, 0].set_ylim(lim[0] - 0.03 * span, lim[1] + 0.03 * span)
        else:
            axes[i, 0].set_ylim(-LIM[col] * 1.12, LIM[col] * 1.12)
    h, l = axes[[c for c, *_ in METRICS].index('gain'), 0].get_legend_handles_labels()
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    hh, ll = h0 + [x for x, y in zip(h, l) if y not in l0], l0 + [y for y in l if y not in l0]
    fig.legend(hh, ll, loc='lower center', ncol=min(4 if axes.shape[1] > 1 else 2, len(ll)), fontsize=8.5, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.subplots_adjust(left=0.065 if axes.shape[1] > 2 else 0.1 if axes.shape[1] == 2 else 0.12, right=0.98,
                        top=0.958 - 0.0095 * getattr(fig, '_sub_lines', 2), bottom=0.07 if axes.shape[1] > 1 else 0.1, hspace=0.3, wspace=0.08)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def lines_figure(d, kind, attack, protocol, series, path, title, sub, pars=PARS, defaults=None, setting='main',
                 mark=None):
    """Rows: the six metrics. Columns: the sweeps in `pars`. `series` = (variant, label, colour, marker, ls, filled).
    mark = (parameter, value): a vertical line at that value in the parameter's column (the training value)."""
    fig, axes = _grid(title, sub, len(pars))
    for j, (par, _, _) in enumerate(pars):
        s = sweep(d, kind, attack, protocol, par, defaults, setting)
        for i, (col, _, _) in enumerate(METRICS):
            ax = axes[i, j]
            if mark and par == mark[0]:
                ax.axvline(mark[1], color=style.INK_SECONDARY, lw=1.0, ls=(0, (1, 2)), zorder=0)
            if col in LIM:
                _refs(ax, s, par, col)
            elif col == 'flagged_pct':                    # ideal = exactly the fake users = β of the user base
                orc = s[s.variant == 'Perfect removal'].sort_values(par)
                if len(orc):
                    ax.plot(orc[par], orc[col], color=C_ORACLE, lw=1.2, ls=':', zorder=1, label='perfect removal')
            for v, lab, c, mk, ls, filled in series:
                x = s[s.variant == v].sort_values(par)
                if not len(x):
                    continue
                TS._line(ax, x[par], x[col], c, lab, LIM.get(col), ls=ls, marker=mk, ms=5, lw=1.9,
                         mfc=c if filled else style.SURFACE, mec=c, mew=1.3, zorder=4 if filled else 3)
    _finish(fig, axes, path, pars)
    return path


def by_beta_figure(d, kind, attack, protocol, variant, label, path):
    """One version of the pooled model along epsilon and r' with one line per test attacker share (0.05, 0.10, 0.15,
    0.20); the same model at every share."""
    fig, axes = _grid(f'{ALABEL[attack]} · {PLABEL[protocol]}: {label}, tested at a larger attacker share '
                      f'({kind.replace("_", "-")})',
                      'One line per test β, the same pooled-β model (trained on β 0.01 to 0.20 at ε ≤ 1) at every share; '
                      'ε sweep at r′ = 4, r′ sweep at ε = 1. Dotted lines in the flagged row: perfect removal (= β).',
                      len(HB_PARS))
    for k, b in enumerate([0.05] + HIGH_BETAS):
        c = style.TAB[k]
        setting = beta_settings(b)
        for j, (par, _, _) in enumerate(HB_PARS):
            s = sweep(d, kind, attack, protocol, par, {'epsilon': 1.0, 'attacker_ratio': b, 'splits': 4}, setting)
            x = s[s.variant == variant].sort_values(par)
            o = s[s.variant == 'Perfect removal'].sort_values(par)
            for i, (col, _, _) in enumerate(METRICS):
                ax = axes[i, j]
                ax.axhline(0, color=style.INK_SECONDARY, lw=0.8, zorder=0)
                if col == 'flagged_pct' and len(o):
                    ax.plot(o[par], o[col], color=c, lw=1.0, ls=':', zorder=1)
                if len(x):
                    TS._line(ax, x[par], x[col], c, f'β = {b:g}', LIM.get(col), ls='-', marker='o', ms=4.5, lw=1.8,
                             mfc=c, mec=c, zorder=3)
    _finish(fig, axes, path, HB_PARS)
    return path


# ------------------------------------------------------------------ transfer figures
def bars_figure(ov_in, ov_cross, attack, variant, label, path):
    """Overall F1 and gain G per protocol and dataset: in-distribution model (light) next to the cross-dataset
    model (dark); Diffstats, FIAD and no removal as short lines."""
    style.apply()
    prots = PROTOCOLS[attack]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(2.6 * len(prots) + 0.9, 6.8), sharex=True)
    w, half, slots, centres = 0.36, 0.44, [], []
    lim = LIM['gain']
    for i, P in enumerate(prots):
        for j, ds in enumerate(DATASETS):
            x = i * 3.9 + j
            slots.append((x, ds))
            for ax, col in ((top, 'f1'), (bottom, 'gain')):
                a = ov_value(ov_in, attack, P, ds, variant, col)
                b = ov_value(ov_cross, attack, P, ds, variant, col)
                for xx, y, c, lab in ((x - w / 2, a, C_IN, 'in-distribution model (trained on the test dataset)'),
                                      (x + w / 2, b, C_CROSS, 'cross-dataset model (trained on the other two)')):
                    yc = y if col == 'f1' else float(np.clip(y, -lim, lim))
                    ax.bar(xx, yc, w * 0.94, color=c, label=lab, zorder=2)
                    if col == 'gain' and abs(y) > lim:
                        ax.text(xx, np.sign(y) * lim * 1.01, f'{y:+.1f}', ha='center', va='bottom' if y > 0 else 'top',
                                fontsize=6.5, color=style.INK_SECONDARY)
                for ref, c, ls, lab in (('Diffstats', TS.C_DIFF, '-', 'Diffstats'), ('FIAD', TS.C_FIAD, (0, (4, 1.5)), 'FIAD')):
                    y = ov_value(ov_in, attack, P, ds, ref, col)
                    if np.isfinite(y):
                        ax.hlines(np.clip(y, -lim, lim) if col == 'gain' else y, x - half, x + half, color=c, lw=1.8,
                                  ls=ls, label=lab, zorder=3)
                if col == 'gain':
                    y = ov_value(ov_in, attack, P, ds, 'No removal', col)
                    ax.hlines(min(y, lim), x - half, x + half, color=style.INK_SECONDARY, lw=1.4, ls=(0, (2, 1.4)),
                              label='no removal (the attack itself)', zorder=3)
                elif a > 0 and abs(b - a) >= 0.03:
                    ax.text(x, max(a, b) + 0.025, f'{100 * (b - a) / a:+.0f}%', ha='center', va='bottom', fontsize=8,
                            color=C_CROSS, fontweight='bold')
        centres.append((i * 3.9 + 1, P))
    top.set_ylim(0, 1.0)
    bottom.set_ylim(-lim * 1.1, lim * 1.1)
    bottom.axhline(0, color=style.INK_SECONDARY, lw=0.8, zorder=1)
    top.set_ylabel('overall F1 (fake users)', fontsize=9.5)
    bottom.set_ylabel('overall gain G of the target items\n(0 = no attack effect left)', fontsize=9.5)
    bottom.set_xticks([x for x, _ in slots])
    bottom.set_xticklabels([ds for _, ds in slots], fontsize=8.5)
    for ax in (top, bottom):
        ax.tick_params(axis='x', length=0)
        ax.grid(axis='x', visible=False)
        ax.set_xlim(-0.75, slots[-1][0] + 0.75)
    for x, P in centres:
        bottom.text(x, -0.15, PLABEL.get(P, P), transform=bottom.get_xaxis_transform(), ha='center', va='top', fontsize=10)
    handles, labels = [], []
    for ax in (top, bottom):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h), labels.append(l)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.895), ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(f'{ALABEL[attack]} · {label} · tested on a seen and on an unseen dataset', fontsize=10.5, y=0.995)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


def paired_figure(ov_in, ov_cross, attack, variant, label, path):
    """Paired dot plot: one row per protocol and test dataset; open circle = in-distribution model, filled =
    cross-dataset model; left F1, right gain G. Values are the overall means of the 14 held-out runs."""
    style.apply()
    prots = PROTOCOLS[attack]
    rows, ys, y = [], [], 0
    for P in prots:
        for ds in DATASETS:
            rows.append((P, ds)), ys.append(y)
            y -= 1
        y -= 0.7
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(rows) + 2.6), sharey=True)
    for ax, col, xlabel in ((axes[0], 'f1', 'overall F1 (fake users)'), (axes[1], 'gain', 'overall gain G of the target items')):
        for (P, ds), yy in zip(rows, ys):
            a, b = ov_value(ov_in, attack, P, ds, variant, col), ov_value(ov_cross, attack, P, ds, variant, col)
            a_, b_ = (float(np.clip(z, -LIM['gain'], LIM['gain'])) if col == 'gain' else z for z in (a, b))
            ax.plot([a_, b_], [yy, yy], color=style.GRID, lw=1.2, zorder=1)
            a, b = a_, b_
            ax.scatter([a], [yy], s=110, facecolors=style.SURFACE, edgecolors=C_CROSS, linewidths=2.0, zorder=3,
                       label='in-distribution model (trained on the test dataset)')
            ax.scatter([b], [yy], s=42, color=style.TAB[3], zorder=4, label='cross-dataset model (trained on the other two)')
            dref = ov_value(ov_in, attack, P, ds, 'Diffstats', col)
            dref = float(np.clip(dref, -LIM['gain'], LIM['gain'])) if col == 'gain' else dref
            ax.scatter([dref], [yy], marker='|', s=140, color=TS.C_DIFF, linewidths=1.6, zorder=2, label='Diffstats')
            if col == 'gain':
                n = ov_value(ov_in, attack, P, ds, 'No removal', col)
                ax.scatter([min(n, LIM['gain'])], [yy], marker='|', s=140, color=style.INK_SECONDARY, linewidths=1.6,
                           zorder=2, label='no removal (the attack itself)')
            fx = ov_value(ov_in, attack, P, ds, 'FIAD', col)
            if np.isfinite(fx):
                ax.scatter([float(np.clip(fx, -LIM['gain'], LIM['gain']))], [yy], marker='v', s=36, facecolors='none',
                           edgecolors=TS.C_FIAD, linewidths=1.3, zorder=2, label='FIAD')
        ax.set_xlabel(xlabel)
        ax.grid(axis='y', visible=False)
        if col == 'f1':
            ax.set_xlim(-0.02, 1.0)
        else:
            ax.axvline(0, color=style.INK_SECONDARY, lw=0.8, zorder=0)
            vals = [ov_value(o, attack, P, ds, v, 'gain') for o in (ov_in, ov_cross) for P, ds in rows
                    for v in (variant, 'No removal', 'Diffstats', 'FIAD')]
            vals = np.clip([x for x in vals if np.isfinite(x)], -LIM['gain'], LIM['gain'])
            pad = 0.06 * (vals.max() - min(vals.min(), 0))
            ax.set_xlim(min(vals.min(), 0) - pad, vals.max() + pad)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f'{PLABEL[P]} · {ds}' for P, ds in rows], fontsize=9)
    h, l = axes[1].get_legend_handles_labels()
    seen, hh, ll = set(), [], []
    for x, yv in zip(h, l):
        if yv not in seen:
            seen.add(yv), hh.append(x), ll.append(yv)
    fig.legend(hh, ll, loc='lower center', ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(f'{ALABEL[attack]} · {label}: in-distribution → cross-dataset model', fontsize=11, fontweight='bold',
                 x=0.01, ha='left', y=0.995)
    fig.text(0.01, 0.955, 'Each value is the mean of the 14 held-out runs of the test dataset (9 at β = 0.05). '
             'Gain G beyond the axis is drawn at the edge.', fontsize=8.5, color=style.INK_SECONDARY, va='top')
    fig.subplots_adjust(left=0.16, right=0.99, top=0.9, bottom=0.1 + 0.6 / len(rows), wspace=0.08)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ tables (markdown)
def fmt(col, x):
    if x is None or not np.isfinite(x):
        return '–'
    if col == 'flagged_pct':
        return f'{x:.2f}%'
    return f'{x:.3f}' if col in ('f1', 'precision', 'recall') else f'{x:+.2f}'.replace('-', '−')


def md_table(head, rows):
    return '| ' + ' | '.join(head) + ' |\n|' + '|'.join(['---'] + ['---:'] * (len(head) - 1)) + '|\n' + \
        '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'


def cell_mean(ov, attack, protocol, variant, col):
    v = [ov_value(ov, attack, protocol, ds, variant, col) for ds in DATASETS]
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def level_tables(ov, kind_label):
    """One table per metric: rows attack · protocol, columns the four versions and the references (mean of the
    three test datasets, each the overall of its 14 runs)."""
    out = []
    for col, label, _ in METRICS:
        cols = [v for v, *_ in VERSIONS] + ['Diffstats', 'FIAD'] + (['No removal', 'Perfect removal'] if col in LIM else
                                                                     ['Perfect removal'] if col == 'flagged_pct' else [])
        names = {v: lab for v, _, lab, *_ in VERSIONS} | {'Diffstats': 'Diffstats', 'FIAD': 'FIAD', 'No removal': 'No removal',
                                                           'Perfect removal': 'Perfect removal'}
        rows = []
        for a in PROTOCOLS:
            for P in PROTOCOLS[a]:
                rows.append([f'{ALABEL[a]} · {PLABEL[P]}'] + [fmt(col, cell_mean(ov, a, P, v, col)) for v in cols])
        out.append(f'**{label}, {kind_label}**\n\n' + md_table(['Attack · protocol'] + [names[v] for v in cols], rows))
    return '\n'.join(out)


def beta_tables(d, kind, kind_label):
    """F1 and gain G of the four versions at each test β (ε = 1, r′ = 4), with Diffstats and FIAD."""
    betas = [0.01, 0.05, 0.06, 0.08, 0.1, 0.2]
    out = []
    for col, label, _ in METRICS:
        if col not in ('f1', 'flagged_pct', 'gain', 'igr'):
            continue
        rows = []
        for a in PROTOCOLS:
            for P in PROTOCOLS[a]:
                s = sweep(d, kind, a, P, 'attacker_ratio')
                for v in [x[0] for x in VERSIONS] + ['Diffstats', 'FIAD'] + (['No removal'] if col in LIM else
                                                                          ['Perfect removal'] if col == 'flagged_pct' else []):
                    x = s[s.variant == v].set_index('attacker_ratio')
                    if not len(x):
                        continue
                    name = {**{vv: lab for vv, _, lab, *_ in VERSIONS}}.get(v, v)
                    rows.append([f'{ALABEL[a]} · {PLABEL[P]} · {name}'] +
                                [fmt(col, x[col].get(b, np.nan)) if any(np.isclose(x.index, b)) else '–' for b in betas])
        out.append(f'**{label} by test β, {kind_label}** (ε = 1, r′ = 4; 3 runs per cell, one per dataset; 9 at β = 0.05)\n\n'
                   + md_table(['Attack · protocol · version'] + [f'β = {b:g}' for b in betas], rows))
    return '\n'.join(out)


def transfer_table(ov_in, ov_cross):
    """In-distribution → cross-dataset per version, attack · protocol and test dataset: F1 with the relative change,
    and gain G."""
    out = []
    for col, label in (('f1', 'F1'), ('flagged_pct', '% of all users flagged'), ('gain', 'gain G'), ('igr', 'IGR')):
        rows = []
        for v, _, lab, *_ in VERSIONS:
            for a in PROTOCOLS:
                for P in PROTOCOLS[a]:
                    cells = []
                    for ds in DATASETS:
                        x, y = ov_value(ov_in, a, P, ds, v, col), ov_value(ov_cross, a, P, ds, v, col)
                        chg = f' ({100 * (y - x) / x:+.0f}%)'.replace('-', '−') if col == 'f1' and x >= 0.01 else ''
                        cells.append(f'{fmt(col, x)} → {fmt(col, y)}{chg}')
                    rows.append([f'{lab} · {ALABEL[a]} · {PLABEL[P]}'] + cells)
        out.append(f'**{label}: in-distribution → cross-dataset model** (overall of the 14 held-out runs of the test dataset'
                   + ('; relative change in brackets where the in-distribution F1 is at least 0.01' if col == 'f1' else '') + ')\n\n'
                   + md_table(['Version · attack · protocol'] + [f'Tested on {ds}' for ds in DATASETS], rows))
    return '\n'.join(out)


# ------------------------------------------------------------------ main
def main(run_dir, olh_user_run=OLH_USER_RUN, high_run=HIGH_RUN, he_run=HE_RUN, resim_run=RESIM_RUN,
         fixed_eps_run=FIXED_EPS_RUN, xsec_he_run=XSEC_HE_RUN):
    run_dir = run_dir.rstrip('/')
    has = lambda x: bool(x) and bool(glob.glob(os.path.join(x, 'scores', '*', 'scored_runs.csv')))
    d = load(run_dir, [x for x in (olh_user_run, he_run) if has(x)], high_run if has(high_run) else None,
             resim_run if has(resim_run) else None, fixed_eps_run if has(fixed_eps_run) else None,
             xsec_he_run if glob.glob(os.path.join(xsec_he_run or '', 'scores', '*', '*', 'scored_runs.csv')) else None)
    for sub in ('in_dist/versions', 'in_dist/baseline', 'cross/versions', 'cross/baseline', 'transfer', 'tables'):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    series_v = [(v, lab, c, mk, ls, filled) for v, _, lab, c, mk, ls, filled in VERSIONS]
    ours = next(x for x in VERSIONS if x[0] == OURS)
    series_b = [(ours[0], ours[2], style.TAB[0], 'o', '-', True)] + [(v, lab, c, mk, ls, filled) for v, lab, c, mk, ls, filled in BASES]
    kinds = {'in_dist': 'In-distribution models (trained on other runs of the test dataset)',
             'cross': 'Cross-dataset models (trained on the other two datasets, cutoffs chosen on their validation runs)'}
    n = 0
    for kind, kdesc in kinds.items():
        for a in PROTOCOLS:
            for P in PROTOCOLS[a]:
                sub = f'Mean over the three datasets and replicates at each point; the other two parameters at their default (ε = 1, β = 0.05, r′ = 4). {kdesc}.'
                lines_figure(d, kind, a, P, series_v, os.path.join(OUT, kind, 'versions', f'{a}_{P}.png'),
                             f'{ALABEL[a]} · {PLABEL[P]}: the four versions along ε, β and r′ ({kind.replace("_", "-")})',
                             sub + ' Dashed / open = fixed threshold, solid / filled = MSE threshold.')
                lines_figure(d, kind, a, P, series_b, os.path.join(OUT, kind, 'baseline', f'{a}_{P}.png'),
                             f'{ALABEL[a]} · {PLABEL[P]}: pooled β, MSE threshold against FIAD and Diffstats ({kind.replace("_", "-")})',
                             sub)
                n += 2
    ov_in, ov_cross = overall(d, 'in_dist'), overall(d, 'cross')
    ov_in.to_csv(os.path.join(OUT, 'tables', 'overall_in_dist.csv'), index=False)
    ov_cross.to_csv(os.path.join(OUT, 'tables', 'overall_cross.csv'), index=False)
    for kind in kinds:
        for par, _, _ in PARS:
            pd.concat([sweep(d, kind, a, P, par).assign(attack=a, protocol=P) for a in PROTOCOLS for P in PROTOCOLS[a]]) \
              .to_csv(os.path.join(OUT, 'tables', f'sweep_{par}_{kind}.csv'), index=False)
    for v, stem, lab, *_ in VERSIONS:
        for a in PROTOCOLS:
            bars_figure(ov_in, ov_cross, a, v, lab, os.path.join(OUT, 'transfer', f'bars_{stem}_{a}.png'))
            paired_figure(ov_in, ov_cross, a, v, lab, os.path.join(OUT, 'transfer', f'paired_{stem}_{a}.png'))
            n += 2
    if (d.setting != 'main').any():
        n += extension_figures(d, kinds)
    n += cross_section_figures(d, kinds)
    write_readme(d, ov_in, ov_cross)
    print(f'{n} figures -> {OUT}')


def xsec_has(d, variants, attack, protocol, setting='main'):
    return (d.variant.isin(variants) & (d.attack == attack) & (d.protocol == protocol) & (d.setting == setting)).any()


def cross_section_figures(d, kinds):
    """cross_sec_eps_beta/<study>/<kind>/<attack>_<protocol>.png: a model trained at one value of a parameter,
    along the three sweeps; and tables/cross_sec_<study>_<kind>.csv."""
    n = 0
    for stem, par, value, vlabel, trained_on, series in XSECS:
        variants = [v for v, *_ in series]
        for kind, kdesc in kinds.items():
            frames = []
            for a in PROTOCOLS:
                for P in PROTOCOLS[a]:
                    if not xsec_has(d, variants, a, P):
                        continue
                    os.makedirs(os.path.join(OUT, XSEC, stem, kind), exist_ok=True)
                    lines_figure(d, kind, a, P, series + [X_REF], os.path.join(OUT, XSEC, stem, kind, f'{a}_{P}.png'),
                                 f'{ALABEL[a]} · {PLABEL[P]}: trained at {vlabel} only, tested along ε, β and r′ '
                                 f'({kind.replace("_", "-")})',
                                 f'Model trained on {trained_on}; dotted vertical line = its training value. Every other '
                                 f'point of that column is a value the model never saw. Dash-dot red = the model trained on '
                                 f'all 14 settings. Mean over the three datasets; the other two parameters at their default '
                                 f'(ε = 1, β = 0.05, r′ = 4). {kdesc}.', mark=(par, value))
                    n += 1
                    frames += [sweep(d, kind, a, P, q).assign(attack=a, protocol=P, sweep=q) for q, _, _ in PARS]
            if frames:
                x = pd.concat(frames)
                x[x.variant.isin(variants + [X_REF[0], 'No removal', 'Perfect removal'])] \
                    .to_csv(os.path.join(OUT, 'tables', f'cross_sec_{stem}_{kind}.csv'), index=False)
            # the same models at epsilon 1, 2, 4, 6 (held-out runs of the higher-epsilon study)
            frames = []
            for a in PROTOCOLS:
                for P in PROTOCOLS[a]:
                    if not xsec_has(d, variants, a, P, 'xsec_higheps'):
                        continue
                    os.makedirs(os.path.join(OUT, XSEC, stem, 'high_eps', kind), exist_ok=True)
                    lines_figure(d, kind, a, P, series + [X_REF] + [(v, lab, c, mk, ls, f) for v, lab, c, mk, ls, f in BASES],
                                 os.path.join(OUT, XSEC, stem, 'high_eps', kind, f'{a}_{P}.png'),
                                 f'{ALABEL[a]} · {PLABEL[P]}: trained at {vlabel} only (ε ≤ 1), tested at ε = 1, 2, 4, 6 '
                                 f'({kind.replace("_", "-")})',
                                 f'Model trained on {trained_on}, at its frozen thresholds, on the held-out runs of the '
                                 f'higher-ε study (β = 0.05, r′ = 4; ε = 1 is its training ε range, 2 to 6 are outside it). '
                                 f'Dash-dot red = the model trained on all 14 settings at ε ≤ 1. Diffstats and FIAD on the same '
                                 f'runs. Mean over the three datasets. {kdesc}.', HE_PARS, {'attacker_ratio': 0.05, 'splits': 4},
                                 'xsec_higheps', mark=('epsilon', 1.0) if par == 'epsilon' else None)
                    n += 1
                    frames.append(sweep(d, kind, a, P, 'epsilon', {'attacker_ratio': 0.05, 'splits': 4}, 'xsec_higheps')
                                  .assign(attack=a, protocol=P, sweep='epsilon'))
            if frames:
                x = pd.concat(frames)
                x[x.variant.isin(variants + [X_REF[0], 'Diffstats', 'FIAD', 'No removal', 'Perfect removal'])] \
                    .to_csv(os.path.join(OUT, 'tables', f'cross_sec_{stem}_high_eps_{kind}.csv'), index=False)
    return n


def xsec_table(d, kind, stem, col, label, high_eps=False):
    """One cross-section study: `col` at each test value of the held-out parameter, per attack · protocol · version
    (high_eps: along epsilon 1, 2, 4, 6 on the higher-epsilon study's held-out runs, with the baselines)."""
    _, par, value, vlabel, _, series = next(x for x in XSECS if x[0] == stem)
    names = {v: lab for v, lab, *_ in series + [X_REF]}
    variants = [v for v, *_ in series]
    setting = 'xsec_higheps' if high_eps else 'main'
    if high_eps:
        par, value = 'epsilon', None
    vals, rows = sorted(d[d.setting == setting][par].round(6).unique()), []
    for a in PROTOCOLS:
        for P in PROTOCOLS[a]:
            if not xsec_has(d, variants, a, P, setting):
                continue
            s = sweep(d, kind, a, P, par, {'attacker_ratio': 0.05, 'splits': 4} if high_eps else None, setting)
            for v in variants + [X_REF[0]] + (['Diffstats', 'FIAD'] if high_eps else []) + (['No removal'] if col in LIM else []):
                y = s[s.variant == v]
                rows.append([f'{ALABEL[a]} · {PLABEL[P]} · {names.get(v, v)}'] +
                            [fmt(col, float(y[np.isclose(y[par], t)][col].mean())) if np.isclose(y[par], t).any() else '–'
                             for t in vals])
    sym = 'ε' if par == 'epsilon' else 'β'
    head = [f'{sym} = {t:g}' + (' (trained)' if value is not None and np.isclose(t, value) else '') for t in vals]
    where = ' at ε = 1, 2, 4, 6 (higher-ε held-out runs, β = 0.05, r′ = 4)' if high_eps else ''
    return (f'**{label} by test {sym}{where}, trained at {vlabel} only, {kind.replace("_", "-")} models**\n\n'
            + md_table(['Attack · protocol · version'] + head, rows))


def cross_section_section(d):
    blocks, pending = [], []
    for stem, par, value, vlabel, trained_on, series in XSECS:
        variants = [v for v, *_ in series]
        pairs = [(a, P) for a in PROTOCOLS for P in PROTOCOLS[a] if xsec_has(d, variants, a, P)]
        missing = [f'{ALABEL[a]} · {PLABEL[P]}' for a in PROTOCOLS for P in PROTOCOLS[a] if (a, P) not in pairs]
        if not pairs:
            pending.append(f'- **Trained at {vlabel} only** (`{XSEC}/{stem}/`): no scored runs yet '
                           f'(`scripts/run_cross_section_study.sh`).')
            continue
        links = []
        for kind in ('in_dist', 'cross'):
            links.append(f'- **{"In-distribution models" if kind == "in_dist" else "Cross-dataset models"}**: '
                         + ' · '.join(f'[{ALABEL[a]} · {PLABEL[P]}]({XSEC}/{stem}/{kind}/{a}_{P}.png)' for a, P in pairs))
        tables = [xsec_table(d, kind, stem, col, label) for col, label in (('f1', 'F1'), ('igr', 'IGR'))
                  for kind in ('in_dist', 'cross')]
        he_pairs = [(a, P) for a in PROTOCOLS for P in PROTOCOLS[a] if xsec_has(d, variants, a, P, 'xsec_higheps')]
        if he_pairs:
            for kind in ('in_dist', 'cross'):
                links.append(f'- **At ε = 1, 2, 4, 6, {"in-distribution" if kind == "in_dist" else "cross-dataset"} models** '
                             f'(`{XSEC}/{stem}/high_eps/{kind}/`): '
                             + ' · '.join(f'[{ALABEL[a]} · {PLABEL[P]}]({XSEC}/{stem}/high_eps/{kind}/{a}_{P}.png)' for a, P in he_pairs))
            tables += [xsec_table(d, kind, stem, col, label, high_eps=True) for col, label in (('f1', 'F1'), ('igr', 'IGR'))
                       for kind in ('in_dist', 'cross')]
        blocks.append(f'''### Trained at {vlabel} only: `{XSEC}/{stem}/`

Trained on {trained_on}.''' + (f' Not yet available for: {", ".join(missing)}.' if missing else '') + f'''

{chr(10).join(links)}

CSV: `tables/cross_sec_{stem}_<kind>.csv`.

{chr(10).join(tables)}''')
    return f"""
## Cross-section studies: `{XSEC}/`

A model is trained at ONE value of a parameter and tested along the three sweeps, so that every other value of that
parameter is unseen in training and in the choice of the cutoff. Four unscaled features, same training procedure and
budget as the other models (for the ε = 1 model the budget is lowered to what its 9 settings can supply with equal
rows per setting, because the β = 0.01 training run holds fewer fake users; the exact number is in the model's
`split_manifest.json` in the threshold-study run directory on the server).

- **Trained at ε = 1 only** (model `fixed_eps_4f_unscaled`): every β and r′ of the design at ε = 1; tested at
  ε = 0.1 to 1. Fixed threshold = probability 0.5; MSE threshold from validation runs of its own 9 settings.
- **Trained at β = 0.05 only**: the fixed-β model of the versions above, shown here as the cross-section over β;
  tested at β = 0.01 to 0.20. Fixed threshold = best validation F1; MSE threshold from validation runs at β = 0.05.

Figures have the rows and columns of the sweep figures. The dotted vertical line marks the training value; the
dash-dot red line is the pooled-β model with its MSE threshold (trained on all 14 settings) on the same settings.
The ε = 1 model of OUE, OLH-User, OLH-Server (MGA-A) and HST-Server was scored on its own simulation of the held-out
runs (`results/fixed_eps_mse_threshold_study/`: same design and seeds, other LDP noise than the pooled model's runs).

**At ε = 1, 2, 4, 6** (`<study>/high_eps/`, source `results/cross_section_high_eps/`,
`scripts/run_cross_section_high_eps.sh`): the same models, at the same frozen thresholds, scored on the held-out runs
of the higher-ε study (β = 0.05, r′ = 4; Diffstats and FIAD flagged on those runs). Both models were trained at
ε ≤ 1, so ε = 2, 4, 6 are outside their training range; the ε = 1 point is the main design's held-out run (same seed).
This differs from the "Higher ε" section below, where the models are trained on the ε = 1, 2, 4, 6 design itself.

{chr(10).join(pending)}

{chr(10).join(blocks)}"""


def extension_figures(d, kinds):
    """high_beta/<kind>/<attack>_<protocol>_b<beta>.png, high_beta/<kind>/by_beta/, high_eps/<kind>/{versions,baseline}/."""
    n = 0
    pooled = [(v, lab, c, mk, ls, filled) for v, _, lab, c, mk, ls, filled in VERSIONS if v.startswith('Pooled beta')]
    versions = [(v, lab, c, mk, ls, filled) for v, _, lab, c, mk, ls, filled in VERSIONS]
    bases = [(v, lab, c, mk, ls, filled) for v, lab, c, mk, ls, filled in BASES]
    ours = next(x for x in VERSIONS if x[0] == OURS)
    ours_b = [(ours[0], ours[2], style.TAB[0], 'o', '-', True)]
    for kind, kdesc in kinds.items():
        for sub in [x for x in ('high_beta', 'high_beta/by_beta') if d.setting.str.startswith('b').any()] + \
                [x for x in ('high_eps/versions', 'high_eps/baseline') if (d.setting == 'higheps').any()]:
            os.makedirs(os.path.join(OUT, sub.split('/')[0], kind, *sub.split('/')[1:]), exist_ok=True)
        for a in PROTOCOLS:
            for P in PROTOCOLS[a]:
                here = (d.attack == a) & (d.protocol == P)
                for b in HIGH_BETAS:
                    setting = f'b{b:.2f}'
                    if not (here & (d.setting == setting)).any():
                        continue
                    lines_figure(d, kind, a, P, pooled + bases, os.path.join(OUT, 'high_beta', kind, f'{a}_{P}_b{b:.2f}.png'),
                                 f'{ALABEL[a]} · {PLABEL[P]}: pooled-β model tested at β = {b:g}, along ε and r′ '
                                 f'({kind.replace("_", "-")})',
                                 f'Every held-out run at β = {b:g}; ε sweep at r′ = 4, r′ sweep at ε = 1; mean over the three '
                                 f'datasets. The model of the main study, trained on β 0.01 to 0.20 at ε ≤ 1, with its frozen '
                                 f'thresholds: dashed / open = probability 0.5, solid / filled = MSE threshold. {kdesc}.',
                                 HB_PARS, {'epsilon': 1.0, 'attacker_ratio': b, 'splits': 4}, setting)
                    n += 1
                if (here & d.setting.str.startswith('b')).any():
                    by_beta_figure(d, kind, a, P, ours[0], ours[2], os.path.join(OUT, 'high_beta', kind, 'by_beta', f'{a}_{P}.png'))
                    n += 1
                if (here & (d.setting == 'higheps')).any():
                    he_sub = ('Models trained on ε = 1, 2, 4, 6 at β = 0.05, r′ = 4, and on β 0.01 to 0.20 and r′ 2 to 8 at ε = 1 '
                              '(fixed β: the β = 0.05 settings only). Held-out runs at β = 0.05, r′ = 4; mean over the three '
                              'datasets. ' + kdesc + '.')
                    lines_figure(d, kind, a, P, versions, os.path.join(OUT, 'high_eps', kind, 'versions', f'{a}_{P}.png'),
                                 f'{ALABEL[a]} · {PLABEL[P]}: the four versions at ε = 1, 2, 4, 6 ({kind.replace("_", "-")})',
                                 he_sub + ' Dashed / open = fixed threshold, solid / filled = MSE threshold.',
                                 HE_PARS, {'attacker_ratio': 0.05, 'splits': 4}, 'higheps')
                    lines_figure(d, kind, a, P, ours_b + bases, os.path.join(OUT, 'high_eps', kind, 'baseline', f'{a}_{P}.png'),
                                 f'{ALABEL[a]} · {PLABEL[P]}: pooled β, MSE threshold vs FIAD, Diffstats at '
                                 f'ε = 1, 2, 4, 6 ({kind.replace("_", "-")})', he_sub,
                                 HE_PARS, {'attacker_ratio': 0.05, 'splits': 4}, 'higheps')
                    n += 2
        frames = []
        for a in PROTOCOLS:
            for P in PROTOCOLS[a]:
                for b in [0.05] + HIGH_BETAS:
                    for par, _, _ in HB_PARS:
                        x = sweep(d, kind, a, P, par, {'epsilon': 1.0, 'attacker_ratio': b, 'splits': 4}, beta_settings(b))
                        frames.append(x.assign(attack=a, protocol=P, setting=f'beta {b:g}', sweep=par))
                for par, _, _ in PARS:               # higher-epsilon models: epsilon sweep, and beta and r' at epsilon 1
                    x = sweep(d, kind, a, P, par, None, 'higheps')
                    frames.append(x.assign(attack=a, protocol=P, setting='higheps', sweep=par))
        pd.concat(frames).to_csv(os.path.join(OUT, 'tables', f'high_beta_eps_sweeps_{kind}.csv'), index=False)
    return n


def hb_mean_table(d, kind, col, label, eps_range):
    """Pooled model and baselines: per attack · protocol · version, the mean of `col` over the epsilon points in
    eps_range (r' 4) at each test beta."""
    lo, hi = eps_range
    names = {v: lab for v, _, lab, *_ in VERSIONS}
    rows = []
    for a in PROTOCOLS:
        for P in PROTOCOLS[a]:
            if not ((d.attack == a) & (d.protocol == P) & d.setting.str.startswith('b')).any():
                continue
            per = {}
            for b in [0.05] + HIGH_BETAS:
                x = sweep(d, kind, a, P, 'epsilon', {'attacker_ratio': b, 'splits': 4}, beta_settings(b))
                per[b] = x[(x.epsilon >= lo - 1e-9) & (x.epsilon <= hi + 1e-9)]
            for v in ['Pooled beta + fixed threshold', 'Pooled beta + MSE threshold', 'Diffstats', 'FIAD'] + \
                    (['No removal'] if col in LIM else ['Perfect removal'] if col == 'flagged_pct' else []):
                vals = [fmt(col, float(x[x.variant == v][col].mean())) if (x.variant == v).any() else '–'
                        for x in per.values()]
                rows.append([f'{ALABEL[a]} · {PLABEL[P]} · {names.get(v, v)}'] + vals)
    return (f'**{label}, mean over ε {lo:g} to {hi:g} (r′ = 4), {kind.replace("_", "-")} models**\n\n'
            + md_table(['Attack · protocol · version'] + [f'β = {b:g}' for b in [0.05] + HIGH_BETAS], rows))


def he_table(d, kind, col, label):
    """The four versions trained on the higher-epsilon design and the baselines at beta 0.05: `col` per epsilon point."""
    names = {v: lab for v, _, lab, *_ in VERSIONS}
    eps = sorted(d[d.setting == 'higheps'].epsilon.unique())
    rows = []
    for a in PROTOCOLS:
        for P in PROTOCOLS[a]:
            x = sweep(d, kind, a, P, 'epsilon', {'attacker_ratio': 0.05, 'splits': 4}, 'higheps')
            if not len(x):
                continue
            for v in [v for v, *_ in VERSIONS] + ['Diffstats', 'FIAD'] + \
                    (['No removal'] if col in LIM else ['Perfect removal'] if col == 'flagged_pct' else []):
                y = x[x.variant == v]
                vals = [fmt(col, float(y[np.isclose(y.epsilon, e)][col].mean())) if np.isclose(y.epsilon, e).any() else '–'
                        for e in eps]
                rows.append([f'{ALABEL[a]} · {PLABEL[P]} · {names.get(v, v)}'] + vals)
    return (f'**{label} at β = 0.05, r′ = 4, {kind.replace("_", "-")} models**\n\n'
            + md_table(['Attack · protocol · version'] + [f'ε = {e:g}' for e in eps], rows))


def extension_section(d):
    has_hb, has_he = d.setting.str.startswith('b').any(), (d.setting == 'higheps').any()
    if not (has_hb or has_he):
        return ''
    links = []
    for kind in ('in_dist', 'cross'):
        links.append(f'- **{"In-distribution models" if kind == "in_dist" else "Cross-dataset models"}**')
        for a in PROTOCOLS:
            for P in PROTOCOLS[a]:
                here = (d.attack == a) & (d.protocol == P)
                parts = ([f'[by β](high_beta/{kind}/by_beta/{a}_{P}.png)'] if (here & d.setting.str.startswith('b')).any() else []) + \
                        [f'[β {b:g}](high_beta/{kind}/{a}_{P}_b{b:.2f}.png)' for b in HIGH_BETAS
                         if (here & (d.setting == f'b{b:.2f}')).any()] + \
                        ([f'[high ε, four versions](high_eps/{kind}/versions/{a}_{P}.png)',
                          f'[high ε, baselines](high_eps/{kind}/baseline/{a}_{P}.png)']
                         if (here & (d.setting == 'higheps')).any() else [])
                if parts:
                    links.append(f'  - {ALABEL[a]} · {PLABEL[P]}: ' + ' · '.join(parts))
    hb_tables, he_tables = [], []
    for col, label in (('f1', 'F1'), ('flagged_pct', '% of all users flagged'), ('gain', 'gain G of the target items'),
                       ('igr', 'IGR')):
        if has_hb:
            hb_tables += [hb_mean_table(d, 'in_dist', col, label, (0.1, 1.0)), hb_mean_table(d, 'in_dist', col, label, (1.5, 3.0))]
        if has_he:
            he_tables += [he_table(d, 'in_dist', col, label), he_table(d, 'cross', col, label)]
    return f"""
## Higher β and higher ε

Settings outside the main sweeps (β up to 0.20 at every ε, ε up to 6), with the four unscaled features and the same
thresholds, on every protocol including OLH-User. Diffstats and FIAD were flagged on the same held-out runs. Figures
have the same rows as the main sweeps (F1, precision, recall, % of all users flagged, gain G, IGR).

### Higher β: the pooled model at a larger attacker share

Source: `results/high_beta_sweep/` (`scripts/run_high_beta_study.sh`). No model trained: the pooled-β model of the
main study (and of the OLH-User run), trained on β 0.01 to 0.20 at ε ≤ 1, with its frozen thresholds (probability 0.5
and the MSE threshold calibrated on every training β), scored on new held-out runs at β = 0.10, 0.15, 0.20: ε = 0.1 … 3.0 at r′ = 4 and r′ = 2, 4, 6,
8 at ε = 1. The same model at β = 0.05 is the main study (ε ≤ 1) plus held-out runs at ε = 1.5 … 3.0. ε > 1 is outside
the model's training range at every β.

- `high_beta/<kind>/<attack>_<protocol>_b<β>.png`: the pooled model at both thresholds, Diffstats and FIAD along ε
  and r′ at one β.
- `high_beta/<kind>/by_beta/<attack>_<protocol>.png`: pooled β with the MSE threshold, one line per test β.

### Higher ε: the four versions trained and tested at ε = 1, 2, 4, 6

Source: `results/eps_1_2_4_6_threshold_study/` (models) and `results/eps_1_2_4_6_mse_threshold_study/` (thresholds
and scoring), `scripts/run_high_eps_study.sh`. The main models were trained at ε ≤ 1, so both models are trained again
on a design with the ε sweep 1, 2, 4, 6 (β = 0.05, r′ = 4); the β sweep (0.01 to 0.20) and the r′ sweep (2 to 8) stay at
ε = 1 as in the main design, 12 settings in all. Fixed β trains on the 7 settings at β = 0.05, pooled β on all 12. The
thresholds are chosen as in the main study: fixed threshold = best validation F1 (fixed β) or probability 0.5 (pooled
β); MSE threshold on validation runs of the model's own training settings. No three-feature model and no IGR
threshold. FIAD was flagged on the ε-sweep held-out runs only, Diffstats on every held-out run.

- `high_eps/<kind>/versions/<attack>_<protocol>.png`: the four versions along ε = 1, 2, 4, 6.
- `high_eps/<kind>/baseline/<attack>_<protocol>.png`: pooled β with the MSE threshold against FIAD and Diffstats.

{chr(10).join(links)}

CSV: `tables/high_beta_eps_sweeps_<kind>.csv` (every sweep point).

### Tables: higher β (pooled model)

{chr(10).join(hb_tables)}

### Tables: higher ε (trained and tested at ε = 1, 2, 4, 6)

{chr(10).join(he_tables)}"""


def write_readme(d, ov_in, ov_cross):
    vlist = '\n'.join(f'- **{lab}** (`{stem}`)' for _, stem, lab, *_ in VERSIONS)
    fig_lines = []
    for kind in ('in_dist', 'cross'):
        fig_lines.append(f'- **{"In-distribution models" if kind == "in_dist" else "Cross-dataset models"}** (`{kind}/`)')
        for a in PROTOCOLS:
            for P in PROTOCOLS[a]:
                fig_lines.append(f'  - {ALABEL[a]} · {PLABEL[P]}: [versions]({kind}/versions/{a}_{P}.png) · [baseline]({kind}/baseline/{a}_{P}.png)')
    tr_lines = []
    for _, stem, lab, *_ in VERSIONS:
        for a in PROTOCOLS:
            tr_lines.append(f'  - {lab}, {ALABEL[a]}: [bars](transfer/bars_{stem}_{a}.png) · [paired dots](transfer/paired_{stem}_{a}.png)')
    olh = ('OLH_User' in PROTOCOLS['mga-a']) or ('OLH_User' in PROTOCOLS['apa'])
    ref = d[(d.variant == 'No removal') & (d.setting == 'main')]
    n_main = int(((ref.protocol != 'OLH_User') & ~ref.resim).sum())
    rs = ref[ref.resim]
    rs_pairs = [(a, P) for a in PROTOCOLS for P in PROTOCOLS[a] if ((rs.attack == a) & (rs.protocol == P)).any()]
    main_pairs = ', '.join(f'{PLABEL[P]} ({" and ".join(ALABEL[a] for a in PROTOCOLS if P in PROTOCOLS[a] and (a, P) not in rs_pairs)})'
                           for P in ALL_PROTOCOLS['mga-a'] if P != 'OLH_User'
                           and any(P in PROTOCOLS[a] and (a, P) not in rs_pairs for a in PROTOCOLS))
    resim_text = (f'''
**Re-simulated pairs.** {", ".join(f"{PLABEL[P]} under {ALABEL[a]}" for a, P in rs_pairs)} come from a later run
pair, `results/hst_user_olh_server_apa_threshold_study/` and `results/hst_user_olh_server_apa_mse_threshold_study/`
(`scripts/run_cross_section_study.sh resim`; {len(rs)} held-out runs). Every training, validation and held-out run of
the same design and seeds was simulated again with the restructured simulator (`attacker_detector/frequency_oracles/`;
attack `apa` = the count-matching attack, S-APA on OLH-Server), and the fixed-β and pooled-β models were trained
again on those runs with the same settings. Diffstats and FIAD were flagged on its own held-out runs. In every table
and figure of the main sweeps these pairs show the new run; the earlier rows of
`results/mse_threshold_scaling_study/` for them are not used. The higher-β section below still scores the earlier
pooled model of these pairs.
''' if rs_pairs else '')
    n_olh = int((ref.protocol == 'OLH_User').sum())
    protos = ', '.join(PLABEL[P] for P in ALL_PROTOCOLS['mga-a'] if any(P in PROTOCOLS[a] for a in PROTOCOLS))
    olh_text = (f'''
**OLH-User** comes from its own run pair, `results/olh_user_threshold_study/` (models trained for it: fixed β and
pooled β, four unscaled features, same training settings) and `results/olh_user_mse_threshold_study/` (thresholds
and scoring; {n_olh} held-out runs, 42 per attack), on the same grid, datasets and settings as OLH-Server
(`scripts/run_olh_user_study.sh`). Its rows appear in every table and figure list below.''' + ''' An OLH-User fake user picks its own hash function: of 1,000,000
candidate seeds it keeps the (seed, bucket) with the most of its targets and a support count closest to its aim
(d/g under MGA-A, the genuine count histogram under APA). The outcome of that search is drawn from its exact
distribution under the uniform-hash model instead of hashing 10^9 items per fake user
(`attacks.best_hash_outcomes`; checked against the literal xxhash search in
`tests/threshold_scaling/test_olh_user.py`). Diffstats and FIAD were flagged on its own held-out runs (for the
other protocols FIAD comes from the threshold and scaling study's runs at the same settings and seeds). FIAD mines
its itemsets in chunks of 20,000 users, now cut in a shuffled order: in row order the fake users, stored after the
genuine ones, filled the last chunk, and at r' = 8 FIAD then flagged every user supporting 4 of the 10 targets
(26-84 % of all users). The r' = 8 FIAD rows were measured again with the shuffled chunks.
''' if olh else '')
    text = f'''# MSE threshold and scaling study: figures and tables

Protocols {protos}; attacks MGA-A and APA (HST-Server under MGA-A only); datasets zipf, emoji, fire; 500,000 users
per run; 42 held-out runs per attack and protocol (14 per dataset). Built with
`python scripts/plots/make_mse_study_figures.py results/mse_threshold_scaling_study`.

Source: `results/mse_threshold_scaling_study/` for {main_pairs} ({n_main} held-out runs).
No model was trained for it: the checkpoints are those of the threshold and scaling study, four unscaled features (block_projection,
block_overlap, one_deviation, excess_share), one z-score fitted on the training rows.
{resim_text}{olh_text}

## Versions

{vlist}

Fixed β: trained on the 9 settings at β = 0.05. Pooled β: trained on all 14 settings (β 0.01, 0.05, 0.06, 0.08, 0.10,
0.20). Fixed threshold: best validation F1 (fixed β) or probability 0.5 (pooled β). MSE threshold: the cutoff that
leaves the lowest mean squared error of the 10 target items on validation runs of the model's own training settings,
every run counting once. Fixed β: the 9 settings at β = 0.05. Pooled β: all 14 settings, so every training β is in
the validation set (one run per setting and training dataset: 9 at β = 0.05, one each at β 0.01, 0.06, 0.08, 0.10,
0.20). No test run, label, β or target set is used for any cutoff.

Baselines: **Diffstats** and **FIAD** on the same held-out settings. **No removal**
keeps every report; **perfect removal** drops exactly the fake users.

## Metrics

Every value is the mean of the per-run values. Fake users are the positive class; a run in which nobody is flagged
counts with precision 0.

- **F1, precision, recall** of the flagged users.
- **% of all users flagged**: flagged users ÷ all 500,000 users of the run, in percent: how much of the user base is
  removed, whatever its label. Perfect removal flags exactly the fake users, i.e. β (5% at β = 0.05).
- **Gain G of the target items**: Σ over the 10 target items of (estimated frequency after removal − true frequency
  among the genuine users), in frequency units (0.1 = 10 percentage points summed over the targets). 0 = no attack effect left; negative = too many genuine supporters removed; the no-removal
  row is the attack itself.
- **IGR** = G / (β × r), r = 10 target items: the gain as a share of the attack's intended shift, comparable across β.

"Overall" = the 14 held-out runs of a test dataset (9 at β = 0.05, one each at β 0.01, 0.06, 0.08, 0.10, 0.20).

## Figures

### Sweeps: `in_dist/` and `cross/`

One figure per attack and protocol, six rows (F1, precision, recall, % of all users flagged, gain G, IGR) by three columns (ε, test β, r′;
the other two at their default ε = 1, β = 0.05, r′ = 4). Gain and IGR rows carry the no-removal band (grey) and
perfect removal (dotted); the flagged row (axis 0 to 100%) carries perfect removal (dotted, = β); values beyond ±3 are drawn at the edge with their value.

- `versions/`: the four versions. Dashed lines with open markers = fixed threshold; solid with filled markers = MSE
  threshold. Blue fixed β, orange pooled β (fixed threshold); green fixed β, red pooled β (MSE threshold).
- `baseline/`: pooled β, MSE threshold (blue) against Diffstats (purple, dotted squares) and FIAD (brown, dashed
  triangles).

`in_dist/` = models trained on other runs of the test dataset. `cross/` = models trained on the other two datasets,
with cutoffs chosen on validation runs of those two, scored on the same held-out runs.

{chr(10).join(fig_lines)}

### Transfer to an unseen dataset: `transfer/`

- `bars_<version>_<attack>.png`: overall F1 (top) and gain G (bottom) per protocol and test dataset; light bar =
  in-distribution model, dark bar = cross-dataset model; Diffstats (purple line), FIAD (brown dashed line), no removal
  (grey dotted line, G only). A percentage marks a change of F1 of 0.03 or more.
- `paired_<version>_<attack>.png`: the same overall values as a paired dot plot, one row per protocol and test
  dataset: open circle = in-distribution model, filled red dot = cross-dataset model, purple tick = Diffstats, brown
  triangle = FIAD, grey tick = no removal (G only). Left F1, right gain G. Values beyond ±3 are drawn at ±3.

{chr(10).join(tr_lines)}

## Tables

Mean of the three test datasets, each the overall of its 14 held-out runs. CSV: `tables/overall_in_dist.csv`,
`tables/overall_cross.csv` (per dataset), `tables/sweep_<parameter>_<kind>.csv` (the sweep points).

### In-distribution models

{level_tables(ov_in, 'in-distribution models')}
### Cross-dataset models

{level_tables(ov_cross, 'cross-dataset models')}
### Along the test β (in-distribution models)

{beta_tables(d, 'in_dist', 'in-distribution models')}
### Transfer: in-distribution → cross-dataset

{transfer_table(ov_in, ov_cross)}
{cross_section_section(d)}
{extension_section(d)}'''
    with open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8') as fh:
        fh.write(text)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], *sys.argv[2:3])
