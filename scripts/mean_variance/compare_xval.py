#!/usr/bin/env python
"""Compare the correction-to-standard set models with the absolute ones on the train / validate on another
source split (configs/mean_variance/breadth_xval.yaml): do they transfer to a dataset they never saw?

  python scripts/mean_variance/compare_xval.py --results-root results/mean_variance_server/xval
  python scripts/mean_variance/compare_xval.py --results-root results/mean_variance_server/xval --no-delta
  python scripts/mean_variance/compare_xval.py --results-root results/mean_variance_server/xval --no-delta \
      --out results/figures/mean_variance_selected/transfer/xval --figures change_asr vs_eps vs_beta

Views of a test round (training source A, validation source B):
  in-distribution   test source = A
  validation source test source = B (seen for early stopping and the choice of gamma)
  unseen            test source = the third source
Per (protocol, test source, view, method, eps): MSE pooled over beta, attack, target and both orderings that give
that view, divided by no defence (the standard method) on the same rounds; eps values averaged with equal weight
(geometric mean). ASR = joint attack success (mean and variance both hit) after defence, arithmetic mean over eps.
Also: the gamma each correction model chose (checkpoints/*/state.json) and the size of its corrections
(per_round: |mean_hat_raw - standard_mean| relative to the standard estimate's RMS error), unless --no-delta.

Input: <root>/<experiment>/attack_success.csv.gz (attack_success.py --results-root <root> --experiments breadth).
Writes tables to <out>/tables and figures (titles only) to <out>; --figures picks them (default: the three change
figures). vs_eps / vs_beta: change unseen vs in-distribution against eps / beta (beta: eps averaged first) for the
absolute and relative-correction set models and k-means, as in transfer_figures.py; taxi and income + retirement
in separate figures (own y-scale).
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter  # noqa: E402

from selected_figures import CHANCE_LABEL, eps_x, header  # noqa: E402
from summary_figures import INK, INK2, ROOT, SURF, Out, asr_rates  # noqa: E402
from transfer_figures import BAR_GREEN, COLORS, METRICS as BAR_METRICS, fig_bars, fig_sweep  # noqa: E402

# method: (label, colour); colours shared with the transfer figures (transfer_figures.COLORS)
SETS = {m: (lab, COLORS[m]) for m, lab in {
    'kmeans': 'k-means (Li et al.)',
    'deepsets_correction_relative': 'Deep Sets, correction',
    'settransformer_correction_relative': 'Set Transformer, correction',
    'settransformer_recovery_context': 'Set Transformer, absolute',
    'deepsets_recovery_context': 'Deep Sets, absolute',
    'deepsets_correction_context': 'Deep Sets, correction\n(full context)',
    'settransformer_correction_context': 'Set Transformer, correction\n(full context)',
}.items()}
CORRECTION = [m for m in SETS if '_correction' in m]
ABSOLUTE = {'deepsets': 'deepsets_recovery_context', 'settransformer': 'settransformer_recovery_context'}
GENUINE, NONE = 'oracle_removal', 'standard'
VIEWS = ['in-distribution', 'validation source', 'unseen']
METRICS = [('mean', 'MSE of the mean'), ('var', 'MSE of the variance'), ('asr', 'ASR (mean and variance both hit)')]
FIGURES = ['change_mean', 'change_var', 'change_asr', 'vs_eps', 'vs_beta', 'bars',
           'transfer_mean', 'transfer_var', 'transfer_asr']    # transfer_*: correction models, transfer layout
GRID_ALL = [['deepsets_recovery_context', 'deepsets_correction_relative', 'kmeans'],      # full-context corrections:
            ['settransformer_recovery_context', 'settransformer_correction_relative', None]]  # tables only
GRID_TRANSFER = [['deepsets_correction_relative', 'settransformer_correction_relative', 'kmeans']]  # as transfer_change_*
BARS = ['settransformer_correction_relative']      # bar figure per model (--figures bars)
SWEEP = ['deepsets_recovery_context', 'deepsets_correction_relative', 'kmeans',          # legend column 1
         'settransformer_recovery_context', 'settransformer_correction_relative']           # column 2 (+ No change)
SWEEP_GROUPS = [(['taxi'], '_taxi'), (['income', 'retirement'], '_income_retirement')]   # own y-scale each


def sweep_style(m):
    """Line style for the sweeps: colour from SETS; marker = model (diamond k-means, hexagon Deep Sets, star Set
    Transformer); dashed = absolute target, solid = correction and k-means."""
    lab, c = SETS[m]
    mk = 'D' if m == 'kmeans' else 'h' if m.startswith('deepsets') else '*'
    out = {'label': lab.replace('\n', ' '), 'color': c, 'marker': mk,
           'linestyle': '--' if '_recovery' in m else '-', 'linewidth': 1.8}
    return {**out, 'markersize': 8} if mk == '*' else out


def gmean(s):
    s = s.astype(float)
    return float(np.exp(np.log(s).mean())) if len(s) and (s > 0).all() else np.nan


def load(root, exp, beta_max):
    p = os.path.join(root, exp, 'attack_success.csv.gz')
    if not os.path.exists(p):
        sys.exit(f'{p} missing: run attack_success.py --results-root {root} --experiments {exp}')
    g = pd.read_csv(p)
    g = g[g.partition.astype(str).str.startswith('val-') & (g.attack != 'none') & (g.beta <= beta_max + 1e-9)]
    val = g.partition.str[len('val-'):]
    g['view'] = np.where(g.source == g.train_sources, 'in-distribution',
                         np.where(g.source == val, 'validation source', 'unseen'))
    return g


def rates(g, extra=()):
    keys = ['protocol', 'source', 'view', 'epsilon', *extra]
    r = asr_rates(g, keys + ['method'])
    s = r[r.method == NONE][keys + ['mse_mean', 'mse_var']].rename(columns={'mse_mean': 'none_mean',
                                                                           'mse_var': 'none_var'})
    r = r.merge(s, on=keys, how='left')
    r['rel_mean'], r['rel_var'], r['asr'] = r.mse_mean / r.none_mean, r.mse_var / r.none_var, r.asr_after_joint
    return r


def average(r, keys):
    return r.groupby(keys).agg(rel_mean=('rel_mean', gmean), rel_var=('rel_var', gmean), asr=('asr', 'mean'),
                               n_eps=('epsilon', 'nunique')).reset_index()


def chosen_gamma(exp_dir):
    rows = []
    for p in glob.glob(os.path.join(exp_dir, 'checkpoints', '*', 'state.json')):
        st = json.load(open(p))
        if st.get('target') != 'correction':
            continue
        tag, prot_eps, train, method, seed = os.path.basename(os.path.dirname(p)).split('__')
        rows.append({'method': method, 'protocol': prot_eps.split('_eps')[0],
                     'epsilon': float(prot_eps.split('_eps')[1]), 'train': train, 'val': tag[len('val-'):],
                     'gamma': st['gamma'], 'best_val': st['best_val_utility'],
                     **{f"val_g{s['gamma']:g}": s['best_val'] for s in st.get('gamma_scores', [])}})
    return pd.DataFrame(rows)


def corrections(exp_dir, beta_max):
    """Median |correction| / RMS error of the standard estimate, per method x protocol x view (attacked rounds)."""
    parts = []
    cols = ['partition', 'train_sources', 'source', 'protocol', 'method', 'attack', 'beta', 'mean_hat_raw',
            'var_hat_raw', 'standard_mean', 'standard_variance', 'genuine_mean', 'genuine_variance']
    for p in glob.glob(os.path.join(exp_dir, 'per_round', '*.csv')):
        if not any(f'__{m}__' in os.path.basename(p) for m in CORRECTION):
            continue
        d = pd.read_csv(p, usecols=lambda c: c in cols)
        d = d[(d.attack.fillna('none') != 'none') & (d.beta <= beta_max + 1e-9)]
        val = d.partition.str[len('val-'):]
        d['view'] = np.where(d.source == d.train_sources, 'in-distribution',
                             np.where(d.source == val, 'validation source', 'unseen'))
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    out = []
    for (m, p, v), x in d.groupby(['method', 'protocol', 'view']):
        rm = np.sqrt(np.mean((x.standard_mean - x.genuine_mean) ** 2))
        rv = np.sqrt(np.mean((x.standard_variance - x.genuine_variance) ** 2))
        out.append({'method': m, 'protocol': p, 'view': v, 'rounds': len(x),
                    'median_abs_corr_mean_rel': float(np.median(np.abs(x.mean_hat_raw - x.standard_mean)) / rm),
                    'median_abs_corr_var_rel': float(np.median(np.abs(x.var_hat_raw - x.standard_variance)) / rv),
                    'share_corrected_mean': float(np.mean(np.abs(x.mean_hat_raw - x.standard_mean) > 0.05 * rm))})
    return pd.DataFrame(out)


def change(t, keys):
    """Unseen vs in-distribution: MSE factor (unseen / in-distribution) and ASR difference, per keys (no view)."""
    w, u = (t[t.view == v].set_index(keys) for v in ('in-distribution', 'unseen'))
    return pd.DataFrame({'f_mean': u.rel_mean / w.rel_mean, 'f_var': u.rel_var / w.rel_var,
                         'd_asr': u.asr - w.asr}).reset_index().dropna(subset=['f_mean'])


# ---------------------------------------------------------------- verdicts

def verdicts(t):
    """Unseen-source MSE / no defence, geometric mean over the three test sources, per protocol."""
    u = t[t.view == 'unseen'].groupby(['protocol', 'method']).agg(rel_mean=('rel_mean', gmean),
                                                                  rel_var=('rel_var', gmean),
                                                                  asr=('asr', 'mean')).reset_index()
    w = t[t.view == 'in-distribution'].groupby(['protocol', 'method']).agg(in_mean=('rel_mean', gmean),
                                                                           in_var=('rel_var', gmean)).reset_index()
    u = u.merge(w, on=['protocol', 'method'], how='left')
    lines = []
    for p in sorted(u.protocol.unique()):
        d = u[u.protocol == p].set_index('method')
        km = d.loc['kmeans'] if 'kmeans' in d.index else None
        for m in CORRECTION:
            if m not in d.index:
                continue
            x, ab = d.loc[m], d.loc[ABSOLUTE[m.split('_')[0]]] if ABSOLUTE[m.split('_')[0]] in d.index else None
            parts = [f'unseen mean {x.rel_mean:.2f}x / var {x.rel_var:.2f}x no defence '
                     f'(in-distribution {x.in_mean:.2f}x / {x.in_var:.2f}x)']
            if km is not None:
                parts.append(f'k-means {km.rel_mean:.2f}x / {km.rel_var:.2f}x')
            if ab is not None:
                parts.append(f'absolute {ab.rel_mean:.2f}x / {ab.rel_var:.2f}x')
            ok = x.rel_mean <= 1.0 and x.rel_var <= 1.0
            beats = km is not None and x.rel_mean < km.rel_mean and x.rel_var < km.rel_var
            tag = 'better than no defence and k-means' if ok and beats else \
                'no harm vs no defence' if ok else 'above no defence on mean or variance'
            lines.append(f'{p} {m}: {tag}; ' + '; '.join(parts))
    return u, lines


# ---------------------------------------------------------------- figure

def fig_change(t, k, out, eps, grid=GRID_ALL, name='correction_change', title=None):
    """Dumbbell per protocol x test dataset: open = in-distribution, filled = unseen dataset. grid = panels (rows of
    methods, None = empty); GRID_TRANSFER gives one row in the layout of transfer_figures.fig_change."""
    col = 'asr' if k == 'asr' else f'rel_{k}'
    d = t.set_index(['protocol', 'source', 'view', 'method'])[col]
    rows = [(p, s) for p in ('PM', 'SR') for s in ('taxi', 'income', 'retirement')
            if (p, s, 'unseen', NONE) in d.index]
    ys = [i + (0.7 if p == 'SR' else 0) for i, (p, _) in enumerate(rows)]
    one = len(grid) == 1
    fig, axes = plt.subplots(len(grid), len(grid[0]), figsize=(11.1, 4.6) if one else (11.5, 8.6), sharey=True,
                             sharex=True, squeeze=False, gridspec_kw={'wspace': 0.1, 'hspace': 0.42})
    fig.subplots_adjust(top=0.78 if one else 0.86)
    for i, line in enumerate(grid):
        for j, m in enumerate(line):
            ax = axes[i, j]
            if m is None or not any((p, s, 'unseen', m) in d.index for p, s in rows):
                ax.axis('off')
                continue
            lab, c = SETS[m]
            for (p, s), y in zip(rows, ys):
                a, b = d.get((p, s, 'in-distribution', m), np.nan), d.get((p, s, 'unseen', m), np.nan)
                ax.plot([a, b], [y, y], color='#c9c8c1', lw=2, zorder=1, solid_capstyle='round')
                ax.plot(d.get((p, s, 'unseen', GENUINE), np.nan), y, marker='|', ms=13, mew=1.6, color=INK, ls='',
                        zorder=2)
                if k == 'asr':
                    ax.plot(d.get((p, s, 'unseen', NONE), np.nan), y, marker='|', ms=13, mew=5, color=INK2,
                            alpha=0.35, ls='', zorder=2)
                ax.plot(a, y, marker='o', ms=9, mfc=SURF, mec=c, mew=2, ls='', zorder=3)
                ax.plot(b, y, marker='o', ms=6.5, color=c, ls='', zorder=4)
            ax.set_title(lab, loc='left', fontsize=9.5)
            if k == 'asr':
                ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
                ax.set_xlim(0, np.nanmax(d.values) * 1.1)
            else:
                ax.set_xscale('log')
                ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.axvline(1, color=INK2, lw=6, alpha=0.3, zorder=1.5)
            ax.grid(axis='y', visible=False)
            ax.tick_params(axis='x', labelbottom=True)
            ax.set_xlabel('÷ no defence (log, below 1 = better)' if k != 'asr' else 'after defence')
    axes[0, 0].set_yticks(ys, [f'{p} · {s}' for p, s in rows])
    axes[0, 0].tick_params(axis='y', length=0)
    axes[0, 0].invert_yaxis()
    handles = [Line2D([], [], marker='o', ms=9, mfc=SURF, mec=INK2, mew=2, ls='',
                      label='in-distribution'),
               Line2D([], [], marker='o', ms=6.5, color=INK2, ls='',
                      label='unseen dataset'),
               Line2D([], [], marker='|', ms=13, mew=1.6, color=INK, ls='', label=CHANCE_LABEL),
               Line2D([], [], color=INK2, lw=6, alpha=0.3, label='No defence')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.87 if one else 0.9), ncol=4,
               fontsize=8.5, columnspacing=1.6)
    title = title or 'correction vs absolute models on an unseen dataset'
    header(fig, f'{dict(METRICS)[k]}: {title}, average over ε = {", ".join(f"{e:g}" for e in eps)}', '',
           y=0.95 if one else 0.955)
    out.fig(fig, f'{name}_{k}')


def sweeps(g, r, out, eps, figures):
    """Change unseen vs in-distribution against eps and against beta (eps averaged first), per protocol."""
    keys = ['protocol', 'source', 'method']
    kw = dict(meths=[m for m in SWEEP if m in set(r.method)], sty=sweep_style, other='unseen')
    if 'vs_eps' in figures:
        ce = change(r, keys + ['epsilon'])
        out.table(ce, 'xval_change_vs_eps')
        for p in sorted(ce.protocol.unique()):
            for src, suffix in SWEEP_GROUPS:
                fig_sweep(ce, p, 'epsilon', out, 'ε (privacy budget)', lambda ax: eps_x(ax, eps),
                          f'{p}: change on the unseen dataset against privacy budget', sources=src,
                          suffix=suffix, **kw)
    if 'vs_beta' in figures:
        tb = average(rates(g, extra=('beta',)), ['protocol', 'source', 'view', 'method', 'beta'])
        cb = change(tb, keys + ['beta'])
        out.table(cb, 'xval_change_vs_beta')
        betas = sorted(cb.beta.unique())
        for p in sorted(cb.protocol.unique()):
            for src, suffix in SWEEP_GROUPS:
                fig_sweep(cb, p, 'beta', out, 'β (share of fake users), average over ε',
                          lambda ax: ax.set_xticks(betas, [f'{b:g}' for b in betas]),
                          f'{p}: change on the unseen dataset against attack size',
                          sources=src, suffix=suffix, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results-root', default='results/mean_variance_server/xval')
    ap.add_argument('--experiment', default='breadth')
    ap.add_argument('--out', default='results/figures/mean_variance_selected/correction')
    ap.add_argument('--beta-max', type=float, default=0.5)
    ap.add_argument('--no-delta', action='store_true', help='skip reading per_round files for correction sizes')
    ap.add_argument('--figures', nargs='+', choices=FIGURES, default=FIGURES[:3],
                    help='figures to write (default: the three change figures)')
    args = ap.parse_args()
    root = args.results_root if os.path.isabs(args.results_root) else os.path.join(ROOT, args.results_root)
    exp_dir = os.path.join(root, args.experiment)
    out = Out(args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out))
    g = load(root, args.experiment, args.beta_max)
    eps = sorted(g.epsilon.unique())
    r = rates(g)
    out.table(r, 'xval_per_eps')
    t = average(r, ['protocol', 'source', 'view', 'method'])
    out.table(t, 'xval_average')
    pd.set_option('display.width', 220)
    show = t.pivot_table(index=['protocol', 'source', 'method'], columns='view', values=['rel_mean', 'rel_var'])
    print('== MSE / no defence, average over eps (geometric), attacked rounds, beta <= '
          f'{args.beta_max:g}; columns: view of the test source')
    print(show.round(3).to_string())
    u, lines = verdicts(t)
    out.table(u, 'xval_unseen_summary')
    gm = chosen_gamma(exp_dir)
    if len(gm):
        out.table(gm, 'xval_chosen_gamma')
        print('\n== gamma chosen on the validation source (units per gamma)')
        print(gm.pivot_table(index=['protocol', 'method'], columns='gamma', values='epsilon', aggfunc='count',
                             fill_value=0).to_string())
    if not args.no_delta:
        cs = corrections(exp_dir, args.beta_max)
        if len(cs):
            out.table(cs, 'xval_correction_size')
            print('\n== median |correction| / RMS error of the standard estimate (attacked rounds)')
            print(cs.pivot_table(index=['protocol', 'method'], columns='view',
                                 values=['median_abs_corr_mean_rel', 'median_abs_corr_var_rel']).round(3).to_string())
    for k, _ in METRICS:
        if f'change_{k}' in args.figures:
            fig_change(t, k, out, eps)
        if f'transfer_{k}' in args.figures:
            fig_change(t, k, out, eps, grid=GRID_TRANSFER, name='transfer_change',
                       title='in-distribution vs unseen dataset')
    if 'bars' in args.figures:      # in-distribution vs unseen, laid out as the transfer bar figures
        tb = t[t.view != 'validation source'].replace({'view': {'in-distribution': 'within', 'unseen': 'multi'}})
        for m in BARS:      # axis limits come from the table, so keep only the methods drawn
            fig_bars(tb[tb.method.isin([m, 'kmeans', GENUINE, NONE])], m, out, eps, labels={m: SETS[m][0]}, x_lab='unseen dataset', km_lab='k-means (Li et al.)',
                     name='correction_bars', metrics=BAR_METRICS[:2], color=BAR_GREEN)
    if {'vs_eps', 'vs_beta'} & set(args.figures):
        sweeps(g, r, out, eps, args.figures)
    print('\n== verdicts (unseen source, geometric mean over test sources)')
    print('\n'.join(lines) if lines else 'no correction methods in the results')
    print(f'\n{len(out.figs)} figures, {len(out.tables)} tables -> {out.d}')


if __name__ == '__main__':
    main()
