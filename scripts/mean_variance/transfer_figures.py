#!/usr/bin/env python
"""Transfer figures: Deep Sets and Set Transformer (the with-group-context models) trained on the test
dataset (in-distribution) vs trained on the other two datasets (cross-dataset, the breadth multi-source runs),
against k-means, genuine reports only and no defence. Attacked rounds, eps >= 1, beta <= 0.5.

  python scripts/mean_variance/transfer_figures.py
  python scripts/mean_variance/transfer_figures.py --results-root results/mean_variance_server \
      --out results/figures/mean_variance_selected/transfer --beta-max 0.5 --eps-min 1

Input: breadth/attack_success.csv.gz (rerun attack_success.py after setfeat so the context views are in it).
Per (protocol, test dataset, model, eps) MSE and ASR are pooled over beta, attack and target; MSE is divided by
no defence in the same cell. The eps values are then averaged with equal weight: geometric mean for MSE ratios,
arithmetic mean for ASR. Change cross vs in-distribution = relative change of MSE in %, difference of ASR in
percentage points. k-means has no training, but its sampling rate is tuned on the training datasets, so it has an
in-distribution and a cross-dataset version too; the bar figures use the cross-dataset one (same data as the
cross-dataset model). No defence and genuine reports only do not depend on the training data.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, PercentFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from selected_figures import CHANCE_LABEL, eps_x, header, style  # noqa: E402
from summary_figures import INK, INK2, ROOT, SURF, Out, asr_rates, load_asr  # noqa: E402

MODELS = ['deepsets_recovery_context', 'settransformer_recovery_context']
LABELS = {'deepsets_recovery_context': 'Deep Sets', 'settransformer_recovery_context': 'Set Transformer',
          'kmeans': 'k-means (Li et al.)'}     # figure names: no feature-view wording
GENUINE, NONE, KMEANS = 'oracle_removal', 'standard', 'kmeans'
PROTOCOLS, SOURCES = ['PM', 'SR'], ['taxi', 'income', 'retirement']
METRICS = [('mean', 'MSE of the mean'), ('var', 'MSE of the variance'), ('asr', 'ASR (mean and variance both hit)')]
BAR_GREEN = '#00b894'      # Set Transformer bar figures here and in compare_xval.py: green, MSE rows only (user)
BAR_STYLE = {'settransformer_recovery_context': {'metrics': METRICS[:2], 'color': BAR_GREEN}}
IN_LAB = 'in-distribution model'
X_LAB = 'cross-dataset model'
LINK = '#c9c8c1'
CHANGE_TICKS = [-90, -80, -50, 0, 100, 400, 1000, 5000, 10000, 50000, 100000]   # % change, log axis
# One colour per method in every transfer figure and in compare_xval.py: categorical slots of the dataviz reference
# palette (1 blue, 2 orange, 3 aqua, 4 yellow, 5 magenta, 6 green, 7 violet, 8 red). Nine methods for eight slots:
# green is shared by two methods that never appear in the same figure. Marker (diamond k-means, hexagon Deep Sets,
# star Set Transformer) and dashes (no group context here, absolute target in compare_xval) separate the closest
# pairs (red / magenta, orange / yellow, aqua / magenta).
COLORS = {
    'kmeans': '#257de0',                               # 1
    'deepsets_correction_relative': '#f47230',         # 2
    'settransformer_correction_relative': '#00b894',   # 3
    'settransformer_recovery_context': '#f2a600',      # 4
    'deepsets_recovery_context': '#ee7fac',            # 5
    'deepsets_correction_context': '#008a17',          # 6 (compare_xval only)
    'deepsets_recovery': '#008a17',                    # 6 (transfer only)
    'settransformer_correction_context': '#6a4ce2',    # 7
    'settransformer_recovery': '#ec4647',              # 8
}


def tstyle(m):
    """Line style of a method in the transfer figures: selected_figures' marker / dashes, colour from COLORS."""
    return {**style(m), 'color': COLORS[m], 'label': LABELS.get(m, style(m)['label'])}


def pct(x):
    return f'{x:+,.0f}%'.replace('-', '−') if abs(x) >= 0.5 else '0%'


# ---------------------------------------------------------------- data

def rates(g, extra=()):
    """MSE, MSE / no defence and joint ASR per protocol x test dataset x view x eps (x extra) x method."""
    keys = ['protocol', 'source', 'view', 'epsilon', *extra]
    r = asr_rates(g, keys + ['method'])
    s = r[r.method == NONE][keys + ['mse_mean', 'mse_var']].rename(columns={'mse_mean': 'none_mean',
                                                                           'mse_var': 'none_var'})
    r = r.merge(s, on=keys, how='left')
    r['rel_mean'], r['rel_var'], r['asr'] = r.mse_mean / r.none_mean, r.mse_var / r.none_var, r.asr_after_joint
    return r


def gmean(s):
    return float(np.exp(np.log(s.astype(float)).mean()))


def over_eps(r, keys):
    """Average over eps, every eps with the same weight."""
    return r.groupby(keys).agg(mse_mean=('mse_mean', gmean), mse_var=('mse_var', gmean),
                               rel_mean=('rel_mean', gmean), rel_var=('rel_var', gmean), asr=('asr', 'mean'),
                               n_eps=('epsilon', 'nunique')).reset_index()


def change(t, keys):
    """Cross-dataset vs in-distribution: MSE factor (cross / in) and ASR difference, per keys (without view)."""
    w, m = (t[t.view == v].set_index(keys) for v in ('within', 'multi'))
    return pd.DataFrame({'f_mean': m.rel_mean / w.rel_mean, 'f_var': m.rel_var / w.rel_var,
                         'd_asr': m.asr - w.asr}).reset_index()


# ---------------------------------------------------------------- axes helpers

def log_axis(axis, fmt=lambda v, _: f'{v:g}'):
    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
    axis.set_major_formatter(FuncFormatter(fmt))
    axis.set_minor_formatter(NullFormatter())


def factor_axis(ax):
    """log scale for cross / in-distribution MSE, ticks written as relative change."""
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(FixedLocator([1 + c / 100 for c in CHANGE_TICKS]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: pct((v - 1) * 100)))
    ax.yaxis.set_minor_formatter(NullFormatter())


def none_band(ax, horizontal=True):
    kw = dict(color=INK2, lw=6, alpha=0.3, zorder=1.5)
    (ax.axhline if horizontal else ax.axvline)(1, **kw)


# ---------------------------------------------------------------- figure 1: bars per model

def fig_bars(t, m, out, eps, labels=None, x_lab=X_LAB, km_lab='k-means (Li et al.), tuned on the other two',
             name='transfer_bars', metrics=METRICS, color=None):
    """One figure per model: in-distribution vs cross-dataset bars per protocol x test dataset. labels / x_lab /
    km_lab / name let compare_xval.py reuse it (views renamed to within / multi there); metrics = rows; color = bar
    colour (default COLORS[m])."""
    labels = labels or LABELS
    d = t.set_index(['protocol', 'source', 'view', 'method'])
    dark = color or COLORS[m]
    hollow = dict(facecolor=SURF, edgecolor=dark, linewidth=1.4)     # in-distribution: outline, as the open dots
    pos, xs = 0.0, {}
    for p in PROTOCOLS:
        for s in SOURCES:
            xs[(p, s)] = pos
            pos += 1
        pos += 0.7
    w = 0.34
    h = 3.5 * len(metrics)                    # header, legend and top margin fixed in inches
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12.5, h), sharex=True, squeeze=False,
                             gridspec_kw={'hspace': 0.14})
    axes = axes[:, 0]
    fig.subplots_adjust(top=1 - 1.155 / h)
    for ax, (k, lab) in zip(axes, metrics):
        col = 'asr' if k == 'asr' else f'rel_{k}'
        base = 0 if k == 'asr' else 1
        for (p, s), x0 in xs.items():
            vi, vc = d.loc[(p, s, 'within', m), col], d.loc[(p, s, 'multi', m), col]
            ax.bar(x0 - w / 2 - 0.02, vi - base, bottom=base, width=w, zorder=1, **hollow)
            ax.bar(x0 + w / 2 + 0.02, vc - base, bottom=base, width=w, color=dark, zorder=1)
            seg = [x0 - 0.47, x0 + 0.47]
            ax.plot(seg, [d.loc[(p, s, 'multi', KMEANS), col]] * 2, color=COLORS[KMEANS], lw=2, zorder=3)
            ax.plot(seg, [d.loc[(p, s, 'within', GENUINE), col]] * 2, color=INK, ls=':', lw=1.6, zorder=3)
            if k == 'asr':
                ax.plot(seg, [d.loc[(p, s, 'within', NONE), col]] * 2, color=INK2, lw=6, alpha=0.3, zorder=1.5,
                        solid_capstyle='butt')
                if vc < 0.005:          # bar too short to see
                    ax.text(x0 + w / 2 + 0.02, 0.004, f'{vc * 100:.0f}%', ha='center', va='bottom', fontsize=7.5,
                            color=INK2)
            else:
                up = vc >= 1
                ax.text(x0 + w / 2 + 0.02, vc * (1.25 if up else 0.8), pct((vc / vi - 1) * 100), ha='center',
                        va='bottom' if up else 'top', fontsize=7.5, color=INK2)
        if k == 'asr':
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_ylim(0, t[col].max() * 1.15)
        else:
            ax.set_yscale('log')
            log_axis(ax.yaxis)
            none_band(ax)
            lo, hi = t[col].min(), t[col].max()
            ax.set_ylim(lo / 2.5, hi * 4)
        ax.set_ylabel(lab + ('\n÷ no defence (log, below 1 = better)' if k != 'asr' else '\nafter defence'))
        ax.grid(axis='x', visible=False)
        ax.set_axisbelow(True)
    ax = axes[-1]
    ax.set_xticks(list(xs.values()), [s for _, s in xs])
    ax.tick_params(axis='x', length=0)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for p in PROTOCOLS:
        ax.text(np.mean([x for (q, _), x in xs.items() if q == p]), -0.14, p, transform=tr, ha='center', va='top',
                fontsize=11)
    handles = [Patch(label=IN_LAB, **hollow), Patch(color=dark, label=x_lab),
               Line2D([], [], color=COLORS[KMEANS], lw=2, label=km_lab),
               Line2D([], [], color=INK, ls=':', lw=1.6, label=CHANCE_LABEL),
               Line2D([], [], color=INK2, lw=6, alpha=0.3, label='No defence')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1 - 0.945 / h), ncol=3, fontsize=8.5,
               columnspacing=1.6)
    header(fig, f'{labels[m]} · tested on a seen and on an unseen dataset, average over ε = '
                f'{", ".join(f"{e:g}" for e in eps)}', '', y=1 - 0.3675 / h)
    out.fig(fig, f'{name}_{m}')


# ---------------------------------------------------------------- figure 2: change per protocol x test dataset

def fig_change(t, k, out, eps):
    """Dumbbell per protocol x test dataset: open = in-distribution, filled = cross-dataset; one panel per method."""
    meths = MODELS + [KMEANS]
    col = 'asr' if k == 'asr' else f'rel_{k}'
    d = t.set_index(['protocol', 'source', 'view', 'method'])[col]
    rows = [(p, s) for p in PROTOCOLS for s in SOURCES]
    ys = [i + (0.7 if p == 'SR' else 0) for i, (p, _) in enumerate(rows)]
    fig, axes = plt.subplots(1, len(meths), figsize=(3.3 * len(meths) + 1.2, 4.6), sharey=True, sharex=True,
                             gridspec_kw={'wspace': 0.1})
    fig.subplots_adjust(top=0.78)
    for ax, m in zip(axes, meths):
        c = COLORS[m]
        for (p, s), y in zip(rows, ys):
            a, b = d[(p, s, 'within', m)], d[(p, s, 'multi', m)]
            ax.plot([a, b], [y, y], color=LINK, lw=2, zorder=1, solid_capstyle='round')
            ax.plot(d[(p, s, 'within', GENUINE)], y, marker='|', ms=13, mew=1.6, color=INK, ls='', zorder=2)
            if k == 'asr':
                ax.plot(d[(p, s, 'within', NONE)], y, marker='|', ms=13, mew=5, color=INK2, alpha=0.35, ls='',
                        zorder=2)
            ax.plot(a, y, marker='o', ms=9, mfc=SURF, mec=c, mew=2, ls='', zorder=3)
            ax.plot(b, y, marker='o', ms=6.5, color=c, ls='', zorder=4)
        ax.set_title(LABELS[m], loc='left', fontsize=9.5)
        if k == 'asr':
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_xlim(0, d.max() * 1.1)
        else:
            ax.set_xscale('log')
            log_axis(ax.xaxis)
            none_band(ax, horizontal=False)
        ax.grid(axis='y', visible=False)
        ax.set_xlabel('÷ no defence (log, below 1 = better)' if k != 'asr' else 'after defence')
    axes[0].set_yticks(ys, [f'{p} · {s}' for p, s in rows])
    axes[0].tick_params(axis='y', length=0)
    axes[0].invert_yaxis()
    handles = [Line2D([], [], marker='o', ms=9, mfc=SURF, mec=INK2, mew=2, ls='',
                      label='in-distribution'),
               Line2D([], [], marker='o', ms=6.5, color=INK2, ls='', label='cross-dataset'),
               Line2D([], [], marker='|', ms=13, mew=1.6, color=INK, ls='', label=CHANCE_LABEL),
               Line2D([], [], color=INK2, lw=6, alpha=0.3, label='No defence')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.87), ncol=4, fontsize=8.5,
               columnspacing=1.6)
    name = dict(METRICS)[k]
    header(fig, f'{name}: in-distribution vs cross-dataset, average over ε = {", ".join(f"{e:g}" for e in eps)}',
           '', y=0.95)
    out.fig(fig, f'transfer_change_{k}')


# ---------------------------------------------------------------- figure 3: change against eps / beta

def fig_sweep(c, p, x, out, xlabel, xfmt, title, meths=None, sty=tstyle, other='cross', sources=None, suffix=''):
    """Change against eps or beta, one panel per metric x test dataset. meths / sty / other (the word for the
    transferred view in the axis labels) / sources (test datasets, own y-scale per figure) / suffix (file name) let
    compare_xval.py reuse it for the train / validate / test split."""
    meths = meths or MODELS + [KMEANS]
    sources = sources or SOURCES
    c = c[(c.protocol == p) & c.source.isin(sources)]
    fig, axes = plt.subplots(len(METRICS), len(sources), figsize=(max(4 * len(sources), 7.5), 10.5), sharex=True,
                             sharey='row', squeeze=False, gridspec_kw={'hspace': 0.2, 'wspace': 0.12})
    for i, (k, lab) in enumerate(METRICS):
        col = 'd_asr' if k == 'asr' else f'f_{k}'
        for j, s in enumerate(sources):
            ax = axes[i, j]
            for m in meths:
                q = c[(c.source == s) & (c.method == m)].sort_values(x)
                ax.plot(q[x], q[col], **sty(m))
            ax.axhline(0 if k == 'asr' else 1, color=INK, lw=0.9, zorder=1)
            if k == 'asr':
                lim = c[col].abs().max() * 1.15
                ax.set_ylim(-lim, lim)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: pct(v * 100).replace('%', ' pp')))
            else:
                factor_axis(ax)
            xfmt(ax)
            if i == 0:
                ax.set_title(f'{p}, test dataset {s}', loc='left')
            if j == 0:
                ax.set_ylabel(f'{lab}\n' + (f'change, {other} vs in-distribution (log)' if k != 'asr'
                                            else f'difference, {other} − in-distribution'))
            if i == len(METRICS) - 1:
                ax.set_xlabel(xlabel)
    handles = [Line2D([], [], **sty(m)) for m in meths] + [Line2D([], [], color=INK, lw=0.9, label='No change')]
    ncol = 3 if len(sources) >= 3 else 2
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.915), ncol=ncol, fontsize=8.5,
               handlelength=2.6, columnspacing=1.6)
    header(fig, title, '', y=0.97 + 0.027 * (-(-len(handles) // ncol) - 2))   # above the legend rows
    out.fig(fig, f"transfer_vs_{'eps' if x == 'epsilon' else x}_{p}{suffix}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results-root', default='results/mean_variance_server')
    ap.add_argument('--out', default='results/figures/mean_variance_selected/transfer')
    ap.add_argument('--beta-max', type=float, default=0.5)
    ap.add_argument('--eps-min', type=float, default=1.0)
    args = ap.parse_args()
    root = args.results_root if os.path.isabs(args.results_root) else os.path.join(ROOT, args.results_root)
    out = Out(args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out))
    g = load_asr(root, 'breadth')
    if g is None:
        sys.exit('breadth/attack_success.csv.gz missing')
    need = set(MODELS + [GENUINE, NONE, KMEANS])
    if need - set(g.method):
        sys.exit(f'attack_success.csv.gz lacks {sorted(need - set(g.method))}; rerun attack_success.py after setfeat')
    g = g[(g.attack != 'none') & (g.epsilon >= args.eps_min) & (g.beta <= args.beta_max + 1e-9)
          & g.view.isin(['within', 'multi']) & g.method.isin(need)]
    eps = sorted(g.epsilon.unique())

    r = rates(g)                                           # per eps
    out.table(r, 'transfer_per_eps')
    t = over_eps(r, ['protocol', 'source', 'view', 'method'])
    out.table(t, 'transfer_average')
    keys = ['protocol', 'source', 'method']
    ch = change(t, keys)
    ch['change_mean_%'], ch['change_var_%'] = (ch.f_mean - 1) * 100, (ch.f_var - 1) * 100
    out.table(ch, 'transfer_change')
    for m in MODELS:
        fig_bars(t, m, out, eps, **BAR_STYLE.get(m, {}))
    for k, _ in METRICS:
        fig_change(t, k, out, eps)

    ce = change(r, keys + ['epsilon'])
    rb = rates(g, extra=('beta',))
    tb = over_eps(rb, ['protocol', 'source', 'view', 'method', 'beta'])
    cb = change(tb, keys + ['beta'])
    out.table(ce, 'transfer_change_vs_eps')
    out.table(cb, 'transfer_change_vs_beta')
    betas = sorted(cb.beta.unique())
    for p in PROTOCOLS:
        fig_sweep(ce, p, 'epsilon', out, 'ε (privacy budget)', lambda ax: eps_x(ax, eps),
                  f'{p}: change on an unseen dataset against privacy budget')

        def bfmt(ax):
            ax.set_xticks(betas, [f'{b:g}' for b in betas])
        fig_sweep(cb, p, 'beta', out, 'β (share of fake users)', bfmt,
                  f'{p}: change on an unseen dataset against attack size, average over ε')
    print(f'{len(out.figs)} figures, {len(out.tables)} tables -> {out.d}')


if __name__ == '__main__':
    main()
