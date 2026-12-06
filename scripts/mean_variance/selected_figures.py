#!/usr/bin/env python
"""Figures and tables for eight methods: no defence, MLP and FT-Transformer removal, Deep Sets and Set
Transformer each without and with group context (the feature-view ablation), and k-means. eps >= 1,
beta <= 0.5, within-source.

  python scripts/mean_variance/selected_figures.py
  python scripts/mean_variance/selected_figures.py --results-root results/mean_variance_server \
      --out results/figures/mean_variance_selected --beta-max 0.5 --eps-min 1

Inputs (no per-round files needed):
  breadth/attack_success.csv.gz         MSE and attack success per cell (run attack_success.py after setfeat)
  budget_sweep, below_budget/attack_success.csv.gz   attack success vs budget (eps 1)
  breadth/aggregate.csv, breadth/setfeat_costs.csv   inference time per round
MSE and ASR use the same sums as summary_figures.py: MSE against the genuine moments; a statistic is hit
when the estimate is within half the intended shift of the target; no defence = the standard method.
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
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter  # noqa: E402

from summary_figures import GRID, INK, INK2, MUTED, ROOT, SURF, Out, asr_rates, load_asr  # noqa: E402

# (label, colour, marker, linestyle, linewidth); colours checked for normal and colour-blind separation
METHODS = {
    'standard': ('No defence', INK2, '', '-', 7),
    'mlp_removal': ('MLP removal', '#eb6834', '^', '-', 1.5),
    'ft_removal': ('FT-Transformer removal', '#1baf7a', 'v', '-', 1.5),
    'deepsets_recovery': ('Deep Sets (no group context)', '#c85fa8', 'h', '--', 1.5),
    'deepsets_recovery_context': ('Deep Sets (with group context)', '#8e2c78', 'h', '-', 1.8),
    'settransformer_recovery': ('Set Transformer (no group context)', '#73631c', '*', '--', 1.5),
    'settransformer_recovery_context': ('Set Transformer (with group context)', '#443a10', '*', '-', 1.8),
    'kmeans': ('k-means (Li et al.)', '#2a78d6', 'D', '-', 1.5),
}
BIG_MARKER = {'*': 8}               # stars read small at the default marker size
ORDER = list(METHODS)
CHANCE = 'oracle_removal'          # genuine reports only: how often noise alone lands on the target
CHANCE_LABEL = 'Genuine reports only'      # never 'oracle' or 'chance level' in figures
PANELS = [(p, a) for p in ('PM', 'SR') for a in ('IPA', 'OPA')]
ASR_ROWS = [('asr_after_joint', 'ASR: mean and variance both hit'), ('asr_after_mean', 'ASR: mean hit'),
            ('asr_after_var', 'ASR: variance hit'), ('kept_joint', 'Kept: hits before defence still hit')]


def style(m, **kw):
    if m == CHANCE:
        return {'label': CHANCE_LABEL, 'color': INK, 'marker': '', 'linestyle': ':', 'linewidth': 1.2, **kw}
    lab, c, mk, ls, lw = METHODS[m]
    if m == 'standard':     # wide band under the other lines: a method that changes nothing sits on it
        return {'label': lab, 'color': c, 'marker': '', 'linestyle': '-', 'linewidth': lw, 'alpha': 0.3,
                'solid_capstyle': 'round', 'zorder': 1.5, **kw}
    out = {'label': lab, 'color': c, 'marker': mk, 'linestyle': ls, 'linewidth': lw}
    if mk in BIG_MARKER:
        out['markersize'] = BIG_MARKER[mk]
    return {**out, **kw}


def legend(fig, methods, y, ncol=4):
    fig.legend(handles=[Line2D([], [], **style(m)) for m in methods], loc='lower center',
               bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=8.5, handlelength=2.6, columnspacing=1.6)


def header(fig, title, sub, y):
    if not sub:                     # title only
        fig.text(0.01, y, title, fontsize=13, fontweight='bold', ha='left', va='bottom')
        return
    lines_ = sub.count('\n') + 1
    fig.text(0.01, y + (0.16 + 0.14 * lines_) / fig.get_figheight(), title, fontsize=13, fontweight='bold',
             ha='left', va='bottom')
    fig.text(0.01, y, sub, fontsize=8.5, color=INK2, ha='left', va='bottom', linespacing=1.4)


MSE_SCALE, MSE_LABEL = 1e3, 'MSE vs genuine value, ×10⁻³ (log)'


def log_y(ax):
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())


def eps_x(ax, eps):
    ax.set_xscale('log')
    ax.set_xticks(eps, [f'{e:g}' for e in eps])
    ax.minorticks_off()


def have(d, methods):
    s = set(d.method.unique())
    return [m for m in methods if m in s]


def lines(ax, r, x, methods, col):
    for m in methods:
        if col.startswith('kept') and m == 'standard':      # kept = 1 by definition
            continue
        s = r[r.method == m].sort_values(x)
        ax.plot(s[x], s[col] * (MSE_SCALE if col.startswith('mse_') else 1), **style(m))


# ---------------------------------------------------------------- figures

def fig_mse_eps(w, out, beta_max):
    r = asr_rates(w, ['protocol', 'kind', 'epsilon', 'method'])
    out.table(r[r.method.isin(ORDER)], 'mse_vs_eps')
    meths = have(r, ORDER)
    eps = sorted(r.epsilon.unique())
    rows = [(k, v) for k in ('attacked', 'clean') for v in ('mean', 'var')]
    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 13), sharex=True, gridspec_kw={'hspace': 0.24, 'wspace': 0.22})
    for i, (k, v) in enumerate(rows):
        for j, p in enumerate(('PM', 'SR')):
            ax = axes[i, j]
            lines(ax, r[(r.protocol == p) & (r.kind == k)], 'epsilon', meths, f'mse_{v}')
            eps_x(ax, eps)
            log_y(ax)
            ax.set_title(f"{p}, {k} rounds: MSE of the {'mean' if v == 'mean' else 'variance'}", loc='left')
            if j == 0:
                ax.set_ylabel(MSE_LABEL)
            if i == len(rows) - 1:
                ax.set_xlabel('ε (privacy budget)')
    legend(fig, meths, y=0.92, ncol=4)
    header(fig, 'Error against privacy budget', '', y=0.97)
    out.fig(fig, 'mse_vs_eps')


def fig_mse_beta(w, out, beta_max):
    r = asr_rates(w, ['protocol', 'epsilon', 'beta', 'method'])
    out.table(r[r.method.isin(ORDER)], 'mse_vs_beta')
    meths = have(r, ORDER)
    eps = sorted(r.epsilon.unique())
    rows = [(p, v) for p in ('PM', 'SR') for v in ('mean', 'var')]
    fig, axes = plt.subplots(len(rows), len(eps), figsize=(3.7 * len(eps), 13), sharex=True,
                             gridspec_kw={'hspace': 0.24, 'wspace': 0.26})
    ticks = np.round(np.arange(0, beta_max + 1e-9, 0.1), 2)
    for i, (p, v) in enumerate(rows):
        for j, e in enumerate(eps):
            ax = axes[i, j]
            lines(ax, r[(r.protocol == p) & (r.epsilon == e)], 'beta', meths, f'mse_{v}')
            log_y(ax)
            ax.axvspan(-0.025, 0.025, color=GRID, zorder=0)
            ax.set_xlim(-0.025, beta_max + 0.025)
            ax.set_xticks(ticks, [f'{b:g}' for b in ticks])
            ax.set_title(f"{p}, ε = {e:g}: {'mean' if v == 'mean' else 'variance'}", loc='left')
            if j == 0:
                ax.set_ylabel(MSE_LABEL)
            if i == len(rows) - 1:
                ax.set_xlabel('β (share of fake users)')
    legend(fig, meths, y=0.92, ncol=4)
    header(fig, 'Error against attack size', '', y=0.97)
    out.fig(fig, 'mse_vs_beta')


def asr_grid(r, panels, sel, x, meths, out, name, title, xlabel, xfmt, ncol, figsize):
    fig, axes = plt.subplots(len(ASR_ROWS), len(panels), figsize=figsize, sharex=True, squeeze=False,
                             gridspec_kw={'hspace': 0.22, 'wspace': 0.2})
    for i, (col, lab) in enumerate(ASR_ROWS):
        for j, key in enumerate(panels):
            ax = axes[i, j]
            lines(ax, sel(r, key), x, meths + [CHANCE], col)
            xfmt(ax)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            if i == 0:
                ax.set_title(key if isinstance(key, str) else ' · '.join(key), loc='left')
            if j == 0:
                ax.set_ylabel(lab)
            if i == len(ASR_ROWS) - 1:
                ax.set_xlabel(xlabel)
    legend(fig, meths + [CHANCE], y=0.915, ncol=ncol)
    header(fig, title, '', y=0.965)
    out.fig(fig, name)


def fig_asr_eps(w, out, beta_max):
    att = w[w.attack != 'none']
    r = asr_rates(att, ['protocol', 'attack', 'epsilon', 'method'])
    out.table(r[r.method.isin(ORDER + [CHANCE])], 'attack_success_vs_eps')
    meths = have(r, ORDER)
    eps = sorted(r.epsilon.unique())
    asr_grid(r, PANELS, lambda d, k: d[(d.protocol == k[0]) & (d.attack == k[1])], 'epsilon', meths, out,
             'attack_success_vs_eps', 'Attack success against privacy budget',
             'ε (privacy budget)', lambda ax: eps_x(ax, eps), 5, (15, 13))


def fig_asr_budget(root, out):
    parts = [x for x in (load_asr(root, 'budget_sweep'), load_asr(root, 'below_budget')) if x is not None]
    if not parts:
        return None
    g = pd.concat(parts, ignore_index=True)
    g = g[(g.view == 'within') & (g.attack != 'none')]
    r = asr_rates(g, ['protocol', 'budget_factor', 'method'])
    out.table(r[r.method.isin(ORDER + [CHANCE])], 'attack_success_vs_budget')
    meths = have(r, ORDER)
    missing = [METHODS[m][0] for m in ORDER if m not in meths]

    def xfmt(ax):
        ax.axvspan(0.45, 1.0, color=GRID, zorder=0)

    asr_grid(r, ['PM', 'SR'], lambda d, k: d[d.protocol == k], 'budget_factor', meths, out,
             'attack_success_vs_budget', 'Attack success against attacker budget, ε = 1',
             'm / m_min (fake users relative to the minimum the attack needs)', xfmt, 3, (11, 12.5))
    return missing


def inference_cost(root):
    """Mean end-to-end inference time per round (ms), per protocol, over every breadth test round."""
    a = pd.read_csv(os.path.join(root, 'breadth', 'aggregate.csv'), usecols=['method', 'protocol', 'n_rounds',
                                                                              'runtime_mean'])
    a = a[a.method.isin(ORDER)].assign(w=lambda d: d.runtime_mean * d.n_rounds)
    g = a.groupby(['method', 'protocol']).agg(w=('w', 'sum'), rounds=('n_rounds', 'sum')).reset_index()
    g['runtime_ms'] = g.w / g.rounds * 1000
    g = g.drop(columns='w')
    p = os.path.join(root, 'breadth', 'setfeat_costs.csv')
    if os.path.exists(p):
        c = pd.read_csv(p)
        c = c[c.view == 'context'].assign(method=lambda d: d.arch + '_recovery_context')
        c = c[c.method.isin(ORDER)]
        g = pd.concat([g, c[['method', 'protocol', 'rounds', 'runtime_ms', 't_features_ms', 't_network_ms']]],
                      ignore_index=True)
    return g


def fig_cost(cost, out):
    out.table(cost, 'inference_cost')
    meths = [m for m in ORDER if m in set(cost.method)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.6 * len(meths) + 1.3), sharey=True, gridspec_kw={'wspace': 0.08})
    lo, hi = cost.runtime_ms.min(), cost.runtime_ms.max()
    for ax, p in zip(axes, ('PM', 'SR')):
        c = cost[cost.protocol == p].set_index('method').reindex(meths)
        y = np.arange(len(meths))
        for yi, m in zip(y, meths):
            v, col = c.loc[m, 'runtime_ms'], METHODS[m][1]
            if m == 'standard':
                col = MUTED
            f = c.loc[m, 't_features_ms'] if 't_features_ms' in c and pd.notna(c.loc[m, 't_features_ms']) else None
            if f:      # feature extraction (hatched) + network
                ax.barh(yi, f, color=SURF, edgecolor=col, hatch='////', height=0.6, linewidth=1)
                ax.barh(yi, v - f, left=f, color=col, height=0.6)
                txt = f'{v:.1f} ms  (features {f:.1f} + network {v - f:.1f})'
            else:
                ax.barh(yi, v, color=col, height=0.6)
                txt = f'{v:.3g} ms'
            ax.text(v * 1.18, yi, txt, va='center', fontsize=8, color=INK2)
        ax.set_yticks(y, [METHODS[m][0] for m in meths])
        ax.set_xscale('log')
        ax.set_xlim(lo / 2, hi * 12)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.grid(axis='y', visible=False)
        ax.set_axisbelow(True)
        ax.set_title(p, loc='left')
        ax.set_xlabel('inference time per round, ms (log)')
    axes[0].invert_yaxis()                  # shared y: invert once
    if any(m.endswith('_context') for m in meths):
        axes[1].legend(handles=[Patch(facecolor=SURF, edgecolor=INK2, hatch='////', label='group-context features'),
                                Patch(facecolor=INK2, label='network')], loc='lower right', fontsize=8)
    header(fig, 'Inference cost per round', '', y=0.95)
    out.fig(fig, 'inference_cost')


# ---------------------------------------------------------------- overall table

def overall(g_all, beta_max, eps_min):
    """Joint ASR after defence by protocol x attack, pooled over every within-source attacked round with
    eps >= eps_min and beta <= beta_max (counts summed, then divided)."""
    w = g_all[(g_all.view == 'within') & (g_all.attack != 'none') & (g_all.epsilon >= eps_min)
              & (g_all.beta <= beta_max + 1e-9)]
    a = asr_rates(w, ['protocol', 'attack', 'method'])
    rows = []
    for meth in ORDER + [CHANCE]:
        row = {'method': meth, 'label': METHODS[meth][0] if meth in METHODS else CHANCE_LABEL}
        for p, at in PANELS:
            x = a[(a.protocol == p) & (a.attack == at) & (a.method == meth)]
            row[f'asr_{p}_{at}'] = x.asr_after_joint.iloc[0] if len(x) else np.nan
            row[f'n_{p}_{at}'] = int(x.n_scored.iloc[0]) if len(x) else 0
        rows.append(row)
    return pd.DataFrame(rows), sorted(w.epsilon.unique())


def fig_overall(t, eps, out, beta_max):
    cols = [(f'asr_{p}_{a}', f'{p}–{a}') for p, a in PANELS]
    defences = [m for m in ORDER if m != 'standard']
    d = t.set_index('method')
    wl, wc = 3.3, 1.15
    xs = [wl + wc * (i + 0.5) for i in range(len(cols))]
    right = xs[-1] + wc / 2
    rows = ORDER + [CHANCE]
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(rows) + 1.1))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    ax.set_xlim(0, right + 0.05)
    ax.set_ylim(len(rows) + 0.1, -1.4)
    ax.axis('off')
    ax.text((xs[0] + xs[-1]) / 2, -1.05, 'Attack success after defence (mean and variance both hit)', ha='center',
            va='center', fontsize=8.8, color=INK2, fontweight='bold')
    ax.plot([xs[0] - wc * 0.45, xs[-1] + wc * 0.45], [-0.75, -0.75], color=GRID, lw=1)
    for x, (_, lab) in zip(xs, cols):
        ax.text(x, -0.4, lab, ha='center', va='center', fontsize=8.8, color=INK2)
    ax.plot([0, right], [-0.05, -0.05], color=MUTED, lw=0.8)
    best = {c: d.loc[defences, c].idxmin() for c, _ in cols if d.loc[defences, c].notna().any()}
    for i, meth in enumerate(rows):
        y = i + 0.5
        if meth == CHANCE:
            ax.plot([0, right], [y - 0.5, y - 0.5], color=GRID, lw=0.8)
        lab = METHODS[meth][0] if meth in METHODS else CHANCE_LABEL
        colr = MUTED if meth == 'standard' else METHODS[meth][1] if meth in METHODS else INK
        ax.plot([0.08], [y], marker='s', ms=7, color=colr, ls='')
        ax.text(0.3, y, lab, va='center', fontsize=9, color=INK if meth != CHANCE else INK2)
        for x, (c, _) in zip(xs, cols):
            v = d.loc[meth, c]
            ax.text(x, y, '–' if pd.isna(v) else f'{v * 100:.0f}%', ha='center', va='center', fontsize=9,
                    fontweight='bold' if best.get(c) == meth else 'normal', color=INK2 if meth == CHANCE else INK)
    header(fig, f'Overall results, ε ≥ {eps[0]:g}', '', y=1.02)
    out.fig(fig, 'overall_table')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results-root', default='results/mean_variance_server')
    ap.add_argument('--out', default='results/figures/mean_variance_selected')
    ap.add_argument('--beta-max', type=float, default=0.5)
    ap.add_argument('--eps-min', type=float, default=1.0)
    args = ap.parse_args()
    root = args.results_root if os.path.isabs(args.results_root) else os.path.join(ROOT, args.results_root)
    out = Out(args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out))
    g = load_asr(root, 'breadth')
    if g is None:
        sys.exit('breadth/attack_success.csv.gz missing')
    if 'deepsets_recovery_context' not in set(g.method):
        print('  note: no deepsets_recovery_context rows; rerun attack_success.py after the setfeat stage')
    g['kind'] = np.where(g.attack == 'none', 'clean', 'attacked')
    w = g[(g.view == 'within') & (g.epsilon >= args.eps_min) & (g.beta <= args.beta_max + 1e-9)]
    fig_mse_eps(w, out, args.beta_max)
    fig_mse_beta(w, out, args.beta_max)
    fig_asr_eps(w, out, args.beta_max)
    missing = fig_asr_budget(root, out)
    cost = inference_cost(root)
    fig_cost(cost, out)
    t, eps = overall(g, args.beta_max, args.eps_min)
    out.table(t, 'overall')
    fig_overall(t, eps, out, args.beta_max)
    if missing:
        print(f"  budget figure lacks: {', '.join(missing)} (not run in budget_sweep)")
    print(f'{len(out.figs)} figures, {len(out.tables)} tables -> {out.d}')


if __name__ == '__main__':
    main()
