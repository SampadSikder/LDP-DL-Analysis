"""Master plotting command of the MSE threshold and scaling study (frequency-oracle detector). Reads the unpacked
run directories under results/ (never runs an experiment) and writes every figure, table, the coverage audit and
the README of

    results/figures/frequency_oracle/mse_threshold_scaling_study/

    python scripts/plots/make_mse_study_figures.py                      # everything
    python scripts/plots/make_mse_study_figures.py --audit-only         # coverage audit + checks, no figure
    python scripts/plots/make_mse_study_figures.py --readme-only        # tables, audit and README, no figure
    python scripts/plots/make_mse_study_figures.py --category fixed_eps --kind cross --compare baseline
    python scripts/plots/make_mse_study_figures.py --attack apa --protocol OLH_User
    python scripts/plots/make_mse_study_figures.py --metric f1 igr --sweep attacker_ratio
    python scripts/plots/make_mse_study_figures.py --dataset zipf

Selection (any combination; a figure is drawn when it matches every option given):
  --category  main fixed_eps fixed_beta high_eps high_beta transfer      (cross_section = fixed_eps + fixed_beta)
  --kind      in_dist cross                 evaluation setting
  --compare   baseline versions             which comparison
  --attack    mga-a apa        --protocol   OUE HST_User OLH_User OLH_Server HST_Server
  --sweep     epsilon attacker_ratio splits      the sweep columns to draw
  --metric    f1 precision recall flagged_pct gain igr mse               the metric rows to draw
  --dataset   zipf emoji fire               the datasets averaged (default: all three)
--sweep / --metric write next to the full figure as <name>__<metrics>__<sweeps>.png; --dataset writes under
by_dataset/<datasets>/ with the same tree, so the full figures are never overwritten by a partial one. The tables,
the audit and the README are written only by an unrestricted run (or --readme-only / --audit-only).

Layout (baseline/ = ONE model of ours, with the MSE threshold, against MLP, FIAD and Diffstats; versions/ = our model
versions against each other, no published baseline; both carry no removal and perfect removal where the metric is
a recovery metric):

  in_dist/{baseline,versions}/<attack>_<protocol>.png      main design (epsilon <= 1), in-distribution models
  cross/{baseline,versions}/...                            the same, cross-dataset models
  cross_sec_eps_beta/<study>/<kind>/{baseline,versions}/   study = fixed_eps (trained at epsilon 1 only) or
                                                           fixed_beta (trained at beta 0.05 only)
  cross_sec_eps_beta/<study>/high_eps/<kind>/{baseline,versions}/   those models at epsilon 1, 2, 4, 6
  high_eps/<kind>/{baseline,versions}/                     models trained on the epsilon 1, 2, 4, 6 design
  high_beta/<kind>/{baseline,versions}/                    the pooled model at beta 0.10, 0.15, 0.20 (when its run is there)
  transfer/...                                             in-distribution -> cross-dataset, paired dots and bars
  tables/*.csv                                             numbers behind the figures, coverage audit, figure manifest

Style: scripts/plots/study_style.py (Seaborn whitegrid / paper / colorblind; one colour, marker and line style per
method). Data and population matching: scripts/plots/mse_study_data.py. Audit and checks: mse_study_coverage.py.
"""
import argparse
import glob
import os
import sys
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mse_study_coverage as C  # noqa: E402
import mse_study_data as D  # noqa: E402
import study_style as S  # noqa: E402

OUT = D.OUT
PLABEL, ALABEL, DLABEL = S.PROTOCOL_LABEL, S.ATTACK_LABEL, S.DATASET_LABEL
KLABEL = {'in_dist': 'in-distribution', 'cross': 'cross-dataset'}
KDESC = {'in_dist': 'In-distribution models: trained on other runs of the test dataset.',
         'cross': 'Cross-dataset models: trained on the other two datasets, cutoffs chosen on their validation runs.'}
# (column, axis label, scale): unit = 0..1; pos = from 0; sym = signed, symmetric limit, zero line; log = log axis
METRICS = [('f1', 'F1', 'unit'), ('precision', 'precision', 'unit'), ('recall', 'recall', 'unit'),
           ('flagged_pct', '% of all users flagged', 'pos'), ('gain', 'gain $G$ of the target items', 'sym'),
           ('igr', 'IGR', 'sym'), ('mse', 'MSE of the target items', 'log')]
MLABEL = {'f1': 'F1', 'precision': 'Precision', 'recall': 'Recall', 'flagged_pct': '% of all users flagged',
          'gain': 'Gain G of the target items', 'igr': 'IGR', 'mse': 'MSE of the target items'}
LIM = {'gain': 3.0, 'igr': 3.0}            # symmetric axis limit; values beyond are drawn at the edge with their value
REFS = {'sym': ['No removal', 'Perfect removal'], 'log': ['No removal', 'Perfect removal'], 'pos': ['Perfect removal']}
PARS3 = ['epsilon', 'attacker_ratio', 'splits']
# short names for the README tables and file stems of the per-version transfer figures
SHORT = {'Fixed beta + fixed threshold': 'Fixed β, fixed threshold', 'Pooled beta + fixed threshold': 'Pooled β, fixed threshold',
         'Fixed beta + MSE threshold': 'Fixed β, MSE threshold', 'Pooled beta + MSE threshold': 'Pooled β, MSE threshold',
         'Fixed eps + fixed threshold': 'Trained at ε = 1 only, fixed threshold',
         'Fixed eps + MSE threshold': 'Trained at ε = 1 only, MSE threshold'}
STEM = {'Fixed beta + fixed threshold': 'fixed_beta_fixed_threshold', 'Pooled beta + fixed threshold': 'pooled_beta_fixed_threshold',
        'Fixed beta + MSE threshold': 'fixed_beta_mse_threshold', 'Pooled beta + MSE threshold': 'pooled_beta_mse_threshold'}
XSEC = 'cross_sec_eps_beta'
# cross-section studies: folder -> held-out parameter, training value, its label, what the model trained on
XSECS = {
    'fixed_eps': dict(par='epsilon', value=1.0, vlabel='ε = 1', models=D.FIXED_EPS, primary='Fixed eps + MSE threshold',
                      trained_on='the 9 settings at ε = 1 (β 0.01 to 0.20 at r′ = 4; r′ 2 to 8 at β = 0.05)'),
    'fixed_beta': dict(par='attacker_ratio', value=0.05, vlabel='β = 0.05', models=D.FIXED_BETA, primary='Fixed beta + MSE threshold',
                       trained_on='the 9 settings at β = 0.05 (ε 0.1 to 1 at r′ = 4; r′ 2 to 8 at ε = 1)'),
}
HE_DEFAULTS = {'attacker_ratio': 0.05, 'splits': 4}
# protocol-specific text of the figure notes
RAPPOR_NOTE = {'RAPPOR': ('Bloom-filter RAPPOR, target block F5: each dataset restricted to its first 256 items (the RAPPOR '
                          'dictionary); ε = 6 is infeasible for it (bound 4.39 with f = 0.5, h = 2). ')}
# added in the baseline/ figures: what the published detectors read on RAPPOR reports
RAPPOR_BASE = {'RAPPOR': ('FIAD and Diffstats adapted to RAPPOR: a report supports an item when all its Bloom positions are 1; '
                          'Diffstats tests the number of one bits per report. ')}


TABLE_BASE = [D.MLP, 'Diffstats', 'FIAD']       # baselines in the README tables
BASE_NAMES = [D.MLP, 'FIAD', 'Diffstats']       # baselines of a baseline/ figure, after our model
MLP_NOTE = ('MLP: a multi-layer perceptron with the features, training rows, MSE-threshold rule and held-out runs of our '
            'model. ')


def _mlp(v, attack, protocol):
    return bool(((v.attack == attack) & (v.protocol == protocol) & (v.variant == D.MLP)).any())


def against(v, attack, protocol):
    """Title text of a baseline/ figure: the baselines this pair has."""
    return 'against MLP, FIAD and Diffstats' if _mlp(v, attack, protocol) else 'against FIAD and Diffstats'


def base_note(v, attack, protocol):
    return RAPPOR_BASE.get(protocol, '') + (MLP_NOTE if _mlp(v, attack, protocol) else '')


RAPPOR_HE_EXTRA = ('Models trained on the higher-ε design: ε = 1, 2, 4 at β = 0.05, r′ = 4 (ε = 6 is above the bound '
                   'RAPPOR reaches with f = 0.5, h = 2), and β 0.01 to 0.20 and r′ 2 to 8 at ε = 1 (fixed β: its β = 0.05 '
                   'settings only). Each column varies one parameter, the other two at their default (ε = 1, β = 0.05, '
                   'r′ = 4). ')
SEL = None                                  # the command-line selection (set in main)


# ------------------------------------------------------------------ sweep figures
def sweep_figure(v, kind, attack, protocol, names, path, title, note, pars=PARS3, defaults=None, mark=None):
    """Rows: the metrics. Columns: the sweeps in `pars` (a single sweep is laid out two panels wide). `names`: the
    methods drawn in every panel; no removal and perfect removal are added to the recovery rows. mark = (parameter,
    value): a dotted vertical line at the training value."""
    names = [n for n in names if n != D.MLP or _mlp(v, attack, protocol)]
    pars = [p for p in pars if not SEL.sweep or p in SEL.sweep] or pars
    metrics = [m for m in METRICS if not SEL.metric or m[0] in SEL.metric]
    wrap = len(pars) == 1 and len(metrics) > 1
    ncols = 2 if wrap else len(pars)
    nrows = int(np.ceil(len(metrics) / 2)) if wrap else len(metrics)
    fig, axes = S.panel_grid(nrows, ncols, title, note, n_legend=len(names) + 2, sharey=False if wrap else 'row',
                             gap_w=0.82 if wrap else S.GAP_W)
    sw = {par: D.sweep(v, kind, attack, protocol, par, defaults) for par in pars}
    for i, (col, label, scale) in enumerate(metrics):
        row = [axes[i // 2, i % 2]] if wrap else list(axes[i])
        drawn = [n for n in REFS.get(scale, []) + names]
        vals = np.concatenate([sw[p][sw[p].variant.isin(drawn)][col].to_numpy(float) for p in pars] or [np.array([])])
        vals = vals[np.isfinite(vals)]
        floor = None
        if scale == 'log':
            pos = vals[vals > 0]
            floor = float(pos.min()) / 3 if len(pos) and (vals <= 0).any() else None
        for ax, par in zip(row, pars):
            s = sw[par]
            if mark and par == mark[0]:
                ax.axvline(mark[1], color=S.INK_SECONDARY, lw=0.9, ls=(0, (1, 2)), zorder=1)
            if scale == 'sym':
                ax.axhline(0, color=S.INK_SECONDARY, lw=0.8, zorder=1)
            for name in drawn:
                x = s[s.variant == name].sort_values(par)
                if not len(x) or not np.isfinite(x[col]).any():
                    continue
                S.line(ax, x[par], x[col], name, lim=LIM.get(col), floor=floor,
                       label=S.METHODS[name]['label'])
            xs = sorted(set(np.concatenate([sw[par][sw[par].variant.isin(names + S.REFERENCES)][par].to_numpy(float)])))
            S.data_ticks(ax, xs)
            if scale == 'log':
                ax.set_yscale('log')
            if i == len(metrics) - 1 or (wrap and i + 2 >= len(metrics)):      # the lowest panel of each column
                ax.set_xlabel(S.PARAM_LABEL[par])
        ax0 = row[0]
        ax0.set_ylabel(label)
        for ax in (row if wrap else [ax0]):
            if scale == 'unit':
                ax.set_ylim(-0.04, 1.04)
                ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            elif scale == 'sym':
                ax.set_ylim(-LIM[col] * 1.14, LIM[col] * 1.14)
            elif scale == 'pos':
                ax.set_ylim(0, max(float(vals.max()) * 1.12 if len(vals) else 1.0, 1.0))
    if wrap:
        for k in range(len(metrics), nrows * ncols):
            axes[k // 2, k % 2].set_axis_off()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return S.finish(fig, axes, path)


def by_beta_figure(views, kind, attack, protocol, path):
    """The pooled model with its MSE threshold along epsilon and r', one line per test attacker share (colour = the
    share, not a method)."""
    pars = ['epsilon', 'splits']
    metrics = [m for m in METRICS if not SEL.metric or m[0] in SEL.metric]
    fig, axes = S.panel_grid(len(metrics), len(pars),
                             f'{ALABEL[attack]} · {PLABEL[protocol]} — pooled β, MSE threshold at a larger test β ({KLABEL[kind]})',
                             'One line per test β, the same pooled-β model (trained on β 0.01 to 0.20 at ε ≤ 1) at every '
                             'share; ε sweep at r′ = 4, r′ sweep at ε = 1. Colour = test β. ' + KDESC[kind], n_legend=4)
    shades = [S.BLUE, S.SKY, S.PURPLE, S.VERMILLION]
    for k, b in enumerate([0.05] + D.HIGH_BETAS):
        v = views.get(f'high_beta_b{b:.2f}')
        if b == 0.05 and 'main' in views:
            v = pd.concat([x for x in (views['main'], v) if x is not None and len(x)], ignore_index=True)
        if v is None or not len(v):
            continue
        for j, par in enumerate(pars):
            s = D.sweep(v, kind, attack, protocol, par, {'epsilon': 1.0, 'attacker_ratio': b, 'splits': 4})
            x = s[s.variant == D.OURS].sort_values(par)
            for i, (col, label, scale) in enumerate(metrics):
                ax = axes[i, j]
                if scale == 'sym':
                    ax.axhline(0, color=S.INK_SECONDARY, lw=0.8, zorder=1)
                if len(x):
                    S.line(ax, x[par], x[col], D.OURS, lim=LIM.get(col), label=f'test β = {b:g}', color=shades[k], record=False)
                if scale == 'log':
                    ax.set_yscale('log')
                if j == 0:
                    ax.set_ylabel(label)
                if i == len(metrics) - 1:
                    ax.set_xlabel(S.PARAM_LABEL[par])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return S.finish(fig, axes, path)


# ------------------------------------------------------------------ transfer figures
def _record(path, method, points):
    st = S.METHODS[method]
    S.DRAWN.append(dict(figure=path, method=method, label=st['label'], color=matplotlib.colors.to_hex(st['color']),
                        marker=st['marker'], linestyle=str(st['ls']), points=int(points)))


def paired_plot(groups, val, path, title, note, gain_label='gain $G$ of the target items', f1_label='F1 (fake users)'):
    """The paired dot plot behind every transfer figure. groups: (heading or None, model, [(row label, key)]), drawn
    with a gap between groups. val(who, key, col) -> value for who in 'in' (in-distribution model), 'cross'
    (cross-dataset model), 'Diffstats', 'FIAD', 'No removal' (nan = not drawn). Left F1, right gain G. Open circle =
    in-distribution model, filled dot = cross-dataset model, both in the model's colour; tick = Diffstats, triangle
    = FIAD, grey tick = no removal (G only). Gain beyond the limit is drawn at the edge."""
    S.apply()
    rows, ys, heads, y = [], [], [], 0
    for head, model, g in groups:
        if head:
            heads.append((head, y + 0.62, S.METHODS[model]['color']))
        for label, key in g:
            rows.append((label, key, model)), ys.append(y)
            y -= 1
        y -= 1.05 if head else 0.7
    lim = LIM['gain']
    clip = lambda z, col: float(np.clip(z, -lim, lim)) if col == 'gain' and np.isfinite(z) else z
    title_lines, note_lines = textwrap.wrap(title, 110), textwrap.wrap(note + ' Gain beyond ±3 is drawn at ±3.', 165)
    top = 0.25 + 0.2 * len(title_lines) + 0.14 * len(note_lines) + 0.12
    h = top + 0.3 * (ys[0] - ys[-1] + 1.6) + 1.15
    fig, axes = plt.subplots(1, 2, figsize=(10.6, h), sharey=True)
    fig.subplots_adjust(left=0.19, right=0.985, top=1 - top / h, bottom=1.05 / h, wspace=0.07)
    seen = {}
    for ax, col, xlabel in ((axes[0], 'f1', f1_label), (axes[1], 'gain', gain_label)):
        xs = []
        for (_, key, model), yy in zip(rows, ys):
            c = S.METHODS[model]['color']
            a, b = clip(val('in', key, col), col), clip(val('cross', key, col), col)
            xs += [a, b]
            if np.isfinite(a) and np.isfinite(b):
                ax.plot([a, b], [yy, yy], color='#c8c8c8', lw=1.1, zorder=1)
            ax.scatter([a], [yy], s=62, facecolors='white', edgecolors=c, linewidths=1.6, zorder=3)
            ax.scatter([b], [yy], s=24, color=c, zorder=4)
            seen[model] = seen.get(model, 0) + int(np.isfinite(a)) + int(np.isfinite(b))
            for ref, marker, size, kw in (('Diffstats', '|', 110, {}), ('FIAD', 'v', 26, {'facecolors': 'none'}),
                                          ('No removal', '|', 110, {})):
                if ref == 'No removal' and col != 'gain':
                    continue
                z = clip(val(ref, key, col), col)
                if np.isfinite(z):
                    xs.append(z)
                    cc = S.METHODS[ref]['color']
                    ax.scatter([z], [yy], marker=marker, s=size, linewidths=1.5, zorder=2,
                               **({'edgecolors': cc, **kw} if kw else {'color': cc}))
                    seen[ref] = seen.get(ref, 0) + 1
        ax.set_xlabel(xlabel)
        ax.grid(axis='y', visible=False)
        if col == 'f1':
            ax.set_xlim(-0.03, 1.03)
        else:
            ax.axvline(0, color=S.INK_SECONDARY, lw=0.8, zorder=0)
            vals = np.array([x for x in xs if np.isfinite(x)] or [0.0])
            pad = 0.06 * max(vals.max() - min(vals.min(), 0), 0.1)
            ax.set_xlim(min(vals.min(), 0) - pad, vals.max() + pad)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([label for label, _, _ in rows], fontsize=S.FONT['tick'] + 0.4)
    for head, yy, c in heads:
        axes[0].text(-0.03, yy, head, fontsize=S.FONT['label'], fontweight='bold', ha='left', va='center', color=c, clip_on=False)
    axes[0].set_ylim(ys[-1] - 0.7, 0.7 + (0.7 if heads else 0))
    grey = '#333333'
    handles = [Line2D([], [], marker='o', ls='none', mfc='white', mec=grey, mew=1.6, ms=7.5),
               Line2D([], [], marker='o', ls='none', color=grey, ms=5)]
    labels = ['in-distribution model (trained on the test dataset)', 'cross-dataset model (trained on the other two datasets)']
    for ref, marker in (('Diffstats', '|'), ('FIAD', 'v'), ('No removal', '|')):
        if ref in seen:
            st = S.METHODS[ref]
            handles.append(Line2D([], [], marker=marker, ls='none', color=st['color'], mfc='none' if ref == 'FIAD' else st['color'],
                                  ms=9 if marker == '|' else 5.5, mew=1.5))
            labels.append(st['label'])
    models = list(dict.fromkeys(m for _, _, m in rows))
    for m in models:
        handles.append(Line2D([], [], marker='s', ls='none', color=S.METHODS[m]['color'], ms=6))
        labels.append('colour: ' + S.METHODS[m]['label'])
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=S.FONT['legend'], bbox_to_anchor=(0.5, 0.05 / h), frameon=False)
    fig.text(0.012, 1 - 0.14 / h, '\n'.join(title_lines), fontsize=S.FONT['title'], fontweight='bold', va='top', ha='left')
    fig.text(0.012, 1 - (0.2 + 0.2 * len(title_lines)) / h, '\n'.join(note_lines), fontsize=S.FONT['note'],
             color=S.INK_SECONDARY, va='top', ha='left', linespacing=1.25)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=S.DPI)
    plt.close(fig)
    for m, n in seen.items():
        _record(path, m, n)
    return path


def paired_figure(ov_in, ov_cross, attack, protocols, datasets, variant, path):
    """Main transfer: one row per protocol and test dataset, the overall means of the held-out runs of that dataset."""
    groups = [(None, variant, [(f'{PLABEL[P]} · {DLABEL[ds]}', (P, ds)) for ds in datasets]) for P in protocols]

    def val(who, key, col):
        P, ds = key
        ov = ov_cross if who == 'cross' else ov_in
        return ov_value(ov, attack, P, ds, variant if who in ('in', 'cross') else who, col)
    return paired_plot(groups, val, path, f'{ALABEL[attack]} · {SHORT[variant]} — in-distribution → cross-dataset model',
                       'Each value is the mean of the 14 held-out runs of the test dataset (9 at β = 0.05).',
                       'overall gain $G$ of the target items', 'overall F1 (fake users)')


def xsec_paired_figure(v, attack, protocol, stem, path, high_eps=False):
    """Cross-section transfer: one row per version and test value of the held-out parameter (epsilon 1, 2, 4, 6 on
    the higher-epsilon held-out runs when high_eps), the mean of the datasets at that value; groups = the two
    threshold rules of the model trained at one value, then the pooled-beta model."""
    X = XSECS[stem]
    par, defaults = ('epsilon', HE_DEFAULTS) if high_eps else (X['par'], None)
    sw = {k: D.sweep(v, k, attack, protocol, par, defaults) for k in D.KINDS}
    vals = sorted(sw['in_dist'][par].round(6).unique())
    sym = S.PARAM_SYMBOL[par]
    groups = [(S.METHODS[m]['label'], m, [(f'{sym} = {t:g}' + (' (trained)' if not high_eps and np.isclose(t, X['value']) else ''), (m, t))
                                           for t in vals]) for m in X['models'] + [D.OURS] if (sw['in_dist'].variant == m).any()]

    def val(who, key, col):
        m, t = key
        s = sw['cross'] if who == 'cross' else sw['in_dist']
        s = s[(s.variant == (m if who in ('in', 'cross') else who)) & np.isclose(s[par], t)]
        return float(s[col].iloc[0]) if len(s) else np.nan
    where = 'tested at ε = 1, 2, 4, 6 (ε ≤ 1 in training)' if high_eps else f'tested along {sym}'
    return paired_plot(groups, val, path,
                       f'{ALABEL[attack]} · {PLABEL[protocol]} — trained at {X["vlabel"]} only, {where}: in-distribution → '
                       f'cross-dataset model',
                       f'Each value is the mean of the datasets at that test {sym} (one held-out run per dataset; '
                       + ('β = 0.05, r′ = 4; higher-ε held-out runs).' if high_eps else
                          'the other parameters at their default ε = 1, β = 0.05, r′ = 4).')
                       + ' Last group = the model trained on all 14 settings.')


def bars_figure(ov_in, ov_cross, attack, protocols, datasets, variant, path):
    """Overall F1 and gain G per protocol and dataset: in-distribution model (light bar) next to the cross-dataset
    model (full bar), both in the model's colour; Diffstats, FIAD and no removal as short lines."""
    S.apply()
    c = S.METHODS[variant]['color']
    width = 2.3 * len(protocols) + 1.0
    if len(protocols) < 3:          # the legend row needs this width (one protocol: the RAPPOR figures)
        width = max(width, 10.6)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(width, 6.4), sharex=True)
    w, half, slots, centres, lim, n = 0.36, 0.44, [], [], LIM['gain'], {}
    for i, P in enumerate(protocols):
        for j, ds in enumerate(datasets):
            x = i * (len(datasets) + 0.9) + j
            slots.append((x, ds))
            for ax, col in ((top, 'f1'), (bottom, 'gain')):
                a, b = ov_value(ov_in, attack, P, ds, variant, col), ov_value(ov_cross, attack, P, ds, variant, col)
                for xx, yv, alpha, lab in ((x - w / 2, a, 0.4, 'in-distribution model (trained on the test dataset)'),
                                           (x + w / 2, b, 1.0, 'cross-dataset model (trained on the other two datasets)')):
                    if not np.isfinite(yv):
                        continue
                    ax.bar(xx, yv if col == 'f1' else float(np.clip(yv, -lim, lim)), w * 0.94, color=c, alpha=alpha, label=lab, zorder=2)
                    n[variant] = n.get(variant, 0) + 1
                    if col == 'gain' and abs(yv) > lim:
                        ax.text(xx, np.sign(yv) * lim * 1.01, f'{yv:+.1f}'.replace('-', '−'), ha='center',
                                va='bottom' if yv > 0 else 'top', fontsize=S.FONT['annot'], color=S.INK_SECONDARY)
                for ref in ('Diffstats', 'FIAD') + (('No removal',) if col == 'gain' else ()):
                    yv = ov_value(ov_in, attack, P, ds, ref, col)
                    if np.isfinite(yv):
                        st = S.METHODS[ref]
                        ax.hlines(np.clip(yv, -lim, lim) if col == 'gain' else yv, x - half, x + half, color=st['color'],
                                  lw=1.7, ls=st['ls'] if ref != 'No removal' else (0, (3, 1.5)), label=st['label'], zorder=3)
                        n[ref] = n.get(ref, 0) + 1
                if col == 'f1' and np.isfinite(a) and a > 0 and np.isfinite(b) and abs(b - a) >= 0.03:
                    ax.text(x, max(a, b) + 0.025, f'{100 * (b - a) / a:+.0f}%'.replace('-', '−'), ha='center', va='bottom',
                            fontsize=S.FONT['tick'], color=S.INK, fontweight='bold')
        centres.append((i * (len(datasets) + 0.9) + (len(datasets) - 1) / 2, P))
    top.set_ylim(0, 1.08)
    bottom.set_ylim(-lim * 1.1, lim * 1.1)
    bottom.axhline(0, color=S.INK_SECONDARY, lw=0.8, zorder=1)
    top.set_ylabel('overall F1 (fake users)')
    bottom.set_ylabel('overall gain $G$ of the target items')
    bottom.set_xticks([x for x, _ in slots])
    bottom.set_xticklabels([DLABEL[ds] for _, ds in slots])
    for ax in (top, bottom):
        ax.tick_params(axis='x', length=0)
        ax.grid(axis='x', visible=False)
        ax.set_xlim(-0.75, slots[-1][0] + 0.75)
    for x, P in centres:
        bottom.text(x, -0.13, PLABEL[P], transform=bottom.get_xaxis_transform(), ha='center', va='top', fontsize=S.FONT['label'])
    handles, labels = S.legend_entries([top, bottom])
    fig.subplots_adjust(left=0.09, right=0.985, top=0.87, bottom=0.11, hspace=0.12)
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.885), ncol=3, fontsize=S.FONT['legend'], frameon=False)
    fig.suptitle(f'{ALABEL[attack]} · {SHORT[variant]} — tested on a seen and on an unseen dataset', fontsize=S.FONT['title'],
                 fontweight='bold', y=0.99)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=S.DPI)
    plt.close(fig)
    for m, k in n.items():
        _record(path, m, k)
    return path


# ------------------------------------------------------------------ the figure list
def ov_value(ov, attack, protocol, dataset, variant, col):
    r = ov[(ov.attack == attack) & (ov.protocol == protocol) & (ov.dataset_type == dataset) & (ov.variant == variant)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def _wanted(category, kind=None, compare=None, attack=None, protocol=None):
    cats = set(SEL.category or [])
    if 'cross_section' in cats:
        cats |= {'fixed_eps', 'fixed_beta'}
    top = {'fixed_eps_high_eps': 'fixed_eps', 'fixed_beta_high_eps': 'fixed_beta'}.get(category, category)
    return ((not cats or top in cats or category in cats) and (not SEL.kind or kind is None or kind in SEL.kind)
            and (not SEL.compare or compare is None or compare in SEL.compare)
            and (not SEL.attack or attack is None or attack in SEL.attack)
            and (not SEL.protocol or protocol is None or protocol in SEL.protocol))


def _path(*parts):
    """Output path of a figure; partial figures (--metric, --sweep, --dataset) get their own name or tree."""
    base = os.path.join(OUT, *(['by_dataset', '+'.join(SEL.dataset)] if SEL.dataset else []), *parts)
    tags = (['-'.join(SEL.metric)] if SEL.metric else []) + (['-'.join(SEL.sweep)] if SEL.sweep else [])
    return base.replace('.png', '__' + '__'.join(tags) + '.png') if tags else base


def figure_list(views):
    """Every figure of the study as (category, kind, compare, attack, protocol, path, draw)."""
    figs = []
    add = lambda *a: figs.append(a)
    note = lambda kind, extra='': (f'Mean over {_ds_text()} at each evaluated point (one held-out run per dataset and '
                                   f'setting). {extra}{KDESC[kind]}')
    base3 = 'Each column varies one parameter, the other two at their default (ε = 1, β = 0.05, r′ = 4). '
    # main design
    v = views.get('main')
    if v is not None and len(v):
        for kind in D.KINDS:
            for a, P in D.pairs(v, [D.OURS]):
                head = f'{ALABEL[a]} · {PLABEL[P]}'
                add('main', kind, 'baseline', a, P, _path(kind, 'baseline', f'{a}_{P}.png'),
                    lambda p, v=v, kind=kind, a=a, P=P, head=head: sweep_figure(
                        v, kind, a, P, [D.OURS] + BASE_NAMES, p,
                        f'{head} — our detector (pooled β, MSE threshold) {against(v, a, P)} ({KLABEL[kind]})',
                        note(kind, base3 + RAPPOR_NOTE.get(P, '') + base_note(v, a, P))))
                add('main', kind, 'versions', a, P, _path(kind, 'versions', f'{a}_{P}.png'),
                    lambda p, v=v, kind=kind, a=a, P=P, head=head: sweep_figure(
                        v, kind, a, P, D.VERSIONS, p, f'{head} — the four model versions ({KLABEL[kind]})',
                        note(kind, base3 + 'Solid line, filled marker = MSE threshold; dashed, open = fixed threshold. '
                             + RAPPOR_NOTE.get(P, ''))))
    # cross-section studies on the main design, and at epsilon 1, 2, 4, 6
    for stem, X in XSECS.items():
        for cat, sub, pars, defaults in ((stem, [], PARS3, None), (f'{stem}_high_eps', ['high_eps'], ['epsilon'], HE_DEFAULTS)):
            v = views.get(cat)
            if v is None or not len(v):
                continue
            he = bool(sub)
            where = 'tested at ε = 1, 2, 4, 6' if he else 'tested along ε, β and r′'
            extra = (f'Model trained on {X["trained_on"]}, at its frozen thresholds, on the held-out runs of the higher-ε '
                     f'study (β = 0.05, r′ = 4); ε = 2, 4, 6 are outside its training range. ' if he else
                     f'Model trained on {X["trained_on"]}; dotted vertical line = its training value, every other point of '
                     f'that column is unseen in training. {base3}')
            mark = None if he and X['par'] != 'epsilon' else (X['par'], X['value'])
            for kind in D.KINDS:
                for a, P in D.pairs(v, [X['primary']]):
                    head = f'{ALABEL[a]} · {PLABEL[P]} — trained at {X["vlabel"]} only, {where}'
                    add(cat, kind, 'baseline', a, P, _path(XSEC, stem, *sub, kind, 'baseline', f'{a}_{P}.png'),
                        lambda p, v=v, kind=kind, a=a, P=P, head=head, X=X, pars=pars, defaults=defaults, mark=mark, extra=extra:
                        sweep_figure(v, kind, a, P, [X['primary']] + BASE_NAMES, p,
                                     f'{head}: MSE threshold {against(v, a, P)} ({KLABEL[kind]})',
                                     note(kind, extra + RAPPOR_NOTE.get(P, '') + base_note(v, a, P)),
                                     pars, defaults, mark))
                    add(cat, kind, 'versions', a, P, _path(XSEC, stem, *sub, kind, 'versions', f'{a}_{P}.png'),
                        lambda p, v=v, kind=kind, a=a, P=P, head=head, X=X, pars=pars, defaults=defaults, mark=mark, extra=extra:
                        sweep_figure(v, kind, a, P, X['models'] + [D.OURS], p,
                                     f'{head}: both thresholds and the pooled-β model ({KLABEL[kind]})',
                                     note(kind, extra + 'Blue = the model trained on all 14 settings (ε ≤ 1). ' + RAPPOR_NOTE.get(P, '')), pars, defaults, mark))
    # models trained on the epsilon 1, 2, 4, 6 design
    v = views.get('high_eps')
    if v is not None and len(v):
        extra = ('Models trained on the higher-ε design: ε = 1, 2, 4, 6 at β = 0.05, r′ = 4, and β 0.01 to 0.20 and r′ 2 to 8 '
                 'at ε = 1 (fixed β: its β = 0.05 settings only). ' + base3)
        for kind in D.KINDS:
            for a, P in D.pairs(v, [D.OURS]):
                head = f'{ALABEL[a]} · {PLABEL[P]} — trained and tested on the ε = ' + ('1, 2, 4' if P == 'RAPPOR' else '1, 2, 4, 6') + ' design'
                add('high_eps', kind, 'baseline', a, P, _path('high_eps', kind, 'baseline', f'{a}_{P}.png'),
                    lambda p, v=v, kind=kind, a=a, P=P, head=head: sweep_figure(
                        v, kind, a, P, [D.OURS] + BASE_NAMES, p,
                        f'{head}: pooled β, MSE threshold {against(v, a, P)} ({KLABEL[kind]})',
                        note(kind, (RAPPOR_HE_EXTRA + RAPPOR_NOTE[P] if P == 'RAPPOR' else
                                    extra + 'FIAD was run on the ε sweep only (one point in the β and r′ columns). ')
                             + base_note(v, a, P))))
                add('high_eps', kind, 'versions', a, P, _path('high_eps', kind, 'versions', f'{a}_{P}.png'),
                    lambda p, v=v, kind=kind, a=a, P=P, head=head: sweep_figure(
                        v, kind, a, P, D.VERSIONS, p, f'{head}: the four model versions ({KLABEL[kind]})',
                        note(kind, (RAPPOR_HE_EXTRA if P == 'RAPPOR' else extra)
                             + 'Solid line, filled marker = MSE threshold; dashed, open = fixed threshold. '
                             + RAPPOR_NOTE.get(P, ''))))
    # the pooled model at a larger attacker share
    hb = {b: views.get(f'high_beta_b{b:.2f}') for b in D.HIGH_BETAS}
    for b, v in hb.items():
        if v is None or not len(v):
            continue
        defaults = {'epsilon': 1.0, 'attacker_ratio': b, 'splits': 4}
        extra = (f'Every held-out run at β = {b:g}: ε sweep at r′ = 4, r′ sweep at ε = 1. The pooled-β model of the main '
                 f'study (trained on β 0.01 to 0.20 at ε ≤ 1) at its frozen thresholds; ε > 1 is outside its training range. ')
        for kind in D.KINDS:
            for a, P in D.pairs(v, [D.OURS]):
                head = f'{ALABEL[a]} · {PLABEL[P]} — pooled-β model tested at β = {b:g}'
                add('high_beta', kind, 'baseline', a, P, _path('high_beta', kind, 'baseline', f'{a}_{P}_b{b:.2f}.png'),
                    lambda p, v=v, kind=kind, a=a, P=P, head=head, defaults=defaults, extra=extra: sweep_figure(
                        v, kind, a, P, [D.OURS] + BASE_NAMES, p, f'{head}: MSE threshold {against(v, a, P)} '
                        f'({KLABEL[kind]})', note(kind, extra + RAPPOR_NOTE.get(P, '') + base_note(v, a, P)), ['epsilon', 'splits'], defaults))
                add('high_beta', kind, 'versions', a, P, _path('high_beta', kind, 'versions', f'{a}_{P}_b{b:.2f}.png'),
                    lambda p, v=v, kind=kind, a=a, P=P, head=head, defaults=defaults, extra=extra: sweep_figure(
                        v, kind, a, P, ['Pooled beta + fixed threshold', D.OURS], p, f'{head}: both thresholds ({KLABEL[kind]})',
                        note(kind, extra + RAPPOR_NOTE.get(P, '')), ['epsilon', 'splits'], defaults))
    if any(v is not None and len(v) for v in hb.values()):
        allhb = pd.concat([v for v in hb.values() if v is not None and len(v)])
        for kind in D.KINDS:
            for a, P in D.pairs(allhb, [D.OURS]):
                add('high_beta', kind, 'versions', a, P, _path('high_beta', kind, 'versions', 'by_beta', f'{a}_{P}.png'),
                    lambda p, kind=kind, a=a, P=P: by_beta_figure(views, kind, a, P, p))
    # transfer
    datasets = SEL.dataset or D.DATASETS
    v = views.get('main')
    if v is not None and len(v):
        ov_in, ov_cross = D.overall(v, 'in_dist'), D.overall(v, 'cross')
        for variant in D.VERSIONS:
            for a in D.ATTACKS:
                prots = [P for aa, P in D.pairs(v, [variant]) if aa == a and (not SEL.protocol or P in SEL.protocol)]
                if not prots:
                    continue
                add('transfer', None, None, a, None, _path('transfer', 'main', 'paired', f'{STEM[variant]}_{a}.png'),
                    lambda p, a=a, prots=prots, variant=variant: paired_figure(ov_in, ov_cross, a, prots, datasets, variant, p))
                add('transfer', None, None, a, None, _path('transfer', 'main', 'bars', f'{STEM[variant]}_{a}.png'),
                    lambda p, a=a, prots=prots, variant=variant: bars_figure(ov_in, ov_cross, a, prots, datasets, variant, p))
    for stem, X in XSECS.items():
        for cat, sub, he in ((stem, [], False), (f'{stem}_high_eps', ['high_eps'], True)):
            v = views.get(cat)
            if v is None or not len(v):
                continue
            for a, P in D.pairs(v, [X['primary']]):
                add('transfer', None, None, a, P, _path('transfer', stem, *sub, 'paired', f'{a}_{P}.png'),
                    lambda p, v=v, a=a, P=P, stem=stem, he=he: xsec_paired_figure(v, a, P, stem, p, he))
    return [f for f in figs if _wanted(*f[:5])]


def _ds_text():
    ds = SEL.dataset or D.DATASETS
    return ', '.join(DLABEL[x] for x in ds) if len(ds) > 1 else DLABEL[ds[0]] + ' only'


# ------------------------------------------------------------------ tables (markdown and CSV)
def fmt(col, x):
    if x is None or not np.isfinite(x):
        return '–'
    if col == 'flagged_pct':
        return f'{x:.2f}%'
    if col == 'mse':
        return f'{x:.2e}'
    return f'{x:.3f}' if col in ('f1', 'precision', 'recall') else f'{x:+.2f}'.replace('-', '−')


def md_table(head, rows):
    return '| ' + ' | '.join(head) + ' |\n|' + '|'.join(['---'] + ['---:'] * (len(head) - 1)) + '|\n' + \
        '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'


def cell_mean(ov, attack, protocol, variant, col):
    v = [ov_value(ov, attack, protocol, ds, variant, col) for ds in D.DATASETS]
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def _ref_cols(col):
    return ['No removal', 'Perfect removal'] if col in ('gain', 'igr', 'mse') else ['Perfect removal'] if col == 'flagged_pct' else []


def level_tables(v, ov, kind_label):
    """One table per metric: rows attack · protocol, columns the four versions and the references (mean of the
    three test datasets, each the overall of its 14 runs)."""
    out = []
    for col, _, _ in METRICS:
        cols = D.VERSIONS + TABLE_BASE + _ref_cols(col)
        rows = [[f'{ALABEL[a]} · {PLABEL[P]}'] + [fmt(col, cell_mean(ov, a, P, x, col)) for x in cols] for a, P in D.pairs(v, [D.OURS])]
        out.append(f'**{MLABEL[col]}, {kind_label}**\n\n' + md_table(['Attack · protocol'] + [SHORT.get(x, x) for x in cols], rows))
    return '\n'.join(out)


def beta_tables(v, kind, kind_label):
    """F1, flagged share, gain and IGR of the four versions at each test beta (epsilon 1, r' 4), with the baselines."""
    betas = [0.01, 0.05, 0.06, 0.08, 0.1, 0.2]
    out = []
    for col in ('f1', 'flagged_pct', 'gain', 'igr'):
        rows = []
        for a, P in D.pairs(v, [D.OURS]):
            s = D.sweep(v, kind, a, P, 'attacker_ratio')
            for x in D.VERSIONS + TABLE_BASE + (['No removal'] if col in LIM else ['Perfect removal'] if col == 'flagged_pct' else []):
                y = s[s.variant == x].set_index('attacker_ratio')
                if not len(y):
                    continue
                rows.append([f'{ALABEL[a]} · {PLABEL[P]} · {SHORT.get(x, x)}'] +
                            [fmt(col, float(y[col][np.isclose(y.index, b)].iloc[0])) if np.isclose(y.index, b).any() else '–' for b in betas])
        out.append(f'**{MLABEL[col]} by test β, {kind_label}** (ε = 1, r′ = 4; 3 runs per cell, one per dataset; 9 at β = 0.05)\n\n'
                   + md_table(['Attack · protocol · version'] + [f'β = {b:g}' for b in betas], rows))
    return '\n'.join(out)


def transfer_table(v, ov_in, ov_cross):
    """In-distribution -> cross-dataset per version, attack · protocol and test dataset."""
    out = []
    for col in ('f1', 'flagged_pct', 'gain', 'igr'):
        rows = []
        for x in D.VERSIONS:
            for a, P in D.pairs(v, [x]):
                cells = []
                for ds in D.DATASETS:
                    p, q = ov_value(ov_in, a, P, ds, x, col), ov_value(ov_cross, a, P, ds, x, col)
                    chg = f' ({100 * (q - p) / p:+.0f}%)'.replace('-', '−') if col == 'f1' and p >= 0.01 else ''
                    cells.append(f'{fmt(col, p)} → {fmt(col, q)}{chg}')
                rows.append([f'{SHORT[x]} · {ALABEL[a]} · {PLABEL[P]}'] + cells)
        out.append(f'**{MLABEL[col]}: in-distribution → cross-dataset model** (overall of the 14 held-out runs of the test dataset'
                   + ('; relative change in brackets where the in-distribution F1 is at least 0.01' if col == 'f1' else '') + ')\n\n'
                   + md_table(['Version · attack · protocol'] + [f'Tested on {DLABEL[ds]}' for ds in D.DATASETS], rows))
    return '\n'.join(out)


def xsec_table(v, kind, stem, col, high_eps=False):
    """One cross-section study: `col` at each test value of the held-out parameter per attack · protocol · version
    (high_eps: along epsilon 1, 2, 4, 6 on the higher-epsilon held-out runs)."""
    X = XSECS[stem]
    par, value, defaults = ('epsilon', None, HE_DEFAULTS) if high_eps else (X['par'], X['value'], None)
    rows, vals = [], set()
    per = {(a, P): D.sweep(v, kind, a, P, par, defaults) for a, P in D.pairs(v, [X['primary']])}
    for s in per.values():
        vals |= set(s[par].round(6))
    vals = sorted(vals)
    for (a, P), s in per.items():
        for x in X['models'] + [D.OURS] + TABLE_BASE + (['No removal'] if col in LIM else []):
            y = s[s.variant == x]
            if not len(y):
                continue
            rows.append([f'{ALABEL[a]} · {PLABEL[P]} · {SHORT.get(x, x)}'] +
                        [fmt(col, float(y[np.isclose(y[par], t)][col].mean())) if np.isclose(y[par], t).any() else '–' for t in vals])
    sym = S.PARAM_SYMBOL[par]
    head = [f'{sym} = {t:g}' + (' (trained)' if value is not None and np.isclose(t, value) else '') for t in vals]
    where = ' at ε = 1, 2, 4, 6 (higher-ε held-out runs, β = 0.05, r′ = 4)' if high_eps else ''
    return (f'**{MLABEL[col]} by test {sym}{where}, trained at {X["vlabel"]} only, {KLABEL[kind]} models**\n\n'
            + md_table(['Attack · protocol · version'] + head, rows))


def he_table(v, kind, col):
    """The four versions trained on the higher-epsilon design and the baselines at beta 0.05: `col` per epsilon."""
    eps = sorted(v.epsilon.unique())
    rows = []
    for a, P in D.pairs(v, [D.OURS]):
        x = D.sweep(v, kind, a, P, 'epsilon', HE_DEFAULTS)
        for name in D.VERSIONS + TABLE_BASE + (['No removal'] if col in LIM else ['Perfect removal'] if col == 'flagged_pct' else []):
            y = x[x.variant == name]
            rows.append([f'{ALABEL[a]} · {PLABEL[P]} · {SHORT.get(name, name)}'] +
                        [fmt(col, float(y[np.isclose(y.epsilon, e)][col].mean())) if np.isclose(y.epsilon, e).any() else '–' for e in eps])
    return (f'**{MLABEL[col]} at β = 0.05, r′ = 4, {KLABEL[kind]} models**\n\n'
            + md_table(['Attack · protocol · version'] + [f'ε = {e:g}' for e in eps], rows))


def hb_mean_table(views, kind, col, eps_range):
    """Pooled model and baselines: the mean of `col` over the epsilon points in eps_range (r' 4) at each test beta."""
    lo, hi = eps_range
    rows = []
    hb = {b: views.get(f'high_beta_b{b:.2f}') for b in [0.05] + D.HIGH_BETAS}
    hb[0.05] = pd.concat([x for x in (views.get('main'), hb[0.05]) if x is not None and len(x)], ignore_index=True)
    allhb = pd.concat([x for b, x in hb.items() if b != 0.05 and x is not None and len(x)])
    for a, P in D.pairs(allhb, [D.OURS]):
        per = {}
        for b, v in hb.items():
            x = D.sweep(v, kind, a, P, 'epsilon', {'attacker_ratio': b, 'splits': 4}) if v is not None and len(v) else None
            per[b] = x[(x.epsilon >= lo - 1e-9) & (x.epsilon <= hi + 1e-9)] if x is not None else None
        for name in ['Pooled beta + fixed threshold', D.OURS] + TABLE_BASE + \
                (['No removal'] if col in LIM else ['Perfect removal'] if col == 'flagged_pct' else []):
            rows.append([f'{ALABEL[a]} · {PLABEL[P]} · {SHORT.get(name, name)}'] +
                        [fmt(col, float(x[x.variant == name][col].mean())) if x is not None and (x.variant == name).any() else '–'
                         for x in per.values()])
    return (f'**{MLABEL[col]}, mean over ε {lo:g} to {hi:g} (r′ = 4), {KLABEL[kind]} models**\n\n'
            + md_table(['Attack · protocol · version'] + [f'β = {b:g}' for b in hb], rows))


def write_tables(views):
    """CSV tables behind the figures and the README tables."""
    T = os.path.join(OUT, 'tables')
    os.makedirs(T, exist_ok=True)
    written = []

    def save(frame, name):
        frame.to_csv(os.path.join(T, name), index=False)
        written.append(name)
    v = views['main']
    save(D.overall(v, 'in_dist'), 'overall_in_dist.csv')
    save(D.overall(v, 'cross'), 'overall_cross.csv')
    for kind in D.KINDS:
        for par in PARS3:
            save(pd.concat([D.sweep(v, kind, a, P, par).assign(attack=a, protocol=P) for a, P in D.pairs(v)]), f'sweep_{par}_{kind}.csv')
        for stem, X in XSECS.items():
            x = views.get(stem)
            if x is not None and len(x):
                save(pd.concat([D.sweep(x, kind, a, P, q).assign(attack=a, protocol=P, sweep=q)
                                for a, P in D.pairs(x, [X['primary']]) for q in PARS3]), f'cross_sec_{stem}_{kind}.csv')
            x = views.get(f'{stem}_high_eps')
            if x is not None and len(x):
                save(pd.concat([D.sweep(x, kind, a, P, 'epsilon', HE_DEFAULTS).assign(attack=a, protocol=P, sweep='epsilon')
                                for a, P in D.pairs(x, [X['primary']])]), f'cross_sec_{stem}_high_eps_{kind}.csv')
        x = views.get('high_eps')
        frames = []
        if x is not None and len(x):
            frames += [D.sweep(x, kind, a, P, q).assign(attack=a, protocol=P, setting='higheps', sweep=q)
                       for a, P in D.pairs(x) for q in PARS3]
        for b in [0.05] + D.HIGH_BETAS:
            x = views.get(f'high_beta_b{b:.2f}')
            if x is not None and len(x):
                frames += [D.sweep(x, kind, a, P, q, {'epsilon': 1.0, 'attacker_ratio': b, 'splits': 4})
                           .assign(attack=a, protocol=P, setting=f'beta {b:g}', sweep=q) for a, P in D.pairs(x) for q in ('epsilon', 'splits')]
        if frames:
            save(pd.concat(frames), f'high_beta_eps_sweeps_{kind}.csv')
    return written


# ------------------------------------------------------------------ README
def _links(pairs, fmt_link):
    return ' · '.join(f'[{ALABEL[a]} · {PLABEL[P]}]({fmt_link(a, P)})' for a, P in pairs)


def _figure_index(views):
    out = []

    def block(title, folder, pairs, name=lambda a, P: f'{a}_{P}.png'):
        if not pairs:
            return
        out.append(f'**{title}**\n')
        for kind in D.KINDS:
            for compare in ('baseline', 'versions'):
                out.append(f'- `{folder}/{kind}/{compare}/` ({KLABEL[kind]}, {compare}): '
                           + _links(pairs, lambda a, P: f'{folder}/{kind}/{compare}/{name(a, P)}'))
        out.append('')
    v = views['main']
    out.append('**Main design (ε ≤ 1): `in_dist/`, `cross/`**\n')
    for kind in D.KINDS:
        for compare in ('baseline', 'versions'):
            out.append(f'- `{kind}/{compare}/`: ' + _links(D.pairs(v, [D.OURS]), lambda a, P: f'{kind}/{compare}/{a}_{P}.png'))
    out.append('')
    for stem, X in XSECS.items():
        x = views.get(stem)
        block(f'Cross-section, trained at {X["vlabel"]} only: `{XSEC}/{stem}/`', f'{XSEC}/{stem}',
              D.pairs(x, [X['primary']]) if x is not None else [])
        x = views.get(f'{stem}_high_eps')
        block(f'Cross-section, trained at {X["vlabel"]} only, tested at ε = 1, 2, 4, 6: `{XSEC}/{stem}/high_eps/`',
              f'{XSEC}/{stem}/high_eps', D.pairs(x, [X['primary']]) if x is not None and len(x) else [])
    x = views.get('high_eps')
    block('Higher ε, models trained on the ε = 1, 2, 4, 6 design: `high_eps/`', 'high_eps',
          D.pairs(x, [D.OURS]) if x is not None and len(x) else [])
    for b in D.HIGH_BETAS:
        x = views.get(f'high_beta_b{b:.2f}')
        block(f'Higher β = {b:g}: `high_beta/`', 'high_beta', D.pairs(x, [D.OURS]) if x is not None and len(x) else [],
              lambda a, P, b=b: f'{a}_{P}_b{b:.2f}.png')
    hb_pairs = sorted({p for b in D.HIGH_BETAS for p in (D.pairs(views[f'high_beta_b{b:.2f}'], [D.OURS])
                       if views.get(f'high_beta_b{b:.2f}') is not None and len(views[f'high_beta_b{b:.2f}']) else [])})
    if hb_pairs:
        out.append('**Higher β, one line per test β (pooled β, MSE threshold; colour = test β, not a method): '
                   '`high_beta/<kind>/versions/by_beta/`**\n')
        for kind in D.KINDS:
            out.append(f'- `high_beta/{kind}/versions/by_beta/` ({KLABEL[kind]}): '
                       + _links(hb_pairs, lambda a, P: f'high_beta/{kind}/versions/by_beta/{a}_{P}.png'))
        out.append('')
    out.append('**Transfer to an unseen dataset: `transfer/`**\n')
    out.append('- `transfer/main/paired/` and `transfer/main/bars/` (one figure per version and attack):')
    for variant in D.VERSIONS:
        for a in D.ATTACKS:
            if any(aa == a for aa, _ in D.pairs(v, [variant])):
                out.append(f'  - {SHORT[variant]}, {ALABEL[a]}: [paired dots](transfer/main/paired/{STEM[variant]}_{a}.png) · '
                           f'[bars](transfer/main/bars/{STEM[variant]}_{a}.png)')
    for stem, X in XSECS.items():
        for cat, sub in ((stem, ''), (f'{stem}_high_eps', 'high_eps/')):
            x = views.get(cat)
            if x is not None and len(x):
                out.append(f'- `transfer/{stem}/{sub}paired/`: '
                           + _links(D.pairs(x, [X['primary']]), lambda a, P: f'transfer/{stem}/{sub}paired/{a}_{P}.png'))
    return '\n'.join(out)


def _legend_table():
    names = {'o': 'circle', '^': 'triangle up', 'D': 'diamond', 'v': 'triangle down', 's': 'square', 'x': 'cross', '': 'none'}
    lines = {'-': 'solid', '--': 'dashed', '-.': 'dash-dot'}
    colour = {S.BLUE: 'blue', S.SKY: 'sky blue', S.VERMILLION: 'vermillion', S.TAN: 'tan', S.PURPLE: 'purple', S.PINK: 'pink',
              S.DARK_RED: 'dark red', S.ORANGE: 'orange', S.GREEN: 'green', S.GREY: 'grey', S.BLACK: 'black'}
    rows = []
    for m, st in S.METHODS.items():
        ls = lines[st['ls']] if isinstance(st['ls'], str) else ('dotted' if st['ls'][1][0] <= 1 else 'long dashes')
        rows.append([st['label'], f'{colour[st["color"]]} `{st["color"]}`', ls,
                     names[st['marker']] + ('' if not st['marker'] or m in S.REFERENCES else ', filled' if st['filled'] else ', open')])
    return md_table(['Method', 'Colour', 'Line', 'Marker'], rows).replace('---:', '---')


def _tree():
    return '''```
mse_threshold_scaling_study/
├── README.md
├── in_dist/                        main design (ε ≤ 1), in-distribution models
│   ├── baseline/                   our detector vs MLP, FIAD and Diffstats
│   └── versions/                   our four model versions
├── cross/                          main design, cross-dataset models
│   ├── baseline/
│   └── versions/
├── cross_sec_eps_beta/
│   ├── fixed_eps/                  model trained at ε = 1 only
│   │   ├── in_dist/{baseline,versions}/
│   │   ├── cross/{baseline,versions}/
│   │   └── high_eps/               the same model tested at ε = 1, 2, 4, 6
│   │       ├── in_dist/{baseline,versions}/
│   │       └── cross/{baseline,versions}/
│   └── fixed_beta/                 model trained at β = 0.05 only (same sub-tree)
├── high_eps/                       models trained on the ε = 1, 2, 4, 6 design
│   ├── in_dist/{baseline,versions}/
│   └── cross/{baseline,versions}/
├── high_beta/                      pooled model at β = 0.10, 0.15, 0.20 (written when results/high_beta_sweep is present)
│   ├── in_dist/{baseline,versions}/  versions/by_beta/: one line per test β
│   └── cross/{baseline,versions}/
├── transfer/                      in-distribution → cross-dataset model
│   ├── main/{paired,bars}/
│   ├── fixed_eps/paired/, fixed_eps/high_eps/paired/
│   └── fixed_beta/paired/, fixed_beta/high_eps/paired/
└── tables/                         CSV behind every figure, coverage audit, figure manifest
```'''


def write_readme(views, raw, audit, tables, n_figures):
    v = views['main']
    ov_in, ov_cross = D.overall(v, 'in_dist'), D.overall(v, 'cross')
    src = D.available_sources()
    nref = v[v.variant == 'No removal'].drop_duplicates(D.KEY + ['seed', 'src'])
    by_src = nref.groupby('src').size().to_dict()
    src_pairs = lambda s: ', '.join(f'{PLABEL[P]} ({ALABEL[a]})' for a, P in D.pairs(nref[nref.src == s]))
    sep_rows = audit['population']
    xsec_blocks = []
    for stem, X in XSECS.items():
        x, xh = views.get(stem), views.get(f'{stem}_high_eps')
        if x is None or not len(x):
            continue
        tabs = [xsec_table(x, kind, stem, col) for col in ('f1', 'igr') for kind in D.KINDS]
        if xh is not None and len(xh):
            tabs += [xsec_table(xh, kind, stem, col, high_eps=True) for col in ('f1', 'igr') for kind in D.KINDS]
        xsec_blocks.append(f'### Trained at {X["vlabel"]} only\n\nTrained on {X["trained_on"]}. CSV: '
                           f'[`tables/cross_sec_{stem}_in_dist.csv`](tables/cross_sec_{stem}_in_dist.csv), '
                           f'[`tables/cross_sec_{stem}_cross.csv`](tables/cross_sec_{stem}_cross.csv)'
                           + (f', [`tables/cross_sec_{stem}_high_eps_in_dist.csv`](tables/cross_sec_{stem}_high_eps_in_dist.csv), '
                              f'[`tables/cross_sec_{stem}_high_eps_cross.csv`](tables/cross_sec_{stem}_high_eps_cross.csv)'
                              if xh is not None and len(xh) else '') + '.\n\n' + '\n'.join(tabs))
    he = views.get('high_eps')
    he_tabs = '\n'.join(he_table(he, kind, col) for col in ('f1', 'flagged_pct', 'gain', 'igr') for kind in D.KINDS) \
        if he is not None and len(he) else '_No scored runs on this machine._'
    has_hb = any(views.get(f'high_beta_b{b:.2f}') is not None and len(views.get(f'high_beta_b{b:.2f}')) for b in D.HIGH_BETAS)
    hb_tabs = '\n'.join(hb_mean_table(views, 'in_dist', col, rng) for col in ('f1', 'flagged_pct', 'gain', 'igr')
                        for rng in ((0.1, 1.0), (1.5, 3.0))) if has_hb else \
        '_`results/high_beta_sweep/` is not on this machine: no higher-β figure or table (see "Missing or unsupported")._'
    mlp_state = '' if src['mlp'][1] else 'Its runs are **not on this machine yet**, so no figure or table shows it.'
    text = f'''# MSE threshold and scaling study (frequency oracles): experiment index

Central index of the study: what was run, how to read every figure, where the numbers are, what is missing.
{n_figures} figures; every one is regenerated by one command (see [Regenerating](#regenerating)).

## 1. Purpose

A local-differential-privacy frequency oracle receives perturbed reports from n = 500,000 users; a share β of them
are fake users who promote r = 10 target items. The study measures how well an FT-Transformer that scores each
report, followed by a cutoff chosen for **utility** (the mean squared error of the target items after removal),
removes the fake users, against an **MLP** trained the same way and the published detectors **FIAD** and
**Diffstats**, on five protocols and Bloom-filter RAPPOR, two attacks and three datasets. It asks three things:

1. Which training set and which cutoff rule work best (the four **versions**)?
2. How does the best version compare with an MLP, FIAD and Diffstats (**baseline** comparisons)?
3. How far does a model reach outside what it was trained on: an unseen dataset (**cross-dataset**), an unseen ε or
   β (**cross-section** studies), ε up to 6 (**higher ε**) and β up to 0.20 at every ε (**higher β**)?

## 2. Directory structure

{_tree()}

**`baseline/` versus `versions/`.** A `baseline/` figure holds exactly one model of ours, always with the MSE
threshold, against the MLP, FIAD and Diffstats. A `versions/` figure holds our model versions against each other and no
baseline. Both carry *no removal* and *perfect removal* in the recovery rows (gain, IGR, MSE) and perfect
removal in the flagged-share row. The model of a `baseline/` figure is the model its folder is about: pooled β in
the main, higher-ε and higher-β folders; the model trained at ε = 1 only in `fixed_eps/`; the model trained at
β = 0.05 only in `fixed_beta/`.

`in_dist/` = models trained on other runs of the test dataset. `cross/` = models trained on the other two datasets,
with every cutoff chosen on validation runs of those two; scored on the same held-out runs. FIAD and Diffstats do
not train, so the same rows appear in both; the MLP is trained per folder like our model.

## 3. Method

### Protocols, attacks, datasets

| | |
|---|---|
| Protocols | OUE, HST-User, OLH-User, OLH-Server, HST-Server (`-User` = the user perturbs, `-Server` = the server picks the hash / seed); Bloom-filter RAPPOR (d = 256, B = 128, h = 2, C = 8, f = 0.5, p and q resolved per ε; target block F5) in every category; ε = 6 is infeasible for it |
| Attacks | MGA-A (fake users report their targets) and APA (fake reports match the genuine support-count histogram; S-APA on OLH-Server). HST-Server has MGA-A only: the generator has no APA for it |
| Datasets | Zipf (synthetic, domain 1,024), Emoji (domain 1,496), Fire (domain 296); every run draws 500,000 users. RAPPOR runs restrict each dataset to its first 256 items (the RAPPOR dictionary), so their populations differ from the other protocols' |
| Targets | r = 10 target items per run; a fake user supports r′ of them |

### Parameter grids (actual stored values; one held-out run per dataset and setting)

| Design | ε sweep (β = 0.05, r′ = 4) | β sweep (ε = 1, r′ = 4) | r′ sweep (ε = 1, β = 0.05) | Settings |
|---|---|---|---|---:|
| Main (ε ≤ 1) | 0.1, 0.2, 0.4, 0.6, 0.8, 1 | 0.01, 0.05, 0.06, 0.08, 0.10, 0.20 | 2, 4, 6, 8 | 14 |
| Higher ε | 1, 2, 4, 6 | 0.01, 0.05, 0.06, 0.08, 0.10, 0.20 | 2, 4, 6, 8 | 12 |
| Higher β | 0.1 … 1, 1.5, 2, 2.5, 3 at each β ∈ {{0.10, 0.15, 0.20}}; 1.5 … 3 at β = 0.05 | – | 2, 4, 6, 8 at each β ∈ {{0.10, 0.15, 0.20}} | 43 |

The default point (ε = 1, β = 0.05, r′ = 4) belongs to all three sweeps and is one run. r is 10 everywhere.

### Training and validation

- Features per report: block_projection, block_overlap, one_deviation, excess_share (four features, unscaled, one
  z-score fitted on the training rows). Model: FT-Transformer (token size 64, 8 heads, 3 blocks).
- Runs are simulated per setting and split by role: training, validation, utility-validation and held-out test.
  A held-out run is never a training, validation or calibration run of the model scored on it.
- In-distribution model: trained on training runs of the test dataset. Cross-dataset model: trained on the other
  two datasets. One model per protocol, attack, dataset and kind.
- Test prevalence is the natural one: a held-out run holds β × 500,000 fake users, nothing is re-balanced.

### MSE-based threshold selection

For a model, the **MSE threshold** is the probability cutoff that leaves the lowest mean squared error of the 10
target items (estimated frequency after removing the flagged reports against the true frequency among the genuine
users) on validation runs of the model's own training settings, every run counting once. It is chosen once and
frozen: no test run, test label, test β or test target set is used for any cutoff. The **fixed threshold** is the
conventional alternative: best validation F1 for the fixed-β model, probability 0.5 for the pooled-β and the
ε = 1 models.

### Model versions

| Version | Trained on | Cutoff | Where |
|---|---|---|---|
| **Pooled β, MSE threshold** (our detector) | all 14 settings (β 0.01 to 0.20) | MSE, validation runs of all 14 settings | every `baseline/` of the main, higher-ε and higher-β folders; every `versions/` |
| Pooled β, fixed threshold | all 14 settings | probability 0.5 | `versions/` |
| Fixed β, MSE threshold (= trained at β = 0.05 only) | the 9 settings at β = 0.05 | MSE, validation runs at β = 0.05 | `versions/`; `fixed_beta/` |
| Fixed β, fixed threshold | the 9 settings at β = 0.05 | best validation F1 | `versions/`; `fixed_beta/` |
| Trained at ε = 1 only, MSE threshold | the 9 settings at ε = 1 | MSE, validation runs of its 9 settings | `fixed_eps/` |
| Trained at ε = 1 only, fixed threshold | the 9 settings at ε = 1 | probability 0.5 | `fixed_eps/` |

In `high_eps/` the same four versions are trained again on the higher-ε design (pooled: its 12 settings; fixed β:
its 7 settings at β = 0.05). Other variants of the threshold and scaling study (three features, per-run scaling, IGR
cutoff) have their own figure set in `../threshold_and_scaling_study/` and are not part of this one.

### MLP

A multi-layer perceptron (hidden layers 64, 32, 16; batch normalisation, LeakyReLU, dropout 0.2) in place of the
FT-Transformer, everything else equal (`attacker_detector/frequency_oracles/studies/mlp_baseline/study.py`): the same four
features, training runs and rows, z-score, batch size, learning rate and early stopping; the same MSE-threshold rule on
the same validation runs; the same held-out users. The optimizer is the project's default for each network (Adam for
the MLP, AdamW with a cosine schedule for the FT-Transformer). The MLP of a figure is trained on the settings of the
model it stands next to: all settings, β = 0.05 only, or ε = 1 only. {mlp_state}

### FIAD and Diffstats

Both are the detectors of Li et al., "Mitigating Data Poisoning Attacks to Local Differential Privacy" (CCS 2025),
ported step for step from the authors' code (`attacker_detector/frequency_oracles/baselines/diffstats.py`, `attacker_detector/frequency_oracles/baselines/fiad.py`) and run
on the whole support matrix of a held-out run; neither is trained and neither sees the labels.

- **Diffstats** compares the histogram of how many items each user supports with the binomial count genuine users
  would produce, and removes the users behind the largest discrepancies who also support the most-supported items,
  keeping the removal whose cleaned histogram fits the binomial best.
- **FIAD** mines itemsets of 4 to 12 items that co-occur in reports more often than independent perturbation allows
  and flags every user whose report supports one of them. One deliberate change from upstream: users are cut into
  the mining chunks in a seeded random order, because in row order the last chunk holds only fake users.
- **On Bloom-filter RAPPOR** (not covered by Li et al.) both are used unchanged on the closest equivalent of what they
  read elsewhere (`attacker_detector/frequency_oracles/baselines/rappor_inputs.py`): a report supports an item when
  every Bloom position of the item in the user's cohort is 1 (OLH's rule for a Bloom filter); Diffstats' count is the
  report's number of one bits, compared with Binomial(B, E[K] / B), because that is the count MGA-A and APA set, as
  the number of supported items is under OUE; FIAD's q is the mean support rate of an item the user does not hold.
- **No removal** keeps every report (the attack itself); **perfect removal** drops exactly the fake users.

### Metrics

Every value is the mean of per-run values; fake users are the positive class; a run in which nobody is flagged
counts with precision 0. Definitions are the same for every method.

- **F1, precision, recall** of the flagged users (axes 0 to 1).
- **% of all users flagged** = flagged users ÷ 500,000. Perfect removal flags exactly β.
- **Gain G** = Σ over the 10 target items of (estimated frequency after removal − true frequency among the genuine
  users). Signed: 0 = no attack effect left, positive = attack effect remains, negative = genuine supporters removed.
- **IGR** = G ÷ (β × r): the gain as a share of the attack's intended shift. Signed, with a zero line; **closer to
  zero is better, a lower signed value is not**. Values beyond ±3 are drawn at the edge with their value written.
- **MSE of the target items** = mean over the 10 targets of (estimated − true frequency)², after removal. Log axis
  (a value of exactly 0 would be drawn at the bottom and labelled 0; none occurs).

## 4. Reading the figures

Sweep figures: one per attack and protocol; rows = the seven metrics, columns = the sweeps (ε, test β, r′), the
other two parameters at their default. A marker sits at every evaluated point, nothing is interpolated beyond the
connecting line. Cross-section figures add a dotted vertical line at the training value. Figures of a single sweep
(ε = 1, 2, 4, 6) lay the metrics out two panels wide.

### Colour and marker legend (the same in every figure)

{_legend_table()}
Solid line with filled marker = MSE threshold; dashed line with open marker = fixed threshold. Style source:
[`scripts/plots/study_style.py`](../../../../scripts/plots/study_style.py). In transfer figures the open circle is the
in-distribution model and the filled dot the cross-dataset model, both in the model's colour.

## 5. Figure index

{_figure_index(views)}

What each transfer folder shows:

- `transfer/main/paired/<version>_<attack>.png`: one row per protocol and test dataset, the overall of the 14 held-out
  runs of that dataset. How much does a version lose on a dataset it never saw?
- `transfer/main/bars/<version>_<attack>.png`: the same values as bars (light = in-distribution, full = cross-dataset);
  a percentage marks a change of F1 of 0.03 or more.
- `transfer/<study>/paired/<attack>_<protocol>.png`: the cross-section model, one row per version and test value of its
  held-out parameter (mean of the three datasets); last group = the pooled-β model. Does a model trained at one value
  lose more than the pooled model when the test dataset is unseen, and does that depend on the test value?
- `transfer/<study>/high_eps/paired/`: the same at ε = 1, 2, 4, 6.

## 6. Data sources

| Source | Run directory | Supplies |
|---|---|---|
| Main run | `results/mse_threshold_scaling_study/` | {src_pairs('main')}: models, Diffstats ({by_src.get('main', 0)} held-out runs) |
| FIAD of the main run | `results/threshold_and_scaling_study/baseline_runs/` | FIAD on a new simulation of those held-out runs |
| OLH-User run | `results/olh_user_mse_threshold_study/` | {src_pairs('olh_user')}: models, Diffstats, FIAD ({by_src.get('olh_user', 0)} runs) |
| FIAD at r′ = 8, corrected | `results/threshold_and_scaling_study/baseline_runs_shuffled/` | {'FIAD with shuffled mining chunks on the r′ = 8 held-out runs; replaces those rows of the line above' if src['main_fiad_redo'][1] else '**not on this machine**'} |
| Re-simulation | `results/hst_user_olh_server_apa_mse_threshold_study/` | {src_pairs('resim')}: every run simulated again, all models trained again, Diffstats, FIAD ({by_src.get('resim', 0)} runs); replaces the main run for these pairs |
| Re-simulation, exact FIAD | `results/oue_olh_server_resim_mse_threshold_study/` | {(src_pairs('resim_oue') + ': every run simulated again with FIAD flagged on the same reports, all models trained again, Diffstats (' + str(by_src.get('resim_oue', 0)) + ' runs); replaces the main run for these pairs') if src['resim_oue'][1] else '**not on this machine**'} |
| ε = 1 model | `results/fixed_eps_mse_threshold_study/` | the model trained at ε = 1 only for the other pairs, Diffstats |
| Higher ε | `results/eps_1_2_4_6_mse_threshold_study/` | models trained on the ε = 1, 2, 4, 6 design, Diffstats, FIAD (ε sweep) |
| Bloom-filter RAPPOR | `results/rappor_f5_mse_threshold_study/` | {(src_pairs('rappor') + ': models, target block F5 (' + str(by_src.get('rappor', 0)) + ' runs)') if src['rappor'][1] else '**not on this machine** (`VARIANT=F5 bash scripts/frequency_oracles/run_rappor_study.sh main`)'} |
| Bloom-filter RAPPOR, cross-section at higher ε | `results/rappor_f5_cross_section_high_eps/` | {'the ε-1, fixed-β and pooled-β models of the RAPPOR run on its higher-ε held-out runs' if src['xsec_he_rappor'][1] else '**not on this machine** (`bash scripts/frequency_oracles/run_rappor_study.sh cross_section_high_eps`)'} |
| Bloom-filter RAPPOR, higher β | `results/rappor_f5_high_beta_sweep/` | {'its pooled-β model at β 0.10, 0.15, 0.20' if src['high_beta_rappor'][1] else '**not on this machine** (`bash scripts/frequency_oracles/run_rappor_study.sh high_beta`)'} |
| Bloom-filter RAPPOR, higher ε | `results/rappor_f5_eps_1_2_4_mse_threshold_study/` | {'Bloom-filter RAPPOR (MGA-A and APA): models trained on the ε = 1, 2, 4 design, target block F5' if src['rappor_higheps'][1] else '**not on this machine**'} |
| FIAD and Diffstats on RAPPOR | `results/rappor_f5_threshold_study/`, `results/rappor_f5_eps_1_2_4_threshold_study/`, `results/rappor_f5_high_beta_sweep/`, each `baseline_runs/` | {'both detectors on the reports of the RAPPOR held-out runs, drawn again from their seeds' if all(src[k][1] for k in ('rappor_baselines', 'rappor_higheps_baselines', 'rappor_high_beta_baselines')) else '**not complete on this machine** (`bash scripts/frequency_oracles/run_rappor_study.sh baselines`)'} |
| MLP | `results/mlp_baseline/` | {'an MLP next to every model of a `baseline/` figure' if src['mlp'][1] else '**not on this machine** (`bash scripts/frequency_oracles/run_mlp_baseline.sh`)'} |
| FIAD of the higher-ε β and r′ sweeps | `results/eps_1_2_4_6_threshold_study/baseline_runs/` | {'FIAD on a new simulation of those held-out runs' if src['higheps_fiad'][1] else '**not on this machine**'} |
| Cross-section at higher ε | `results/cross_section_high_eps/` | the ε ≤ 1 models scored on the higher-ε held-out runs |
| Cross-section at higher ε, exact-FIAD models | `results/cross_section_high_eps_resim_oue/` | {'the models of the exact-FIAD re-simulation on the higher-ε held-out runs; replaces the line above for its pairs' if src['xsec_he_resim_oue'][1] else '**not on this machine** (`bash scripts/frequency_oracles/run_mse_study_missing.sh resim_high_eps`): the higher-ε figures of OUE and OLH-Server (MGA-A) show the earlier models of these pairs'} |
| Higher β | `results/high_beta_sweep/` | {'pooled model at β 0.10, 0.15, 0.20' if src['high_beta'][1] else '**not on this machine**'} |

### Populations

Two results are on the **same held-out population** when they come from the same simulated run: same configuration
and seed and the same no-removal IGR to 1e-9. A baseline is drawn for a model only from rows matched on the complete
configuration key (attack, dataset, protocol, ε, β, r, r′, seed); rows of different populations are never averaged
together. A second simulation of a run keeps the users' items, the target set and the seed, but for
{sep_rows['pairs_text']} it draws other perturbation noise, so the no-removal IGR of the two simulations
differs slightly (by at most {sep_rows['nd_max']:.3f}); for the other pairs a second simulation reproduces the run exactly.

Consequences (listed in the audit; the figures carry no mark):

- FIAD of the main run was flagged later, on a new simulation of the held-out runs (the stored runs do not keep
  the report matrix). For {sep_rows['pairs_text']} that is not the models' population, so the ε ≤ 1 figures of these
  pairs use the exact-FIAD re-simulation (`results/oue_olh_server_resim_mse_threshold_study/`: FIAD flagged on the same
  reports as the models) wherever it is on this machine. Diffstats is always on the identical population.
- {sep_rows['incompatible_text']}
{f"- The ε = 1 model of {sep_rows['fixed_eps_text']} was scored on its own simulation of the held-out runs; in its `versions/` figures the pooled-β reference curve of those pairs comes from the main run." if sep_rows['fixed_eps_text'] != 'no pair' else ''}
- Measured size of the effect: Diffstats flagged on two simulations of the same runs differs in F1 by
  {sep_rows['f1_mean']:.4f} on average per run (largest {sep_rows['f1_max']:.3f}) and in IGR by {sep_rows['igr_mean']:.3f}
  on average ([`tables/baseline_population_check.csv`](tables/baseline_population_check.csv)).

## 7. Coverage audit

[`tables/experiment_coverage.csv`](tables/experiment_coverage.csv): one row per category, evaluation setting, attack,
dataset, protocol, method, ε, β, r and r′ (one held-out run), with its status, source, population, reason and the
per-run value of every metric in its own column.
[`tables/missing_experiments.csv`](tables/missing_experiments.csv): everything that is not plainly available, grouped,
with the reason and the launch command. [`tables/figure_manifest.csv`](tables/figure_manifest.csv): every curve of
every figure with its colour. [`tables/verification.md`](tables/verification.md): the checks of the last build.

{audit['summary_md']}

### Missing or unsupported

{audit['missing_md']}

Launcher for the missing runs (foreground, resumable; one part per gap):

```bash
bash scripts/frequency_oracles/run_mse_study_missing.sh olh_user        # OLH-User models again (FIAD with shuffled chunks) + their scoring at ε = 1, 2, 4, 6
bash scripts/frequency_oracles/run_mse_study_missing.sh fiad_r8         # FIAD at r′ = 8 again with shuffled chunks (main run)
bash scripts/frequency_oracles/run_mse_study_missing.sh high_beta       # the higher-β sweep
bash scripts/frequency_oracles/run_mse_study_missing.sh high_eps_fiad   # optional: FIAD on the β and r′ sweeps of the higher-ε design
bash scripts/frequency_oracles/run_mse_study_missing.sh exact_fiad      # optional: OUE and OLH-Server (MGA-A) simulated again with FIAD
                                                      # flagged at simulation time, models trained again on those runs
```

## 8. Tables

CSV: {', '.join(f'[`{t}`](tables/{t})' for t in tables)}.

Mean of the three test datasets, each the overall of its 14 held-out runs ("overall" = 9 runs at β = 0.05 and one each
at β 0.01, 0.06, 0.08, 0.10, 0.20).

### Main design, in-distribution models

{level_tables(v, ov_in, 'in-distribution models')}
### Main design, cross-dataset models

{level_tables(v, ov_cross, 'cross-dataset models')}
### Along the test β (in-distribution models)

{beta_tables(v, 'in_dist', 'in-distribution models')}
### Transfer: in-distribution → cross-dataset

{transfer_table(v, ov_in, ov_cross)}
## 9. Cross-section studies

A model is trained at ONE value of a parameter and tested along the sweeps, so every other value of that parameter
is unseen in training and in the choice of the cutoff. Same features, training procedure and budget as the other
models (for the ε = 1 model the budget is lowered to what its 9 settings can supply with equal rows per setting).
At ε = 1, 2, 4, 6 the same models, at the same frozen thresholds, are scored on the held-out runs of the higher-ε
study (`scripts/frequency_oracles/run_cross_section_high_eps.sh`); this differs from `high_eps/`, where the models are trained on the
higher-ε design itself.

{chr(10).join(xsec_blocks)}
## 10. Higher ε and higher β

### Higher ε: the four versions trained and tested on the ε = 1, 2, 4, 6 design

Source: `results/eps_1_2_4_6_mse_threshold_study/` (`scripts/frequency_oracles/run_high_eps_study.sh`). FIAD was flagged on the ε-sweep
held-out runs only, Diffstats on every held-out run. CSV:
[`tables/high_beta_eps_sweeps_in_dist.csv`](tables/high_beta_eps_sweeps_in_dist.csv),
[`tables/high_beta_eps_sweeps_cross.csv`](tables/high_beta_eps_sweeps_cross.csv).

{he_tabs}
### Higher β: the pooled model at β = 0.10, 0.15, 0.20

Source: `results/high_beta_sweep/` (`scripts/frequency_oracles/run_high_beta_study.sh`): no model trained, the pooled-β model at its
frozen thresholds on new held-out runs.

{hb_tabs}

## Regenerating

Plotting reads only the unpacked run directories under `results/`; it never simulates or trains.

```bash
python scripts/plots/make_mse_study_figures.py                       # every figure, table, audit, this README
python scripts/plots/make_mse_study_figures.py --audit-only          # coverage audit and checks only
python scripts/plots/make_mse_study_figures.py --readme-only         # tables, audit, README; no figure
python scripts/plots/make_mse_study_figures.py --category fixed_eps --kind cross --compare baseline
python scripts/plots/make_mse_study_figures.py --attack apa --protocol OLH_User
python scripts/plots/make_mse_study_figures.py --metric f1 igr --sweep attacker_ratio   # -> <name>__f1-igr__attacker_ratio.png
python scripts/plots/make_mse_study_figures.py --dataset zipf                           # -> by_dataset/zipf/...
```

Options: `--category` (main, fixed_eps, fixed_beta, cross_section, high_eps, high_beta, transfer), `--kind` (in_dist,
cross), `--compare` (baseline, versions), `--attack`, `--protocol`, `--sweep` (epsilon, attacker_ratio, splits),
`--metric` (f1, precision, recall, flagged_pct, gain, igr, mse), `--dataset` (zipf, emoji, fire). The figures before
this layout are kept in `../archive/mse_threshold_scaling_study_before_seaborn_reorganization/`.
'''
    with open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8') as fh:
        fh.write(text)


# ------------------------------------------------------------------ main
def main(argv=None):
    global SEL
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir', nargs='?', default=D.MAIN_RUN, help='the main run directory (default results/mse_threshold_scaling_study)')
    ap.add_argument('--category', nargs='+', choices=['main', 'fixed_eps', 'fixed_beta', 'cross_section', 'fixed_eps_high_eps', 'fixed_beta_high_eps',
                                                      'high_eps', 'high_beta', 'transfer'])
    ap.add_argument('--kind', nargs='+', choices=D.KINDS)
    ap.add_argument('--compare', nargs='+', choices=['baseline', 'versions'])
    ap.add_argument('--attack', nargs='+', choices=D.ATTACKS)
    ap.add_argument('--protocol', nargs='+', choices=D.ALL_PROTOCOLS)
    ap.add_argument('--dataset', nargs='+', choices=D.DATASETS)
    ap.add_argument('--sweep', nargs='+', choices=PARS3)
    ap.add_argument('--metric', nargs='+', choices=[m for m, _, _ in METRICS])
    ap.add_argument('--audit-only', action='store_true', help='coverage audit and checks, no figure, table or README')
    ap.add_argument('--readme-only', action='store_true', help='tables, audit and README, no figure')
    SEL = ap.parse_args(argv)
    if SEL.dataset:
        SEL.dataset = [d for d in D.DATASETS if d in SEL.dataset]
    partial = any([SEL.category, SEL.kind, SEL.compare, SEL.attack, SEL.protocol, SEL.dataset, SEL.sweep, SEL.metric])
    raw = D.load_raw(SEL.run_dir.rstrip('/'))
    full_views = {c: D.view(raw, c) for c in D.CATEGORIES}
    views = {c: (x[x.dataset_type.isin(SEL.dataset)] if SEL.dataset else x) for c, x in full_views.items()}
    os.makedirs(os.path.join(OUT, 'tables'), exist_ok=True)
    manifest_path = os.path.join(OUT, 'tables', 'figure_manifest.csv')
    n = 0
    if not (SEL.audit_only or SEL.readme_only):
        figs = figure_list(views)
        print(f'{len(figs)} figures to draw')
        for i, (cat, kind, compare, a, P, path, draw) in enumerate(figs, 1):
            draw(path)
            if i % 20 == 0 or i == len(figs):
                print(f'  {i}/{len(figs)}  {os.path.relpath(path, OUT)}', flush=True)
        n = len(figs)
        m = pd.DataFrame(S.manifest())
        if len(m) and not (SEL.dataset or SEL.sweep or SEL.metric):
            m['figure'] = [os.path.relpath(p, OUT) for p in m.figure]
            if partial and os.path.exists(manifest_path):          # the redrawn figures replace their rows
                old = pd.read_csv(manifest_path, keep_default_na=False)
                m = pd.concat([old[~old.figure.isin(set(m.figure))], m], ignore_index=True)
            m.sort_values(['figure', 'method']).to_csv(manifest_path, index=False)
        if not partial:
            made = {os.path.abspath(f[5]) for f in figs}
            stale = [p for p in glob.glob(os.path.join(OUT, '**', '*.png'), recursive=True)
                     if os.path.abspath(p) not in made and os.sep + 'by_dataset' + os.sep not in p and '__' not in os.path.basename(p)]
            for p in stale:
                os.remove(p)
            for root, dirs, files in os.walk(OUT, topdown=False):
                if not dirs and not files:
                    os.rmdir(root)
            print(f'{len(stale)} figures of the earlier layout removed (archived copy: ../archive/)')
    if partial and not SEL.audit_only:
        print(f'{n} figures -> {OUT} (partial run: tables, audit and README not rewritten)')
        return 0
    manifest = pd.read_csv(manifest_path, keep_default_na=False) if os.path.exists(manifest_path) else None
    audit = C.audit(raw, full_views, OUT)
    tables = [] if SEL.audit_only else write_tables(full_views)
    if not SEL.audit_only:
        n_fig = len(glob.glob(os.path.join(OUT, '**', '*.png'), recursive=True))
        tables += ['experiment_coverage.csv', 'missing_experiments.csv', 'baseline_population_check.csv', 'figure_manifest.csv']
        write_readme(full_views, raw, audit, sorted(tables), n_fig)
    ok = C.verify(raw, full_views, audit, manifest, OUT)
    print(f'{n} figures drawn -> {OUT}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
