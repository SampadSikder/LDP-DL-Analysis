"""MSE threshold against IGR threshold on the same checkpoints: F1, mean IGR and IGR size at each test β, how well a
cutoff calibrated at one β serves the other β values, and what the objective does to the cross-dataset models.

Used by make_mse_threshold_page.py (one section of the page); can also be run on its own:

    python scripts/plots/make_mse_vs_igr.py results/mse_threshold_scaling_study

Figures go to results/figures/frequency_oracle/<run name>/mse_vs_igr/. Every number comes from scores/*/scored_runs.csv
of the run directory: the MSE and the IGR cutoff of a checkpoint were chosen on the same validation runs and are
scored on the same held-out users, so the two rows of a pair differ in the cutoff only.

IGR size of a cell = root of the mean squared IGR over its runs: 0 = no attack effect left on the sum of the target
items, about 1 = the attack as intended (the no-removal row). The share of the attack error removed, (MSE without
removal − MSE after removal) / (MSE without removal − MSE after perfect removal), is still written to by_beta.csv as
`rec` but no longer shown. Colours follow matplotlib's default cycle (style.TAB).
"""
import glob
import os
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import style  # noqa: E402
import make_mse_threshold_figures as MS  # noqa: E402
from make_cross_summary import dot_figure  # noqa: E402
from attacker_detector.frequency_oracles.studies.mse_threshold.table import VARIANTS  # noqa: E402

BETAS = [0.01, 0.05, 0.06, 0.08, 0.10, 0.20]
PROTOCOLS = {'mga-a': ['OUE', 'HST_User', 'OLH_Server', 'HST_Server'], 'apa': ['OUE', 'HST_User', 'OLH_Server']}
CELLS = [(a, p) for a in ('mga-a', 'apa') for p in PROTOCOLS[a]]
DATASETS = ['zipf', 'emoji', 'fire']
PLABEL = style.PROTOCOL_LABEL
ALABEL = {'mga-a': 'MGA-A', 'apa': 'APA'}
BLUE, ORANGE, GREEN, RED = style.TAB[:4]          # matplotlib default cycle: one colour per checkpoint, in order
C_NONE, C_ORACLE, C_DIFF = style.TAB[7], style.MUTED, style.TAB[4]

# (label, MSE-threshold variant, IGR-threshold variant, colour, marker). Same checkpoint in both variants.
PAIRS = [
    ('Fixed β', 'Fixed beta + MSE threshold', 'Fixed beta + IGR threshold', BLUE, 'o'),
    ('Pooled β', 'Pooled beta + MSE threshold', 'Pooled beta + IGR threshold', ORANGE, 's'),
    ('Fixed β, 3 features', 'Fixed beta, 3 features + MSE threshold', 'Fixed beta, 3 features + IGR threshold',
     GREEN, '^'),
]
ALL_BETA = ('Pooled β, calibrated on every β', 'Pooled beta + MSE threshold, all-beta calibration',
            'Pooled beta + IGR threshold, all-beta calibration', RED, 'D')
SIZE_LIM = 3.0        # upper edge of the IGR-size axis; larger values are written at the edge
SIZE_OK = 0.2         # IGR size at or below this = at most a fifth of the attack's gain is left


# ------------------------------------------------------------------ data
def runs(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, 'scores', '*', 'scored_runs.csv')))
    d = pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)
    names = {(m, r): v for v, m, r in VARIANTS}
    d['variant'] = [names.get((m, r)) for m, r in zip(d.model, d.threshold_rule)]
    return d.dropna(subset=['variant'])


def by_beta(d):
    """Per attack, protocol, model kind, version and test β: mean F1, mean signed IGR, mean squared IGR, mean MSE
    of the target items; the no-removal and perfect-removal values of the same runs; the IGR size (root of the mean
    squared IGR) and the share of the attack error removed (kept in the CSV only)."""
    g = (d.groupby(['attack', 'protocol', 'kind', 'variant', 'attacker_ratio'])
         .agg(f1=('f1', 'mean'), igr=('igr', 'mean'), igr2=('igr2', 'mean'), mse=('mse_target', 'mean'),
              fpr=('fpr', 'mean'), recall=('recall', 'mean'), n=('f1', 'size'))
         .reset_index().rename(columns={'attacker_ratio': 'beta'}))
    ref = g[g.kind == 'both'].pivot_table(index=['attack', 'protocol', 'beta'], columns='variant',
                                          values=['mse', 'igr2', 'igr'])
    ref.columns = [f'{a}_{b}' for a, b in ref.columns]
    ref = ref.rename(columns={'mse_No removal': 'mse_none', 'mse_Perfect removal': 'mse_oracle',
                              'igr2_No removal': 'igr2_none', 'igr2_Perfect removal': 'igr2_oracle',
                              'igr_No removal': 'igr_none', 'igr_Perfect removal': 'igr_oracle'})
    g = g.merge(ref[['mse_none', 'mse_oracle', 'igr2_none', 'igr2_oracle', 'igr_none', 'igr_oracle']].reset_index(),
                on=['attack', 'protocol', 'beta'])
    g['size'] = np.sqrt(g.igr2)
    g['size_none'], g['size_oracle'] = np.sqrt(g.igr2_none), np.sqrt(g.igr2_oracle)
    g['rec'] = (g.mse_none - g.mse) / (g.mse_none - g.mse_oracle)
    g['igr_left'] = np.sqrt(g.igr2 / g.igr2_none)
    return g


def pick(g, attack, protocol, variant, beta, kind='in_dist'):
    r = g[(g.attack == attack) & (g.protocol == protocol) & (g.variant == variant) & np.isclose(g.beta, beta)
          & g.kind.isin([kind, 'both'])]
    return r.iloc[0] if len(r) else None


def val(g, attack, protocol, variant, beta, col, kind='in_dist'):
    r = pick(g, attack, protocol, variant, beta, kind)
    return float(r[col]) if r is not None else np.nan


def overall(ov, attack, protocol, dataset, variant, col, kind):
    r = ov[(ov.attack == attack) & (ov.protocol == protocol) & (ov.dataset_type == dataset) & (ov.variant == variant)
           & ov.kind.isin([kind, 'both'])]
    return float(r[col].iloc[0]) if len(r) else np.nan


def pair_frame(g, kind='in_dist', pairs=PAIRS):
    """One row per checkpoint, attack, protocol and β with the MSE and the IGR value side by side."""
    rows = []
    for lab, vm, vi, *_ in pairs:
        for a, p in CELLS:
            for b in BETAS:
                m, i = pick(g, a, p, vm, b, kind), pick(g, a, p, vi, b, kind)
                if m is None or i is None:
                    continue
                r = {'checkpoint': lab, 'attack': a, 'protocol': p, 'beta': b, 'server': p.endswith('Server'),
                     'n': int(m.n), 'mse_none': m.mse_none, 'mse_oracle': m.mse_oracle,
                     'size_none': m.size_none, 'size_oracle': m.size_oracle}
                for col in ('f1', 'igr', 'igr2', 'size', 'mse', 'rec', 'igr_left', 'fpr', 'recall'):
                    r[f'{col}_mse'], r[f'{col}_igr'] = m[col], i[col]
                rows.append(r)
    f = pd.DataFrame(rows)
    f['same_f1'] = (f.f1_mse - f.f1_igr).abs() <= 0.01
    f['same_mse'] = (f.mse_mse / f.mse_igr).between(1 / 1.1, 1.1)
    f['same_igr2'] = (f.igr2_mse / f.igr2_igr).between(1 / 1.1, 1.1)
    return f


def cross_cases(ov, variants):
    rows = []
    for v in variants:
        for a, p in CELLS:
            for ds in DATASETS:
                r = {'variant': v, 'attack': a, 'protocol': p, 'dataset': ds, 'server': p.endswith('Server')}
                for col in ('f1', 'mse_target', 'err', 'igr2', 'size'):
                    r[f'{col}_in'] = overall(ov, a, p, ds, v, col, 'in_dist')
                    r[f'{col}_cross'] = overall(ov, a, p, ds, v, col, 'cross')
                r['mse_none'] = overall(ov, a, p, ds, 'No removal', 'mse_target', 'both')
                r['igr2_none'] = overall(ov, a, p, ds, 'No removal', 'igr2', 'both')
                r['f1_diff'] = overall(ov, a, p, ds, 'Diffstats', 'f1', 'both')
                rows.append(r)
    c = pd.DataFrame(rows).dropna(subset=['f1_in', 'f1_cross'])
    c['f1_rel'] = np.where(c.f1_in >= 0.01, 100 * (c.f1_cross - c.f1_in) / c.f1_in, np.nan)
    c['ratio'] = c.mse_target_cross / c.mse_target_in
    c['igr_ratio'] = c.igr2_cross / c.igr2_in
    return c


# ------------------------------------------------------------------ figures
def _lines(ax, xs, ys, color, ls, marker, label, lo=None, k=0, hi=None):
    """A line clipped at `lo` / `hi`; clipped points carry their value at the edge, staggered by line index k."""
    ys = np.asarray(ys, float)
    yc = ys if lo is None else np.maximum(ys, lo)
    yc = yc if hi is None else np.minimum(yc, hi)
    ax.plot(xs, yc, color=color, ls=ls, marker=marker, ms=5, lw=1.8, label=label,
            mfc=color if ls == '-' else style.SURFACE, mec=color, mew=1.4, zorder=4 if ls == '-' else 3)
    for x, y in zip(xs, ys):
        if lo is not None and np.isfinite(y) and y < lo:
            ax.annotate(f'{y:.1f}'.replace('-', '−'), (x, lo), textcoords='offset points',
                        xytext=(0, 5 + 7.5 * k), ha='center', fontsize=6.5, color=color, zorder=6)
        if hi is not None and np.isfinite(y) and y > hi:
            ax.annotate(f'{y:.1f}', (x, hi), textcoords='offset points', xytext=(0, -9 - 7.5 * k), ha='center',
                        fontsize=6.5, color=color, zorder=6)


def sweep_figure(g, attack, kind, path, pairs=PAIRS, styles=None, title=None, sub=None,
                 what=('MSE threshold', 'IGR threshold')):
    """Rows: F1, mean IGR, IGR size. Columns: the protocols of the attack. One colour per
    checkpoint; solid = MSE threshold, dashed = IGR threshold (or `styles`: label -> ((ls, col) for MSE, for IGR))."""
    style.apply()
    prots = PROTOCOLS[attack]
    fig, axes = plt.subplots(3, len(prots), figsize=(3.15 * len(prots) + 0.6, 8.0), sharey='row', squeeze=False)
    xs = np.arange(len(BETAS))
    for j, p in enumerate(prots):
        k_line = 0
        for lab, vm, vi, col, mk in pairs:
            (ls_m, c_m), (ls_i, c_i) = styles[lab] if styles else (('-', col), ('--', col))
            for v, ls, c, w in ((vm, ls_m, c_m, what[0]), (vi, ls_i, c_i, what[1])):
                rows = [pick(g, attack, p, v, b, kind) for b in BETAS]
                f1 = [r.f1 if r is not None else np.nan for r in rows]
                igr = [r.igr if r is not None else np.nan for r in rows]
                size = [r['size'] if r is not None else np.nan for r in rows]
                name = f'{lab}, {w}'
                _lines(axes[0, j], xs, f1, c, ls, mk, name)
                _lines(axes[1, j], xs, igr, c, ls, mk, name)
                _lines(axes[2, j], xs, size, c, ls, mk, name, hi=SIZE_LIM, k=k_line)
                k_line += 1
        none = [val(g, attack, p, 'No removal', b, 'igr', 'both') for b in BETAS]
        axes[1, j].plot(xs, none, color=C_NONE, lw=5, alpha=0.55, solid_capstyle='round', zorder=1,
                        label='no removal')
        axes[1, j].axhline(0, color=style.INK_SECONDARY, lw=0.8, zorder=0)
        none_s = [min(val(g, attack, p, 'No removal', b, 'size', 'both'), SIZE_LIM) for b in BETAS]
        axes[2, j].plot(xs, none_s, color=C_NONE, lw=5, alpha=0.55, solid_capstyle='round', zorder=1)
        orc = [val(g, attack, p, 'Perfect removal', b, 'size', 'both') for b in BETAS]
        axes[2, j].plot(xs, orc, color=C_ORACLE, lw=1.0, ls=':', zorder=1, label='perfect removal')
        axes[2, j].axhline(0, color=style.INK_SECONDARY, lw=0.8, zorder=0)
        axes[0, j].set_title(PLABEL[p], fontsize=10)
        for ax in axes[:, j]:
            ax.set_xticks(xs)
            ax.set_xticklabels([f'{b:g}' for b in BETAS], fontsize=8)
        axes[2, j].set_xlabel(r'test fake-user share $\beta$')
    axes[0, 0].set_ylabel('F1')
    axes[0, 0].set_ylim(0, 1)
    axes[1, 0].set_ylabel('mean IGR (0 = attack effect gone)')
    ys = np.concatenate([np.asarray(l.get_ydata(), float) for ax in axes[1] for l in ax.get_lines()])
    ys = ys[np.isfinite(ys)]
    axes[1, 0].set_ylim(max(min(-0.5, ys.min() - 0.1), -2.0), max(1.4, ys.max() + 0.1))
    axes[2, 0].set_ylabel('IGR size after removal')
    axes[2, 0].set_ylim(-0.05, SIZE_LIM * 1.08)
    h, l = axes[1, 0].get_legend_handles_labels()
    h2, l2 = axes[2, 0].get_legend_handles_labels()
    h, l = h + h2[-1:], l + l2[-1:]
    fig.legend(h, l, loc='lower center', ncol=min(4, len(l)), fontsize=8, bbox_to_anchor=(0.5, 0.0),
               frameon=False)
    fig.suptitle(title or f'{ALABEL[attack]}: MSE threshold (solid) against IGR threshold (dashed) of the same '
                 f'checkpoint, at each test β', fontsize=11, fontweight='bold', x=0.01, y=0.992, ha='left',
                 wrap=True)
    sub = textwrap.wrap(sub or ('Mean over the runs of the cell (27 at β = 0.05, 3 elsewhere; three datasets). '
                                'Bottom row: root of the mean squared IGR; grey band = no removal, dotted = perfect '
                                f'removal; values above {SIZE_LIM:g} are written at the edge.'), 34 * len(prots) + 10)
    fig.text(0.01, 0.962, '\n'.join(sub), fontsize=8.5, color=style.INK_SECONDARY, va='top', linespacing=1.3)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.905 - 0.022 * len(sub), bottom=0.11 + 0.03 * (len(l) > 4),
                        hspace=0.3, wspace=0.08)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return os.path.basename(path)


GROUPS = [('All 7 attack · protocol cases', lambda f: f), ('User-side: OUE and HST-User (4 cases)', lambda f: f[~f.server]),
          ('Server-side: OLH-Server and HST-Server (3 cases)', lambda f: f[f.server])]


def mean_by_beta(f, pairs, what=('MSE threshold', 'IGR threshold')):
    """Per group, checkpoint, cutoff and β: mean F1, mean signed IGR and mean IGR size over the cases of the group
    (sizes above SIZE_LIM count as SIZE_LIM, so that one ruined case cannot hide the rest); the share of the attack
    error removed is kept for the CSV."""
    rows = []
    for gname, sel in GROUPS:
        x = sel(f)
        for lab, *_ in pairs:
            y = x[x.checkpoint == lab]
            for w, name in (('mse', what[0]), ('igr', what[1])):
                for b in BETAS:
                    z = y[np.isclose(y.beta, b)]
                    if not len(z):
                        continue
                    rows.append({'group': gname, 'checkpoint': lab, 'cutoff': name, 'rule': w, 'beta': b, 'n': len(z),
                                 'f1': z[f'f1_{w}'].mean(), 'igr': z[f'igr_{w}'].mean(),
                                 'size': z[f'size_{w}'].clip(upper=SIZE_LIM).mean(),
                                 'size_none': z.size_none.clip(upper=SIZE_LIM).mean(),
                                 'size_ok': int((z[f'size_{w}'] <= SIZE_OK).sum()),
                                 'rec': z[f'rec_{w}'].clip(lower=-1).mean(),
                                 'rec_ge80': int((z[f'rec_{w}'] >= 0.8).sum())})
    return pd.DataFrame(rows)


def mean_figure(m, pairs, path, title, sub, what=('MSE threshold', 'IGR threshold'), colours=None):
    """Rows: the three groups of cases. Columns: F1, mean IGR, IGR size. Lines: the checkpoints in `pairs`,
    solid = first cutoff, dashed = second; the no-removal IGR size as a grey band."""
    style.apply()
    fig, axes = plt.subplots(3, 3, figsize=(10.2, 8.6), sharex=True, squeeze=False)
    xs = np.arange(len(BETAS))
    for i, (gname, _) in enumerate(GROUPS):
        for lab, vm, vi, col, mk in pairs:
            (c_m, c_i) = colours[lab] if colours else (col, col)
            for w, ls, c, name in (('mse', '-', c_m, what[0]), ('igr', '--', c_i, what[1])):
                y = m[(m.group == gname) & (m.checkpoint == lab) & (m.rule == w)].set_index('beta').reindex(BETAS)
                for j, colname in enumerate(('f1', 'igr', 'size')):
                    _lines(axes[i, j], xs, y[colname].values, c, ls, mk, f'{lab}, {name}')
        none_s = m[(m.group == gname) & (m.checkpoint == pairs[0][0]) & (m.rule == 'mse')].set_index('beta').reindex(BETAS)
        axes[i, 2].plot(xs, none_s.size_none.values, color=C_NONE, lw=5, alpha=0.55, solid_capstyle='round',
                        zorder=1, label='no removal')
        axes[i, 1].axhline(0, color=style.INK_SECONDARY, lw=0.8, zorder=0)
        axes[i, 2].axhline(0, color=style.INK_SECONDARY, lw=0.8, zorder=0)
        axes[i, 0].set_ylim(0, 1)
        axes[i, 2].set_ylim(-0.05, SIZE_LIM * 1.08)
        axes[i, 0].set_ylabel(gname.split(':')[0].replace(' attack · protocol cases', ' cases'), fontsize=9.5)
        for ax in axes[i]:
            ax.set_xticks(xs)
            ax.set_xticklabels([f'{b:g}' for b in BETAS], fontsize=8)
    lo = min(-0.3, np.nanmin(m.igr) - 0.1)
    for ax in axes[:, 1]:
        ax.set_ylim(lo, max(0.6, np.nanmax(m.igr) + 0.1))
    axes[0, 0].set_title('F1 (mean over the cases)', fontsize=10)
    axes[0, 1].set_title('mean IGR (0 = attack effect gone)', fontsize=10)
    axes[0, 2].set_title('IGR size (0 = no attack effect left)', fontsize=10)
    for ax in axes[2]:
        ax.set_xlabel(r'test fake-user share $\beta$')
    h, l = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 2].get_legend_handles_labels()
    h, l = h + h2[-1:], l + l2[-1:]
    fig.legend(h, l, loc='lower center', ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(title, fontsize=11, fontweight='bold', x=0.01, y=0.992, ha='left')
    sub = textwrap.wrap(sub, 118)
    fig.text(0.01, 0.962, '\n'.join(sub), fontsize=8.5, color=style.INK_SECONDARY, va='top', linespacing=1.3)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.905 - 0.022 * len(sub), bottom=0.13, hspace=0.22, wspace=0.22)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return os.path.basename(path)


def diff_by_beta(f, pairs):
    """MSE cutoff minus IGR cutoff of the same checkpoint, per group of cases and β, on the group means: relative F1
    change in % (left empty where the IGR-cutoff F1 is below 0.01), change of the mean IGR, change of the IGR size
    (per-case sizes capped at SIZE_LIM)."""
    rows = []
    for gname, sel in GROUPS:
        x = sel(f)
        for lab, *_ in pairs:
            y = x[x.checkpoint == lab]
            for b in BETAS:
                z = y[np.isclose(y.beta, b)]
                if not len(z):
                    continue
                fm, fi = z.f1_mse.mean(), z.f1_igr.mean()
                rows.append({'group': gname, 'checkpoint': lab, 'beta': b, 'n': len(z), 'f1_mse': fm, 'f1_igr': fi,
                             'f1_rel': 100 * (fm - fi) / fi if fi >= 0.01 else np.nan,
                             'igr_mse': z.igr_mse.mean(), 'igr_igr': z.igr_igr.mean(),
                             'd_igr': z.igr_mse.mean() - z.igr_igr.mean(),
                             'size_mse': z.size_mse.clip(upper=SIZE_LIM).mean(),
                             'size_igr': z.size_igr.clip(upper=SIZE_LIM).mean(),
                             'd_size': z.size_mse.clip(upper=SIZE_LIM).mean() - z.size_igr.clip(upper=SIZE_LIM).mean()})
    return pd.DataFrame(rows)


def diff_by_case(f, pairs):
    """The same differences per attack, protocol, checkpoint and β (one cell each)."""
    d = f.copy()
    d['f1_rel'] = np.where(d.f1_igr >= 0.01, 100 * (d.f1_mse - d.f1_igr) / d.f1_igr, np.nan)
    d['d_igr'] = d.igr_mse - d.igr_igr
    d['d_size'] = d.size_mse.clip(upper=SIZE_LIM) - d.size_igr.clip(upper=SIZE_LIM)
    return d


DIFF_COLS = [('f1_rel', 'F1: |relative change| (%)', '|F1 change| (%)', True),
             ('d_igr', 'Δ mean IGR (MSE − IGR cutoff)', 'Δ mean IGR', False),
             ('d_size', 'Δ IGR size (MSE − IGR cutoff)', 'Δ IGR size', False)]


def _diff_axes(axes_col, vals, absolute):
    v = np.abs(vals) if absolute else vals
    v = v[np.isfinite(v)]
    top = max(float(v.max()) if len(v) else 0, 1e-9)
    for ax in axes_col:
        if absolute:
            ax.set_ylim(0, top * 1.15)
        else:
            lim = max(float(np.abs(v).max()) if len(v) else 0, 1e-9) * 1.15
            ax.set_ylim(-lim, lim)
            ax.axhline(0, color=style.INK_SECONDARY, lw=0.9, zorder=0)


def diff_figure(d, pairs, path, title, sub):
    """Rows: the three groups of cases. Columns: |relative F1 change|, Δ mean IGR, Δ IGR size (MSE cutoff minus
    IGR cutoff of the same checkpoint). One solid line per checkpoint."""
    style.apply()
    fig, axes = plt.subplots(3, 3, figsize=(10.2, 8.6), sharex=True, squeeze=False)
    xs = np.arange(len(BETAS))
    for i, (gname, _) in enumerate(GROUPS):
        for lab, vm, vi, col, mk in pairs:
            y = d[(d.group == gname) & (d.checkpoint == lab)].set_index('beta').reindex(BETAS)
            for j, (c, _, _, absolute) in enumerate(DIFF_COLS):
                v = y[c].values
                _lines(axes[i, j], xs, np.abs(v) if absolute else v, col, '-', mk, lab)
        axes[i, 0].set_ylabel(gname.split(':')[0].replace(' attack · protocol cases', ' cases'), fontsize=9.5)
        for ax in axes[i]:
            ax.set_xticks(xs)
            ax.set_xticklabels([f'{b:g}' for b in BETAS], fontsize=8)
    for j, (c, t, ylabel, absolute) in enumerate(DIFF_COLS):
        _diff_axes(axes[:, j], d[c].values, absolute)
        axes[0, j].set_title(t, fontsize=10)
    for ax in axes[2]:
        ax.set_xlabel(r'test fake-user share $\beta$')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=len(l), fontsize=8.5, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(title, fontsize=11, fontweight='bold', x=0.01, y=0.992, ha='left')
    sub = textwrap.wrap(sub, 118)
    fig.text(0.01, 0.962, '\n'.join(sub), fontsize=8.5, color=style.INK_SECONDARY, va='top', linespacing=1.3)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.905 - 0.022 * len(sub), bottom=0.1, hspace=0.22, wspace=0.26)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return os.path.basename(path)


def diff_sweep_figure(dc, attack, path, pairs=PAIRS):
    """Per protocol: rows |relative F1 change|, Δ mean IGR, Δ IGR size; one line per checkpoint."""
    style.apply()
    prots = PROTOCOLS[attack]
    fig, axes = plt.subplots(3, len(prots), figsize=(3.15 * len(prots) + 0.6, 8.0), sharey='row', squeeze=False)
    xs = np.arange(len(BETAS))
    x_att = dc[dc.attack == attack]
    for j, p in enumerate(prots):
        for lab, vm, vi, col, mk in pairs:
            y = x_att[(x_att.protocol == p) & (x_att.checkpoint == lab)].set_index('beta').reindex(BETAS)
            for i, (c, _, _, absolute) in enumerate(DIFF_COLS):
                v = y[c].values
                _lines(axes[i, j], xs, np.abs(v) if absolute else v, col, '-', mk, lab)
        axes[0, j].set_title(PLABEL[p], fontsize=10)
        for ax in axes[:, j]:
            ax.set_xticks(xs)
            ax.set_xticklabels([f'{b:g}' for b in BETAS], fontsize=8)
        axes[2, j].set_xlabel(r'test fake-user share $\beta$')
    for i, (c, t, ylabel, absolute) in enumerate(DIFF_COLS):
        _diff_axes(axes[i], x_att[c].values, absolute)
        axes[i, 0].set_ylabel(ylabel)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=len(l), fontsize=8, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(f'{ALABEL[attack]}: MSE cutoff minus IGR cutoff of the same checkpoint, per protocol and test β',
                 fontsize=11, fontweight='bold', x=0.01, y=0.992, ha='left')
    sub = textwrap.wrap('Top: |relative F1 change| = |F1(MSE) − F1(IGR)| / F1(IGR) in % (empty where F1(IGR) < 0.01; the '
                        'sign is in the tables). Middle: change of the mean IGR, centred on 0; above 0 the MSE cutoff '
                        'leaves more of the attack (removes fewer users), below 0 it removes more. Bottom: change of the '
                        'IGR size, centred on 0; below 0 the MSE cutoff leaves the smaller IGR size (better).',
                        34 * len(prots) + 10)
    fig.text(0.01, 0.962, '\n'.join(sub), fontsize=8.5, color=style.INK_SECONDARY, va='top', linespacing=1.3)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.905 - 0.022 * len(sub), bottom=0.09, hspace=0.3, wspace=0.08)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return os.path.basename(path)


def spct(x):
    return '–' if x is None or not np.isfinite(x) else f'{x:+.0f}%'.replace('-', '−')


def spts(x):
    return '–' if x is None or not np.isfinite(x) else f'{x:+.0f}'.replace('-', '−')


def diff_table(d, col, fmt, klass, pairs=PAIRS, by_case=False):
    """Signed differences (MSE cutoff minus IGR cutoff) by β. Blocks: groups of cases, or attack · protocol."""
    rows = []
    blocks = ([(g, d[d.group == g]) for g, _ in GROUPS] if not by_case else
              [(f'{ALABEL[a]} · {PLABEL[p]}', d[(d.attack == a) & (d.protocol == p)]) for a, p in CELLS])
    for name, x in blocks:
        rows.append(f'<tr class="group"><td colspan="{len(BETAS) + 1}">{name}</td></tr>')
        for lab, *_ in pairs:
            y = x[x.checkpoint == lab].set_index('beta').reindex(BETAS)
            if y[col].isna().all():
                continue
            tds = ''.join(f'<td class="{klass(y.loc[b])}">{fmt(y.loc[b, col])}</td>' for b in BETAS)
            rows.append(f'<tr><td>{lab}</td>{tds}</tr>')
    return _table(beta_head('Checkpoint (MSE cutoff − IGR cutoff)'), rows)


def mean_table(m, col, fmt, better, pairs=PAIRS):
    """One block per group of cases; the MSE row of each checkpoint coloured against its IGR row."""
    rows = []
    for gname, _ in GROUPS:
        rows.append(f'<tr class="group"><td colspan="{len(BETAS) + 1}">{gname}</td></tr>')
        for lab, *_ in pairs:
            x = m[(m.group == gname) & (m.checkpoint == lab)]
            if not len(x):
                continue
            a, b_ = (x[x.rule == w].set_index('beta').reindex(BETAS) for w in ('mse', 'igr'))
            tm = ''.join(f'<td class="{better(a.loc[b, col], b_.loc[b, col], None)}">{fmt(a.loc[b, col])}</td>' for b in BETAS)
            ti = ''.join(f'<td>{fmt(b_.loc[b, col])}</td>' for b in BETAS)
            rows.append(f'<tr><td>{lab}, {x[x.rule == "mse"].cutoff.iloc[0]}</td>{tm}</tr>')
            rows.append(f'<tr><td>{lab}, {x[x.rule == "igr"].cutoff.iloc[0]}</td>{ti}</tr>')
    return _table(beta_head('Cases · checkpoint, cutoff'), rows)


def calibration_figure(g, attack, path):
    """The pooled checkpoint: both objectives, calibrated at β 0.05 (solid) and on every β (dashed)."""
    pairs = [('MSE threshold', 'Pooled beta + MSE threshold', 'Pooled beta + MSE threshold, all-beta calibration',
              BLUE, 's'),
             ('IGR threshold', 'Pooled beta + IGR threshold', 'Pooled beta + IGR threshold, all-beta calibration',
              ORANGE, '^')]
    styles = {lab: (('-', col), ('--', col)) for lab, _, _, col, _ in pairs}
    # reuse sweep_figure with "MSE"/"IGR" slots meaning "calibrated at β 0.05" / "on every β"
    out = sweep_figure(g, attack, 'in_dist', path, pairs=pairs, styles=styles,
                       what=('calibrated at β 0.05', 'calibrated on every β'),
                       title=f'{ALABEL[attack]}, pooled β: cutoff calibrated at β = 0.05 (solid) against calibrated '
                             'on every β (dashed), for both objectives',
                       sub='Same checkpoint in all four lines. Blue: MSE threshold; orange: IGR threshold. Bottom '
                           'row: IGR size, grey band = no removal, dotted = perfect removal; values above '
                           f'{SIZE_LIM:g} are written at the edge.')
    return out




def cross_figures(ov, out):
    series = [
        ('Fixed beta + MSE threshold', 'Fixed β, MSE threshold', BLUE, 'o', 6.0, True),
        ('Fixed beta + IGR threshold', 'Fixed β, IGR threshold', BLUE, 'o', 8.5, False),
        ('Pooled beta + MSE threshold', 'Pooled β, MSE threshold', ORANGE, 's', 5.6, True),
        ('Pooled beta + IGR threshold', 'Pooled β, IGR threshold', ORANGE, 's', 7.5, False),
    ]
    diff = ('Diffstats', 'Diffstats', C_DIFF, '|', 11, True)
    get = lambda col, kind: (lambda k, a, p, ds: overall(ov, a, p, ds, k, col, kind))

    def rel(k, a, p, ds):
        i, c = overall(ov, a, p, ds, k, 'f1', 'in_dist'), overall(ov, a, p, ds, k, 'f1', 'cross')
        return 100 * (c - i) / i if i >= 0.01 else np.nan

    ratio = lambda k, a, p, ds: overall(ov, a, p, ds, k, 'igr2', 'cross') / overall(ov, a, p, ds, k, 'igr2', 'in_dist')
    made = {}
    made['f1'] = dot_figure(get('f1', 'cross'), series, [diff], os.path.join(out, 'cross_f1.png'),
                            'MSE against IGR threshold: F1 of the cross-dataset models',
                            'Higher is better. Overall F1 of the 14 held-out runs of the test dataset; the model was '
                            'trained on the other two datasets. Filled = MSE threshold, open = IGR threshold of the '
                            'same checkpoint. Purple tick: Diffstats on the same runs.', 'F1', (0, 1))
    made['f1_change'] = dot_figure(rel, series, [], os.path.join(out, 'cross_f1_change.png'),
                                   'MSE against IGR threshold: F1, change from the in-distribution model',
                                   'Relative change (cross-dataset − in-distribution) / in-distribution, in %. A row '
                                   'is left empty where the in-distribution F1 is below 0.01.',
                                   'F1 change from the in-distribution model (%)', (-100, 100), zero=0)
    made['size_change'] = dot_figure(ratio, series, [], os.path.join(out, 'cross_size_change.png'),
                                     'MSE against IGR threshold: mean squared IGR, cross-dataset ÷ in-distribution model',
                                     'Left of "same": the cross-dataset model leaves a smaller IGR than the '
                                     'in-distribution model of the same version. Log axis.',
                                     'mean squared IGR ratio (cross-dataset ÷ in-distribution)', (1 / 4.3, 4.3),
                                     log=True, zero=1)
    return made


# ------------------------------------------------------------------ html
def n3(x):
    return '–' if x is None or not np.isfinite(x) else f'{x:.3f}'


def n2(x):
    return '–' if x is None or not np.isfinite(x) else f'{x:.2f}'


def sgn(x):
    return '–' if x is None or not np.isfinite(x) else f'{x:+.2f}'.replace('-', '−')


def pct(x):
    return '–' if x is None or not np.isfinite(x) else (f'{100 * x:.0f}%' if x > -9.995 else '< −900%').replace('-', '−')


def _table(head, rows):
    return f'<div class="scroll"><table>\n{head}\n<tbody>\n' + '\n'.join(rows) + '\n</tbody></table></div>'


def beta_head(first):
    return ('<thead><tr><th>' + first + '</th>' + ''.join(f'<th class="b">β = {b:g}</th>' for b in BETAS)
            + '</tr></thead>')


def pair_table(f, g, col, fmt, better, kind='in_dist', pairs=PAIRS, extra=()):
    """Per attack and protocol: the MSE row and the IGR row of each checkpoint, by β. The MSE row is coloured
    against the IGR row: better / same / worse by `better` (a function (mse_value, igr_value, row) -> 'good' |
    'same' | 'bad'). `extra` = reference variants listed dimmed."""
    rows = []
    for a, p in CELLS:
        rows.append(f'<tr class="group"><td colspan="{len(BETAS) + 1}">{ALABEL[a]} · {PLABEL[p]}</td></tr>')
        for lab, vm, vi, *_ in pairs:
            x = f[(f.checkpoint == lab) & (f.attack == a) & (f.protocol == p)].set_index('beta')
            if not len(x):
                continue
            tm, ti = [], []
            for b in BETAS:
                r = x.loc[b]
                tm.append(f'<td class="{better(r[f"{col}_mse"], r[f"{col}_igr"], r)}">{fmt(r[f"{col}_mse"])}</td>')
                ti.append(f'<td>{fmt(r[f"{col}_igr"])}</td>')
            rows.append(f'<tr><td>{lab}, MSE threshold</td>{"".join(tm)}</tr>')
            rows.append(f'<tr><td>{lab}, IGR threshold</td>{"".join(ti)}</tr>')
        for v in extra:
            tds = ''.join(f'<td class="dim">{fmt(val(g, a, p, v, b, col, "both"))}</td>' for b in BETAS)
            rows.append(f'<tr><td>{v}</td>{tds}</tr>')
    return _table(beta_head('Checkpoint, cutoff'), rows)


def transfer_table(f):
    """β transfer of a cutoff calibrated at β = 0.05: IGR size at β = 0.05, the largest IGR size at the other five
    β, and the number of those five at which the IGR size is at most SIZE_OK."""
    head = ('<thead><tr><th>Attack · protocol</th>'
            + ''.join(f'<th class="b">{w}: at β 0.05</th><th class="b">{w}: largest other β</th>'
                      f'<th class="b">{w}: other β ≤ {SIZE_OK:g}</th>' for w in ('MSE', 'IGR')) + '</tr></thead>')
    out = []
    for lab, *_ in PAIRS:
        rows = []
        for a, p in CELLS:
            x = f[(f.checkpoint == lab) & (f.attack == a) & (f.protocol == p)].set_index('beta')
            if not len(x):
                continue
            tds = ''
            for w in ('mse', 'igr'):
                at = x.loc[0.05, f'size_{w}']
                oth = x.drop(index=0.05)[f'size_{w}']
                worst_b = oth.idxmax()
                n_ok = int((oth <= SIZE_OK).sum())
                k = 'good' if n_ok == 5 else ('bad' if n_ok <= 2 else '')
                tds += (f'<td>{n2(at)}</td><td>{n2(oth.max())} (β {worst_b:g})</td>'
                        f'<td class="{k}">{n_ok} of 5</td>')
            rows.append(f'<tr><td>{ALABEL[a]} · {PLABEL[p]}</td>{tds}</tr>')
        out.append(f'<h4>{lab}</h4>\n' + _table(head, rows))
    return '\n  '.join(out)


def cross_table(c, variants, names):
    head = ('<thead><tr><th>Version</th>' + ''.join(f'<th class="b">Tested on {ds}</th>' for ds in DATASETS)
            + '</tr></thead>')
    out = []
    for title, col in (('F1: in-distribution → cross-dataset model (relative change)', 'f1'),
                       ('IGR size: in-distribution → cross-dataset model (✕ = cross-dataset model worse than without removal)', 'size')):
        rows = []
        for a, p in CELLS:
            rows.append(f'<tr class="group"><td colspan="4">{ALABEL[a]} · {PLABEL[p]}</td></tr>')
            for v in variants:
                tds = []
                for ds in DATASETS:
                    r = c[(c.variant == v) & (c.attack == a) & (c.protocol == p) & (c.dataset == ds)]
                    if not len(r):
                        tds.append('<td>–</td>')
                        continue
                    r = r.iloc[0]
                    if col == 'f1':
                        k = ('same' if not np.isfinite(r.f1_rel) or abs(r.f1_rel) <= 10
                             else ('good' if r.f1_rel > 0 else 'bad'))
                        chg = f' ({r.f1_rel:+.0f}%)'.replace('-', '−') if np.isfinite(r.f1_rel) else ''
                        tds.append(f'<td class="{k}">{n3(r.f1_in)} → {n3(r.f1_cross)}{chg}</td>')
                    else:
                        k = 'good' if r.igr_ratio < 1 / 1.1 else ('bad' if r.igr_ratio > 1.1 else 'same')
                        x = ' ✕' if r.igr2_cross > 1.1 * r.igr2_none else ''
                        tds.append(f'<td class="{k}">{n2(r.size_in)} → {n2(r.size_cross)}{x}</td>')
                rows.append(f'<tr><td>{names[v]}</td>{"".join(tds)}</tr>')
        out.append(f'<h3>{title}</h3>\n' + _table(head, rows))
    return '\n  '.join(out)


def MS_e2(x):
    if x is None or not np.isfinite(x):
        return '–'
    return f'{x:.2f}' if x < 9.995 else (f'{x:.1f}' if x < 99.95 else f'{x:.0f}')


def figure(src, alt, caption, k):
    return (f'<figure>\n<div class="plate"><img src="{src}" alt="{alt}"></div>\n<div class="figbar">\n'
            f'<figcaption>{caption}</figcaption>\n<button class="zoom" type="button" id="zoom-{k}">Enlarge</button>\n'
            f'</div>\n</figure>')


def cols(items):
    return '<dl class="cols">' + ''.join(f'<dt>{a}</dt><dd>{b}</dd>' for a, b in items) + '</dl>'


# ------------------------------------------------------------------ the section
def section(run_dir, out_dir, first_zoom=100):
    """HTML of the section; figures written to <out_dir>/mse_vs_igr/."""
    fig_dir = os.path.join(out_dir, 'mse_vs_igr')
    os.makedirs(fig_dir, exist_ok=True)
    d = runs(run_dir)
    g = by_beta(d)
    ov = MS.overall(run_dir)
    f = pair_frame(g, 'in_dist')
    fc = pair_frame(g, 'cross')
    fa = pair_frame(g, 'in_dist', [ALL_BETA])
    names = dict((v[1], v[0] + ', MSE threshold') for v in PAIRS) | dict((v[2], v[0] + ', IGR threshold') for v in PAIRS)
    c = cross_cases(ov, list(names))
    c['rule'] = np.where(c.variant.str.contains('MSE'), 'mse', 'igr')
    c['checkpoint'] = c.variant.map(names).str.replace(', MSE threshold', '').str.replace(', IGR threshold', '')

    figs = {}
    for a in ('mga-a', 'apa'):
        figs[('sweep', a)] = sweep_figure(g, a, 'in_dist', os.path.join(fig_dir, f'beta_sweep_{a}.png'))
        figs[('sweep_cross', a)] = sweep_figure(
            g, a, 'cross', os.path.join(fig_dir, f'beta_sweep_{a}_cross.png'),
            title=f'{ALABEL[a]}, cross-dataset models: MSE threshold (solid) against IGR threshold (dashed) of the '
                  'same checkpoint, at each test β')
        figs[('cal', a)] = calibration_figure(g, a, os.path.join(fig_dir, f'calibration_{a}.png'))
    figs.update(cross_figures(ov, fig_dir))
    two = PAIRS[:2]
    mean_in = mean_by_beta(f, PAIRS)
    mean_cross = mean_by_beta(fc, PAIRS)
    sub_mean = ('Each point is the mean over the attack · protocol cases of the row (each case = the mean of its runs at '
                'that β: 27 at β 0.05, 3 elsewhere, three datasets). Solid = MSE cutoff, dashed = IGR cutoff of the '
                'same checkpoint, both chosen on validation runs at β 0.05 only. IGR size: 0 = no attack effect left, '
                f'grey band = no removal; a case above {SIZE_LIM:g} counts as {SIZE_LIM:g}.')
    figs['mean'] = mean_figure(mean_in, two, os.path.join(fig_dir, 'beta_transfer_mean.png'),
                               'β transfer, mean over cases: MSE cutoff (solid) against IGR cutoff (dashed), in-distribution models',
                               sub_mean)
    figs['mean_cross'] = mean_figure(mean_cross, two, os.path.join(fig_dir, 'beta_transfer_mean_cross.png'),
                                     'β transfer, mean over cases: MSE cutoff (solid) against IGR cutoff (dashed), cross-dataset models',
                                     sub_mean)
    cal_pairs = [('Pooled β, MSE threshold', 'Pooled beta + MSE threshold', 'Pooled beta + MSE threshold, all-beta calibration', BLUE, 's'),
                 ('Pooled β, IGR threshold', 'Pooled beta + IGR threshold', 'Pooled beta + IGR threshold, all-beta calibration', ORANGE, '^')]
    mean_cal = mean_by_beta(pair_frame(g, 'in_dist', cal_pairs), cal_pairs, what=('calibrated at β 0.05', 'calibrated on every β'))
    figs['mean_cal'] = mean_figure(mean_cal, cal_pairs, os.path.join(fig_dir, 'beta_transfer_mean_calibration.png'),
                                   'β transfer, mean over cases, pooled β: cutoff calibrated at β 0.05 (solid) against calibrated on every β (dashed)',
                                   'Same checkpoint in all lines; blue = MSE objective, orange = IGR objective. Each point is the mean over '
                                   'the attack · protocol cases of the row. IGR size: 0 = no attack effect left; grey band = no removal; a case '
                                   f'above {SIZE_LIM:g} counts as {SIZE_LIM:g}.', what=('calibrated at β 0.05', 'calibrated on every β'))
    diff_in = diff_by_beta(f, PAIRS)
    diff_case = diff_by_case(f, PAIRS)
    sub_diff = ('MSE cutoff minus IGR cutoff of the same checkpoint, on the means over the cases of the row. Left: '
                '|F1(MSE) − F1(IGR)| / F1(IGR) in % (sign in the tables; empty where F1(IGR) < 0.01). Middle: change of '
                'the mean IGR, centred on 0; above 0 the MSE cutoff leaves more of the attack, below 0 it removes more. '
                'Right: change of the IGR size, centred on 0; below 0 the MSE cutoff leaves the smaller IGR size (better).')
    figs['diff'] = diff_figure(diff_in, PAIRS, os.path.join(fig_dir, 'beta_transfer_diff.png'),
                               'β transfer, mean over cases: what changes when the cutoff is chosen on MSE instead of IGR',
                               sub_diff)
    for a in ('mga-a', 'apa'):
        figs[('diff', a)] = diff_sweep_figure(diff_case, a, os.path.join(fig_dir, f'beta_diff_{a}.png'))
    diff_in.to_csv(os.path.join(fig_dir, 'beta_transfer_diff.csv'), index=False)
    diff_case.to_csv(os.path.join(fig_dir, 'beta_diff_cases.csv'), index=False)
    du = diff_in[diff_in.group == GROUPS[1][0]]
    ds_ = diff_in[diff_in.group == GROUPS[2][0]]
    dd = {'user_f1_max': float(du.f1_rel.abs().max()), 'user_f1_max_not01': float(du[~np.isclose(du.beta, 0.01)].f1_rel.abs().max()),
          'user_igr_max': float(du.d_igr.abs().max()), 'srv_f1_min': float(ds_.f1_rel.min()), 'srv_f1_max': float(ds_.f1_rel.max()),
          'srv_igr_min': float(ds_.d_igr.min()), 'srv_igr_max': float(ds_.d_igr.max()),
          'srv_size_min': float(ds_.d_size.min()), 'srv_size_max': float(ds_.d_size.max()),
          'user_size_max': float(du.d_size.abs().max()), 'user_size_max_not01': float(du[~np.isclose(du.beta, 0.01)].d_size.abs().max())}
    mean_in.to_csv(os.path.join(fig_dir, 'beta_transfer_mean.csv'), index=False)
    mean_cross.to_csv(os.path.join(fig_dir, 'beta_transfer_mean_cross.csv'), index=False)
    # numbers: user-side means at β != 0.05, MSE minus IGR, per checkpoint
    mu = mean_in[(mean_in.group == GROUPS[1][0]) & ~np.isclose(mean_in.beta, 0.05)]
    ms_ = mean_in[(mean_in.group == GROUPS[2][0])]
    md = {}
    for lab, *_ in PAIRS:
        a, b_ = (mu[(mu.checkpoint == lab) & (mu.rule == w)].set_index('beta') for w in ('mse', 'igr'))
        sa, sb = (ms_[(ms_.checkpoint == lab) & (ms_.rule == w)].set_index('beta') for w in ('mse', 'igr'))
        md[lab] = {'size_gap_max': float((a['size'] - b_['size']).abs().max()),
                   'f1_gap_max': float((a.f1 - b_.f1).abs().max()),
                   'size01': (float(a.loc[0.01, 'size']), float(b_.loc[0.01, 'size'])),
                   'size20': (float(a.loc[0.2, 'size']), float(b_.loc[0.2, 'size'])),
                   'srv_size_mean': (float(sa['size'].mean()), float(sb['size'].mean())),
                   'srv_none_mean': float(sa.size_none.mean()),
                   'srv_f1_mean': (float(sa.f1.mean()), float(sb.f1.mean()))}

    # ---- numbers for the prose
    n_cells = len(f[f.checkpoint == 'Pooled β'])
    user, srv = f[~f.server], f[f.server]
    same_f1 = {lab: int(f[f.checkpoint == lab].same_f1.sum()) for lab, *_ in PAIRS}
    f1_mse_up = {lab: int((f[f.checkpoint == lab].f1_mse > f[f.checkpoint == lab].f1_igr + 0.01).sum()) for lab, *_ in PAIRS}
    f1_mse_dn = {lab: int((f[f.checkpoint == lab].f1_mse < f[f.checkpoint == lab].f1_igr - 0.01).sum()) for lab, *_ in PAIRS}
    user_same_f1 = int(user.same_f1.sum()), len(user)
    user_f1_gap = float((user.f1_mse - user.f1_igr).abs().max())
    ug = user.loc[(user.f1_mse - user.f1_igr).abs().idxmax()]
    srv_f1_lower = int((srv.f1_mse < srv.f1_igr - 0.01).sum()), len(srv)
    srv_fpr = (100 * srv.fpr_mse.median(), 100 * srv.fpr_igr.median())
    # mean IGR: the IGR cutoff leaves a smaller |mean IGR| (its own measure); sign tells over- or under-removal
    igr_closer_igr = int((f.igr_igr.abs() < f.igr_mse.abs() - 0.02).sum())
    igr_closer_mse = int((f.igr_mse.abs() < f.igr_igr.abs() - 0.02).sum())
    srv_over_igr = int((srv.igr_igr < -0.05).sum())
    srv_over_mse = int((srv.igr_mse < -0.05).sum())
    # worse than no removal: mean squared IGR more than 10% above the no-removal value (the ✕ rule of the tables)
    worse = lambda sub, w: int((sub[f'igr2_{w}'] > 1.1 * sub.size_none ** 2).sum())
    harm_igr, harm_mse = worse(f, 'igr'), worse(f, 'mse')
    harm_srv_igr, harm_srv_mse = worse(srv, 'igr'), worse(srv, 'mse')
    # IGR size smaller under one cutoff than the other by more than 10% of the mean squared IGR
    size_lower_mse = int((f.igr2_mse < 0.9 * f.igr2_igr).sum())
    size_lower_mse_srv = int((srv.igr2_mse < 0.9 * srv.igr2_igr).sum())
    size_lower_igr = int((f.igr2_igr < 0.9 * f.igr2_mse).sum())
    # APA on OLH-Server: where the IGR cutoff of the fixed-β and the three-feature checkpoint over-removes
    olh = f[(f.attack == 'apa') & (f.protocol == 'OLH_Server') & f.checkpoint.isin(['Fixed β', 'Fixed β, 3 features'])]
    olh_neg = sorted(set(olh[olh.igr_igr < -0.05].beta))
    olh_peak = olh.loc[olh.size_igr.idxmax()]
    def lst(xs):
        xs = [f'{x:g}' for x in xs]
        return '–' if not xs else (xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1])
    b01 = f[np.isclose(f.beta, 0.01)]
    harm01 = worse(b01, 'mse'), worse(b01, 'igr'), len(b01)
    # β transfer: of the 5 test β other than 0.05, how many keep the IGR size at or below SIZE_OK
    oth = f[~np.isclose(f.beta, 0.05)]
    keep = lambda w, sub: int((sub[f'size_{w}'] <= SIZE_OK).sum())
    oth_user = oth[~oth.server]
    n_oth_user = len(oth_user)
    keep_user = keep('mse', oth_user), keep('igr', oth_user)
    oth_user_mid = oth_user[~np.isclose(oth_user.beta, 0.01)]
    keep_user_mid = keep('mse', oth_user_mid), keep('igr', oth_user_mid), len(oth_user_mid)
    # cells at β ≠ 0.05 where the two rules differ by more than 10% in mean squared IGR and which is lower
    diff_oth = oth[~oth.same_igr2]
    size_lower_oth = int((diff_oth.igr2_mse < diff_oth.igr2_igr).sum()), len(diff_oth)
    # HST-User MGA-A at β 0.20, pooled, both rules
    hu = lambda w, b, fr=f: float(fr[(fr.checkpoint.str.startswith('Pooled')) & (fr.attack == 'mga-a')
                                     & (fr.protocol == 'HST_User') & np.isclose(fr.beta, b)][f'size_{w}'].iloc[0])
    # all-β calibration: change of the IGR size at β 0.01 and β 0.20 against the β 0.05 calibration, per rule
    pooled = f[f.checkpoint == 'Pooled β'].set_index(['attack', 'protocol', 'beta'])
    allb = fa.set_index(['attack', 'protocol', 'beta'])
    cal = pd.DataFrame({'size05_mse': pooled.size_mse, 'size05_igr': pooled.size_igr, 'sizeall_mse': allb.size_mse,
                        'sizeall_igr': allb.size_igr, 'f105_mse': pooled.f1_mse, 'f105_igr': pooled.f1_igr,
                        'f1all_mse': allb.f1_mse, 'f1all_igr': allb.f1_igr}).reset_index()
    cal['server'] = cal.protocol.str.endswith('Server')
    cal_user = cal[~cal.server]
    cal_user_01 = cal_user[np.isclose(cal_user.beta, 0.01)]
    cal_user_20 = cal_user[np.isclose(cal_user.beta, 0.20)]
    gain = lambda sub, w: float((sub[f'size05_{w}'] - sub[f'sizeall_{w}']).mean())   # positive = IGR size lowered
    hu_cal = lambda w, b, col: float(cal[(cal.attack == 'mga-a') & (cal.protocol == 'HST_User') & np.isclose(cal.beta, b)][f'{col}_{w}'].iloc[0])
    # cross-dataset
    cs = {}
    for v in names:
        x = c[c.variant == v]
        u, s_ = x[~x.server], x[x.server]
        cs[v] = {'user_within': int((u.f1_rel.abs() <= 10).sum()), 'user_n': len(u),
                 'user_max': float(u.f1_rel.abs().max()), 'srv_within': int((s_.f1_rel.abs() <= 10).sum()),
                 'srv_n': len(s_), 'worse_none': int((x.igr2_cross > 1.1 * x.igr2_none).sum()),
                 'ratio_within': int(x.igr_ratio.between(1 / 1.1, 1.1).sum()), 'n': len(x),
                 'med_rel': float(u.f1_rel.abs().median())}
    vm_f, vi_f, vm_p, vi_p = PAIRS[0][1], PAIRS[0][2], PAIRS[1][1], PAIRS[1][2]
    vm_3, vi_3 = PAIRS[2][1], PAIRS[2][2]
    # cross-dataset: do the two rules still coincide? F1 within 0.01 on the cross models
    cross_same_f1 = {lab: int(fc[fc.checkpoint == lab].same_f1.sum()) for lab, *_ in PAIRS}
    cross_harm = {w: worse(fc, w) for w in ('mse', 'igr')}
    cross_harm_srv = {w: worse(fc[fc.server], w) for w in ('mse', 'igr')}
    n_cross = len(fc[fc.checkpoint == 'Pooled β'])
    # paired difference of the cross-dataset penalty between the two rules, per case (same checkpoint)
    pen = c.pivot_table(index=['checkpoint', 'attack', 'protocol', 'dataset'], columns='rule', values='f1_rel')
    pen = pen.dropna()
    pen_gap = (pen.mse.abs() - pen.igr.abs())
    pen_mse_smaller, pen_igr_smaller = int((pen_gap < -2).sum()), int((pen_gap > 2).sum())
    k = first_zoom

    def size_cell(x, y, r):
        return 'good' if x * x < 0.9 * y * y else ('bad' if x * x > 1.1 * y * y else 'same')

    def f1_cell(x, y, r):
        return 'good' if x > y + 0.01 else ('bad' if x < y - 0.01 else 'same')

    def igr_cell(x, y, r):
        return 'good' if abs(x) < abs(y) - 0.02 else ('bad' if abs(x) > abs(y) + 0.02 else 'same')

    gap = lambda a_, lo=0.05: user[(user.attack == a_) & (user.beta >= lo)].assign(
        d=lambda x: (x.f1_mse - x.f1_igr).abs()).pipe(lambda x: x.loc[x.d.idxmax()])
    gm, ga = gap('mga-a'), gap('apa')
    b01u = b01[~b01.server]
    keep01 = keep('mse', b01u), keep('igr', b01u), len(b01u)
    srv_keep = keep('mse', srv) + keep('igr', srv)
    apa01 = b01[b01.attack == 'apa']
    apa01_harm = worse(apa01, 'mse'), worse(apa01, 'igr'), len(apa01)
    # server side under each attack: cells where the IGR cutoff's IGR size is above the no-removal band and the MSE
    # cutoff's is not
    srv_a = lambda a_: srv[srv.attack == a_]
    srv_above = {a_: (worse(srv_a(a_), 'igr'), worse(srv_a(a_), 'mse'), len(srv_a(a_))) for a_ in ('mga-a', 'apa')}
    verdict2 = ('MSE is the safer cutoff at every β, not the better-transferring one'
                if keep_user[0] <= keep_user[1] + 1 else 'MSE transfers better across β on the user-side protocols')
    html = f'''<section>
  <span class="tag warn">2b · MSE against IGR across β and datasets</span>
  <h2>MSE threshold against IGR threshold: F1 and IGR at each test β, β transfer, and the unseen dataset</h2>
  <p>Three questions on the same three checkpoints, each with its MSE cutoff and its IGR cutoff chosen on the same validation runs at β = 0.05 (the pooled checkpoint also with both cutoffs calibrated on every β). (1) How do F1, the mean IGR and the IGR size of the two cutoffs compare across the test β values? (2) Does a cutoff chosen on the MSE serve the other β values better than one chosen on IGR, which is divided by β? (3) Does the objective change how the cross-dataset models transfer?</p>
  <div class="summary">
    <ol>
      <li><strong>(1) On OUE and HST-User the two objectives pick nearly the same cutoff; they part on the server-side protocols.</strong> F1 is within 0.01 in {user_same_f1[0]} of the {user_same_f1[1]} user-side cells (three checkpoints × 4 user-side cases × 6 β); the largest gap is {user_f1_gap:.2f} ({ALABEL[ug.attack]} · {PLABEL[ug.protocol]}, {ug.checkpoint}, β = {ug.beta:g}: {n2(ug.f1_mse)} MSE against {n2(ug.f1_igr)} IGR). Over all {3 * n_cells} cells F1 is the same in {sum(same_f1.values())}, higher under MSE in {sum(f1_mse_up.values())} and lower in {sum(f1_mse_dn.values())}. The lower F1 is mostly on the server side: there the MSE cutoff flags fewer users (median false-positive rate {srv_fpr[0]:.1f}% against {srv_fpr[1]:.1f}%), and F1 is lower in {srv_f1_lower[0]} of {srv_f1_lower[1]} server-side cells.</li>
      <li><strong>(1) IGR: the IGR cutoff ends nearer 0 more often, as its own objective predicts; where the MSE cutoff is ahead it is mostly on the server side, where the IGR cutoff over-removes.</strong> |mean IGR| is smaller under the IGR cutoff in {igr_closer_igr} cells and under the MSE cutoff in {igr_closer_mse}; the IGR size (root of the mean squared IGR, the IGR cutoff's own objective) is smaller under the IGR cutoff in {size_lower_igr} cells and under the MSE cutoff in {size_lower_mse} ({size_lower_mse_srv} of them server-side; by more than 10% of the mean squared IGR). On the server-side protocols the IGR cutoff ends with a negative mean IGR (too many genuine supporters removed) in {srv_over_igr} of {len(srv)} cells, the MSE cutoff in {srv_over_mse}. The IGR cutoff is worse than no removal in {harm_igr} of {3 * n_cells} cells ({harm_srv_igr} of them server-side), the MSE cutoff in {harm_mse} ({harm_srv_mse} server-side).</li>
      <li><strong>(2) β transfer: {verdict2}.</strong> Of the user-side cells at a test β other than the calibration β 0.05, the IGR size stays at or below {SIZE_OK:g} (at most a fifth of the attack's gain left) in {keep_user[0]} of {n_oth_user} under the MSE cutoff and {keep_user[1]} under the IGR cutoff; without β = 0.01 it is {keep_user_mid[0]} and {keep_user_mid[1]} of {keep_user_mid[2]}. Averaged over the four user-side cases, the IGR size of the two cutoffs differs by at most {max(md[l]['size_gap_max'] for l, *_ in two):.2f} at any β away from 0.05 (mean figure below). Where the two cutoffs differ by more than 10% in mean squared IGR at a β other than 0.05, the MSE cutoff has the smaller IGR size in {size_lower_oth[0]} of {size_lower_oth[1]} cells. Neither cutoff transfers down to β = 0.01: removal is worse than no removal there in {harm01[0]} (MSE) and {harm01[1]} (IGR) of {harm01[2]} cells. The known loss at high β on HST-User under MGA-A is the pooled checkpoint's, not the objective's: IGR size at β = 0.20 is {n2(hu('mse', 0.2))} (MSE) and {n2(hu('igr', 0.2))} (IGR).</li>
      <li><strong>(2) The β dependency of IGR shows in the all-β calibration, where it helps at small β.</strong> Calibrated on one run of every β, the IGR cutoff of the pooled model lowers the IGR size at β = 0.01 on the user-side protocols by {gain(cal_user_01, 'igr'):.2f} (mean over the 4 cases), the MSE cutoff by {gain(cal_user_01, 'mse'):.2f}; at β = 0.20 the changes are {gain(cal_user_20, 'igr'):.2f} and {gain(cal_user_20, 'mse'):.2f}. IGR is divided by β, so the β = 0.01 run dominates its all-β objective; the MSE is in frequency units, so the large-β runs dominate. Which weighting is right depends on which β matters; the equal-weight-per-β calibration (not yet run on the server) removes the choice.</li>
      <li><strong>(3) The objective does not change how the models transfer to an unseen dataset.</strong> The cross-dataset F1 is within 10% of the in-distribution F1 in {cs[vm_f]['user_within']} (fixed β, MSE), {cs[vi_f]['user_within']} (fixed β, IGR), {cs[vm_p]['user_within']} (pooled β, MSE) and {cs[vi_p]['user_within']} (pooled β, IGR) of {cs[vm_f]['user_n']} user-side cases. Case by case, the relative change is smaller under the MSE cutoff in {pen_mse_smaller} cases and under the IGR cutoff in {pen_igr_smaller} (by more than 2 points; {len(pen)} cases with both values). On the cross-dataset models the two cutoffs still give the same F1 (within 0.01) in {cross_same_f1['Fixed β']}, {cross_same_f1['Pooled β']} and {cross_same_f1['Fixed β, 3 features']} of {n_cross} cells, and the MSE cutoff stays the safer one: worse than no removal in {cross_harm['mse']} cells ({cross_harm_srv['mse']} server-side) against {cross_harm['igr']} ({cross_harm_srv['igr']} server-side) for IGR. The three-feature model loses OUE under MGA-A on every unseen dataset under both cutoffs (fire: F1 {n3(c[(c.variant == vm_3) & (c.attack == "mga-a") & (c.protocol == "OUE") & (c.dataset == "fire")].f1_in.iloc[0])} → {n3(c[(c.variant == vm_3) & (c.attack == "mga-a") & (c.protocol == "OUE") & (c.dataset == "fire")].f1_cross.iloc[0])} MSE, {n3(c[(c.variant == vi_3) & (c.attack == "mga-a") & (c.protocol == "OUE") & (c.dataset == "fire")].f1_in.iloc[0])} → {n3(c[(c.variant == vi_3) & (c.attack == "mga-a") & (c.protocol == "OUE") & (c.dataset == "fire")].f1_cross.iloc[0])} IGR).</li>
    </ol>
  </div>
  {cols([('IGR size', 'Root of the mean squared IGR over the runs of the cell; the quantity the IGR threshold minimizes on validation runs. 0 = no attack effect left on the sum of the target items; the no-removal row is the attack itself (about 1 when the attack lands as intended). It is a ratio to β × r, so it can be compared across β. ✕ = larger than without any removal (mean squared IGR more than 10% above it).'),
         ('Mean IGR', 'Signed mean of the per-run IGR over the runs of the cell. 0 = no attack effect left; negative = too many genuine supporters removed.'),
         ('Cells and colours', 'A cell is one attack, protocol and test β averaged over the three datasets (27 runs at β = 0.05, 3 at each other β). The MSE row of a pair is coloured against the IGR row of the same checkpoint: green = better, red = worse, grey = the same (F1 within 0.01; mean squared IGR within 10%; |mean IGR| within 0.02). The three checkpoints have {n_cells} cells each. Colours of the lines: blue = fixed β, orange = pooled β, green = fixed β with three features, red = the all-β calibration.')])}

  <h3>(1) F1, mean IGR and IGR size at each test β</h3>
  {figure('mse_vs_igr/' + figs[('sweep', 'mga-a')], 'MGA-A: F1, mean IGR and IGR size at each test beta, MSE threshold against IGR threshold of the same checkpoint', f'Under MGA-A the solid and the dashed line of a colour run close together on OUE and HST-User from β = 0.05 on (largest F1 gap {gm.d:.2f}: {gm.checkpoint} on {PLABEL[gm.protocol]} at β = {gm.beta:g}, {n2(gm.f1_mse)} against {n2(gm.f1_igr)}) and part at β = 0.01. On OLH-Server and HST-Server the IGR cutoff (dashed) has the higher F1 and a mean IGR nearer 0, and in several cells it goes below 0: it removes genuine supporters of the targets, and its IGR size is above the no-removal band in {srv_above["mga-a"][0]} of the {srv_above["mga-a"][2]} server-side cells under MGA-A against {srv_above["mga-a"][1]} for the MSE cutoff.', k)}
  {figure('mse_vs_igr/' + figs[('sweep', 'apa')], 'APA: F1, mean IGR and IGR size at each test beta, MSE threshold against IGR threshold of the same checkpoint', f'Under APA the two cutoffs coincide on OUE at every β and nearly so on HST-User (largest user-side F1 gap from β = 0.05 on: {ga.d:.2f}). On OLH-Server the IGR cutoff of the fixed-β and the three-feature checkpoint goes below 0 in mean IGR at β = {lst(olh_neg)} (it removes genuine supporters) and its IGR size peaks at β = {olh_peak.beta:g} ({n2(olh_peak.size_igr)} against {n2(olh_peak.size_none)} without removal; values above {SIZE_LIM:g} are written at the edge); the IGR size of the IGR cutoff is above the band in {srv_above["apa"][0]} of the {srv_above["apa"][2]} server-side APA cells, that of the MSE cutoff in {srv_above["apa"][1]}. At β = 0.01 removal is worse than no removal under both cutoffs in {apa01_harm[0]} (MSE) and {apa01_harm[1]} (IGR) of the {apa01_harm[2]} APA cells.', k + 1)}
  <h4>F1</h4>
  {pair_table(f, g, 'f1', n3, f1_cell)}
  <h4>Mean IGR (signed)</h4>
  {pair_table(f, g, 'igr', sgn, igr_cell, extra=['No removal', 'Perfect removal'])}
  <h4>IGR size</h4>
  {pair_table(f, g, 'size', n2, size_cell, extra=['No removal', 'Perfect removal'])}

  <h3>(2) β transfer of a cutoff calibrated at β = 0.05</h3>
  <p>The question is whether one frozen cutoff serves the β values it was not calibrated at, and whether the answer depends on the objective. The first figure is the overall picture: the mean over the cases at each test β, for the user-side and the server-side protocols separately, MSE cutoff against IGR cutoff of the same checkpoint. The per-protocol sweeps are in part (1) above.</p>
  {figure('mse_vs_igr/' + figs['mean'], 'Beta transfer, mean over cases: MSE cutoff against IGR cutoff of the same checkpoint, in-distribution models', f"On the user-side protocols the solid and the dashed line of a checkpoint are nearly the same at every β away from 0.05: the mean IGR size differs by at most {max(md[l]['size_gap_max'] for l, *_ in two):.2f} (fixed β: {n2(md['Fixed β']['size01'][0])} MSE against {n2(md['Fixed β']['size01'][1])} IGR at β 0.01, {n2(md['Fixed β']['size20'][0])} against {n2(md['Fixed β']['size20'][1])} at β 0.20; pooled β: {n2(md['Pooled β']['size01'][0])} against {n2(md['Pooled β']['size01'][1])} at β 0.01), F1 by at most {max(md[l]['f1_gap_max'] for l, *_ in two):.2f}. Both cutoffs fall off at β 0.01 and hold from β 0.05 to 0.20. On the server-side protocols the IGR cutoff has the higher F1 (mean {md['Fixed β']['srv_f1_mean'][1]:.2f} against {md['Fixed β']['srv_f1_mean'][0]:.2f} for fixed β) and an IGR size that is {'larger' if md['Fixed β']['srv_size_mean'][1] > md['Fixed β']['srv_size_mean'][0] else 'smaller'} for fixed β (mean over β {n2(md['Fixed β']['srv_size_mean'][1])} against {n2(md['Fixed β']['srv_size_mean'][0])}) and {'larger' if md['Pooled β']['srv_size_mean'][1] > md['Pooled β']['srv_size_mean'][0] else 'smaller'} for pooled β ({n2(md['Pooled β']['srv_size_mean'][1])} against {n2(md['Pooled β']['srv_size_mean'][0])}), both below no removal ({n2(md['Fixed β']['srv_none_mean'])}): it removes genuine supporters, the MSE cutoff removes almost nobody.", k + 9)}
  {cols([('Reading the mean', f'A mean over cases hides which case fails; the per-protocol figures above and the table below show that. The IGR size is capped at {SIZE_LIM:g} per case before averaging, otherwise OLH-Server under APA with the IGR cutoff would set the mean on its own. The mean IGR column is the plain mean of the signed per-case means.')])}
  <h4>F1, mean over the cases of the group</h4>
  {mean_table(mean_in, 'f1', n3, f1_cell)}
  <h4>IGR size, mean over the cases of the group</h4>
  {mean_table(mean_in, 'size', n2, size_cell)}
  <h4>The same comparison as differences: MSE cutoff minus IGR cutoff</h4>
  <p>Two cutoffs on the same checkpoint and runs, so the difference is exact. The F1 panel shows the size of the relative change only; its sign is in the first table below. The two IGR panels are centred on zero: above zero the cutoff chosen on MSE leaves a larger mean IGR (removes fewer users) or a larger IGR size (worse), below zero a smaller one.</p>
  {figure('mse_vs_igr/' + figs['diff'], 'Beta transfer, mean over cases: relative F1 change, change of mean IGR and change of IGR size when the cutoff is chosen on MSE instead of IGR', f"User-side: the relative F1 change is at most {dd['user_f1_max_not01']:.0f}% at any β from 0.05 on and {dd['user_f1_max']:.0f}% at β 0.01; the mean IGR moves by at most {dd['user_igr_max']:.2f} and the IGR size by at most {dd['user_size_max_not01']:.2f} from β 0.05 on ({dd['user_size_max']:.2f} at β 0.01, where the three-feature IGR cutoff leaves more on OUE). Server-side: F1 changes by {spct(dd['srv_f1_min'])} to {spct(dd['srv_f1_max'])}, the mean IGR by {sgn(dd['srv_igr_min'])} to {sgn(dd['srv_igr_max'])} (the MSE cutoff leaves more positive IGR because it removes fewer users), and the IGR size by {sgn(dd['srv_size_min'])} to {sgn(dd['srv_size_max'])}.", k + 12)}
  <h4>Relative F1 change, MSE cutoff − IGR cutoff, in %</h4>
  {cols([('Sign', 'Positive: the MSE cutoff has the higher F1. Green / red beyond ±10%; empty where the IGR-cutoff F1 is below 0.01.')])}
  {diff_table(diff_in, 'f1_rel', spct, lambda r: 'good' if r.f1_rel > 10 else ('bad' if r.f1_rel < -10 else 'same'))}
  <h4>Change of the mean IGR, MSE cutoff − IGR cutoff</h4>
  {cols([('Sign', 'Positive: the MSE cutoff leaves a larger mean IGR (more of the attack remains); negative: it removes more. Green: the MSE cutoff ends nearer 0 in mean IGR by more than 0.02; red: farther from 0.')])}
  {diff_table(diff_in, 'd_igr', sgn, lambda r: 'good' if abs(r.igr_mse) < abs(r.igr_igr) - 0.02 else ('bad' if abs(r.igr_mse) > abs(r.igr_igr) + 0.02 else 'same'))}
  <h4>Change of the IGR size, MSE cutoff − IGR cutoff</h4>
  {cols([('Sign', 'Negative: the MSE cutoff leaves the smaller IGR size (better). Green / red where the mean squared IGR differs by more than 10%.')])}
  {diff_table(diff_in, 'd_size', sgn, lambda r: size_cell(r.size_mse, r.size_igr, r))}
  <details><summary>The differences per protocol: two figures and the per-case tables</summary>
  {figure('mse_vs_igr/' + figs[('diff', 'mga-a')], 'MGA-A: relative F1 change, change of mean IGR and change of IGR size per protocol and test beta, MSE cutoff minus IGR cutoff', 'Under MGA-A the differences are near zero on OUE and HST-User from β 0.05 on; the mean-IGR panel of the server-side protocols stays above zero (the MSE cutoff leaves more positive IGR) and the three-feature checkpoint shows the largest gaps on OLH-Server.', k + 13)}
  {figure('mse_vs_igr/' + figs[('diff', 'apa')], 'APA: relative F1 change, change of mean IGR and change of IGR size per protocol and test beta, MSE cutoff minus IGR cutoff', 'Under APA the differences are zero on OUE at every β; on OLH-Server the fixed-β and the three-feature checkpoint show the largest positive change of mean IGR and the largest drop of IGR size, where the IGR cutoff over-removed.', k + 14)}
  <h4>Per case: relative F1 change in %</h4>
  {diff_table(diff_case, 'f1_rel', spct, lambda r: 'good' if r.f1_rel > 10 else ('bad' if r.f1_rel < -10 else 'same'), by_case=True)}
  <h4>Per case: change of the mean IGR</h4>
  {diff_table(diff_case, 'd_igr', sgn, lambda r: 'good' if abs(r.igr_mse) < abs(r.igr_igr) - 0.02 else ('bad' if abs(r.igr_mse) > abs(r.igr_igr) + 0.02 else 'same'), by_case=True)}
  <h4>Per case: change of the IGR size</h4>
  {diff_table(diff_case, 'd_size', sgn, lambda r: size_cell(r.size_mse, r.size_igr, r), by_case=True)}
  </details>
  <details><summary>The same mean figure for the cross-dataset models, and for the two calibrations of the pooled checkpoint</summary>
  {figure('mse_vs_igr/' + figs['mean_cross'], 'Beta transfer, mean over cases: MSE cutoff against IGR cutoff, cross-dataset models', 'Models trained on the other two datasets, cutoffs chosen on their validation runs. The picture is the same as for the in-distribution models.', k + 10)}
  {figure('mse_vs_igr/' + figs['mean_cal'], 'Beta transfer, mean over cases, pooled checkpoint: cutoff calibrated at beta 0.05 against calibrated on every beta, both objectives', 'Blue = MSE objective, orange = IGR objective; solid = calibrated at β 0.05, dashed = on every β. On the user-side protocols the all-β IGR cutoff lowers the IGR size at β 0.01 and the all-β MSE cutoff at β 0.20, as in finding (2) above.', k + 11)}
  </details>
  <p>Per protocol: the table takes the IGR size at the calibration β and the largest IGR size at the other five test β, per cutoff. A cutoff transfers across β when the IGR size stays small away from 0.05. Both cutoffs are chosen on the same 9 validation runs at β = 0.05; the IGR objective divides by β but sees one β only here, so any difference is in what the two measures weigh (IGR sums the 10 items before squaring and is a ratio to β × r; the MSE squares each item in frequency units).</p>
  {transfer_table(f)}
  <p class="note">An IGR size of {SIZE_OK:g} or less means the cutoff leaves at most a fifth of the attack's intended gain on the sum of the target items. On the server-side protocols it is reached in {srv_keep} of {2 * len(srv)} cells (both cutoffs, every β); on the user-side protocols at β = 0.01 in {keep01[0]} (MSE) and {keep01[1]} (IGR) of {keep01[2]} cells.</p>
  <h4>Calibrating on every β: what each objective does with the other β values</h4>
  {figure('mse_vs_igr/' + figs[('cal', 'mga-a')], 'MGA-A, pooled model: MSE and IGR cutoff calibrated at beta 0.05 against calibrated on every beta', f"Solid = calibrated at β 0.05, dashed = on one run of each of the 14 settings (9 of them at β 0.05). Blue = MSE cutoff, orange = IGR cutoff. On HST-User the all-β IGR cutoff recovers β = 0.01 (IGR size {n2(hu_cal('igr', 0.01, 'size05'))} → {n2(hu_cal('igr', 0.01, 'sizeall'))}) and the all-β MSE cutoff does not ({n2(hu_cal('mse', 0.01, 'size05'))} → {n2(hu_cal('mse', 0.01, 'sizeall'))}); at β = 0.20 both end near the level of perfect removal ({n2(hu_cal('mse', 0.2, 'sizeall'))} and {n2(hu_cal('igr', 0.2, 'sizeall'))}, from {n2(hu_cal('mse', 0.2, 'size05'))} and {n2(hu_cal('igr', 0.2, 'size05'))}).", k + 2)}
  <details><summary>The same figure under APA</summary>
  {figure('mse_vs_igr/' + figs[('cal', 'apa')], 'APA, pooled model: MSE and IGR cutoff calibrated at beta 0.05 against calibrated on every beta', 'Under APA the all-β calibration changes little for either objective on OUE and HST-User; on OLH-Server it moves the MSE cutoff towards more removal at β ≥ 0.08.', k + 3)}
  </details>

  <h3>(3) On an unseen dataset</h3>
  <p>Every version exists as an in-distribution model (trained on runs of the test dataset) and a cross-dataset model (trained on the other two datasets, cutoffs chosen on validation runs of those two). The relative change of the overall F1 (14 held-out runs of the test dataset) is the transfer measure; the question is whether it depends on which objective chose the cutoff.</p>
  {figure('mse_vs_igr/' + figs['f1_change'], 'MSE against IGR threshold: relative change of F1 from the in-distribution to the cross-dataset model, per case', f"Filled markers: MSE cutoff; open markers: IGR cutoff of the same checkpoint. The two markers of a colour sit on the same spot in most rows: the transfer penalty belongs to the checkpoint, not to the objective. The median |change| on the user-side protocols is {cs[vm_p]['med_rel']:.0f}% (pooled β, MSE) and {cs[vi_p]['med_rel']:.0f}% (pooled β, IGR), {cs[vm_f]['med_rel']:.0f}% and {cs[vi_f]['med_rel']:.0f}% for fixed β. The server-side rows swing because the F1 there is a few hundredths.", k + 4)}
  <details><summary>Cross-dataset F1 level and mean squared IGR ratio (two figures)</summary>
  {figure('mse_vs_igr/' + figs['f1'], 'MSE against IGR threshold: F1 of the cross-dataset models per case', 'Overall F1 of the cross-dataset models. Purple tick: Diffstats on the same runs.', k + 5)}
  {figure('mse_vs_igr/' + figs['size_change'], 'MSE against IGR threshold: mean squared IGR of the cross-dataset model divided by that of the in-distribution model', f"Within ±10% in {cs[vm_p]['ratio_within']} (pooled β, MSE), {cs[vi_p]['ratio_within']} (pooled β, IGR), {cs[vm_f]['ratio_within']} (fixed β, MSE) and {cs[vi_f]['ratio_within']} (fixed β, IGR) of {cs[vm_p]['n']} cases.", k + 6)}
  </details>
  {cross_table(c, [vm_f, vi_f, vm_p, vi_p, vm_3, vi_3], names)}
  <details><summary>The per-β sweeps for the cross-dataset models (two figures)</summary>
  {figure('mse_vs_igr/' + figs[('sweep_cross', 'mga-a')], 'MGA-A, cross-dataset models: F1, mean IGR and IGR size at each test beta', 'Same layout as the in-distribution figure above, for the models trained on the other two datasets.', k + 7)}
  {figure('mse_vs_igr/' + figs[('sweep_cross', 'apa')], 'APA, cross-dataset models: F1, mean IGR and IGR size at each test beta', 'Same layout as the in-distribution figure above, for the models trained on the other two datasets.', k + 8)}
  </details>
  <p class="note">Tables of this section: <code>mse_vs_igr/beta_transfer_mean.csv</code> and <code>_cross.csv</code> (the means per group, checkpoint, cutoff and β), <code>mse_vs_igr/beta_transfer_diff.csv</code> and <code>beta_diff_cases.csv</code> (MSE minus IGR, by group and by case), <code>mse_vs_igr/by_beta.csv</code> (every cell of every version, in-distribution and cross-dataset, with the no-removal and perfect-removal values; the share of the attack error removed is kept there as <code>rec</code>) and <code>mse_vs_igr/cross_cases.csv</code>.</p>
</section>
'''
    g.to_csv(os.path.join(fig_dir, 'by_beta.csv'), index=False)
    c.to_csv(os.path.join(fig_dir, 'cross_cases.csv'), index=False)
    return html


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rd = sys.argv[1].rstrip('/')
    out = os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', os.path.basename(rd))
    html = section(rd, out)
    with open(os.path.join(out, 'mse_vs_igr', 'section.html'), 'w', encoding='utf-8') as fh:
        fh.write(html)
    print(os.path.join(out, 'mse_vs_igr'))
