"""Figures of the threshold and scaling study (attacker_detector/frequency_oracles/studies/threshold_scaling/study.py), made locally
from an unpacked run directory.

    python scripts/plots/make_threshold_scaling_figures.py results/threshold_and_scaling_study

One figure per model version, attack, protocol and kind, each comparing that one version with the published
baselines only:

    results/figures/frequency_oracle/<run name>/{in_dist,cross}/<version>/<attack>_<protocol>.png

  top row      F1 along the epsilon, test-beta and r' sweeps: the version, Diffstats and FIAD
  bottom row   signed IGR along the same sweeps: the same three, on the no-removal reference line

Both baselines ran on the study's own held-out runs (the baselines stage of the study; FIAD has no IGR only in a
run directory that was never given that stage, where its F1 is read from the earlier baseline runs of the same
settings instead). IGR axes are linear and symmetric about 0; values beyond the limit are drawn at the edge as
triangles. The comparison tables of the run are copied to side_by_side/.

Bar figures of the transfer to an unseen dataset, one per version and attack:

    results/figures/frequency_oracle/<run name>/cross_vs_in_dist/<version>_<attack>.png

  top      overall F1 per protocol and test dataset: in-distribution model (light) next to the cross-dataset model
           (dark, trained on the other two datasets); Diffstats and FIAD as short lines
  bottom   IGR size (root of the mean squared IGR) of the same models, with Diffstats, FIAD and no removal

"Overall" = all 14 held-out runs of the dataset (9 of them at beta 0.05). Bars above the axis limit are cut at the
edge and carry their value.
"""
import glob
import os
import shutil
import sys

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
from attacker_detector.frequency_oracles.studies.threshold_scaling.table import VARIANTS  # noqa: E402

IGR_LIM = 3.0
PARS = [('epsilon', r'privacy budget $\varepsilon$'), ('test_beta', r'test fake-user share $\beta$'),
        ('splits', "targets per fake user $r'$")]
DEFAULT = {'epsilon': 1.0, 'test_beta': 0.05, 'splits': 4}
FIAD_COL = {'epsilon': 'epsilon', 'test_beta': 'attacker_ratio', 'splits': 'splits'}
FIAD_DIR = {'mga-a': os.path.join(ROOT, 'results', 'archive', 'oat_v3_n500k_v3f', 'baselines')}
# (variant name in the tables, folder, label in the figures)
VERSIONS = [
    ('Fixed beta + fixed threshold', 'fixed_beta_fixed_threshold', 'Fixed β, fixed threshold'),
    ('Pooled beta + fixed threshold', 'pooled_beta_fixed_threshold', 'Pooled β, fixed threshold'),
    ('Fixed beta + utility threshold', 'fixed_beta_dynamic_threshold', 'Fixed β, dynamic threshold'),
    ('Pooled beta + utility threshold', 'pooled_beta_dynamic_threshold', 'Pooled β, dynamic threshold'),
    ('Fixed beta, 3 features scaled + utility threshold', 'fixed_beta_3_features_dynamic_threshold',
     'Fixed β, 3 features, dynamic threshold'),
    ('Fixed beta, 3 features unscaled + utility threshold', 'fixed_beta_3_features_unscaled_dynamic_threshold',
     'Fixed β, 3 features unscaled, dynamic threshold'),
    ('Fixed beta, 4 features unscaled + fixed threshold', 'fixed_beta_4_features_unscaled_fixed_threshold',
     'Fixed β, 4 features unscaled, fixed threshold'),
    ('Fixed beta, 4 features unscaled + utility threshold', 'fixed_beta_4_features_unscaled_dynamic_threshold',
     'Fixed β, 4 features unscaled, dynamic threshold'),
    ('Pooled beta, 4 features unscaled + fixed threshold', 'pooled_beta_4_features_unscaled_fixed_threshold',
     'Pooled β, 4 features unscaled, fixed threshold'),
    ('Pooled beta, 4 features unscaled + utility threshold', 'pooled_beta_4_features_unscaled_dynamic_threshold',
     'Pooled β, 4 features unscaled, dynamic threshold'),
]
C_OURS, C_DIFF, C_FIAD, C_NONE = style.TAB[0], style.TAB[4], style.TAB[5], style.TAB[7]   # matplotlib default cycle
ST_OURS = dict(ls='-', marker='o', ms=5, lw=2.0)
ST_DIFF = dict(ls=':', marker='s', ms=4.5, lw=1.5, fillstyle='none')
ST_FIAD = dict(ls='--', marker='^', ms=5, lw=1.5, fillstyle='none')
ST_NONE = dict(ls='-', marker=None, lw=5, alpha=0.55, solid_capstyle='round')
BAR_PROTOCOLS = ['OUE', 'HST_User', 'OLH_Server', 'HST_Server']
BAR_DATASETS = ['zipf', 'emoji', 'fire']
BAR_LIM = 4.0          # IGR size axis; no removal is at most 3
C_IN = style.TAB_LIGHT[0]   # in-distribution model: the light partner of C_OURS


def fiad_runs(attack, run_dir=None):
    """Per-run FIAD results: the rows of this study's baselines stage when the run directory has them (both
    attacks, every protocol, with IGR; column own = True), otherwise the earlier baseline runs of the same
    settings and seeds (MGA-A only, F1 without IGR). None if neither exists for this attack."""
    own = os.path.join(run_dir, 'baseline_runs', 'baseline_runs.csv') if run_dir else None
    if own and os.path.exists(own):
        d = pd.read_csv(own)
        d = d[(d.model == 'fiad') & (d.attack == attack)].copy()
        if len(d):
            d['own'] = True
            return d
    base = FIAD_DIR.get(attack)
    files = sorted(glob.glob(os.path.join(base, '*', 'fiad', 'baseline_runs.csv'))) if base else []
    if not files:
        return None
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).rename(columns={'F1_Score': 'f1'})
    d['own'] = False
    return d


def fiad_label(runs):
    return 'FIAD' if runs is not None and bool(runs.own.iloc[0]) else 'FIAD (earlier runs of the same settings)'


def fiad_sweep(runs, protocol, par, col='f1'):
    """Mean of one FIAD column over the datasets along one sweep (the other two parameters at their default)."""
    if runs is None or col not in runs.columns:
        return None
    d = runs[runs.protocol == protocol]
    for other, value in DEFAULT.items():
        if other != par:
            d = d[np.isclose(d[FIAD_COL[other]].astype(float), value)]
    return d.groupby(d[FIAD_COL[par]].astype(float))[col].mean() if len(d) else None


def _line(ax, x, y, color, label, lim=None, **kw):
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    ax.plot(x, y if lim is None else np.clip(y, -lim, lim), color=color, label=label, **kw)
    if lim is None:
        return
    for xi, yi in zip(x, y):
        if np.isfinite(yi) and abs(yi) > lim:
            ax.plot([xi], [np.sign(yi) * lim], marker='^' if yi > 0 else 'v', ms=8, color=color, zorder=5)
            ax.annotate(f'{yi:+.1f}', (xi, np.sign(yi) * lim), textcoords='offset points',
                        xytext=(0, -12 if yi > 0 else 7), ha='center', fontsize=7, color=color)


def version_figure(sweeps, fiad, attack, kind, protocol, variant, label, path):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2), sharey='row')
    for j, (par, xlabel) in enumerate(PARS):
        d = sweeps[par]
        d = d[(d.attack == attack) & (d.protocol == protocol)]
        ours, diff, none = (d[d.variant == v] for v in (variant, 'Diffstats', 'No removal'))
        top, bottom = axes[0, j], axes[1, j]
        for ax, col in ((top, 'f1'), (bottom, 'igr')):
            f = fiad_sweep(fiad, protocol, par, col)
            if f is not None:
                f = f[[any(np.isclose(x, v) for v in d[par]) for x in f.index]]
                _line(ax, f.index, f.values, C_FIAD, fiad_label(fiad), None if col == 'f1' else IGR_LIM, **ST_FIAD)
        _line(top, diff[par], diff.f1, C_DIFF, 'Diffstats', **ST_DIFF)
        _line(top, ours[par], ours.f1, C_OURS, label, **ST_OURS)
        _line(bottom, none[par], none.igr, C_NONE, 'no removal (the attack itself)', IGR_LIM, **ST_NONE)
        _line(bottom, diff[par], diff.igr, C_DIFF, 'Diffstats', IGR_LIM, **ST_DIFF)
        _line(bottom, ours[par], ours.igr, C_OURS, label, IGR_LIM, **ST_OURS)
        for ax in (top, bottom):
            ticks = sorted(set(d[par]))
            ax.set_xticks(ticks)
            style.set_data_ticks(ax, ticks)
            ax.tick_params(labelsize=8.5)
            ax.set_xlabel(xlabel, fontsize=9.5)
        top.set_ylim(-0.03, 1.03)
        bottom.set_ylim(-IGR_LIM * 1.14, IGR_LIM * 1.14)
        bottom.axhline(0, color=style.INK_SECONDARY, lw=0.9, zorder=1)
    axes[0, 0].set_ylabel('F1 (fake users)', fontsize=9.5)
    axes[1, 0].set_ylabel('signed IGR (0 = no attack effect left)', fontsize=9.5)
    handles, labels = [], []
    for ax in (axes[0, 0], axes[1, 0]):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h), labels.append(l)
    order = sorted(range(len(labels)), key=lambda k: (labels[k] != label, labels[k] != 'Diffstats',
                                                      not labels[k].startswith('FIAD')))
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc='upper center',
               bbox_to_anchor=(0.5, 1.0), ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle(f'{attack.upper()} · {style.PROTOCOL_LABEL.get(protocol, protocol)} · '
                 f'{"in-distribution" if kind == "in_dist" else "cross-dataset"} model', fontsize=10.5, y=1.045)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def overall(run_dir):
    """Per attack, protocol, test dataset, model kind and version: mean F1 / precision / recall / FPR and the IGR
    size over all held-out runs of the dataset. Diffstats and no removal have kind 'both'."""
    files = sorted(glob.glob(os.path.join(run_dir, 'scores', '*', 'scored_runs.csv')))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    names = {(m, r): v for v, m, r in VARIANTS}
    names.update({('diffstats', None): 'Diffstats', ('no_defense', None): 'No removal'})
    d['variant'] = [names.get((m, r if isinstance(r, str) else None)) for m, r in zip(d.model, d.threshold_rule)]
    g = (d.dropna(subset=['variant']).groupby(['attack', 'protocol', 'dataset_type', 'kind', 'variant'])
         .agg(f1=('f1', 'mean'), precision=('precision', 'mean'), recall=('recall', 'mean'), fpr=('fpr', 'mean'),
              igr2=('igr2', 'mean'), n_runs=('f1', 'size'), none_flagged=('flagged', lambda x: int((x == 0).sum())))
         .reset_index())
    g['size'] = np.sqrt(g.igr2)
    return g


def overall_value(ov, attack, protocol, dataset, variant, kind, col):
    r = ov[(ov.attack == attack) & (ov.protocol == protocol) & (ov.dataset_type == dataset) & (ov.variant == variant)
           & ov.kind.isin([kind, 'both'])]
    return float(r[col].iloc[0]) if len(r) else np.nan


def transfer_figure(ov, fiad, attack, variant, label, path):
    """In-distribution against cross-dataset model of one version: overall F1 and IGR size per protocol and dataset."""
    protocols = [p for p in BAR_PROTOCOLS if p in set(ov[ov.attack == attack].protocol)]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.5, 6.6), sharex=True)
    w, half, slots, centres = 0.36, 0.44, [], []
    for i, P in enumerate(protocols):
        for j, ds in enumerate(BAR_DATASETS):
            x = i * 3.9 + j
            slots.append((x, ds))
            get = lambda variant_, kind, col: overall_value(ov, attack, P, ds, variant_, kind, col)
            for ax, col, lim in ((top, 'f1', None), (bottom, 'size', BAR_LIM)):
                a, b = get(variant, 'in_dist', col), get(variant, 'cross', col)
                for xx, y, c, lab in ((x - w / 2, a, C_IN, 'in-distribution model (trained on the test dataset)'),
                                      (x + w / 2, b, C_OURS, 'cross-dataset model (trained on the other two)')):
                    ax.bar(xx, y if lim is None else min(y, lim), w * 0.94, color=c, label=lab, zorder=2)
                    if lim is not None and y > lim:
                        ax.text(xx, lim * 1.012, f'{y:.0f}', ha='center', va='bottom', fontsize=6.5, color=style.INK_SECONDARY)
                base = get('Diffstats', 'both', col)
                ax.hlines(base, x - half, x + half, color=C_DIFF, lw=1.8, label='Diffstats', zorder=3)
                if col == 'size':
                    ax.hlines(get('No removal', 'both', col), x - half, x + half, color=style.INK_SECONDARY, lw=1.4, ls=(0, (2, 1.4)),
                              label='no removal (the attack itself)', zorder=3)
                elif a > 0 and abs(b - a) >= 0.03:          # mark only the real changes of F1
                    y = max(a, b)
                    y = base if y <= base < y + 0.09 else y      # keep the label clear of the Diffstats line
                    ax.text(x, y + 0.025, f'{100 * (b - a) / a:+.0f}%', ha='center', va='bottom', fontsize=8,
                            color=C_OURS, fontweight='bold')
            if fiad is not None:
                f = fiad[(fiad.protocol == P) & (fiad.dataset_type == ds)]
                if len(f):
                    top.hlines(f.f1.mean(), x - half, x + half, color=C_FIAD, lw=1.8, ls=(0, (4, 1.5)),
                               label=fiad_label(fiad), zorder=3)
                    if 'igr' in f.columns:
                        size = float(np.sqrt((f.igr.astype(float) ** 2).mean()))
                        bottom.hlines(min(size, BAR_LIM), x - half, x + half, color=C_FIAD, lw=1.8,
                                      ls=(0, (4, 1.5)), label=fiad_label(fiad), zorder=3)
                        if size > BAR_LIM:
                            bottom.text(x + half, BAR_LIM * 1.012, f'{size:.0f}', ha='right', va='bottom',
                                        fontsize=6.5, color=C_FIAD)
        centres.append((i * 3.9 + 1, P))
    top.set_ylim(0, 1.0)
    bottom.set_ylim(0, BAR_LIM * 1.07)
    top.set_ylabel('overall F1 (fake users)', fontsize=9.5)
    bottom.set_ylabel('IGR size (0 = no attack effect left)', fontsize=9.5)
    bottom.set_xticks([x for x, _ in slots])
    bottom.set_xticklabels([ds for _, ds in slots], fontsize=8.5)
    for ax in (top, bottom):
        ax.tick_params(axis='y', labelsize=8.5)
        ax.tick_params(axis='x', length=0)
        ax.grid(axis='x', visible=False)
        ax.set_xlim(-0.75, slots[-1][0] + 0.75)
    for x, P in centres:
        bottom.text(x, -0.15, style.PROTOCOL_LABEL.get(P, P), transform=bottom.get_xaxis_transform(), ha='center',
                    va='top', fontsize=10)
    handles, labels = [], []
    for ax in (top, bottom):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h), labels.append(l)
    order = sorted(range(len(labels)), key=lambda k: [labels[k].startswith(s_) for s_ in
                                                      ('in-dist', 'cross', 'Diffstats', 'FIAD', 'no removal')].index(True))
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc='lower center',
               bbox_to_anchor=(0.5, 0.885), ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(f'{attack.upper()} · {label} · tested on a seen and on an unseen dataset', fontsize=10.5, y=0.995)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main(run_dir, out=None):
    run_dir = run_dir.rstrip('/')
    comp = os.path.join(run_dir, 'comparison')
    out = out or os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', os.path.basename(run_dir))
    style.apply()
    fiad = {a: fiad_runs(a, run_dir) for a in ('mga-a', 'apa')}
    n = 0
    for kind in ('in_dist', 'cross'):
        sweeps = {par: pd.read_csv(os.path.join(comp, kind, f'sweep_{par}.csv')) for par, _ in PARS}
        for variant, slug, label in VERSIONS:
            if variant not in set(sweeps['test_beta'].variant):      # a version this run directory does not have
                continue
            os.makedirs(os.path.join(out, kind, slug), exist_ok=True)
            for (attack, protocol), _ in sweeps['test_beta'].groupby(['attack', 'protocol']):
                version_figure(sweeps, fiad[attack], attack, kind, protocol, variant, label,
                               os.path.join(out, kind, slug, f'{attack}_{protocol}.png'))
                n += 1
    ov, m = overall(run_dir), 0
    os.makedirs(os.path.join(out, 'cross_vs_in_dist'), exist_ok=True)
    for variant, slug, label in VERSIONS:
        if variant not in set(ov.variant):
            continue
        for attack in ('mga-a', 'apa'):
            transfer_figure(ov, fiad[attack], attack, variant, label,
                            os.path.join(out, 'cross_vs_in_dist', f'{slug}_{attack}.png'))
            m += 1
    side = os.path.join(out, 'side_by_side')
    os.makedirs(side, exist_ok=True)
    for f in os.listdir(os.path.join(comp, 'side_by_side')):
        shutil.copyfile(os.path.join(comp, 'side_by_side', f), os.path.join(side, f))
    print(f'{n} sweep figures and {m} transfer figures -> {out}')
    return out


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
