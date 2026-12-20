"""Figures of the MSE threshold study (attacker_detector/frequency_oracles/studies/mse_threshold/study.py), made locally from an unpacked
run directory.

    python scripts/plots/make_mse_threshold_figures.py results/mse_threshold_scaling_study

One figure per model version, attack, protocol and kind, each comparing that one version with the published
baselines only:

    results/figures/frequency_oracle/<run name>/{in_dist,cross}/<version>/<attack>_<protocol>.png

  top row      F1 along the epsilon, test-beta and r' sweeps: the version, Diffstats and FIAD
  middle row   IGR size (root of the mean squared IGR): the version and Diffstats, on the no-removal reference line
  bottom row   signed IGR along the same sweeps: the version and Diffstats, on the no-removal reference line

IGR size = root of the mean squared IGR over the runs of a point: 0 = no attack effect left on the sum of the
target items, about 1 = the attack as intended. The target-item error (100 * root of the mean squared error of the 10
target items, in percentage points) is the quantity the MSE threshold minimizes; it stays in the CSV tables but is
not drawn. Diffstats was run on the study's held-out users. FIAD was not: its F1 comes from the threshold and
scaling study's runs of the same settings and seeds (other LDP noise) and it has no IGR line here. IGR axes are
linear; values beyond the limit are drawn at the edge as triangles. Colours: matplotlib's default cycle (the version
C0 blue, Diffstats C4 purple, FIAD C5 brown, no removal grey). The comparison tables of the run are copied to
side_by_side/.

Bar figures of the transfer to an unseen dataset, one per version and attack:

    results/figures/frequency_oracle/<run name>/cross_vs_in_dist/<version>_<attack>.png

  top      overall F1 per protocol and test dataset: in-distribution model (light) next to the cross-dataset model
           (dark, trained on the other two datasets); Diffstats and FIAD as short lines
  bottom   IGR size of the same models, with Diffstats, FIAD and no removal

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
from make_threshold_scaling_figures import (BAR_DATASETS, BAR_LIM, BAR_PROTOCOLS, C_DIFF, C_FIAD, C_IN, C_NONE,  # noqa: E402
                                            C_OURS, IGR_LIM, PARS, ST_DIFF, ST_FIAD, ST_NONE, ST_OURS, _line,
                                            fiad_runs, fiad_sweep, overall_value)
from attacker_detector.frequency_oracles.studies.mse_threshold.table import SOURCE_IGR, VARIANTS  # noqa: E402

# FIAD was not run on this study's simulations; its rows come from the threshold and scaling study's own
# re-simulation of the same settings and seeds (other LDP noise), under both attacks
FIAD_RUN_DIR = os.path.join(ROOT, 'results', 'threshold_and_scaling_study')
# (variant name in the tables, folder, label in the figures)
VERSIONS = [
    ('Fixed beta + fixed threshold', 'fixed_beta_fixed_threshold', 'Fixed β, fixed threshold'),
    ('Pooled beta + fixed threshold', 'pooled_beta_fixed_threshold', 'Pooled β, fixed threshold'),
    ('Fixed beta + MSE threshold', 'fixed_beta_mse_threshold', 'Fixed β, MSE threshold'),
    ('Pooled beta + MSE threshold', 'pooled_beta_mse_threshold', 'Pooled β, MSE threshold'),
    ('Fixed beta, 3 features + fixed threshold', 'fixed_beta_3_features_fixed_threshold',
     'Fixed β, 3 features, fixed threshold'),
    ('Fixed beta, 3 features + MSE threshold', 'fixed_beta_3_features_mse_threshold',
     'Fixed β, 3 features, MSE threshold'),
    ('Pooled beta + MSE threshold, all-beta calibration', 'pooled_beta_mse_threshold_all_beta_calibration',
     'Pooled β, MSE threshold calibrated on every β'),
]


def err(mse):
    """Mean squared error of the target items -> error in percentage points of frequency."""
    return 100.0 * np.sqrt(mse)


def version_figure(sweeps, fiad, attack, kind, protocol, variant, label, path):
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 8.8), sharey='row')
    for j, (par, xlabel) in enumerate(PARS):
        d = sweeps[par]
        d = d[(d.attack == attack) & (d.protocol == protocol)]
        ours, diff, none = (d[d.variant == v] for v in (variant, 'Diffstats', 'No removal'))
        top, mid, bottom = axes[0, j], axes[1, j], axes[2, j]
        f = fiad_sweep(fiad, protocol, par)
        if f is not None:
            f = f[[any(np.isclose(x, v) for v in d[par]) for x in f.index]]
            _line(top, f.index, f.values, C_FIAD, 'FIAD (threshold-study runs of the same settings)', **ST_FIAD)
        _line(top, diff[par], diff.f1, C_DIFF, 'Diffstats', **ST_DIFF)
        _line(top, ours[par], ours.f1, C_OURS, label, **ST_OURS)
        _line(mid, none[par], np.sqrt(none.igr2), C_NONE, 'no removal (the attack itself)', IGR_LIM, **ST_NONE)
        _line(mid, diff[par], np.sqrt(diff.igr2), C_DIFF, 'Diffstats', IGR_LIM, **ST_DIFF)
        _line(mid, ours[par], np.sqrt(ours.igr2), C_OURS, label, IGR_LIM, **ST_OURS)
        _line(bottom, none[par], none.igr, C_NONE, 'no removal (the attack itself)', IGR_LIM, **ST_NONE)
        _line(bottom, diff[par], diff.igr, C_DIFF, 'Diffstats', IGR_LIM, **ST_DIFF)
        _line(bottom, ours[par], ours.igr, C_OURS, label, IGR_LIM, **ST_OURS)
        for ax in (top, mid, bottom):
            ticks = sorted(set(d[par]))
            ax.set_xticks(ticks)
            style.set_data_ticks(ax, ticks)
            ax.tick_params(labelsize=8.5)
            ax.set_xlabel(xlabel, fontsize=9.5)
        top.set_ylim(-0.03, 1.03)
        mid.set_ylim(-0.05, IGR_LIM * 1.14)
        bottom.set_ylim(-IGR_LIM * 1.14, IGR_LIM * 1.14)
        bottom.axhline(0, color=style.INK_SECONDARY, lw=0.9, zorder=1)
    axes[0, 0].set_ylabel('F1 (fake users)', fontsize=9.5)
    axes[1, 0].set_ylabel('IGR size after removal\n(0 = no attack effect left)', fontsize=9.5)
    axes[2, 0].set_ylabel('signed IGR (0 = no attack effect left)', fontsize=9.5)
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
                 f'{"in-distribution" if kind == "in_dist" else "cross-dataset"} model', fontsize=10.5, y=1.032)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def overall(run_dir):
    """Per attack, protocol, test dataset, model kind and version: mean F1 / precision / recall / FPR, the
    target-item error (CSV only) and the IGR size over all held-out runs of the dataset. Diffstats, no removal and perfect
    removal have kind 'both'."""
    files = sorted(glob.glob(os.path.join(run_dir, 'scores', '*', 'scored_runs.csv')))
    d = pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)
    names = {(m, r): v for v, m, r in VARIANTS + SOURCE_IGR}
    d['variant'] = [names.get((m, r)) for m, r in zip(d.model, d.threshold_rule)]
    g = (d.dropna(subset=['variant']).groupby(['attack', 'protocol', 'dataset_type', 'kind', 'variant'])
         .agg(f1=('f1', 'mean'), precision=('precision', 'mean'), recall=('recall', 'mean'), fpr=('fpr', 'mean'),
              mse_target=('mse_target', 'mean'), igr2=('igr2', 'mean'), n_runs=('f1', 'size'),
              none_flagged=('flagged', lambda x: int((x == 0).sum())))
         .reset_index())
    g['err'] = err(g.mse_target)
    g['size'] = np.sqrt(g.igr2)
    return g


def transfer_figure(ov, fiad, attack, variant, label, path):
    """In-distribution against cross-dataset model of one version: overall F1 and IGR size per protocol and
    dataset."""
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
                        ax.text(xx, lim * 1.012, f'{y:.1f}', ha='center', va='bottom', fontsize=6.5,
                                color=style.INK_SECONDARY)
                base = get('Diffstats', 'both', col)
                ax.hlines(min(base, lim) if lim else base, x - half, x + half, color=C_DIFF, lw=1.8, label='Diffstats',
                          zorder=3)
                if col == 'size':
                    ax.hlines(min(get('No removal', 'both', col), lim), x - half, x + half, color=style.INK_SECONDARY, lw=1.4,
                              ls=(0, (2, 1.4)), label='no removal (the attack itself)', zorder=3)
                elif a > 0 and abs(b - a) >= 0.03:          # mark only the real changes of F1
                    y = max(a, b)
                    y = base if y <= base < y + 0.09 else y      # keep the label clear of the Diffstats line
                    ax.text(x, y + 0.025, f'{100 * (b - a) / a:+.0f}%', ha='center', va='bottom', fontsize=8,
                            color=C_OURS, fontweight='bold')
            if fiad is not None:
                f = fiad[(fiad.protocol == P) & (fiad.dataset_type == ds)].f1
                if len(f):
                    top.hlines(f.mean(), x - half, x + half, color=C_FIAD, lw=1.8, ls=(0, (4, 1.5)),
                               label='FIAD (threshold-study runs of the same settings)', zorder=3)
        centres.append((i * 3.9 + 1, P))
    top.set_ylim(0, 1.0)
    bottom.set_ylim(0, BAR_LIM * 1.07)
    top.set_ylabel('overall F1 (fake users)', fontsize=9.5)
    bottom.set_ylabel('IGR size after removal', fontsize=9.5)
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
    fiad = {a: fiad_runs(a, FIAD_RUN_DIR) for a in ('mga-a', 'apa')}
    n = 0
    for kind in ('in_dist', 'cross'):
        sweeps = {par: pd.read_csv(os.path.join(comp, kind, f'sweep_{par}.csv')) for par, _ in PARS}
        for variant, slug, label in VERSIONS:
            os.makedirs(os.path.join(out, kind, slug), exist_ok=True)
            for (attack, protocol), _ in sweeps['test_beta'].groupby(['attack', 'protocol']):
                version_figure(sweeps, fiad[attack], attack, kind, protocol, variant, label,
                               os.path.join(out, kind, slug, f'{attack}_{protocol}.png'))
                n += 1
    ov, m = overall(run_dir), 0
    os.makedirs(os.path.join(out, 'cross_vs_in_dist'), exist_ok=True)
    for variant, slug, label in VERSIONS:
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
