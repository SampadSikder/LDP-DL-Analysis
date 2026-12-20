"""Figures of the Bloom-filter RAPPOR feature comparison F1 to F7 (attacker_detector/frequency_oracles/studies/rappor/feature_comparison.py),
made from the tables and pooled histograms of a run directory:

    python scripts/plots/make_rappor_feature_figures.py results/rappor_feature_comparison [output directory]

Output (default results/figures/frequency_oracle/rappor_feature_comparison/), PNG (300 DPI):
  fig1_candidates                 target recall and candidate precision against N at the lowest attacker fraction
  fig2_target_energy              share of the block weights on target positions against N
  fig3_auroc_population_size      AUROC of block_projection and block_overlap against N at the lowest fraction
  fig4_auroc_attacker_fraction    the same against the attacker fraction at the largest N stored for every fraction
  fig5_distribution_<feature>     genuine and fake reports of every method, pooled over replicates (two figures)
  fig6_feature_correlation        Spearman correlation of the four features, per method
  fig7_cross_fitting              in sample minus cross-fitted AUROC against N
Points are means over replicates (one replicate = one independent population); bars are 95% Student-t intervals
over replicates. Targets come from ground truth and are used for evaluation only.
Style: scripts/plots/study_style.py (Seaborn colorblind, white background).
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import study_style as style                                                    # noqa: E402

OUT = os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', 'rappor_feature_comparison')
DATASET_LABEL = {'uniform': 'Uniform population', 'zipf': 'Zipf population'}
ATTACK_LABEL = {'mga-a': 'MGA-A', 'apa': 'APA'}
FEATURE_LABEL = {'block_projection': 'block_projection', 'block_overlap': 'block_overlap',
                 'one_deviation': 'one_deviation', 'excess_share': 'excess_share'}
REFERENCE = 'true_targets'
METHOD_STYLE = {
    'F1': dict(label='F1 bit excess, covariance (E1)', color=style.PURPLE, marker='v', ls='--', open=True),
    'F2': dict(label='F2 bit excess, background-centred (E2)', color=style.ORANGE, marker='D', ls='--', open=True),
    'F3': dict(label='F3 bit excess, compatibility-corrected (E3)', color=style.BLUE, marker='o', ls='--',
               open=True),
    'F4': dict(label='F4 item excess, background-centred (E2)', color=style.ORANGE, marker='D', ls='-', open=False),
    'F5': dict(label='F5 item excess, compatibility-corrected (E3)', color=style.BLUE, marker='o', ls='-',
               open=False),
    'F6': dict(label='F6 item excess, marginal frequencies alone', color=style.GREEN, marker='s', ls='-',
               open=False),
    'F7': dict(label='F7 item excess, covariance (E1)', color=style.PURPLE, marker='v', ls='-', open=False),
    REFERENCE: dict(label='True target positions, equal weights (reference, not a method)', color=style.BLACK,
                    marker='', ls=(0, (1, 2.2)), open=False),
}
SELECTION_STYLE = {
    'bit_excess': dict(label='Cohort-specific bit excess (32 positions per cohort)', color=style.VERMILLION,
                       marker='^', ls='--', open=True),
    'item_excess': dict(label='Cross-cohort item excess (16 items, support counts)', color=style.BLUE, marker='o',
                        ls='-', open=False),
    'item_bit_excess': dict(label='Cross-cohort item excess (16 items, summed bit counts)', color=style.SKY,
                            marker='s', ls='-', open=True),
}
SHORT = {'projection': 'block_projection', 'overlap': 'block_overlap', 'one_deviation': 'one_deviation',
         'excess_share': 'excess_share'}


def select(frame, **where):
    for column, value in where.items():
        frame = frame[np.isclose(frame[column], value)] if isinstance(value, float) else frame[frame[column] == value]
    return frame


def draw(ax, x, part, st, offset=0.0):
    part = part.set_index(x.name).reindex(x)
    mean = part['mean'].to_numpy(float)
    half = ((part['ci_high'] - part['ci_low']) / 2).fillna(0).to_numpy(float)
    keep = np.isfinite(mean)
    positions = np.arange(len(x))[keep] + offset
    ax.errorbar(positions, mean[keep], yerr=half[keep], color=st['color'], marker=st['marker'], ls=st['ls'],
                lw=style.LW * 0.8, ms=style.MS * 0.85, mfc='white' if st['open'] else st['color'],
                mec=st['color'], capsize=1.8, elinewidth=0.8, label=st['label'], zorder=3)


def category_axis(ax, values, label, last_row, fmt='{:,}'):
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels([fmt.format(v) for v in values])
    ax.tick_params(labelbottom=last_row)
    if last_row:
        ax.set_xlabel(label)
    ax.set_xlim(-0.35, len(values) - 0.65)


def panels(T):
    return [(d, a) for d in T['datasets'] for a in T['attacks']]


def panel_title(ax, dataset, attack):
    ax.set_title(f'{DATASET_LABEL.get(dataset, dataset)}, {ATTACK_LABEL.get(attack, attack)}',
                 fontsize=style.FONT['label'], loc='left', pad=3)


def curves(T, table, measurement, by, names, styles, x_column, title, note, ylabel, path, fits, fixed,
           reference=None, hline=None, ylim=None):
    """rows = measurements (or one), columns = dataset x attack; one curve per name in `by`."""
    measurements = measurement if isinstance(measurement, (list, tuple)) else [measurement]
    ylabels = ylabel if isinstance(ylabel, (list, tuple)) else [ylabel]
    grid = panels(T)
    fig, axes = style.panel_grid(len(measurements), len(grid), title, note,
                                 n_legend=len(names) + (reference is not None), sharey='row')
    for r, measure in enumerate(measurements):
        for c, (dataset, attack) in enumerate(grid):
            ax = axes[r, c]
            part = select(T[table], dataset=dataset, measurement=measure, **fixed)
            if x_column == 'beta':            # the matched genuine-only run is beta = 0 of every attack
                part = part[part.attack.isin([attack, 'none'])]
            else:
                part = part[part.attack == attack]
            x = pd.Index(sorted(part[x_column].unique()), name=x_column)
            for i, name in enumerate(names):
                draw(ax, x, part[(part[by] == name) & (part.fit == fits)], styles[name],
                     offset=(i - (len(names) - 1) / 2) * 0.035)
            if reference is not None:
                ref = part[(part[by] == reference) & (part.fit == 'in_sample')]
                if len(ref):
                    draw(ax, x, ref, styles[reference])
            if hline is not None:
                ax.axhline(hline[0], color=style.GREY, lw=0.8, ls=(0, (4, 2)), zorder=1)
                if c == 0 and r == 0:
                    ax.annotate(hline[1], (len(x) - 0.7, hline[0]), xytext=(0, 2), textcoords='offset points',
                                ha='right', va='bottom', fontsize=style.FONT['annot'], color=style.INK_SECONDARY)
            if r == 0:
                panel_title(ax, dataset, attack)
            if c == 0:
                ax.set_ylabel(ylabels[r])
            if ylim:
                ax.set_ylim(*ylim)
            category_axis(ax, list(x), 'total reports N' if x_column == 'n' else r'fake-user share $\beta$',
                          r == len(measurements) - 1, '{:,}' if x_column == 'n' else '{:g}')
    return style.finish(fig, axes, path)


def fig_candidates(T, out):
    return curves(
        T, 'candidate_summary', ['item_recall', 'item_precision'], 'selection', list(SELECTION_STYLE),
        SELECTION_STYLE, 'n',
        f"Candidate selection under Bloom-filter RAPPOR at fake-user share {T['low']:g}",
        'Top: share of the 10 target items among the candidates. Bottom: share of the candidates that are targets '
        '(at most 10 / 16 = 0.625 with 16 candidate items). For the bit excess an item counts as selected in a '
        'cohort when all of its Bloom positions are candidates. Targets come from ground truth; evaluation only. '
        f"Bars: 95% intervals over {T['replicates']} replicates.",
        ['target recall', 'candidate precision'], os.path.join(out, 'fig1_candidates.png'), 'in_sample',
        dict(beta=float(T['low'])), ylim=(-0.03, 1.05))


def fig_target_energy(T, out):
    return curves(
        T, 'method_summary', 'target_energy', 'method', T['methods'], METHOD_STYLE, 'n',
        f"Share of the block weights on target Bloom positions at fake-user share {T['low']:g}",
        'Squared weights of the block a report is scored against (leading eigenvector for F1 to F5 and F7, item '
        f"excess for F6), cross-fitted with {T['folds']} folds, mean over cohorts. Dashed line: a random direction "
        f"over all positions. Bars: 95% intervals over {T['replicates']} replicates.",
        'target energy', os.path.join(out, 'fig2_target_energy.png'), T['fit'], dict(beta=float(T['low'])),
        hline=(T['chance_energy'], 'random direction'), ylim=(0, 1.03))


def fig_auroc_population_size(T, out):
    return curves(
        T, 'method_summary', ['auroc_block_projection', 'auroc_block_overlap'], 'method', T['methods'],
        METHOD_STYLE, 'n',
        f"AUROC of the two block features against the population size at fake-user share {T['low']:g}",
        'Fake against genuine reports of the same experimental round; candidates and block cross-fitted with '
        f"{T['folds']} folds. Dotted: equal weights on the true target positions, a reference from ground truth. "
        f"Bars: 95% intervals over {T['replicates']} replicates.",
        ['AUROC, block_projection', 'AUROC, block_overlap'], os.path.join(out, 'fig3_auroc_population_size.png'),
        T['fit'], dict(beta=float(T['low'])), reference=REFERENCE, hline=(0.5, 'no separation'), ylim=(0.45, 1.0))


def fig_auroc_attacker_fraction(T, out):
    part = T['method_summary']
    T = dict(T, method_summary=part[part.attack != 'none'])
    return curves(
        T, 'method_summary', ['auroc_block_projection', 'auroc_block_overlap'], 'method', T['methods'],
        METHOD_STYLE, 'beta',
        f"AUROC of the two block features against the fake-user share, N = {T['largest']:,}",
        'Fake against genuine reports of the same experimental round; candidates and block cross-fitted with '
        f"{T['folds']} folds. Dotted: equal weights on the true target positions, a reference from ground truth. "
        f"Bars: 95% intervals over {T['replicates']} replicates.",
        ['AUROC, block_projection', 'AUROC, block_overlap'],
        os.path.join(out, 'fig4_auroc_attacker_fraction.png'), T['fit'], dict(n=T['largest']),
        reference=REFERENCE, hline=(0.5, 'no separation'), ylim=(0.45, 1.0))


def fig_distributions(T, out, dataset='zipf', attack='mga-a'):
    written = []
    names = T['methods'] + [REFERENCE]
    for feature in ('block_projection', 'block_overlap'):
        low, high, bins = T['histogram'][feature]
        edges = np.linspace(low, high, bins + 1)
        fig, axes = style.panel_grid(
            2, 4, f"{feature}: genuine and fake reports, {DATASET_LABEL[dataset]}, {ATTACK_LABEL[attack]}, "
                  f"N = {T['largest']:,}, fake-user share {T['low']:g}",
            f"Reports of {T['replicates']} replicates pooled; each class is scaled to unit area. Methods are "
            f"cross-fitted with {T['folds']} folds; the last panel puts equal weights on the true target positions "
            '(reference from ground truth, in sample).', n_legend=2, sharey=False, gap_w=0.5)
        for ax, name in zip(axes.ravel(), names):
            fit = 'in_sample' if name == REFERENCE else T['fit']
            drawn = []
            for cls, color, label in (('genuine', style.BLUE, 'Genuine reports'),
                                      ('fake', style.VERMILLION, 'Fake reports')):
                counts = T['histograms'].get((dataset, T['largest'], attack, T['low'], name, fit, feature, cls))
                if counts is None:
                    continue
                density = counts / counts.sum() / np.diff(edges)
                ax.stairs(density, edges, color=color, lw=1.1, fill=True, alpha=0.28)
                ax.stairs(density, edges, color=color, lw=1.1, label=label)
                drawn.append(counts)
            if drawn:
                total = np.sum(drawn, axis=0)
                used = np.flatnonzero(np.cumsum(total) / total.sum() > 0.0005)
                last = np.flatnonzero(np.cumsum(total) / total.sum() >= 0.9995)
                ax.set_xlim(edges[used[0]], edges[min(last[0] + 1, bins)])
            ax.set_title(METHOD_STYLE[name]['label'] if name != REFERENCE else 'True target positions (reference)',
                         fontsize=style.FONT['tick'], loc='left', pad=3)
            ax.set_yticks([])
        for ax in axes[1]:
            ax.set_xlabel(feature)
        axes[0, 0].set_ylabel('density')
        axes[1, 0].set_ylabel('density')
        fig.subplots_adjust(hspace=0.42)
        written.append(style.finish(fig, axes, os.path.join(out, f'fig5_distribution_{feature}.png')))
    return written


def fig_correlation(T, out, dataset='zipf', attack='mga-a'):
    part = select(T['feature_correlation'], dataset=dataset, attack=attack, n=T['largest'], beta=float(T['low']))
    part = part[(part.statistic == 'spearman') & (part.fit == T['fit'])]
    features = list(FEATURE_LABEL)
    fig, axes = style.panel_grid(
        2, 4, f"Spearman correlation of the four features, {DATASET_LABEL[dataset]}, {ATTACK_LABEL[attack]}, "
              f"N = {T['largest']:,}, fake-user share {T['low']:g}",
        f"Over all reports of an experimental round, cross-fitted, mean over {T['replicates']} replicates. "
        'one_deviation and excess_share depend on the number of one bits alone and are the same for every method.',
        n_legend=0, sharey=False, gap_w=0.62)
    for ax, name in zip(axes.ravel(), T['methods']):
        matrix = np.eye(len(features))
        for _, row in part[part.method == name].iterrows():
            a, b = next((SHORT[first], SHORT[row['features'][len(first) + 1:]]) for first in SHORT
                        if row['features'].startswith(first + '_') and row['features'][len(first) + 1:] in SHORT)
            i, j = features.index(a), features.index(b)
            matrix[i, j] = matrix[j, i] = row['mean']
        ax.imshow(matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        for i in range(len(features)):
            for j in range(len(features)):
                ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', fontsize=style.FONT['annot'],
                        color='white' if abs(matrix[i, j]) > 0.6 else style.INK)
        ax.set_xticks(range(len(features)))
        ax.set_xticklabels([f.replace('_', '\n') for f in features], fontsize=style.FONT['annot'])
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels([f.replace('_', '\n') for f in features], fontsize=style.FONT['annot'])
        ax.grid(False)
        ax.set_title(METHOD_STYLE[name]['label'], fontsize=style.FONT['tick'], loc='left', pad=3)
    for ax in axes.ravel()[len(T['methods']):]:
        ax.axis('off')
    fig.subplots_adjust(hspace=0.62)
    return style.finish(fig, axes, os.path.join(out, 'fig6_feature_correlation.png'))


def fig_cross_fitting(T, out):
    gap = T['cross_fit_gap'].rename(columns={'difference_mean': 'mean', 'difference_ci_low': 'ci_low',
                                             'difference_ci_high': 'ci_high'}).assign(fit='gap')
    return curves(
        dict(T, gap=gap), 'gap', ['auroc_block_projection', 'auroc_block_overlap'], 'method', T['methods'],
        METHOD_STYLE, 'n', f"In sample minus cross-fitted AUROC at fake-user share {T['low']:g}",
        'Positive: scoring a report with candidates and a block it helped to estimate raises its AUROC. Paired '
        f"difference on the same stored runs, {T['folds']} folds. Bars: 95% intervals over {T['replicates']} "
        'replicates.',
        ['AUROC difference,\nblock_projection', 'AUROC difference,\nblock_overlap'],
        os.path.join(out, 'fig7_cross_fitting.png'), 'gap', dict(beta=float(T['low'])), hline=(0.0, ''))


def load(run_dir):
    with open(os.path.join(run_dir, 'settings.json')) as f:
        cfg = json.load(f)
    T = {name: pd.read_csv(os.path.join(run_dir, 'tables', f'{name}.csv'))
         for name in ('candidate_summary', 'method_summary', 'cross_fit_gap', 'feature_correlation')}
    stored = np.load(os.path.join(run_dir, 'histograms.npz'))
    T['histograms'] = {}
    for i, key in enumerate(stored['keys']):
        dataset, n, attack, beta, method, fit, feature, cls = str(key).split('|')
        T['histograms'][(dataset, int(n), attack, float(beta), method, fit, feature, cls)] = stored[f'h{i}']
    summary = T['method_summary']
    betas = sorted(b for b in summary.beta.unique() if b > 0)
    complete = [n for n in sorted(summary.n.unique())
                if set(betas) <= set(summary[summary.n == n].beta.unique())]
    T.update(datasets=[d for d in ('uniform', 'zipf') if d in set(summary.dataset)],
             attacks=[a for a in ('mga-a', 'apa') if a in set(summary.attack)], low=betas[0],
             largest=max(complete or summary.n.unique()), folds=cfg['folds'],
             fit='cross_fitted' if cfg['folds'] >= 2 else 'in_sample',
             replicates=int(summary.replicates.max()), methods=[m for m in METHOD_STYLE if m != REFERENCE],
             histogram=cfg['histogram'])
    T['chance_energy'] = float(summary[summary.measurement == 'target_position_share']['mean'].mean())
    return T


def main(run_dir, out=OUT):
    T = load(run_dir)
    os.makedirs(out, exist_ok=True)
    style.apply()
    written = [fig_candidates(T, out), fig_target_energy(T, out), fig_auroc_population_size(T, out),
               fig_auroc_attacker_fraction(T, out), *fig_distributions(T, out), fig_correlation(T, out),
               fig_cross_fitting(T, out)]
    for path in written:
        print(os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main(*sys.argv[1:3])
