"""Figures of the Bloom-filter RAPPOR compatibility correction (attacker_detector/frequency_oracles/studies/rappor/correction_validation.py),
made from the tables and example matrices of a run directory:

    python scripts/plots/make_rappor_correction_figures.py results/rappor_correction [output directory]

Output (default results/figures/frequency_oracle/rappor_correction/), every figure as PNG (300 DPI) and PDF:
  fig1_genuine_matrices          E1, E2 and E3 of one genuine cohort: one experimental round, and the mean over
                                 replicates on the positions of the most frequent items
  fig2_corrected_matrices        E3 of the genuine-only, MGA-A and APA population (common colour scale)
  fig3_residual_vs_cohort_size   RMS entry on eligible pairs of genuine cohorts against the cohort size
  fig4_variance_inflation        variance of the randomized estimators relative to E3, theory and simulation
  fig5_target_residuals          mean entry of target-target, target-other and other-other pairs against beta
  fig6_largest_eigenvalue        largest eigenvalue of the five matrices against beta
  fig7_target_energy             share of the leading eigenvector on target positions against beta
  fig8_budget_controls           attacks against reports with the same number of one bits placed at random
Points are means over replicates (one replicate = one independent population); bars are 95% Student-t intervals
over replicates. Target positions come from ground truth and are used for display and evaluation only.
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
from matplotlib.lines import Line2D
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import study_style as style                                                    # noqa: E402
from attacker_detector.frequency_oracles.generation import rappor_run          # noqa: E402
from attacker_detector.frequency_oracles.protocols import rappor               # noqa: E402
from attacker_detector.frequency_oracles.protocols.rappor import RapporConfig  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', 'rappor_correction')
DATASET_LABEL = {'uniform': 'Uniform population', 'zipf': 'Zipf population'}
ATTACK_LABEL = {'mga-a': 'MGA-A', 'apa': 'APA'}
ATTACK_COLOR = {'mga-a': style.VERMILLION, 'apa': style.BLUE}
ATTACK_MARKER = {'mga-a': 's', 'apa': 'o'}
METHOD_STYLE = {
    'E1': dict(label='E1 empirical covariance', color=style.GREY, marker='v', ls='--'),
    'E2': dict(label='E2 background-centred second moment', color=style.ORANGE, marker='D', ls='--'),
    'E3': dict(label='E3 compatibility-corrected', color=style.BLUE, marker='o', ls='-'),
    'E4': dict(label='E4 randomized retention 0.75', color=style.GREEN, marker='s', ls='-'),
    'E5': dict(label='E5 randomized retention 0.50', color=style.PURPLE, marker='^', ls='-'),
}
GENUINE_LABEL = 'Genuine reports only'


def save(fig, out, name, handles=None, labels=None, ncol=None):
    """Shared legend below the panels; PNG and PDF."""
    w, h = fig.get_size_inches()
    if handles:
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.06 / h),
                   ncol=ncol or min(len(labels), style.legend_ncol(w)), fontsize=style.FONT['legend'],
                   frameon=False, handlelength=2.6, columnspacing=1.6)
    paths = [os.path.join(out, f'{name}.{ext}') for ext in ('png', 'pdf')]
    for path in paths:
        fig.savefig(path, dpi=style.DPI, facecolor='white')
    plt.close(fig)
    return paths


def unique_handles(axes):
    found = {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            found.setdefault(l, h)
    return list(found.values()), list(found.keys())


def mean_ci(values):
    """Mean and half width of the 95% Student-t interval over replicates."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan), 0.0
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def over_beta(runs, measurement, dataset, n, attack, kind, method, genuine=True):
    """beta, mean, half width of one curve; beta = 0 is the matched genuine-only run of the same populations."""
    part = runs[(runs.dataset == dataset) & (runs.n == n) & (runs.method == method)]
    rows = []
    if genuine:
        rows.append((0.0, *mean_ci(part[part.kind == 'genuine'][measurement])))
    attacked = part[(part.attack == attack) & (part.kind == kind)]
    for beta, group in attacked.groupby('beta'):
        rows.append((float(beta), *mean_ci(group[measurement])))
    return np.array(rows).T


def errorbar(ax, x, y, half, *, color, marker, ls='-', label=None, offset=0.0, open_marker=False, lw=None):
    ax.errorbar(np.asarray(x) + offset, y, yerr=half, color=color, marker=marker, ls=ls, lw=lw or style.LW * 0.8,
                ms=style.MS * 0.85, mfc='white' if open_marker else color, mec=color, capsize=1.8, elinewidth=0.8,
                label=label, zorder=3)


def panel_title(ax, text):
    ax.set_title(text, fontsize=style.FONT['label'], loc='left', pad=3)


def beta_axis(ax, betas, last_row):
    ax.set_xticks(betas)
    ax.set_xticklabels([f'{b:g}' for b in betas])
    ax.tick_params(labelbottom=last_row)
    if last_row:
        ax.set_xlabel(r'fake-user share $\beta$')


# ---- heatmaps ------------------------------------------------------------------------------------------------------

def heatmap_grid(nrows, ncols, title, note, cell=2.35, legend=False):
    """Square panels with one colour bar per row on the right."""
    style.apply()
    import textwrap
    left, right, gap, bar = 0.62, 0.95, 0.30, 0.10
    w = left + ncols * cell + (ncols - 1) * gap + right
    title_lines = textwrap.wrap(title, int(w * 11.5))
    note_lines = textwrap.wrap(note, int(w * 16.5))
    top = 0.16 + 0.19 * len(title_lines) + 0.135 * len(note_lines) + 0.34
    bottom, vgap = 0.86 if legend else 0.50, 0.62
    h = top + nrows * cell + (nrows - 1) * vgap + bottom
    fig = plt.figure(figsize=(w, h))
    axes = np.empty((nrows, ncols), dtype=object)
    bars = []
    for i in range(nrows):
        y0 = (bottom + (nrows - 1 - i) * (cell + vgap)) / h
        for j in range(ncols):
            axes[i, j] = fig.add_axes([(left + j * (cell + gap)) / w, y0, cell / w, cell / h])
        bars.append(fig.add_axes([(left + ncols * cell + (ncols - 1) * gap + 0.14) / w, y0, bar / w, cell / h]))
    fig.text(0.25 * left / w, 1 - 0.12 / h, '\n'.join(title_lines), fontsize=style.FONT['title'], fontweight='bold',
             va='top', ha='left', color=style.INK)
    fig.text(0.25 * left / w, 1 - (0.16 + 0.19 * len(title_lines) + 0.03) / h, '\n'.join(note_lines),
             fontsize=style.FONT['note'], va='top', ha='left', color=style.INK_SECONDARY, linespacing=1.25)
    return fig, axes, bars


def draw_matrix(ax, matrix, limit, title, xlabel='Bloom position', ylabel=None, extent=None):
    shown = np.array(matrix, float)
    np.fill_diagonal(shown, 0.0)
    image = ax.imshow(shown, cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='nearest', extent=extent)
    panel_title(ax, title)
    ax.grid(False)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    else:
        ax.tick_params(labelleft=False)
    return image


def colour_bar(fig, bar, image, label):
    cb = fig.colorbar(image, cax=bar)
    cb.set_label(label, fontsize=style.FONT['tick'])
    cb.ax.tick_params(labelsize=style.FONT['tick'] - 0.6)
    cb.outline.set_visible(False)


def fig_genuine_matrices(X, cfg, out, top_items=6):
    dataset = 'zipf' if 'zipf' in cfg['datasets'] else cfg['datasets'][0]
    n, reps = cfg['example_n'], cfg['experiments']
    config = RapporConfig(**cfg['config'])
    # positions of the most frequent items first (item prior: validation only, for display)
    prior = rappor_run.synthetic_prior(dataset, config.d)
    first = []
    for x in np.argsort(-prior, kind='stable')[:top_items]:
        first += [int(i) for i in rappor.encoding(config).positions[0, x] if int(i) not in first]
    zoom = 2 * len(first)
    order = np.concatenate([first, np.setdiff1d(np.arange(config.B), first)])[:zoom]
    fig, axes, bars = heatmap_grid(
        2, 3, 'Second-moment matrices of one genuine cohort',
        f'{DATASET_LABEL[dataset]}, N = {n:,}, cohort 0, genuine reports only; diagonal not shown. Top: one '
        f'experimental round, all {config.B} Bloom positions; the three matrices differ by less than their '
        f'finite-sample noise. Bottom: mean over {reps} replicates, Bloom positions of the {top_items} most frequent '
        f'items first (first {zoom} shown): the two positions one item activates together keep a positive entry '
        'in E1 and E2, which the compatibility mask sets to zero in E3.', legend=True)
    rows = [('Bloom position, one experimental round',
             [X[f'{dataset}_none_0_genuine_{m}'] for m in ('E1', 'E2', 'E3')], None),
            (f'position rank, mean over {reps} replicates',
             [X[f'{dataset}_mean_{m}'][np.ix_(order, order)] for m in ('E1', 'E2', 'E3')], (0, zoom, zoom, 0))]
    for i, (row_label, matrices, extent) in enumerate(rows):
        off = [m[~np.eye(len(m), dtype=bool)] for m in matrices]
        limit = float(np.quantile(np.abs(np.concatenate(off)), 0.999 if i == 0 else 0.995))
        for j, (method, matrix) in enumerate(zip(('E1', 'E2', 'E3'), matrices)):
            image = draw_matrix(axes[i, j], matrix, limit, f"{METHOD_STYLE[method]['label']}",
                                xlabel='position rank (most frequent items first)' if i == 1 else '',
                                ylabel=row_label if j == 0 else None, extent=extent)
            if i == 1:
                edge = len(first)
                axes[i, j].plot([0, edge, edge, 0, 0], [0, 0, edge, edge, 0], color=style.INK, lw=0.9)
        colour_bar(fig, bars[i], image, 'entry')
    handles = [Line2D([], [], color=style.INK, lw=0.9, label=f'Positions of the {top_items} most frequent items')]
    return save(fig, out, 'fig1_genuine_matrices', handles, [h.get_label() for h in handles])


def fig_corrected_matrices(X, cfg, out):
    dataset = 'zipf' if 'zipf' in cfg['datasets'] else cfg['datasets'][0]
    n, beta = cfg['example_n'], max(cfg['ratios'])
    targets = X[f'{dataset}_none_0_targets']
    order = np.concatenate([targets, np.setdiff1d(np.arange(cfg['config']['B']), targets)])
    zoom = min(cfg['config']['B'], 3 * len(targets))
    fig, axes, bars = heatmap_grid(
        2, 3, 'Compatibility-corrected matrix E3: genuine-only, MGA-A and APA population',
        f'{DATASET_LABEL[dataset]}, N = {n:,}, cohort 0, one experimental round, fake-user share {beta:g}; one '
        f'colour scale for all panels. Top: all {cfg["config"]["B"]} Bloom positions in their natural order. '
        f'Bottom: positions reordered so that the {len(targets)} target positions come first (first {zoom} shown); '
        'the reordering uses ground truth and is for display only.', legend=True)
    panels = [(GENUINE_LABEL, X[f'{dataset}_none_0_genuine_E3'])]
    panels += [(f'{ATTACK_LABEL[a]}, ' + r'$\beta$' + f' = {beta:g}', X[f'{dataset}_{a}_{beta:g}_mixed_E3'])
               for a in cfg['attacks']]
    limit = float(max(np.quantile(np.abs(m), 0.9995) for _, m in panels))
    for j, (label, matrix) in enumerate(panels):
        image = draw_matrix(axes[0, j], matrix, limit, label, xlabel='',
                            ylabel='Bloom position, natural order' if j == 0 else None)
        sub = matrix[np.ix_(order[:zoom], order[:zoom])]
        draw_matrix(axes[1, j], sub, limit, label, xlabel='position rank (target positions first)',
                    ylabel='position rank' if j == 0 else None, extent=(0, zoom, zoom, 0))
        edge = len(targets)
        axes[1, j].plot([0, edge, edge, 0, 0], [0, 0, edge, edge, 0], color=style.INK, lw=0.9)
    for bar in bars:
        colour_bar(fig, bar, image, 'entry')
    handles = [Line2D([], [], color=style.INK, lw=0.9, label='Target-target block')]
    return save(fig, out, 'fig2_corrected_matrices', handles, [h.get_label() for h in handles])


# ---- genuine noise -------------------------------------------------------------------------------------------------

def fig_residual_vs_cohort_size(T, cfg, out):
    cohorts = T['genuine_cohort_metrics']
    cohorts = cohorts[cohorts.pair_set == 'eligible']
    c = cfg['config']
    p0 = c['f'] / 2 * c['q'] + (1 - c['f'] / 2) * c['p']
    delta = (1 - c['f']) * (c['q'] - c['p'])
    second = p0 * (1 - p0) + c['h'] / c['B'] * delta * (1 - 2 * p0)        # mean E[Z_i^2] over positions
    fig, axes = style.panel_grid(
        1, len(cfg['datasets']), 'Genuine cohorts: RMS entry on eligible pairs against the cohort size',
        'One point per cohort size class (cohorts of the same N), mean over cohorts and replicates of the RMS entry; '
        'both axes logarithmic. Lines: the finite-sample noise level E[Z^2] / sqrt(pi n_c) of a matrix whose '
        'expectation is zero. E1 and E2 coincide with E3 on these pairs to within 0.3%.', n_legend=6)
    for j, dataset in enumerate(cfg['datasets']):
        ax = axes[0, j]
        part = cohorts[cohorts.dataset == dataset]
        sizes = np.array(sorted(part.groupby('n').n_c.mean()))
        grid = np.geomspace(sizes.min() * 0.8, sizes.max() * 1.25, 50)
        for method in ('E3', 'E4', 'E5'):
            st = METHOD_STYLE[method]
            pi = cfg['retention'].get(method, 1.0)
            ax.plot(grid, second / np.sqrt(pi * grid), color=st['color'], lw=style.LW_REF, ls=':', zorder=2)
            points = part[part.method == method].groupby('n').agg(n_c=('n_c', 'mean'), rms=('rms', 'mean'))
            ax.plot(points.n_c, points.rms, color=st['color'], marker=st['marker'], ls='', ms=style.MS,
                    label=st['label'], zorder=3)
        points = part[part.method == 'E1'].groupby('n').agg(n_c=('n_c', 'mean'), rms=('rms', 'mean'))
        ax.plot(points.n_c, points.rms, color=METHOD_STYLE['E1']['color'], marker='x', ls='', ms=style.MS + 1.5,
                label=METHOD_STYLE['E1']['label'], zorder=4)
        ax.plot([], [], color=style.INK_SECONDARY, lw=style.LW_REF, ls=':', label='Noise level of a zero-mean matrix')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks(sizes)
        ax.set_xticklabels([f'{s:,.0f}' for s in sizes])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.3f'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([0.005, 0.0075, 0.01, 0.015, 0.02])
        ax.set_xlabel(r'mean cohort size $n_c$')
        panel_title(ax, DATASET_LABEL[dataset])
        if j == 0:
            ax.set_ylabel('RMS entry, eligible pairs')
    return save(fig, out, 'fig3_residual_vs_cohort_size', *unique_handles(axes))


def fig_variance_inflation(T, cfg, out):
    inflation, parts = T['variance_inflation'], T['variance_decomposition']
    estimates = [('per_user_ratio', 'Per user: variance of the kept, reweighted product', style.BLUE, 'o'),
                 ('squared_rms_ratio', 'Per run: squared RMS matrix entry', style.ORANGE, 's'),
                 ('across_replicates_ratio', 'Across replicates: variance of a fixed entry', style.GREEN, '^')]
    fig, axes = style.panel_grid(
        1, len(cfg['datasets']), 'Randomized retention: variance relative to the deterministic correction E3',
        'Eligible pairs of genuine cohorts; every N is one point per estimate (points of the three N overlap). '
        'Theory: Var = E[W^2] / pi - E[W]^2, which is 1 / pi when the expectation is zero. Diamonds: 1 + variance '
        'over repeated retention draws on fixed reports, divided by the variance over populations.', n_legend=5)
    grid = np.linspace(0.45, 1.05, 100)
    for j, dataset in enumerate(cfg['datasets']):
        ax = axes[0, j]
        ax.plot(grid, 1 / grid, color=style.BLACK, lw=style.LW_REF, label=r'Theory, $1/\pi$', zorder=2)
        part = inflation[inflation.dataset == dataset]
        for k, (column, label, color, marker) in enumerate(estimates):
            ax.plot(part.pi + (k - 1.5) * 0.012, part[column], color=color, marker=marker, ls='', ms=style.MS * 0.9,
                    mfc='white', mew=1.1, label=label, zorder=3)
        draws = parts[parts.dataset == dataset]
        if len(draws):
            ax.plot(draws.pi + 1.5 * 0.012, 1 + draws.retention_over_population, color=style.PURPLE, marker='D',
                    ls='', ms=style.MS * 0.8, mfc='white', mew=1.1, label='Repeated retention draws', zorder=3)
        ax.set_xticks([0.5, 0.75, 1.0])
        ax.set_xticklabels(['0.50 (E5)', '0.75 (E4)', '1 (E3)'])
        ax.set_xlim(0.44, 1.06)
        ax.set_xlabel(r'retention probability $\pi$')
        panel_title(ax, DATASET_LABEL[dataset])
        if j == 0:
            ax.set_ylabel('variance / variance of E3')
    return save(fig, out, 'fig4_variance_inflation', *unique_handles(axes))


# ---- fake users ----------------------------------------------------------------------------------------------------

def fig_target_residuals(T, cfg, out):
    runs = T['run_metrics']
    n, betas = cfg['example_n'], [0.0] + list(cfg['ratios'])
    groups = [('A_mean', 'both positions in the target set'), ('B_mean', 'one position in the target set'),
              ('C_mean', 'no position in the target set')]
    fig, axes = style.panel_grid(
        len(groups), len(cfg['datasets']),
        'Mean entry of E3 on eligible pairs, by target membership, against the fake-user share',
        f'N = {n:,}; genuine and fake reports together. Share 0 = the matched genuine-only run. Dashed: every fake '
        'report replaced by one with the same number of one bits at random positions. Target positions: ground '
        'truth, evaluation only.',
        n_legend=5, sharey='row')
    for i, (measurement, label) in enumerate(groups):
        for j, dataset in enumerate(cfg['datasets']):
            ax = axes[i, j]
            ax.axhline(0, color=style.GREY, lw=style.LW_REF, zorder=1)
            for k, attack in enumerate(cfg['attacks']):
                color, marker = ATTACK_COLOR[attack], ATTACK_MARKER[attack]
                x, y, half = over_beta(runs, measurement, dataset, n, attack, 'mixed', 'E3')
                errorbar(ax, x, y, half, color=color, marker=marker, label=ATTACK_LABEL[attack],
                         offset=(k - 0.5) * 0.003)
                x, y, half = over_beta(runs, measurement, dataset, n, attack, 'mixed_control', 'E3')
                errorbar(ax, x, y, half, color=color, marker=marker, ls='--', open_marker=True,
                         label=f'{ATTACK_LABEL[attack]}, same one-bit counts at random positions',
                         offset=(k - 0.5) * 0.003)
            panel_title(ax, f'{DATASET_LABEL[dataset]}: {label}')
            beta_axis(ax, betas, i == len(groups) - 1)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.4f'))
            if j == 0:
                ax.set_ylabel('mean entry')
    ax.plot([], [], color=style.GREY, lw=style.LW_REF, label='Zero (expectation for genuine reports)')
    return save(fig, out, 'fig5_target_residuals', *unique_handles(axes), ncol=2)


def _spectral_panels(T, cfg, out, measurement, name, title, note, ylabel, reference=None):
    runs = T['run_metrics']
    betas = [0.0] + list(cfg['ratios'])
    rows = [(d, a) for d in cfg['datasets'] for a in cfg['attacks']]
    fig, axes = style.panel_grid(len(rows), len(cfg['n']), title, note, n_legend=6, sharey=True)
    for i, (dataset, attack) in enumerate(rows):
        for j, n in enumerate(cfg['n']):
            ax = axes[i, j]
            if reference:
                part = runs[(runs.dataset == dataset) & (runs.n == n) & (runs.kind == 'genuine')]
                ax.axhline(part[reference].mean(), color=style.GREY, lw=style.LW_REF, ls=':',
                           label='Random direction, |T| / B', zorder=1)
            for k, method in enumerate(METHOD_STYLE):
                st = METHOD_STYLE[method]
                x, y, half = over_beta(runs, measurement, dataset, n, attack, 'mixed', method)
                errorbar(ax, x, y, half, color=st['color'], marker=st['marker'], ls=st['ls'], label=st['label'],
                         offset=(k - 2) * 0.0022)
            panel_title(ax, f'{DATASET_LABEL[dataset]}, {ATTACK_LABEL[attack]}, N = {n:,}')
            beta_axis(ax, betas, i == len(rows) - 1)
            if j == 0:
                ax.set_ylabel(ylabel)
    return save(fig, out, name, *unique_handles(axes))


def fig_largest_eigenvalue(T, cfg, out):
    return _spectral_panels(
        T, cfg, out, 'eig_max', 'fig6_largest_eigenvalue',
        'Largest eigenvalue of the second-moment matrix against the fake-user share',
        'Full population; mean over cohorts, then over replicates. Share 0 = the matched genuine-only run, whose '
        'eigenvalue is finite-sample noise: it falls with N and rises with the variance of the estimator (E4, E5). '
        'E1 and E2 with zero diagonal.', 'largest eigenvalue')


def fig_target_energy(T, cfg, out):
    return _spectral_panels(
        T, cfg, out, 'target_energy', 'fig7_target_energy',
        'Share of the leading eigenvector on target positions against the fake-user share',
        'Target energy = sum of squared loadings on the Bloom positions of the target items (ground truth, '
        'evaluation only). Full population; mean over cohorts, then over replicates. Share 0 = the matched '
        'genuine-only run. E1 and E2 with zero diagonal.', 'target energy', reference='target_reference')


def fig_budget_controls(T, cfg, out):
    runs = T['run_metrics']
    n, betas = cfg['example_n'], [0.0] + list(cfg['ratios'])
    measures = [('A_mean', 'mean entry, target-target pairs', 'mean entry'),
                ('eig_max', 'largest eigenvalue', 'largest eigenvalue'),
                ('target_energy', 'target energy', 'target energy')]
    fig, axes = style.panel_grid(
        len(measures), len(cfg['datasets']),
        'E3 of attacked populations against budget-matched controls',
        f'N = {n:,}; genuine and fake reports together. Control: every fake report replaced by one with the same '
        'number of one bits at uniformly random positions of its cohort (same support budget, no targets). '
        'Share 0 = the matched genuine-only run.', n_legend=5, sharey='row')
    for i, (measurement, label, axis_label) in enumerate(measures):
        for j, dataset in enumerate(cfg['datasets']):
            ax = axes[i, j]
            genuine = runs[(runs.dataset == dataset) & (runs.n == n) & (runs.method == 'E3')
                           & (runs.kind == 'genuine')][measurement]
            ax.axhline(mean_ci(genuine)[0], color=style.GREY, lw=style.LW_REF, label=GENUINE_LABEL, zorder=1)
            for k, attack in enumerate(cfg['attacks']):
                color, marker = ATTACK_COLOR[attack], ATTACK_MARKER[attack]
                x, y, half = over_beta(runs, measurement, dataset, n, attack, 'mixed', 'E3')
                errorbar(ax, x, y, half, color=color, marker=marker, label=ATTACK_LABEL[attack],
                         offset=(k - 0.5) * 0.003)
                x, y, half = over_beta(runs, measurement, dataset, n, attack, 'mixed_control', 'E3')
                errorbar(ax, x, y, half, color=color, marker=marker, ls='--', open_marker=True,
                         label=f'{ATTACK_LABEL[attack]} budget-matched control', offset=(k - 0.5) * 0.003)
            panel_title(ax, f'{DATASET_LABEL[dataset]}: {label}')
            beta_axis(ax, betas, i == len(measures) - 1)
            if j == 0:
                ax.set_ylabel(axis_label)
    return save(fig, out, 'fig8_budget_controls', *unique_handles(axes), ncol=3)


def main(run_dir, out=OUT):
    with open(os.path.join(run_dir, 'settings.json')) as f:
        cfg = json.load(f)
    T = {name: pd.read_csv(os.path.join(run_dir, 'tables', f'{name}.csv'))
         for name in ('run_metrics', 'genuine_cohort_metrics', 'variance_inflation', 'variance_decomposition')}
    X = np.load(os.path.join(run_dir, 'examples.npz'))
    os.makedirs(out, exist_ok=True)
    style.apply()
    written = []
    written += fig_genuine_matrices(X, cfg, out)
    written += fig_corrected_matrices(X, cfg, out)
    written += fig_residual_vs_cohort_size(T, cfg, out)
    written += fig_variance_inflation(T, cfg, out)
    written += fig_target_residuals(T, cfg, out)
    written += fig_largest_eigenvalue(T, cfg, out)
    written += fig_target_energy(T, cfg, out)
    written += fig_budget_controls(T, cfg, out)
    for path in written:
        print(os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main(*sys.argv[1:3])
