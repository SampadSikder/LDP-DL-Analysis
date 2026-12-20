"""Figures of the Bloom-filter RAPPOR stage 1 validation (attacker_detector/frequency_oracles/studies/rappor/validation.py), made from the
tables of a run directory:

    python scripts/plots/make_rappor_validation_figures.py results/rappor_validation [output directory]

Output (default results/figures/frequency_oracle/rappor_validation/), every figure as PNG (300 DPI) and PDF:
  fig1_genuine_bit_support       theoretical PMF against the empirical bit-support count K of genuine reports
  fig2_bit_support_by_group      K of genuine, MGA-A and APA reports
  fig3_item_support_by_group     item-support count K_item of genuine, MGA-A and APA reports
  fig4_target_support_gain       target item-support gain against the attacker fraction
  fig5_cohort_encoding           part of the Bloom encoding matrix of two cohorts: shared positions, collisions
Histograms are normalised frequencies (pooled over replicates), so panels of different N compare directly.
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
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import study_style as style                                                    # noqa: E402
from attacker_detector.frequency_oracles.protocols import rappor              # noqa: E402

OUT = os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', 'rappor_validation')
GENUINE, MGA, APA, THEORY = style.GREY, style.VERMILLION, style.BLUE, style.BLACK
DATASET_LABEL = {'uniform': 'Uniform population', 'zipf': 'Zipf population'}
ATTACK_STYLE = {'mga-a': dict(label='MGA-A (RAPPOR adaptation)', color=MGA, marker='s'),
                'apa': dict(label='APA (RAPPOR adaptation)', color=APA, marker='o')}
N_STYLE = {0: ':', 1: '--', 2: '-'}


def save(fig, axes, out, name, handles=None, labels=None, ncol=None):
    """Shared legend below the panels; PNG and PDF."""
    if handles is None:
        handles, labels = style.legend_entries(axes)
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


def frequencies(hist, dataset, n, group, kind, betas=None):
    """Normalised frequency per k of one group, pooled over the given betas (all when None)."""
    part = hist[(hist.dataset == dataset) & (hist.n == n) & (hist.group == group) & (hist.kind == kind)]
    if betas is not None:
        part = part[part.beta.isin(betas)]
    counts = part.groupby('k')['count'].sum()
    return counts / counts.sum() if len(counts) else counts


def k_range(series_list, floor=2e-4, pad=1):
    ks = np.concatenate([s.index[s.values > floor].to_numpy() for s in series_list if len(s)])
    return int(ks.min()) - pad, int(ks.max()) + pad


def panel_title(ax, dataset, n):
    ax.set_title(f'{DATASET_LABEL[dataset]}, N = {n:,}', fontsize=style.FONT['label'], loc='left', pad=3)


def fig_genuine_bit_support(T, cfg, out):
    hist, theory = T['histograms'], T['theoretical_bit_support']
    datasets, sizes = cfg['datasets'], cfg['n']
    fig, axes = style.panel_grid(
        len(datasets), len(sizes), 'Bit-support count K of genuine reports: theory against simulation',
        f"Normalised frequency over {cfg['experiments']} genuine-only runs per panel. Theory: "
        'K = Binomial(a, p1) + Binomial(B - a, p0), mixed over the distinct-position counts a under the '
        "population's item prior.", n_legend=2)
    lo, hi = k_range([frequencies(hist, d, n, 'genuine', 'bit') for d in datasets for n in sizes])
    for i, dataset in enumerate(datasets):
        pmf = theory[theory.dataset == dataset].set_index('k').pmf_true_prior
        for j, n in enumerate(sizes):
            ax = axes[i, j]
            observed = frequencies(hist, dataset, n, 'genuine', 'bit')
            ax.bar(observed.index, observed.values, width=0.86, color=GENUINE, alpha=0.75,
                   label='Genuine reports, simulated', zorder=2)
            ks = np.arange(lo, hi + 1)
            ax.plot(ks, pmf.reindex(ks).values, color=THEORY, lw=1.3, marker='o', ms=2.2, label='Theoretical PMF',
                    zorder=3)
            full = observed.reindex(pmf.index, fill_value=0.0)
            ax.text(0.97, 0.93, f'TV = {0.5 * np.abs(full.values - pmf.values).sum():.4f}', transform=ax.transAxes,
                    ha='right', va='top', fontsize=style.FONT['annot'] + 0.8, color=style.INK_SECONDARY)
            ax.set_xlim(lo, hi)
            panel_title(ax, dataset, n)
            ax.tick_params(labelbottom=i == len(datasets) - 1)
            if i == len(datasets) - 1:
                ax.set_xlabel('one bits in the report, K')
            if j == 0:
                ax.set_ylabel('frequency')
    return save(fig, axes, out, 'fig1_genuine_bit_support')


def _group_panels(T, cfg, out, kind, name, title, note, xlabel):
    hist = T['histograms']
    datasets, sizes = cfg['datasets'], cfg['n']
    fig, axes = style.panel_grid(len(datasets), len(sizes), title, note, n_legend=3)
    everything = [frequencies(hist, d, n, g, kind) for d in datasets for n in sizes
                  for g in ['genuine'] + list(cfg['attacks'])]
    lo, hi = k_range([s for s in everything if len(s) > 3], floor=4e-4 if kind == 'bit' else 1e-3)
    ks = np.arange(lo, hi + 1)
    for i, dataset in enumerate(datasets):
        for j, n in enumerate(sizes):
            ax = axes[i, j]
            genuine = frequencies(hist, dataset, n, 'genuine', kind)
            fake = {a: frequencies(hist, dataset, n, a, kind) for a in cfg['attacks']}
            ax.fill_between(ks, genuine.reindex(ks, fill_value=0).values, step='mid', color=GENUINE, alpha=0.55,
                            lw=0, label='Genuine reports', zorder=2)
            top = max([genuine.max()] + [s.max() for s in fake.values() if len(s) > 3]) * 1.28
            for attack, series in fake.items():
                st = ATTACK_STYLE[attack]
                if len(series) <= 3:                           # a spike: every report at (nearly) the same count
                    k0 = int(series.idxmax())
                    ax.plot([k0, k0], [0, top], color=st['color'], lw=1.8, label=st['label'], zorder=4)
                    ax.plot([k0], [top * 0.985], marker='^', color=st['color'], ms=4.6, zorder=5, clip_on=False)
                    ax.annotate(f'{series.max():.0%} at K = {k0}', (k0, top * 0.9), textcoords='offset points',
                                xytext=(5, 0), fontsize=style.FONT['annot'] + 0.6, color=st['color'], va='center')
                else:
                    ax.plot(ks, series.reindex(ks, fill_value=0).values, color=st['color'], lw=1.4,
                            marker=st['marker'], ms=2.3 if kind == 'bit' else 0, label=st['label'], zorder=3)
            ax.set_xlim(lo, hi)
            ax.set_ylim(0, top)
            panel_title(ax, dataset, n)
            ax.tick_params(labelbottom=i == len(datasets) - 1)
            if i == len(datasets) - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel('frequency')
    return save(fig, axes, out, name)


def fig_bit_support_by_group(T, cfg, out):
    betas = ', '.join(f'{b:g}' for b in cfg['ratios'])
    return _group_panels(
        T, cfg, out, 'bit', 'fig2_bit_support_by_group',
        'Bit-support count K: genuine, MGA-A and APA reports',
        f"Normalised frequency, pooled over {cfg['experiments']} replicates; fake reports pooled over β = {betas}. "
        'MGA-A gives every fake report the rounded theoretical mean; APA follows the theoretical histogram.',
        'one bits in the report, K')


def fig_item_support_by_group(T, cfg, out):
    betas = ', '.join(f'{b:g}' for b in cfg['ratios'])
    return _group_panels(
        T, cfg, out, 'item', 'fig3_item_support_by_group',
        'Item-support count K_item: genuine, MGA-A and APA reports',
        f"K_item = number of dictionary items whose Bloom positions are all set in the report. Normalised "
        f"frequency, pooled over {cfg['experiments']} replicates; fake reports pooled over β = {betas}.",
        'supported items in the report, K_item')


def fig_target_support_gain(T, cfg, out):
    runs = T['per_run_metrics']
    fake = runs[runs.group == 'malicious']
    datasets, sizes = cfg['datasets'], cfg['n']
    rows = [('target_support_gain', 'gain per fake report'),
            ('population_target_support_gain', 'gain over all N reports')]
    fig, axes = style.panel_grid(
        len(rows), len(datasets), 'Target item-support gain against the attacker fraction',
        'Top: target item-support rate of fake reports minus that of the genuine reports of the same run. '
        'Bottom: change of the target item-support rate over all N reports against the matched genuine-only '
        f"run. Mean and standard deviation over {cfg['experiments']} replicates. Item support is not a decoded "
        'frequency.', n_legend=len(cfg['attacks']) * len(sizes), sharey='row', gap_w=0.5)
    betas = sorted(fake.beta.unique())
    width = 0.0045 * (betas[-1] - betas[0]) / 0.15
    for i, (column, ylabel) in enumerate(rows):
        for j, dataset in enumerate(datasets):
            ax = axes[i, j]
            combos = [(a, n) for a in cfg['attacks'] for n in sizes]
            for c, (attack, n) in enumerate(combos):
                part = fake[(fake.dataset == dataset) & (fake.attack == attack) & (fake.n == n)]
                stats = part.groupby('beta')[column].agg(['mean', 'std'])
                st = ATTACK_STYLE[attack]
                shift = (c - (len(combos) - 1) / 2) * width / len(combos) * 2
                ax.errorbar(stats.index + shift, stats['mean'], yerr=stats['std'], color=st['color'],
                            ls=N_STYLE[sizes.index(n) % 3 if len(sizes) > 1 else 2], marker=st['marker'], ms=3.6,
                            lw=1.3, elinewidth=0.8, capsize=1.6,
                            label=f"{st['label'].split(' ')[0]}, N = {n:,}")
            ax.axhline(0, color=style.INK_SECONDARY, lw=0.7, zorder=1)
            ax.set_xticks(betas)
            ax.set_xticklabels([f'{b:g}' for b in betas])
            if i == 0:
                ax.set_title(DATASET_LABEL[dataset], fontsize=style.FONT['label'], loc='left', pad=3)
            if i == len(rows) - 1:
                ax.set_xlabel('attacker fraction β')
            if j == 0:
                ax.set_ylabel(ylabel)
            ax.tick_params(labelleft=True)
    return save(fig, axes, out, 'fig4_target_support_gain', ncol=len(sizes))


def fig_cohort_encoding(cfg, out, cohorts=(0, 1), n_items=24):
    config = rappor.RapporConfig(**cfg['config'])
    enc = rappor.encoding(config)
    collided = np.flatnonzero(enc.distinct[cohorts[0]] < config.h)[:3].tolist()
    items = sorted(set(range(n_items - len(collided))) | set(collided))
    while len(items) < min(n_items, config.d):
        items.append(next(x for x in range(config.d) if x not in items))
    items = sorted(items)
    style.apply()
    w, panel_h = 9.6, 0.125 * len(items) + 0.35
    fig, axes = plt.subplots(len(cohorts), 1, figsize=(w, 1.55 + len(cohorts) * (panel_h + 0.42)), squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.985, top=1 - 0.78 / fig.get_size_inches()[1],
                        bottom=0.86 / fig.get_size_inches()[1], hspace=0.17)
    cmap = ListedColormap(['#ffffff', APA, MGA])
    for ax, c in zip(axes[:, 0], cohorts):
        a = enc.A[c][items].astype(int)
        shared = a.sum(axis=0) >= 2
        ax.imshow(a * (1 + shared[None, :]), cmap=cmap, vmin=0, vmax=2, aspect='auto', interpolation='nearest')
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([f'{x}{" *" if enc.distinct[c, x] < config.h else ""}' for x in items],
                           fontsize=style.FONT['annot'])
        ax.set_xticks(np.arange(0, config.B, 8))
        ax.set_xticks(np.arange(-0.5, config.B, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(items), 1), minor=True)
        ax.grid(False)
        ax.grid(which='minor', color='#ececec', lw=0.35)
        ax.tick_params(which='minor', length=0)
        ax.tick_params(axis='x', labelsize=style.FONT['annot'] + 0.6)
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.set_ylabel('item x')
        ax.set_title(f'Cohort {c}: A_{c}[x, j] for {len(items)} of {config.d} items; {int(shared.sum())} positions '
                     f'shared among them', fontsize=style.FONT['label'], loc='left', pad=3)
    axes[-1, 0].set_xlabel('Bloom position j')
    fig.text(0.012, 1 - 0.12 / fig.get_size_inches()[1],
             f'Cohort-specific Bloom encoding (B = {config.B}, h = {config.h})', fontsize=style.FONT['title'],
             fontweight='bold', va='top', ha='left', color=style.INK)
    fig.text(0.012, 1 - 0.37 / fig.get_size_inches()[1],
             'The same items in two cohorts: every cohort hashes an item to different positions. '
             '* = within-item collision (fewer than h distinct positions).',
             fontsize=style.FONT['note'], va='top', ha='left', color=style.INK_SECONDARY)
    handles = [Patch(facecolor=APA, label='position activated by one of the shown items'),
               Patch(facecolor=MGA, label='position shared by two or more of the shown items')]
    return save(fig, axes, out, 'fig5_cohort_encoding', handles, [h.get_label() for h in handles], ncol=2)


def main(run_dir, out=OUT):
    with open(os.path.join(run_dir, 'settings.json')) as f:
        cfg = json.load(f)
    T = {name: pd.read_csv(os.path.join(run_dir, 'tables', f'{name}.csv'))
         for name in ('histograms', 'theoretical_bit_support', 'per_run_metrics')}
    os.makedirs(out, exist_ok=True)
    style.apply()
    written = []
    written += fig_genuine_bit_support(T, cfg, out)
    written += fig_bit_support_by_group(T, cfg, out)
    written += fig_item_support_by_group(T, cfg, out)
    written += fig_target_support_gain(T, cfg, out)
    written += fig_cohort_encoding(cfg, out)
    for path in written:
        print(os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main(*sys.argv[1:3])
