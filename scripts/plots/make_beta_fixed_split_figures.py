"""Separate (one comparison per figure) F1 / IGR figures of the reference-beta run with the utility-selected
threshold (mean IGR^2) -> results/figures/frequency_oracle/igr_beta_fixed_dynamic_threshold/.

"This run" = models trained on source-beta runs only, cut at their frozen utility threshold (threshold_utility.json).

  this_run_f1/<root>/in_dist/fig1_<P>_f1_score.png   in-distribution model vs FIAD / Diffstats
  this_run_f1/<root>/cross/fig1_<P>_f1_score.png     cross-dataset model (trained on the other two datasets)
                                                      vs FIAD / Diffstats
  this_run_f1/<root>/cross/fig6_cross_f1_score.png   cross-dataset (solid) vs in-distribution (faded)
  this_run_f1/<root>/fig3_gap_<root>.png             histogram: overall F1, in-distribution vs cross, and the gap
  this_run_f1/<root>/<in_dist|cross>/fig_metric_*.png  accuracy / precision / recall of that model
  this_run_f1/run_<root>_in_dist.png, run_<root>_cross.png   those figures tiled (the earlier run_<root> sheets)
      F1 on the stored held-out runs (sensitivity_test_results_utility.csv), the layout of the earlier
      frequency-oracle figures (make_figures_v6). FIAD / Diffstats: measured on the same held-out runs
      (results/archive/<root>_v3f/baselines); APA: the paper's F1 = 0, as in the earlier APA figures.

  vs_previous/<root>/<in_dist|cross>/f1_<P>.png      this run vs the earlier model (trained on every beta of
  vs_previous/<root>/<in_dist|cross>/igr_<P>.png     the sweep) at p > 0.5 and at p > 1 - beta_train
      on the re-simulated held-out runs (results/<root>/igr/igr_runs.csv; earlier model:
      results/archive/<root>_v3f/igr/igr_runs.csv). IGR on a linear axis, symmetric about 0 (IGR_LIM);
      points beyond it are drawn at the edge as triangles, exact values in the tables.
  this_run_igr/<root>/<in_dist|cross>/igr_<P>.png    this run vs Diffstats vs no defence (same runs, same IGR axis)
  vs_previous/summary.csv   per root / model / protocol: mean F1, mean IGR and mean |IGR| over every held-out run
  vs_previous/points.csv    every plotted point (one-at-a-time sweeps, other parameters at their defaults)
  thresholds.csv, split_counts.csv   both frozen thresholds and the split of every model (all roots)
  highlights/<name>.png     the few two-way comparisons shown in highlights.html (HIGHLIGHTS; --highlights-only):
                            pooled-beta vs fixed-beta training at their fixed thresholds, and the fixed-beta model
                            at its fixed (best validation F1) vs dynamic (utility) threshold, for IGR and for F1

A root without an earlier model (the APA beta 0.10 / 0.15 / high-eps roots) gets this_run_f1 and this_run_igr
only; its table rows leave the earlier-model columns empty. FIAD / Diffstats F1: measured on the root's own
held-out runs when results/<root>/baselines exists (run_beta_fixed.sh baselines), else the earlier root's.

HST_Server has no APA (generate_dataset.py: it ignores --attack and always runs MGA-A), so its panels under an
APA root are MGA-A runs: their titles, legend entries and the `attack` column of the tables say MGA-A, and its
baselines in the main APA root are the ones measured on the MGA-A twin, not the paper's APA F1 = 0.

    python scripts/plots/make_beta_fixed_split_figures.py [--roots oat_v3_n500k_bfix ...]
"""
import argparse
import contextlib
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style  # noqa: E402
import fig3_protocols  # noqa: E402
import fig_metrics  # noqa: E402
from make_sheet import make_sheet  # noqa: E402
import make_beta_fixed_figures as bf  # noqa: E402
import make_figures_v4 as v4  # noqa: E402
import make_figures_v5 as v5  # noqa: E402
from loader import RESULTS, load_baselines_oat, load_oat  # noqa: E402

OUT = os.path.join(RESULTS, 'figures', 'frequency_oracle', 'igr_beta_fixed_dynamic_threshold')
ARCHIVE = 'archive'
UTILITY_FILE = 'sensitivity_test_results_utility.csv'
IGR_LIM = 3.0
BASELINE_MAX_EPS = 1.0

# new root -> (earlier root under results/archive or None, attack, the earlier root has measured FIAD /
# Diffstats, keep eps = 2)
ROOTS = {
    'oat_v3_n500k_bfix':         ('oat_v3_n500k_v3f', 'MGA-A', True, False),
    'oat_apa_n500k_bfix':        ('oat_apa_n500k_v3f', 'APA', False, False),
    'oat_b010_mga-a_n500k_bfix': ('oat_b010_mga-a_n500k_v3f', 'MGA-A', True, True),
    'oat_b015_mga-a_n500k_bfix': ('oat_b015_mga-a_n500k_v3f', 'MGA-A', True, True),
    'oat_higheps_mga-a_n500k_bfix': ('oat_higheps_mga-a_n500k_v3f', 'MGA-A', True, True),
    'oat_b010_apa_n500k_bfix':    (None, 'APA', False, True),
    'oat_b015_apa_n500k_bfix':    (None, 'APA', False, True),
    'oat_higheps_apa_n500k_bfix': (None, 'APA', False, True),
}
NO_APA = ('HST_Server',)     # protocols whose generator has no APA: under an APA root they are MGA-A runs
NO_APA_NOTE = 'HST-Server has no APA: these are MGA-A runs'
MGA_TWIN = {'oat_apa_n500k_bfix': os.path.join(ARCHIVE, 'oat_v3_n500k_v3f')}   # measured baselines for NO_APA
SWEEP_KEYS = ['epsilon', 'attacker_ratio', 'splits']          # r' = splits; r (target_set_size) is fixed
DEFAULT_KEYS = ['epsilon', 'attacker_ratio', 'splits', 'target_set_size']
KIND_LABEL = {'in_dist': 'in-distribution model', 'cross': 'cross-dataset model (trained on the other two datasets)'}
DETECTOR = {'in_dist': 'ours_in_dist', 'cross': 'ours_cross'}

BLUE, VIOLET, GRAY, AQUA = '#2a78d6', '#4a3aa7', '#898781', '#1baf7a'
SERIES = {   # vs_previous series: key -> (rows, style)
    'this':   dict(color=VIOLET, ls='-', lw=2.0, marker='D', ms=5, mfc=VIOLET,
                   label='This run: β_src training, utility threshold'),
    'prev05': dict(color=BLUE, ls='-', lw=1.6, marker='o', ms=5, mfc=BLUE,
                   label='Earlier model (all-β training), p > 0.5'),
    'prev1b': dict(color=BLUE, ls='--', lw=1.6, marker='o', ms=5, mfc='white',
                   label='Earlier model (all-β training), p > 1 − β_train'),
    'none':   dict(color=GRAY, ls='-', lw=6.0, marker=None, ms=4, mfc=GRAY, alpha=0.35,
                   solid_capstyle='round', label='No defence (wide band: curves on it coincide)'),
}
SERIES['diffstats'] = dict(color=AQUA, ls=':', lw=1.5, marker='s', ms=4.5, mfc='white', label='Diffstats')
SERIES['thisf1'] = dict(color=VIOLET, ls='--', lw=1.6, marker='D', ms=5, mfc='white',
                        label='This run: β_src training, F1 threshold')
LEGEND_ORDER = ['this', 'thisf1', 'prev1b', 'prev05', 'diffstats', 'none']

# highlights.html: one comparison per figure, in the page's words (pooled / fixed beta, fixed / dynamic threshold)
HIGHLIGHT_LABEL = {
    'none':   'No removal (wide band: curves on it coincide)',
    'diffstats': 'Diffstats (baseline detector)',
    'prev05': 'Pooled-β training, fixed threshold (p > 0.5)',
    'thisf1': 'Fixed-β training, fixed threshold (best validation F1)',
    'this':   'Fixed-β training, dynamic threshold (lowest validation IGR²)',
}
HIGHLIGHTS = [   # file name, root, model kind, protocol, metric, series, IGR axis limit
    ('igr_pooled_vs_fixed_beta', 'oat_apa_n500k_bfix', 'in_dist', 'OUE', 'igr', ['none', 'diffstats', 'prev05', 'thisf1'], 6.0),
    ('igr_fixed_vs_dynamic_threshold', 'oat_b010_apa_n500k_bfix', 'in_dist', 'HST_User', 'igr',
     ['none', 'diffstats', 'thisf1', 'this'], 6.0),
    ('f1_pooled_vs_fixed_beta', 'oat_apa_n500k_bfix', 'in_dist', 'HST_User', 'f1', ['prev05', 'thisf1'], None),
    ('f1_fixed_vs_dynamic_threshold', 'oat_v3_n500k_bfix', 'in_dist', 'OUE', 'f1', ['thisf1', 'this'], None),
]


def attack_of(root, protocol):
    """The attack the runs of this protocol really are (NO_APA protocols are MGA-A under every root)."""
    attack = ROOTS[root][1]
    return 'MGA-A' if attack == 'APA' and protocol in NO_APA else attack


@contextlib.contextmanager
def relabelled(root):
    """Figures that show every protocol of an APA root together: mark the ones that are MGA-A runs."""
    keep = dict(style.PROTOCOL_LABEL)
    if ROOTS[root][1] == 'APA':
        for p in NO_APA:
            style.PROTOCOL_LABEL[p] = f'{keep[p]} (MGA-A)'
    try:
        yield
    finally:
        style.PROTOCOL_LABEL.clear()
        style.PROTOCOL_LABEL.update(keep)


# ------------------------------------------------------------------------------------------
# this run only: F1 on the stored held-out runs vs FIAD / Diffstats (earlier figure layout)
# ------------------------------------------------------------------------------------------

def baselines(root, ind):
    old, attack, measured, _ = ROOTS[root]
    # measured on this root's own held-out runs first, then on the earlier root's (same runs and seeds)
    for tree in [root] + ([os.path.join(ARCHIVE, old)] if old and measured else []):
        if os.path.isdir(os.path.join(RESULTS, tree, 'baselines')):
            base = load_baselines_oat(tree)
            if len(base):
                return v5._drop_excluded(base)
    base = v4.build_baselines(ind)
    if attack != 'APA':
        return base.iloc[0:0]                 # nothing measured: no baseline curves
    base['f1'] = 0.0                          # APA: the paper reports FIAD and Diffstats at F1 = 0
    base['provenance'] = 'paper p.10: APA evades detection, F1 = 0'
    base = base[(base['param'] != 'epsilon') | (base['x'] <= BASELINE_MAX_EPS + 1e-9)]
    twin = MGA_TWIN.get(root)
    if twin and os.path.isdir(os.path.join(RESULTS, twin, 'baselines')):
        mga = v5._drop_excluded(load_baselines_oat(twin))      # the same runs: measured, not the APA zero
        base = pd.concat([base[~base['protocol'].isin(NO_APA)], mga[mga['protocol'].isin(NO_APA)]],
                         ignore_index=True)
    return base


def this_run_figures(root, out):
    old, attack, _, keep_eps2 = ROOTS[root]
    v5.EXCLUDE = {'attacker_ratio': [0.015]} if keep_eps2 else {'epsilon': [2.0], 'attacker_ratio': [0.015]}
    ours = load_oat(root, fname=UTILITY_FILE)
    ours = v5._drop_excluded(ours[ours['param'].isin(v5.PARAMS)])
    ind, crs = ours[ours['source'] == 'in_dist'], ours[ours['source'] == 'cross']
    base = baselines(root, ind)
    label = v5.SERIES['v2']['label']
    for kind, frame, series_label in (('in_dist', ind, 'Ours, in-distribution (β_src training, utility threshold)'),
                                      ('cross', crs, 'Ours, cross-dataset (β_src training, utility threshold)')):
        d = os.path.join(out, kind)
        os.makedirs(d, exist_ok=True)
        v5.OUT = d
        v5.SERIES['v2']['label'] = series_label
        for protocol in [p for p in style.PROTOCOL_ORDER if p in set(frame['protocol'])]:
            real = attack_of(root, protocol)
            v5.ATTACK_LABEL = (f'{real} attack' + (f': {NO_APA_NOTE}' if real != attack else '')
                               + f' · {KIND_LABEL[kind].split(" (")[0]}')
            v5.fig_vs_sota(protocol, frame, frame, base)
        base.to_csv(os.path.join(d, 'baselines_used.csv'), index=False)
        fig_metrics.PARAMS, fig_metrics.XLABEL, fig_metrics.OUT = v5.PARAMS, v5.XLABEL, d
        with relabelled(root):
            for metric in ('Accuracy', 'Precision', 'Recall'):
                fig_metrics.make_figure(metric, frame)
    v5.SERIES['v2']['label'] = label
    v4.OUT_V4 = os.path.join(out, 'cross')
    fig3_protocols.OUT, fig3_protocols.SENS_FILE = out, UTILITY_FILE
    with relabelled(root):
        v4.fig_cross(ours, 'F1_Score')
        fig3_protocols.main(ind_tree=f'{root}/in_dist', cross_tree=f'{root}/cross',
                            out_name=f'fig3_gap_{root}.png')
    fig3_protocols.SENS_FILE = 'sensitivity_test_results.csv'
    mixed = attack == 'APA' and any(p in set(ours['protocol']) for p in NO_APA)
    gap = os.path.join(out, f'fig3_gap_{root}.png')
    metrics = [f'fig_metric_{m}.png' for m in ('accuracy', 'precision', 'recall')]
    fig1 = [f'fig1_{p}_f1_score.png' for p in ('HST_Server', 'HST_User', 'OLH_Server', 'OUE')]
    for kind, extra in (('in_dist', []), ('cross', ['fig6_cross_f1_score.png'])):
        d = os.path.join(out, kind)
        make_sheet([os.path.join(d, n) for n in fig1 + extra] + [gap] + [os.path.join(d, n) for n in metrics],
                   os.path.join(os.path.dirname(out), f'run_{root}_{kind}.png'),
                   f'{root}: {KIND_LABEL[kind]}, utility threshold ({attack} attack'
                   + ('; HST-Server panels are MGA-A runs)' if mixed else ')'))


# ------------------------------------------------------------------------------------------
# this run vs the earlier model (p > 0.5, p > 1 - beta_train), on the re-simulated held-out runs
# ------------------------------------------------------------------------------------------

def igr_rows(root):
    old = ROOTS[root][0]
    new = pd.read_csv(os.path.join(RESULTS, root, 'igr', 'igr_runs.csv'))
    prev_p = os.path.join(RESULTS, ARCHIVE, old, 'igr', 'igr_runs.csv') if old else None
    prev = pd.read_csv(prev_p) if prev_p and os.path.exists(prev_p) else None
    parts = []
    for kind, det in DETECTOR.items():
        for key, df, variant in (('this', new, 'frozen_utility'), ('thisf1', new, 'frozen'),
                                 ('prev05', prev, 'original'), ('prev1b', prev, 'prior')):
            if df is None:
                continue
            x = df[(df.detector == det) & (df.variant == variant)].assign(kind=kind, series=key)
            parts.append(x)
        parts.append(new[new.detector == 'no_defense'].assign(kind=kind, series='none'))
        parts.append(new[new.detector == 'diffstats'].assign(kind=kind, series='diffstats'))
    d = pd.concat(parts, ignore_index=True)
    for k in DEFAULT_KEYS:
        d[k] = d[k].astype(float)
    return d


def sweep_points(d, design):
    dflt = {k: float(design['defaults'][k]) for k in DEFAULT_KEYS}
    sweeps = [k for k in SWEEP_KEYS if len(design['sweeps'].get(k, [])) > 1]
    out = []
    for p in sweeps:
        m = np.ones(len(d), dtype=bool)
        for k in DEFAULT_KEYS:
            if k != p:
                m &= np.isclose(d[k], dflt[k])
        g = (d[m].groupby(['kind', 'protocol', 'dataset_type', 'series', p], as_index=False)[['f1', 'igr']].mean()
             .rename(columns={p: 'x'}).assign(param=p))
        out.append(g)
    return pd.concat(out, ignore_index=True), sweeps


def _draw(ax, x, y, st, clip=None):
    kw = {k: v for k, v in st.items() if k != 'label'}
    if clip is None:
        ax.plot(x, y, markeredgecolor=st['color'], **kw)
        return
    y = np.asarray(y, dtype=float)
    yc = np.clip(y, -clip * 0.97, clip * 0.97)
    ax.plot(x, yc, **{**kw, 'marker': None})
    inside = np.abs(y) <= clip * 0.97
    if st['marker']:
        ax.plot(np.asarray(x)[inside], yc[inside], ls='none', marker=st['marker'], ms=st['ms'],
                mfc=st['mfc'], markeredgecolor=st['color'])
    for sign, mk in ((1, '^'), (-1, 'v')):
        sel = sign * y > clip * 0.97
        if sel.any():
            ax.plot(np.asarray(x)[sel], yc[sel], ls='none', marker=mk, ms=st['ms'] + 2.5, mfc=st['mfc'],
                    markeredgecolor=st['color'], alpha=st.get('alpha', 1.0), clip_on=False)


def vs_previous_figure(pts, sweeps, root, kind, protocol, metric, path, series=None, lim=None, labels=None):
    attack = attack_of(root, protocol)
    lim = lim or IGR_LIM
    labels = labels or {}
    series = series or (['none', 'prev05', 'prev1b', 'this'] if metric == 'igr' else ['prev05', 'prev1b', 'this'])
    one = len(sweeps) == 1          # one swept parameter (b010 / b015: eps): datasets side by side
    nrow, ncol = (1, len(style.DATASET_ORDER)) if one else (len(style.DATASET_ORDER), len(sweeps))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12.0, 3.9) if one else (3.6 * ncol + 1.2, 7.4),
                             sharey=True, squeeze=False)
    for i, ds in enumerate(style.DATASET_ORDER):
        for j, p in enumerate(sweeps):
            r, c = (0, i) if one else (i, j)
            ax = axes[r, c]
            if p == 'attacker_ratio':
                ax.set_xscale('log')
            s = pts[(pts.kind == kind) & (pts.protocol == protocol) & (pts.dataset_type == ds) & (pts.param == p)]
            for key in series:
                h = s[s.series == key].sort_values('x')
                if len(h):
                    _draw(ax, h.x, h[metric], SERIES[key], clip=lim if metric == 'igr' else None)
            if metric == 'igr':
                ax.axhline(0, color=style.AXIS, lw=1.0, zorder=0)
                ax.set_ylim(-lim, lim)
                ax.set_yticks(np.arange(-lim, lim + 1e-9, 1.0 if lim <= 4 else 2.0))
            else:
                ax.set_ylim(-0.04, 1.02)
                ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            style.set_data_ticks(ax, sorted(s.x.unique()), log=p == 'attacker_ratio')
            if one:
                ax.set_title(ds, fontsize=11, fontweight='bold', color=style.INK)
            elif c == 0:
                ax.set_ylabel(ds, fontsize=11, fontweight='bold', color=style.INK)
            if r == nrow - 1:
                ax.set_xlabel(v4.XLABEL[p], fontsize=13, color=style.INK)
    handles = [Line2D([], [], markeredgecolor=SERIES[k]['color'],
                      **{a: (labels.get(k, b) if a == 'label' else b)
                         for a, b in SERIES[k].items() if a != 'solid_capstyle'})
               for k in LEGEND_ORDER if k in series]
    if one:      # one row: legend under the panels, title on top
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=9)
    else:
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=9)
    sub = ((f'{NO_APA_NOTE} · ' if attack != ROOTS[root][1] else '')
           + f'{KIND_LABEL[kind]} · re-simulated held-out runs'
           + (f' · IGR 0 = all attack gain removed; ▲/▼ beyond ±{lim:g}' if metric == 'igr' else ''))
    fig.suptitle(f'{style.PROTOCOL_LABEL[protocol]}  ({attack} attack)\n{sub}', fontsize=11,
                 color=style.INK, y=1.0 if one else 0.955)
    fig.supylabel('IGR' if metric == 'igr' else 'F1 Score', fontsize=11, color=style.INK, x=0.015)
    fig.tight_layout(rect=[0.02, 0.06, 1.0, 0.88] if one else [0.02, 0.0, 1.0, 0.915])
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def vs_previous(root, out, out_this):
    if not os.path.exists(os.path.join(RESULTS, root, 'igr', 'igr_runs.csv')):
        print(f'{root}: no igr/igr_runs.csv yet, IGR figures skipped')
        return None, None
    d = igr_rows(root)
    design = json.load(open(sorted(glob.glob(os.path.join(RESULTS, root, 'igr', 'design_*.json')))[0]))
    pts, sweeps = sweep_points(d, design)
    has_prev = (d.series == 'prev05').any()
    for kind in DETECTOR:
        kd, td = os.path.join(out, kind), os.path.join(out_this, kind)
        os.makedirs(td, exist_ok=True)
        for protocol in [p for p in style.PROTOCOL_ORDER if p in set(pts.protocol)]:
            vs_previous_figure(pts, sweeps, root, kind, protocol, 'igr', os.path.join(td, f'igr_{protocol}.png'),
                               series=['none', 'diffstats', 'this'])
            if not has_prev:
                continue
            os.makedirs(kd, exist_ok=True)
            for metric in ('f1', 'igr'):
                vs_previous_figure(pts, sweeps, root, kind, protocol, metric,
                                   os.path.join(kd, f'{metric}_{protocol}.png'))
    wide = pts.pivot_table(index=['kind', 'protocol', 'dataset_type', 'param', 'x'], columns='series',
                           values=['f1', 'igr']).reset_index()
    wide.columns = ['_'.join(c).strip('_') for c in wide.columns]
    wide = wide.drop(columns=[c for c in ('f1_none',) if c in wide.columns]).assign(root=root)
    d['abs_igr'] = d.igr.abs()
    summ = d.groupby(['kind', 'protocol', 'series'])[['f1', 'igr', 'abs_igr']].mean().unstack('series')
    summ.columns = [f'{m}_{s}' for m, s in summ.columns]
    summ = summ.drop(columns=[c for c in ('f1_none',) if c in summ.columns]).reset_index().assign(
        root=root, runs=d[d.series == 'this'].groupby(['kind', 'protocol']).size().values)
    return wide, summ


def highlight_figures(out):
    """The comparisons of highlights.html (HIGHLIGHTS), one figure each."""
    os.makedirs(out, exist_ok=True)
    cache = {}
    for name, root, kind, protocol, metric, series, lim in HIGHLIGHTS:
        if root not in cache:
            design = json.load(open(sorted(glob.glob(os.path.join(RESULTS, root, 'igr', 'design_*.json')))[0]))
            cache[root] = sweep_points(igr_rows(root), design)
        pts, sweeps = cache[root]
        path = os.path.join(out, f'{name}.png')
        vs_previous_figure(pts, sweeps, root, kind, protocol, metric, path, series=series, lim=lim,
                           labels=HIGHLIGHT_LABEL)
        print(f'saved {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--roots', nargs='+', choices=list(ROOTS))
    ap.add_argument('--highlights-only', action='store_true',
                    help='only redraw highlights/ (the figures of highlights.html)')
    a = ap.parse_args()
    roots = a.roots or [r for r in ROOTS if os.path.isdir(os.path.join(RESULTS, r))]
    style.apply()
    highlight_figures(os.path.join(OUT, 'highlights'))
    if a.highlights_only:
        return 0
    points, summary = [], []
    for root in roots:
        this_run_figures(root, os.path.join(OUT, 'this_run_f1', root))
        w, s = vs_previous(root, os.path.join(OUT, 'vs_previous', root), os.path.join(OUT, 'this_run_igr', root))
        if w is not None:
            points.append(w), summary.append(s)
        print(f'{root}: done')
    thr, counts = bf.threshold_table(roots)
    tables = [(os.path.join(OUT, 'thresholds.csv'), thr), (os.path.join(OUT, 'split_counts.csv'), counts)]
    if summary:
        all_s = ('this', 'prev05', 'prev1b', 'diffstats')
        cols = ['root', 'kind', 'protocol', 'runs'] + [f'f1_{s}' for s in all_s] + \
            [f'igr_{s}' for s in ('none',) + all_s] + [f'abs_igr_{s}' for s in ('none',) + all_s]
        pts = pd.concat(points, ignore_index=True)
        os.makedirs(os.path.join(OUT, 'vs_previous'), exist_ok=True)
        tables += [(os.path.join(OUT, 'vs_previous', 'summary.csv'),
                    pd.concat(summary, ignore_index=True).reindex(columns=cols)),
                   (os.path.join(OUT, 'vs_previous', 'points.csv'),
                    pts[['root'] + [c for c in pts.columns if c != 'root']])]
    for path, df in tables:
        if not len(df):
            continue
        if os.path.exists(path):          # a --roots subset only replaces its own rows
            old = pd.read_csv(path)
            df = pd.concat([old[~old.root.isin(roots)], df], ignore_index=True)
        if 'protocol' in df:              # the attack each row really is (HST_Server is never APA)
            df = df.drop(columns=[c for c in ('attack',) if c in df])
            df.insert(list(df.columns).index('root') + 1, 'attack',
                      [attack_of(r, p) for r, p in zip(df.root, df.protocol)])
        df['_o'] = df.root.map({r: i for i, r in enumerate(ROOTS)})
        df = df.sort_values(['_o'] + [c for c in ('kind', 'model', 'protocol') if c in df], kind='stable') \
               .drop(columns='_o')
        (df.round(4) if 'vs_previous' in path else df).to_csv(path, index=False)   # thresholds stay exact
    print(f'-> {OUT}/this_run_f1, {OUT}/this_run_igr, {OUT}/vs_previous')
    return 0


if __name__ == '__main__':
    sys.exit(main())
