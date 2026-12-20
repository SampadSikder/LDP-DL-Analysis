"""Summary page of the MSE threshold study, built from an unpacked run directory after
make_mse_threshold_figures.py.

    python scripts/plots/make_mse_threshold_page.py results/mse_threshold_scaling_study

Writes results/figures/frequency_oracle/<run name>/highlights.html (same sheet as the threshold and scaling page).
Tables use the in-distribution models unless they say otherwise. "Target-item error" is 100 * the root of the mean
squared error of the target items over the runs of a cell (percentage points of frequency); "IGR size" is the root
of the mean squared IGR. The training settings are read from the local copy of the threshold and scaling study
(results/threshold_and_scaling_study/study_config.json), whose models this study reuses.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from make_mse_threshold_figures import FIAD_RUN_DIR, overall  # noqa: E402
from make_mse_vs_igr import section as mse_vs_igr  # noqa: E402
from make_threshold_scaling_figures import fiad_runs, overall_value  # noqa: E402
from make_threshold_scaling_page import (ALABEL, BETAS, CELLS, DATASETS, PLABEL, STYLE_FROM, TIGHT, cols, figure,  # noqa: E402
                                         n2, n3, table)
from attacker_detector.frequency_oracles.studies.mse_threshold.table import BEST, MAIN, PAIRS, SOURCE  # noqa: E402

SOURCE_CFG = os.path.join(ROOT, 'results', 'threshold_and_scaling_study', 'study_config.json')
NAMES = {
    'Fixed beta + fixed threshold': 'Fixed β, fixed threshold',
    'Pooled beta + fixed threshold': 'Pooled β, fixed threshold',
    'Fixed beta + MSE threshold': 'Fixed β, MSE threshold',
    'Pooled beta + MSE threshold': 'Pooled β, MSE threshold',
    'Fixed beta, 3 features + fixed threshold': 'Fixed β, 3 features, fixed threshold',
    'Fixed beta, 3 features + MSE threshold': 'Fixed β, 3 features, MSE threshold',
    BEST: 'Best IGR-threshold version of the earlier study',
    'Diffstats': 'Diffstats', 'No removal': 'No removal', 'Perfect removal': 'Perfect removal',
}
PAIR_KEYS = ['thr_pooled', 'thr_fixed', 'features', 'beta', 'obj_pooled', 'obj_fixed', 'obj_3f', 'calibration']
PAIR_TITLE = {
    'thr_pooled': 'Pooled β: fixed threshold → MSE threshold',
    'thr_fixed': 'Fixed β: fixed threshold → MSE threshold',
    'obj_pooled': 'Pooled β: IGR threshold → MSE threshold',
    'obj_fixed': 'Fixed β: IGR threshold → MSE threshold',
    'obj_3f': 'Fixed β, 3 features: IGR threshold → MSE threshold',
    'beta': 'MSE threshold: fixed β → pooled β',
    'features': 'Fixed β, MSE threshold: 4 → 3 features (no excess_share)',
    'calibration': 'Pooled β, MSE threshold: calibrated at β 0.05 → on every β',
}
EXTRA = ('<style>\ndetails { margin: 10px 0 4px; }\ndetails > summary { cursor: pointer; font-weight: 600; }\n'
         'td.ref { font-style: italic; }\n</style>')


def e2(x):
    """Target-item error in percentage points."""
    if x is None or not np.isfinite(x):
        return '–'
    return f'{x:.2f}' if x < 9.995 else (f'{x:.1f}' if x < 99.95 else f'{x:.0f}')


def err(mse):
    return 100.0 * np.sqrt(mse)


def sgn(x):
    return '–' if x is None or not np.isfinite(x) else f'{x:+.2f}'.replace('-', '−')


def load(run_dir):
    side = os.path.join(run_dir, 'comparison', 'side_by_side')
    t = pd.read_csv(os.path.join(side, 'side_by_side_by_test_beta.csv'))
    t['err'] = err(t.mse_target)
    t['size'] = np.sqrt(t.igr2)
    t['fnr'] = 1 - t.recall
    t['worse'] = t.mse_target > 1.1 * t.no_removal_mse_target
    t['worse_igr'] = t.igr2 > 1.1 * t.no_removal_igr2
    pc = pd.read_csv(os.path.join(side, 'paired_comparisons.csv'))
    pc['key'] = pc.comparison.map(dict(zip([p[0] for p in PAIRS], PAIR_KEYS)))
    best = pd.read_csv(os.path.join(side, 'best_igr_reference.csv'))
    cfg = json.load(open(os.path.join(run_dir, 'study_config.json')))
    return t, pc, best, cfg


def cell(t, attack, protocol, beta, variant, kind='in_dist'):
    r = t[(t.attack == attack) & (t.protocol == protocol) & (t.kind == kind) & (t.variant == variant)
          & np.isclose(t.test_beta, beta)]
    return r.iloc[0] if len(r) else None


def source_name(v):
    """Readable name of a version of the threshold and scaling study."""
    v = v.replace(SOURCE, '')
    scaled = 'unscaled' not in v
    v = (v.replace(' + utility threshold, all-beta calibration', ', IGR threshold calibrated on every β')
          .replace(' + utility threshold', ', IGR threshold').replace('beta', 'β')
          .replace(' retrained (control)', ' retrained'))
    return v + (' (per-run scaling)' if scaled else '')


SIDE_METRICS = [  # title, column, FIAD column of the earlier baseline runs, best of the six, extra rows
    ('F1', 'f1', 'f1', 'max'),
    ('IGR size after removal (✕ = worse than without removal)', 'size', None, 'min'),
    ('Mean IGR after removal (signed; 0 = no attack effect left, negative = over-removal)', 'igr', None, None),
    ('Precision (share of flagged users who are fake)', 'precision', 'precision', None),
    ('Recall (share of fake users flagged)', 'recall', 'recall', None),
    ('False-positive rate (share of genuine users flagged)', 'fpr', 'fpr', None),
    ('False-negative rate (share of fake users not flagged)', 'fnr', 'fnr', None),
]


def side_tables(t, fiad, kind='in_dist'):
    """The six versions, the reference row, Diffstats and (MGA-A, earlier runs) FIAD by test beta: one table per
    metric."""
    out = []
    for title, col, fiad_col, best in SIDE_METRICS:
        util = col in ('size', 'igr')
        fmt = n2 if col == 'size' else (sgn if col == 'igr' else n3)
        rows = []
        for a, P in CELLS:
            rows.append(f'<tr class="group"><td colspan="7">{ALABEL[a]} · {PLABEL[P]}</td></tr>')
            versions = MAIN + [BEST, 'Diffstats'] + (['No removal', 'Perfect removal'] if util else [])
            got = {v: [cell(t, a, P, b, v, kind) for b in BETAS] for v in versions}
            for v in versions:
                tds = []
                for k in range(len(BETAS)):
                    r = got[v][k]
                    val, klass, txt = r[col], '', fmt(r[col])
                    bad = r.worse_igr if col == 'size' else False
                    if util and v not in ('No removal', 'Perfect removal') and bad:
                        klass, txt = 'bad', txt + ' ✕'
                    elif v in MAIN and best:
                        ref = (max if best == 'max' else min)(got[m][k][col] for m in MAIN)
                        if abs(val - ref) <= 5e-4 * max(1.0, abs(ref)) and (best == 'min' or val > 0.005):
                            klass = 'ours'
                    elif v not in MAIN:
                        klass = 'dim'
                    tds.append(f'<td class="{klass}">{txt}</td>')
                rows.append(f'<tr><td{" class=ref" if v == BEST else ""}>{NAMES[v]}</td>{"".join(tds)}</tr>')
            d = fiad.get(a)
            if fiad_col and d is not None:
                g = d[d.protocol == P].groupby(d.attacker_ratio.astype(float))[fiad_col].mean()
                tds = ''.join(f'<td class="dim">{n3(next((y for x, y in g.items() if np.isclose(x, b)), np.nan))}</td>'
                              for b in BETAS)
                rows.append(f'<tr><td>FIAD (threshold-study runs)</td>{tds}</tr>')
        out.append(f'<h3>{title}</h3>\n' + table('Version', rows))
    return '\n  '.join(out)


def pair_tables(pc, key, kind='in_dist', fold=False):
    """before -> after by test beta, one table per metric. fold: the four rate tables go into a closed block."""
    p = pc[(pc.key == key) & (pc.kind == kind)]
    v = {'helped': 'good', 'hurt': 'bad', 'same': 'same'}
    xi = lambda r, w: ' ✕' if r[f'igr2_{w}'] > 1.1 * r.no_removal_igr2 else ''
    main = [
        ('F1', lambda r: n3(r.f1_before), lambda r: n3(r.f1_after), lambda r: v[r.f1]),
        ('IGR size after removal (✕ = worse than without removal)',
         lambda r: n2(np.sqrt(r.igr2_before)) + xi(r, 'before'), lambda r: n2(np.sqrt(r.igr2_after)) + xi(r, 'after'),
         lambda r: v[r.igr]),
        ('Mean IGR after removal (signed)', lambda r: sgn(r.igr_before), lambda r: sgn(r.igr_after), lambda r: ''),
    ]
    rates = [
        ('Precision (share of flagged users who are fake)', lambda r: n3(r.precision_before),
         lambda r: n3(r.precision_after), lambda r: ''),
        ('Recall (share of fake users flagged)', lambda r: n3(r.recall_before), lambda r: n3(r.recall_after),
         lambda r: ''),
        ('False-positive rate (share of genuine users flagged)', lambda r: n3(r.fpr_before), lambda r: n3(r.fpr_after),
         lambda r: ''),
        ('False-negative rate (share of fake users not flagged)', lambda r: n3(1 - r.recall_before),
         lambda r: n3(1 - r.recall_after), lambda r: ''),
    ]

    def block(specs):
        out = []
        for title, before, after, klass in specs:
            rows = []
            for a, P in CELLS:
                tds = []
                for b in BETAS:
                    r = p[(p.attack == a) & (p.protocol == P) & np.isclose(p.test_beta, b)].iloc[0]
                    tds.append(f'<td class="{klass(r)}">{before(r)} → {after(r)}</td>')
                rows.append(f'<tr><td>{ALABEL[a]} · {PLABEL[P]}</td>{"".join(tds)}</tr>')
            out.append(f'<h3>{title}: before → after</h3>\n' + table('Attack · protocol', rows))
        return '\n  '.join(out)

    if not fold:
        return block(main + rates)
    return (block(main) + '\n  <details><summary>Precision, recall, false-positive rate and false-negative rate of '
            'this comparison (four tables)</summary>\n  ' + block(rates) + '\n  </details>')


def counts(pc, key, kind):
    p = pc[(pc.key == key) & (pc.kind == kind)]
    return {c: {k: int((p[c] == k).sum()) for k in ('helped', 'same', 'hurt')} for c in ('f1', 'mse', 'igr')}


def hurt_cells(pc, key, col, verdict='hurt', kind='in_dist'):
    """The cells of one comparison with a given verdict, as 'HST-User under MGA-A at β = 0.01, 0.10 and 0.20; ...'."""
    p = pc[(pc.key == key) & (pc.kind == kind) & (pc[col] == verdict)]
    parts = []
    for a, P in CELLS:
        b = sorted(p[(p.attack == a) & (p.protocol == P)].test_beta)
        if b:
            bs = [f'{x:.2f}' for x in b]
            parts.append(f'{PLABEL[P]} under {ALABEL[a]} at β = ' + (bs[0] if len(bs) == 1 else ', '.join(bs[:-1]) + ' and ' + bs[-1]))
    return '; '.join(parts)


def counts_table(pc, keys=PAIR_KEYS):
    rows = []
    for key in keys:
        rows.append(f'<tr class="group"><td colspan="7">{PAIR_TITLE[key]}</td></tr>')
        for kind, lab in (('in_dist', 'Same dataset (in-distribution)'), ('cross', 'Unseen dataset (cross-dataset)')):
            c = counts(pc, key, kind)
            tds = ''.join(f'<td class="good">{c[m]["helped"]}</td><td class="same">{c[m]["same"]}</td>'
                          f'<td class="bad">{c[m]["hurt"]}</td>' for m in ('f1', 'igr'))
            rows.append(f'<tr><td>{lab}</td>{tds}</tr>')
    head = ('<thead><tr><th>Model tested on</th><th>F1 better</th><th>F1 same</th><th>F1 worse</th>'
            '<th>IGR size better</th><th>IGR size same</th><th>IGR size worse</th></tr></thead>')
    return f'<div class="scroll"><table>\n{head}\n<tbody>\n' + '\n'.join(rows) + '\n</tbody></table></div>'


def reference_table(best):
    """Which version of the earlier study the reference row is, per attack, protocol and kind of model."""
    rows = []
    for a, P in CELLS:
        tds = ''
        for kind in ('in_dist', 'cross'):
            r = best[(best.attack == a) & (best.protocol == P) & (best.kind == kind)].iloc[0]
            tds += (f'<td>{source_name(r.variant)}</td><td>{n3(r.mean_f1)}</td>'
                    f'<td>{n2(np.sqrt(r.mean_igr2))}</td>')
        rows.append(f'<tr><td>{ALABEL[a]} · {PLABEL[P]}</td>{tds}</tr>')
    head = ('<thead><tr><th>Attack · protocol</th><th class="b">In-distribution: version</th><th class="b">F1</th>'
            '<th class="b">IGR size</th><th class="b">Cross-dataset: version</th>'
            '<th class="b">F1</th><th class="b">IGR size</th></tr></thead>')
    return f'<div class="scroll"><table>\n{head}\n<tbody>\n' + '\n'.join(rows) + '\n</tbody></table></div>'


def against(t, variant, other, kind='in_dist'):
    """Cells (of 42) in which `variant` is better / worse than `other`: F1 by 0.01, mean squared IGR by 10%."""
    i = t[t.kind == kind].set_index(['attack', 'protocol', 'test_beta'])
    x, y = i[i.variant == variant], i[i.variant == other]
    return {'f1+': int((x.f1 > y.f1 + 0.01).sum()), 'f1-': int((x.f1 < y.f1 - 0.01).sum()),
            'err+': int((x.mse_target < 0.9 * y.mse_target).sum()), 'err-': int((x.mse_target > 1.1 * y.mse_target).sum()),
            'igr+': int((x.igr2 < 0.9 * y.igr2).sum()), 'igr-': int((x.igr2 > 1.1 * y.igr2).sum())}


def against_table(t, versions, other):
    rows = []
    for kind, lab in (('in_dist', 'Same dataset (in-distribution)'), ('cross', 'Unseen dataset (cross-dataset)')):
        rows.append(f'<tr class="group"><td colspan="7">{lab}</td></tr>')
        for v, name in versions:
            c = against(t, v, other, kind)
            tds = ''.join(f'<td class="good">{c[m + "+"]}</td><td class="same">{42 - c[m + "+"] - c[m + "-"]}</td>'
                          f'<td class="bad">{c[m + "-"]}</td>' for m in ('f1', 'igr'))
            rows.append(f'<tr><td>{name}</td>{tds}</tr>')
    head = ('<thead><tr><th>Version</th><th>F1 better</th><th>F1 same</th><th>F1 worse</th>'
            '<th>IGR size better</th><th>IGR size same</th><th>IGR size worse</th></tr></thead>')
    return f'<div class="scroll"><table>\n{head}\n<tbody>\n' + '\n'.join(rows) + '\n</tbody></table></div>'


def transfer_tables(ov):
    """In-distribution -> cross-dataset model per test dataset, one table for F1 and one for the IGR size."""
    head = ('<thead><tr><th>Version</th>' + ''.join(f'<th class="b">Tested on {ds}</th>' for ds in DATASETS)
            + '</tr></thead>')
    out = []
    for title, col in (('Overall F1: in-distribution → cross-dataset model', 'f1'),
                       ('IGR size after removal: in-distribution → cross-dataset model (✕ = cross-dataset model '
                        'worse than without removal)', 'size')):
        rows = []
        for a, P in CELLS:
            rows.append(f'<tr class="group"><td colspan="4">{ALABEL[a]} · {PLABEL[P]}</td></tr>')
            for v in MAIN:
                tds = []
                for ds in DATASETS:
                    x, y = (overall_value(ov, a, P, ds, v, k, col) for k in ('in_dist', 'cross'))
                    if col == 'f1':
                        k = 'good' if y > x + 0.01 else ('bad' if y < x - 0.01 else 'same')
                        tds.append(f'<td class="{k}">{n3(x)} → {n3(y)}</td>')
                    else:
                        k = 'good' if y * y < 0.9 * x * x else ('bad' if y * y > 1.1 * x * x else 'same')
                        none = overall_value(ov, a, P, ds, 'No removal', 'both', 'size')
                        tds.append(f'<td class="{k}">{n2(x)} → {n2(y)}{" ✕" if y * y > 1.1 * none * none else ""}</td>')
                rows.append(f'<tr><td>{NAMES[v]}</td>{"".join(tds)}</tr>')
            for v in ['Diffstats'] + (['No removal', 'Perfect removal'] if col == 'size' else []):
                fmt = n3 if col == 'f1' else n2
                tds = ''.join(f'<td class="dim">{fmt(overall_value(ov, a, P, ds, v, "both", col))}</td>' for ds in DATASETS)
                rows.append(f'<tr><td>{NAMES[v]}</td>{tds}</tr>')
        out.append(f'<h3>{title}</h3>\n<div class="scroll"><table>\n{head}\n<tbody>\n' + '\n'.join(rows)
                   + '\n</tbody></table></div>')
    return '\n  '.join(out)


def transfer_stats(ov):
    p = ov[ov.kind != 'both'].pivot_table(index=['variant', 'attack', 'protocol', 'dataset_type'], columns='kind',
                                          values=['f1', 'size']).reset_index()
    p.columns = ['_'.join(c).strip('_') for c in p.columns]
    p['rel'] = 100 * (p.f1_cross - p.f1_in_dist) / p.f1_in_dist
    p['server'] = p.protocol.isin(['OLH_Server', 'HST_Server'])
    return p


def training_settings():
    if not os.path.exists(SOURCE_CFG):
        return ''
    hp = json.load(open(SOURCE_CFG))['train']
    val = int(round(hp['train_samples'] * hp['val_size']))
    rows = [
        ('Model', f"FT-Transformer: token size {hp['d_token']}, {hp['n_heads']} attention heads, {hp['n_layers']} layers"),
        ('Epochs', f"At most {hp['epochs']}. Training stops after {hp['patience']} epochs without a better validation "
                   'F1 (at probability 0.5), and the best epoch is kept.'),
        ('Batch size', f"{hp['batch_size']}, each batch half fake and half genuine users"),
        ('Learning rate', f"{hp['lr']:g}, lowered along a cosine curve over the {hp['epochs']} epochs"),
        ('Dropout', f"{hp['dropout']:g} (attention dropout {hp['attention_dropout']:g}, residual dropout "
                    f"{hp['residual_dropout']:g})"),
        ('Optimizer', 'AdamW, weight decay 0.01'),
        ('Rows per model', f"{hp['train_samples']:,}: {hp['train_samples'] - val:,} for training and {val:,} for "
                           'validation, half fake and half genuine users in both'),
        ('Features', 'block_projection, block_overlap, one_deviation and excess_share (the three-feature model has '
                     'no excess_share). No per-run median/IQR scaling; one z-score fitted on the training rows.'),
        ('Training β', 'Fixed β: the 9 settings at β = 0.05. Pooled β: all 14 settings (β 0.01, 0.05, 0.06, 0.08, '
                       '0.10, 0.20), the same number of rows from each.'),
        ('Seed', f"{hp['seed']}; one model per case"),
    ]
    body = '\n'.join(f'<tr><td>{a}</td><td>{b}</td></tr>' for a, b in rows)
    return f'''<section>
  <h2>Training settings of every model</h2>
  <p>No model was trained in this study. The three models were trained in the threshold and scaling study, all with the same settings, and are read here unchanged (each checkpoint verified by SHA-256). Only the cutoff differs between the rows of a model.</p>
  <div class="scroll"><table class="kv">
<thead><tr><th>Setting</th><th>Value</th></tr></thead>
<tbody>
{body}
</tbody></table></div>
</section>
'''


def build(run_dir):
    run_dir = run_dir.rstrip('/')
    name = os.path.basename(run_dir)
    out = os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', name)
    t, pc, best, cfg = load(run_dir)
    cur = open(STYLE_FROM, encoding='utf-8').read()
    head = cur[:cur.index('<title>')]
    style = cur[cur.index('<meta name="claude:viewport-fit-sides"'):cur.index('<main class="sheet">')]
    script = cur[cur.rindex('<script>'):]

    C = {k: {kind: counts(pc, k, kind) for kind in ('in_dist', 'cross')} for k in PAIR_KEYS}
    worse = {v: int(t[(t.kind == 'in_dist') & (t.variant == v)].worse_igr.sum()) for v in t.variant.unique()}
    V = MAIN
    fix_fix, pool_fix, fix_mse, pool_mse, f3_fix, f3_mse = V
    fix_igr, pool_igr, f3_igr = 'Fixed beta + IGR threshold', 'Pooled beta + IGR threshold', 'Fixed beta, 3 features + IGR threshold'
    pool_all = 'Pooled beta + MSE threshold, all-beta calibration'

    def f(a_, P, b, v, col='f1', kind='in_dist'):
        return n2(cell(t, a_, P, b, v, kind)[col])

    sweeps = {(kind, par): pd.read_csv(os.path.join(run_dir, 'comparison', kind, f'sweep_{par}.csv'))
              for kind in ('in_dist', 'cross') for par in ('epsilon', 'test_beta', 'splits')}

    def s(par, x, a_, P, v, col='f1', kind='in_dist'):
        """Value of one point of a sweep figure."""
        d = sweeps[(kind, par)]
        r = d[(d.attack == a_) & (d.protocol == P) & (d.variant == v) & np.isclose(d[par], x)].iloc[0]
        return n2(np.sqrt(r.igr2)) if col == 'size' else (f'{r.igr:+.1f}'.replace('-', '−') if col == 'igr' else n2(r[col]))

    def sv(par, x, a_, P, v, col='f1', kind='in_dist'):
        """Numeric value of one point of a sweep figure."""
        d = sweeps[(kind, par)]
        r = d[(d.attack == a_) & (d.protocol == P) & (d.variant == v) & np.isclose(d[par], x)].iloc[0]
        return float(np.sqrt(r.igr2)) if col == 'size' else float(r[col])

    SWEEP_X = {'epsilon': (0.1, 0.2, 0.4, 0.6, 0.8, 1), 'test_beta': (0.01, 0.05, 0.06, 0.08, 0.1, 0.2), 'splits': (2, 4, 6, 8)}

    def below_none(a_, P, v, par, tol=0.9):
        """Sweep points of `par` at which the mean squared IGR of `v` is below tol × the no-removal value."""
        return [x for x in SWEEP_X[par] if sv(par, x, a_, P, v, 'size') ** 2 < tol * sv(par, x, a_, P, 'No removal', 'size') ** 2]

    def above_none(a_, P, v, par, tol=1.1):
        return [x for x in SWEEP_X[par] if sv(par, x, a_, P, v, 'size') ** 2 > tol * sv(par, x, a_, P, 'No removal', 'size') ** 2]

    def lst(xs):
        xs = [f'{x:g}' for x in xs]
        return '–' if not xs else (xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1])

    def verdict_betas(key, a_, P, col):
        """'better at β = 0.05 and 0.06, the same at β = 0.08, worse at β = 0.01' (empty verdicts left out)."""
        q = pc[(pc.key == key) & (pc.kind == 'in_dist') & (pc.attack == a_) & (pc.protocol == P)]
        parts = [f'{w} at β = {lst(sorted(q[q[col] == k].test_beta))}' for k, w in
                 (('helped', 'better'), ('same', 'the same'), ('hurt', 'worse')) if (q[col] == k).any()]
        return ', '.join(parts[:-1]) + (' and ' if len(parts) > 1 else '') + parts[-1]

    def srv_counts(key, col, a_=None):
        q = pc[(pc.key == key) & (pc.kind == 'in_dist') & pc.protocol.isin(['OLH_Server', 'HST_Server'])]
        if a_:
            q = q[q.attack == a_]
        return int((q[col] == 'helped').sum()), int((q[col] == 'hurt').sum()), len(q)

    tp_, tf_ = C['thr_pooled']['in_dist'], C['thr_fixed']['in_dist']
    op, of, o3 = C['obj_pooled']['in_dist'], C['obj_fixed']['in_dist'], C['obj_3f']['in_dist']
    cb, cf, cc = C['beta']['in_dist'], C['features']['in_dist'], C['calibration']['in_dist']
    th = pc[(pc.key == 'thr_pooled') & (pc.kind == 'in_dist')]
    hard = th[th.protocol.isin(['OLH_Server', 'HST_Server']) | (th.attack == 'apa')]
    rng = lambda x: f'{100 * x.min():.1f} to {100 * x.max():.0f}%'
    fiad = {a_: fiad_runs(a_, FIAD_RUN_DIR) for a_ in ('mga-a', 'apa')}
    for d_ in fiad.values():
        if d_ is not None and 'fnr' not in d_:
            d_['fnr'] = 1 - d_.recall
    ov = overall(run_dir)
    tp = transfer_stats(ov)
    fx = fiad['apa'][fiad['apa'].protocol == 'OUE']
    fa8 = fx[fx.splits == 8].f1.mean()
    assert fx[fx.splits != 8].f1.max() == 0, 'FIAD flags someone under APA on OUE away from r\'=8; fix the caption'
    ref = {v: against(t, v, BEST) for v in (fix_mse, pool_mse, pool_all, f3_mse)}
    i = t[t.kind == 'in_dist'].set_index(['attack', 'protocol', 'test_beta'])
    srv = i[i.index.get_level_values('protocol').isin(['OLH_Server', 'HST_Server'])]
    srv_f1 = lambda v: f'{srv[srv.variant == v].f1.min():.2f} to {srv[srv.variant == v].f1.max():.2f}'
    n_srv = int((srv.variant == fix_mse).sum())

    def srv_none(v):
        """Server-side cells with an IGR size below / above the no-removal one (10% of the mean squared IGR), typical
        ratio of the sizes."""
        x = srv[srv.variant == v]
        r = x.igr2 / x.no_removal_igr2
        return int((r < 0.9).sum()), int((r > 1.1).sum()), float(np.sqrt(r).median())

    sm, si_ = srv_none(fix_mse), srv_none(fix_igr)
    sx = srv[srv.variant == fix_mse]
    usr = i[(i.index.get_level_values('attack') == 'mga-a') & i.index.get_level_values('protocol').isin(['OUE', 'HST_User'])
            & (i.index.get_level_values('test_beta') >= 0.05)]
    below_diff = {v: int((usr[usr.variant == v].igr2 < usr[usr.variant == 'Diffstats'].igr2).sum())
                  for v in (fix_mse, pool_mse, f3_mse, pool_all)}
    usr_below_none = sum(int((usr[usr.variant == v].igr2 < usr[usr.variant == v].no_removal_igr2).sum()) for v in MAIN), 6 * len(usr[usr.variant == fix_mse])
    oue_apa = pc[(pc.key == 'obj_pooled') & (pc.kind == 'in_dist') & (pc.attack == 'apa') & (pc.protocol == 'OUE')]
    oue_apa_same = bool((oue_apa.f1 == 'same').all() and (oue_apa.igr == 'same').all())
    hu_obj = verdict_betas('obj_pooled', 'mga-a', 'HST_User', 'igr')
    srv_obj = srv_counts('obj_pooled', 'igr')
    srv_obj_apa = {k: srv_counts(k, 'igr', 'apa') for k in ('obj_fixed', 'obj_3f')}
    srv_helped_obj = ', '.join(str(srv_counts(k, 'igr')[0]) for k in ('obj_pooled', 'obj_fixed', 'obj_3f'))
    eps_below_diff = [x for x in SWEEP_X['epsilon'] if sv('epsilon', x, 'mga-a', 'HST_User', pool_mse, 'size') < sv('epsilon', x, 'mga-a', 'HST_User', 'Diffstats', 'size')]
    eps_ratio = max(sv('epsilon', x, 'mga-a', 'HST_User', pool_mse, 'size') / sv('epsilon', x, 'mga-a', 'HST_User', 'Diffstats', 'size')
                    for x in SWEEP_X['epsilon'])
    apa_oue_fix_above = sum(len(above_none('apa', 'OUE', pool_fix, par)) for par in SWEEP_X)
    apa_oue_mse_below = {par: below_none('apa', 'OUE', pool_mse, par, 1.0) for par in SWEEP_X}
    olh_below = {par: below_none('mga-a', 'OLH_Server', fix_mse, par) for par in SWEEP_X}
    cross_user_mga = [(P, ds) for P in ('OUE', 'HST_User') for ds in DATASETS]
    pool_cross_below_diff = sum(overall_value(ov, 'mga-a', P, ds, pool_mse, 'cross', 'size') < overall_value(ov, 'mga-a', P, ds, 'Diffstats', 'both', 'size')
                                for P, ds in cross_user_mga)
    pool_cross_level_diff = sum(abs(overall_value(ov, 'mga-a', P, ds, pool_mse, 'cross', 'f1') - overall_value(ov, 'mga-a', P, ds, 'Diffstats', 'both', 'f1')) <= 0.05
                                for P, ds in cross_user_mga)
    fq = pc[(pc.key == 'features') & (pc.kind == 'in_dist')]
    fq = fq[(fq.attack == 'apa') | fq.protocol.isin(['OLH_Server', 'HST_Server'])]
    feat_max = float((fq.f1_after - fq.f1_before).abs().max())
    n_thr = len(glob.glob(os.path.join(run_dir, 'thresholds', '**', 'threshold_mse.json'), recursive=True))
    n_models = len(cfg['models_sha256'])

    def within(v, server):
        x = tp[(tp.variant == v) & (tp.server == server)]
        return int((x.rel.abs() <= 10).sum()), len(x), x.rel.abs().max()

    def o(a_, P, ds, v, col='f1'):
        return ' → '.join(n2(overall_value(ov, a_, P, ds, v, k, col)) for k in ('in_dist', 'cross'))

    tol_note = ('Green = better, red = worse, grey = the same within the tolerance (F1 within 0.01; mean squared '
                'IGR within 10%).')
    igr_note = ('IGR size', 'The root of the mean squared IGR over the runs of the cell; the quantity the IGR threshold '
                'minimizes. 0 means no attack effect is left on the sum of the target items; about 1 is the attack as '
                'intended (row “No removal”). ✕ = larger than without any removal (mean squared IGR more than 10% '
                'above it). The target-item error, the quantity the MSE threshold minimizes, is in the CSV tables of '
                '<code>side_by_side/</code>.')
    migr_note = ('Mean IGR', 'Signed mean of the per-run IGR over the runs of the cell. Negative = too many genuine '
                 'supporters of the target items removed (over-removal); positive = part of the attack left.')
    rate_note = ('Recall, precision, false-positive rate, false-negative rate',
                 'Recall: share of fake users flagged. Precision: share of flagged users who are fake. False-positive '
                 'rate: share of genuine users flagged. False-negative rate: share of fake users not flagged '
                 '(1 − recall). Each value is the mean of the per-run values of the cell; a run in which nobody is '
                 'flagged counts with precision 0. Only the F1 and IGR size tables are coloured.')
    beta_note = ('β columns', 'Share of fake users in the test runs. The models were trained at β 0.05 (fixed β) or on '
                 'all six shares (pooled β). The β 0.05 column averages 27 runs (the ε and r′ sweeps are at this share), '
                 'every other column 3 runs.')

    page = f'''<title>MSE Threshold Study</title>
{style}
{TIGHT}
{EXTRA}
<main class="sheet">

<header>
  <span class="eyebrow">LDP frequency oracles · fake-user detection</span>
  <h1>Choosing the cutoff on the error of the target items (MSE) instead of on IGR</h1>
  <p class="meta">24 Nov 2026 · 588 simulated runs of 500,000 users, 294 of them held out for testing · no model trained, {n_models} checkpoints reused · datasets zipf, emoji, fire · results in <code>results/{name}/</code></p>
  <p class="lede">The threshold and scaling study chose the dynamic threshold of a detector by the lowest squared IGR on validation runs. This study repeats those experiments with one change: the threshold is the one that leaves the lowest mean squared error on the target items. No model uses the per-run median/IQR scaling any more. Every row is scored on the same held-out users, at each test β separately.</p>
  <div class="versions">
    <div><h3>Fixed β, fixed threshold</h3><p>Four features, trained on the 9 settings at β = 0.05. A user is removed when the score is above the threshold with the best validation F1.</p></div>
    <div><h3>Pooled β, fixed threshold</h3><p>Four features, trained on all 14 settings (six values of β). A user is removed when the probability is above 0.5.</p></div>
    <div><h3>Fixed β, MSE threshold</h3><p>The same fixed-β checkpoint with the threshold that left the lowest target-item error on 9 validation runs at β = 0.05.</p></div>
    <div><h3>Pooled β, MSE threshold</h3><p>The same pooled checkpoint with its MSE threshold, chosen on the same 9 validation settings at β = 0.05.</p></div>
    <div><h3>Fixed β, 3 features, fixed threshold</h3><p>The fixed-β model without excess_share, at its best-validation-F1 threshold.</p></div>
    <div><h3>Fixed β, 3 features, MSE threshold</h3><p>The same three-feature checkpoint with its MSE threshold.</p></div>
  </div>
  <p class="note">Each of the three checkpoints also has an IGR threshold chosen on the same validation runs, so the two objectives can be compared on identical models and runs (section 2). The pooled model has a second MSE threshold calibrated on one validation run of every setting (section 5). The reference row “Best IGR-threshold version of the earlier study” is explained below the first tables.</p>
  <div class="summary">
    <ol>
      <li><strong>The MSE threshold does what the IGR threshold did: better estimates, lower F1.</strong> Against the fixed threshold of the same checkpoint the IGR size is lower in {tp_['igr']['helped']} of 42 cells for pooled β and {tf_['igr']['helped']} for fixed β, and F1 is lower in {tp_['f1']['hurt']} and {tf_['f1']['hurt']}. With the fixed threshold the pooled model was worse than no removal in {worse[pool_fix]} cells and the fixed-β model in {worse[fix_fix]}; with the MSE threshold in {worse[pool_mse]} and {worse[fix_mse]}.</li>
      <li><strong>MSE and IGR pick the same or nearly the same cutoff in about half of the cells.</strong> On the same checkpoint and the same validation runs, F1 is unchanged in {op['f1']['same']} (pooled β), {of['f1']['same']} (fixed β) and {o3['f1']['same']} (three features) of 42 cells. {'On OUE under APA the two give the same F1 and the same IGR in every cell. ' if oue_apa_same else ''}Where they differ, the MSE threshold is usually the stricter one: F1 is lower in {op['f1']['hurt']}, {of['f1']['hurt']} and {o3['f1']['hurt']} cells and higher in {op['f1']['helped']}, {of['f1']['helped']} and {o3['f1']['helped']}.</li>
      <li><strong>The MSE threshold is the safer of the two.</strong> It ends worse than no removal (mean squared IGR more than 10% above it) in {worse[pool_mse]}, {worse[fix_mse]} and {worse[f3_mse]} cells; the IGR threshold of the same checkpoints in {worse[pool_igr]}, {worse[fix_igr]} and {worse[f3_igr]}. Measured by the IGR size, the IGR threshold's own objective, the MSE threshold is more often the worse one: higher in {op['igr']['hurt']}, {of['igr']['hurt']} and {o3['igr']['hurt']} cells and lower in {op['igr']['helped']}, {of['igr']['helped']} and {o3['igr']['helped']} ({srv_helped_obj} of those on the server-side protocols, where the IGR threshold over-removes). On its own objective, the target-item error, it is lower in {op['mse']['helped']}, {of['mse']['helped']} and {o3['mse']['helped']} cells and higher in {op['mse']['hurt']}, {of['mse']['hurt']} and {o3['mse']['hurt']} (CSV tables in <code>side_by_side/</code>): each threshold wins on its own measure.</li>
      <li><strong>On the server-side protocols the MSE threshold flags few users and still lowers the IGR a little.</strong> The fixed-β model with the MSE threshold flags {100 * sx.fpr.min():.1f} to {100 * sx.fpr.max():.1f}% of the genuine users and {100 * sx.recall.min():.1f} to {100 * sx.recall.max():.1f}% of the fake users there. Its F1 is {srv_f1(fix_mse)}, against {srv_f1(fix_igr)} with the IGR threshold and {srv_f1(fix_fix)} with the fixed threshold. The IGR size ends below the no-removal one in {sm[0]} of the {n_srv} server-side cells and above it in {sm[1]}, typically at {100 * sm[2]:.0f}% of it. With the IGR threshold it ends below in {si_[0]} and above in {si_[1]}. Example, OLH-Server under APA at β = 0.05, fixed β: IGR size {f('apa', 'OLH_Server', 0.05, fix_fix, 'size')} (fixed threshold), {f('apa', 'OLH_Server', 0.05, fix_igr, 'size')} (IGR threshold), {f('apa', 'OLH_Server', 0.05, fix_mse, 'size')} (MSE threshold), {f('apa', 'OLH_Server', 0.05, 'No removal', 'size')} without removal.</li>
      <li><strong>A cutoff calibrated at β = 0.05 leaves part of the attack at high β on HST-User; calibrating on every β removes it.</strong> Pooled β with the MSE threshold on HST-User under MGA-A: IGR size {f('mga-a', 'HST_User', 0.1, pool_mse, 'size')} at β = 0.10 and {f('mga-a', 'HST_User', 0.2, pool_mse, 'size')} at β = 0.20. Calibrated on one run of each of the 14 settings: {f('mga-a', 'HST_User', 0.1, pool_all, 'size')} and {f('mga-a', 'HST_User', 0.2, pool_all, 'size')}, near the level of perfect removal ({f('mga-a', 'HST_User', 0.1, 'Perfect removal', 'size')} and {f('mga-a', 'HST_User', 0.2, 'Perfect removal', 'size')}), with F1 {f('mga-a', 'HST_User', 0.2, pool_mse)} → {f('mga-a', 'HST_User', 0.2, pool_all)} at β = 0.20. Over all 42 cells the all-β calibration lowers the IGR size in {cc['igr']['helped']}, raises it in {cc['igr']['hurt']} and changes nothing in {cc['igr']['same']}.</li>
      <li><strong>Across β, MSE is the safer cutoff, not the better-transferring one.</strong> A cutoff chosen at β = 0.05 keeps the IGR size small at the other β values in about the same number of user-side cells under either objective; neither serves β = 0.01 on most protocols. The IGR cutoff over-removes on the server side at every β, the MSE cutoff never does. Calibrated on every β, the IGR cutoff mends β = 0.01 (its objective is divided by β) and the MSE cutoff mends β = 0.20 (its objective is in frequency units): section 2b, question 2.</li>
      <li><strong>Pooled β against fixed β under the MSE threshold: pooled is ahead in F1, mixed in IGR.</strong> F1 is better in {cb['f1']['helped']} cells and worse in {cb['f1']['hurt']}; the IGR size is better in {cb['igr']['helped']} and worse in {cb['igr']['hurt']}. The clear gain is OUE under MGA-A at high β (β = 0.20: F1 {f('mga-a', 'OUE', 0.2, fix_mse)} → {f('mga-a', 'OUE', 0.2, pool_mse)}, IGR size {f('mga-a', 'OUE', 0.2, fix_mse, 'size')} → {f('mga-a', 'OUE', 0.2, pool_mse, 'size')}). The clear loss is HST-User under MGA-A at β ≥ 0.10 (finding 5), which the all-β calibration removes.</li>
      <li><strong>Without excess_share the unscaled model is not clearly worse on the same dataset, and fails on an unseen one.</strong> With the MSE threshold, F1 is better in {cf['f1']['helped']} cells, worse in {cf['f1']['hurt']} and the same in {cf['f1']['same']}. The three-feature model is ahead at β = 0.01 under MGA-A (HST-User: F1 {f('mga-a', 'HST_User', 0.01, fix_mse)} → {f('mga-a', 'HST_User', 0.01, f3_mse)}) and behind on OUE under MGA-A from β = 0.05 on ({f('mga-a', 'OUE', 0.05, fix_mse)} → {f('mga-a', 'OUE', 0.05, f3_mse)}). As a cross-dataset model it loses OUE under MGA-A on every unseen dataset (fire: F1 {o('mga-a', 'OUE', 'fire', f3_mse)}), while the four-feature model holds ({o('mga-a', 'OUE', 'fire', fix_mse)}).</li>
      <li><strong>Against the best IGR-threshold version of the earlier study, the MSE threshold has the lower F1; only with the all-β calibration is its IGR size ahead.</strong> That reference is the most favourable version of the earlier study per attack and protocol, picked on these test runs. Against it the pooled model with the MSE threshold has the lower IGR size in {ref[pool_mse]['igr+']} of 42 cells and the higher in {ref[pool_mse]['igr-']}; calibrated on every β, the lower in {ref[pool_all]['igr+']} and the higher in {ref[pool_all]['igr-']}. F1 is lower in {ref[pool_mse]['f1-']} and {ref[pool_all]['f1-']} cells and higher in {ref[pool_mse]['f1+']} and {ref[pool_all]['f1+']}.</li>
    </ol>
    <p><strong>On an unseen dataset.</strong> A cross-dataset model is trained on two of zipf, emoji and fire and tested on the third, with its thresholds chosen on validation runs of those two.</p>
    <ol start="9">
      <li><strong>The four-feature versions transfer on OUE and HST-User at every threshold.</strong> The overall F1 of the cross-dataset model is within 10% of the in-distribution model in {within(fix_fix, False)[0]}, {within(pool_fix, False)[0]}, {within(fix_mse, False)[0]} and {within(pool_mse, False)[0]} of 12 cases for the four four-feature versions. The verdicts on the threshold and on the calibration keep their direction for the cross-dataset models; pooled against fixed β does not (last table of the cross-dataset section).</li>
      <li><strong>The objective does not change how a model transfers; the checkpoint does.</strong> Per case, the MSE and the IGR cutoff of the same checkpoint have the same cross-dataset penalty in F1 and the same verdict on the IGR size; the two cutoffs keep giving the same F1 on an unseen dataset where they did on the training dataset (section 2b, question 3).</li>
      <li><strong>On the server-side protocols the F1 under the MSE threshold is too low to judge transfer.</strong> Only {within(fix_mse, True)[0]} and {within(pool_mse, True)[0]} of 9 cases are within 10%, with relative changes up to {max(within(fix_mse, True)[2], within(pool_mse, True)[2]):.0f}%, on an F1 of a few hundredths. The IGR size of both kinds of model stays at or somewhat below the no-removal one there.</li>
    </ol>
  </div>
</header>

<section>
  <h2>Terms used in the tables</h2>
  <dl>
    <dt>IGR and IGR size</dt>
    <dd>Item gain ratio: the gain left on the sum of the target items, divided by β × r. 0 means the attack has no effect left on the sum; about 1 means the attack landed as intended; negative means too many genuine supporters were removed. IGR size is the root of the mean squared IGR over the runs of a cell; it is the utility measure of every table and figure on this page. Even with every fake user removed it is not 0, because the LDP noise remains (row “Perfect removal”).</dd>
    <dt>Target-item error (MSE)</dt>
    <dd>For each of the 10 target items: the estimated frequency after removing the flagged users minus the true frequency among the genuine users, squared. The mean of the 10 values is the MSE of a run; it is the quantity the MSE threshold minimizes on validation runs. It is not shown on this page; the CSV tables in <code>side_by_side/</code> carry it (100 × the root of the mean MSE reads as percentage points of frequency).</dd>
    <dt>How the two differ</dt>
    <dd>IGR adds the errors of the 10 target items before squaring, so an overestimate on one item can cancel an underestimate on another; the MSE squares each item first. IGR is divided by β, so a run at β = 0.01 weighs most in a mean; the MSE is in frequency units, so runs with a large β or a small ε weigh most.</dd>
    <dt>Fixed, MSE and IGR threshold</dt>
    <dd>Fixed: best validation F1 (fixed-β models) or probability 0.5 (pooled model). MSE threshold: the cutoff with the lowest mean target-item MSE on validation runs. IGR threshold: the cutoff with the lowest mean squared IGR on the same validation runs. All are chosen once per model after training. No test run, test label, test β or test target set is used for any of them.</dd>
    <dt>F1, precision, recall</dt>
    <dd>Detection quality on the fake users (fake = positive class). Precision is the share of flagged users who are fake, recall the share of fake users who are flagged, F1 combines the two.</dd>
    <dt>False-positive and false-negative rate</dt>
    <dd>False-positive rate: share of genuine users flagged by mistake. False-negative rate: share of fake users not flagged (1 − recall).</dd>
    <dt>Values in the tables</dt>
    <dd>Means of the per-run values of a cell. A run in which nobody is flagged counts with precision 0.</dd>
    <dt>β, ε, r′</dt>
    <dd>β is the share of fake users, ε the privacy budget. Each fake user promotes r′ of the 10 target items.</dd>
    <dt>Cell</dt>
    <dd>One attack, one protocol and one test β, averaged over the three datasets. There are 7 × 6 = 42 cells. HST-Server has no APA, so it appears under MGA-A only.</dd>
  </dl>
</section>

{training_settings()}
<section>
  <span class="tag">Side by side</span>
  <h2>All six versions at each test β</h2>
  <p>In-distribution models: trained and tested on the same dataset, on different runs. One table per measure. In the F1 and IGR size tables violet marks the best of the six versions in a column. The reference row, Diffstats, no removal and perfect removal are listed for comparison; FIAD is in the detection tables, from the threshold and scaling study's runs of the same settings.</p>
  <p>Three patterns stand out. The fixed-threshold versions have the highest F1 almost everywhere and are worse than no removal in {worse[fix_fix]}, {worse[pool_fix]} and {worse[f3_fix]} of the 42 cells, on the server-side protocols and under APA. The MSE-threshold versions are worse than no removal in {worse[fix_mse]}, {worse[pool_mse]} and {worse[f3_mse]} cells. On OUE and HST-User under MGA-A the six versions are below the no-removal IGR from β = 0.05 on in {usr_below_none[0]} of {usr_below_none[1]} cells. Of those 10 cells per version, the IGR size of the MSE-threshold versions is below that of Diffstats in {below_diff[fix_mse]} (fixed β), {below_diff[pool_mse]} (pooled β) and {below_diff[f3_mse]} (three features), and in {below_diff[pool_all]} for the pooled model calibrated on every β.</p>
  {cols([igr_note, migr_note, beta_note,
         ('Best IGR-threshold version of the earlier study', 'Reference row. Per attack and protocol, the version of the threshold and scaling study with an IGR-selected threshold that has the lowest mean squared IGR over all held-out runs of this study (table below). It is chosen with the test results, so it is the most favourable view of the earlier study, not a version that could have been picked in advance.'),
         ('Diffstats', 'The published baseline detector, run on the same held-out users.'),
         ('FIAD (threshold-study runs)', 'The second published baseline. It was not run on these held-out users: the values are from the threshold and scaling study’s own re-simulation of the same settings and seeds (other LDP noise), under both attacks. Its IGR on those runs is on that study’s page, not here.'),
         ('Perfect removal', 'Every fake user and no genuine user removed: the IGR that the LDP noise alone leaves.')])}
  {side_tables(t, fiad)}
  <p class="note">Signed IGR, mean squared IGR and mean squared error for these and the further versions (the IGR thresholds of the three checkpoints, the all-β calibrations, the pooled model at its validation-F1 threshold, every IGR-threshold version of the earlier study): <code>side_by_side/side_by_side_by_test_beta.md</code> and <code>.csv</code>, for both the in-distribution and the cross-dataset models.</p>
  <h3>Which version of the earlier study the reference row is</h3>
  <p>Mean over all held-out runs of the attack and protocol (3 datasets × 14 runs). The versions marked “per-run scaling” still use the median/IQR step; all other versions, and every model of this study, do not.</p>
  {reference_table(best)}
  <h3>The MSE-threshold versions against the reference row</h3>
  {cols([('Counts', 'Number of cells out of 42 (attack × protocol × test β) in which the version is better than, the same as or worse than the reference row. F1 counts as the same within 0.01, the IGR size within 10% of the mean squared IGR.')])}
  {against_table(t, [(fix_mse, NAMES[fix_mse]), (pool_mse, NAMES[pool_mse]), (pool_all, 'Pooled β, MSE threshold calibrated on every β'), (f3_mse, NAMES[f3_mse])], BEST)}
</section>

<section>
  <span class="tag">Baselines</span>
  <h2>Against Diffstats and FIAD</h2>
  <p>Each figure shows one version next to the two published detectors and nothing else. Top row: F1. Middle row: IGR size, with the attack without removal as a grey band. Bottom row: signed IGR. Colours: the version blue, Diffstats purple, FIAD brown (matplotlib's default cycle). Left to right: ε, test β and r′, the other two at their default (ε = 1, β = 0.05, r′ = 4). Only the cases worth a look are shown here. All 98 figures (7 versions × 7 attack and protocol combinations × 2 model kinds) are in <code>in_dist/&lt;version&gt;/</code> and <code>cross/&lt;version&gt;/</code>.</p>
  <p>Diffstats ran on the same held-out users. FIAD did not: its F1 is from the threshold and scaling study’s runs of the same settings, and it has no IGR line here.</p>
  <p class="note">The β = 0.05 point of a figure is the single default setting (3 runs). The β = 0.05 column of the tables averages all 27 runs at that share, so the two can differ.</p>
  <h3>Level with Diffstats in F1, less of the attack left at small ε: pooled β, MSE threshold, HST-User under MGA-A</h3>
  {figure('in_dist/pooled_beta_mse_threshold/mga-a_HST_User.png', 'Pooled model with MSE threshold against Diffstats and FIAD on HST-User under MGA-A', f"F1 follows Diffstats along ε and β ({s('epsilon', 1, 'mga-a', 'HST_User', pool_mse)} against {s('epsilon', 1, 'mga-a', 'HST_User', 'Diffstats')} at the default setting) and passes it as r′ grows ({s('splits', 8, 'mga-a', 'HST_User', pool_mse)} against {s('splits', 8, 'mga-a', 'HST_User', 'Diffstats')} at r′ = 8). Both leave almost nothing of the attack at ε = 1 (IGR size {s('epsilon', 1, 'mga-a', 'HST_User', pool_mse, 'size')} against {s('epsilon', 1, 'mga-a', 'HST_User', 'Diffstats', 'size')}); the model is below Diffstats at ε = {lst(eps_below_diff)} ({s('epsilon', 0.1, 'mga-a', 'HST_User', pool_mse, 'size')} against {s('epsilon', 0.1, 'mga-a', 'HST_User', 'Diffstats', 'size')} at ε = 0.1). At high β the model's IGR size rises ({s('test_beta', 0.2, 'mga-a', 'HST_User', pool_mse, 'size')} at β = 0.20, against {s('test_beta', 0.2, 'mga-a', 'HST_User', 'Diffstats', 'size')} for Diffstats): the cutoff was calibrated at β = 0.05 only.", 1)}
  <h3>The same model with the cutoff calibrated on every β</h3>
  {figure('in_dist/pooled_beta_mse_threshold_all_beta_calibration/mga-a_HST_User.png', 'Pooled model with the MSE threshold calibrated on every beta against Diffstats and FIAD on HST-User under MGA-A', f"The rise at high β is gone: IGR size {s('test_beta', 0.1, 'mga-a', 'HST_User', pool_all, 'size')} at β = 0.10 and {s('test_beta', 0.2, 'mga-a', 'HST_User', pool_all, 'size')} at β = 0.20, against {s('test_beta', 0.2, 'mga-a', 'HST_User', 'Diffstats', 'size')} for Diffstats at β = 0.20. F1 at β = 0.20 is {s('test_beta', 0.2, 'mga-a', 'HST_User', pool_all)} against {s('test_beta', 0.2, 'mga-a', 'HST_User', 'Diffstats')}.", 2)}
  <h3>Detection at the price of the estimates: pooled β, fixed threshold, OUE under APA</h3>
  {figure('in_dist/pooled_beta_fixed_threshold/apa_OUE.png', 'Pooled model with fixed threshold against Diffstats on OUE under APA', f"Diffstats detects nothing under APA and stays on the no-removal band. The pooled model detects (F1 {s('epsilon', 1, 'apa', 'OUE', pool_fix)} at the default setting, {s('test_beta', 0.2, 'apa', 'OUE', pool_fix)} at β = 0.20), but its IGR size is above the no-removal band at {apa_oue_fix_above} of the 16 sweep points ({s('epsilon', 1, 'apa', 'OUE', pool_fix, 'size')} against {s('epsilon', 1, 'apa', 'OUE', 'No removal', 'size')} at ε = 1) and the signed IGR is far below 0: it removes too many genuine supporters of the targets. FIAD (threshold-study runs) flags nobody here except at r′ = 8 (F1 {n2(fa8)}).", 3)}
  <h3>The same model with the MSE threshold, OUE under APA</h3>
  {figure('in_dist/pooled_beta_mse_threshold/apa_OUE.png', 'Pooled model with MSE threshold against Diffstats on OUE under APA', f"F1 is higher than with the fixed threshold at the default setting ({s('epsilon', 1, 'apa', 'OUE', pool_mse)} against {s('epsilon', 1, 'apa', 'OUE', pool_fix)}) and the IGR size is below the no-removal band at ε = {lst(apa_oue_mse_below['epsilon'])}, at β = {lst(apa_oue_mse_below['test_beta'])} and at r′ = {lst(apa_oue_mse_below['splits'])} ({s('epsilon', 1, 'apa', 'OUE', pool_mse, 'size')} against {s('epsilon', 1, 'apa', 'OUE', 'No removal', 'size')} at ε = 1). It reaches an F1 of {s('splits', 8, 'apa', 'OUE', pool_mse)} at r′ = 8. At β = 0.20 the F1 falls to {s('test_beta', 0.2, 'apa', 'OUE', pool_mse)} and much of the attack is left (IGR size {s('test_beta', 0.2, 'apa', 'OUE', pool_mse, 'size')} against {s('test_beta', 0.2, 'apa', 'OUE', 'No removal', 'size')} without removal).", 4)}
  <h3>Almost nothing removed: fixed β, MSE threshold, OLH-Server under MGA-A</h3>
  {figure('in_dist/fixed_beta_mse_threshold/mga-a_OLH_Server.png', 'Fixed-beta model with MSE threshold against Diffstats and FIAD on OLH-Server under MGA-A', f"Diffstats and FIAD stay at F1 0 and leave the attack unchanged. The model's F1 is low too (at most {max(float(s(p_, x_, 'mga-a', 'OLH_Server', fix_mse)) for p_, xs in (('epsilon', (0.1, 0.2, 0.4, 0.6, 0.8, 1)), ('test_beta', (0.01, 0.05, 0.06, 0.08, 0.1, 0.2)), ('splits', (2, 4, 6, 8))) for x_ in xs):.2f} over the three sweeps). The IGR size is more than 10% below the no-removal band at ε = {lst(olh_below['epsilon'])}, at β = {lst(olh_below['test_beta'])} and at r′ = {lst(olh_below['splits'])} ({s('test_beta', 0.1, 'mga-a', 'OLH_Server', fix_mse, 'size')} against {s('test_beta', 0.1, 'mga-a', 'OLH_Server', 'No removal', 'size')} at β = 0.10; {s('splits', 8, 'mga-a', 'OLH_Server', fix_mse, 'size')} against {s('splits', 8, 'mga-a', 'OLH_Server', 'No removal', 'size')} at r′ = 8). With its fixed threshold the same model has an F1 of {s('test_beta', 0.1, 'mga-a', 'OLH_Server', fix_fix)} at β = 0.10 and an IGR size of {s('test_beta', 0.1, 'mga-a', 'OLH_Server', fix_fix, 'size')}.", 5)}
</section>

<section>
  <span class="tag good">1 · Threshold</span>
  <h2>Pooled β: fixed threshold against MSE threshold</h2>
  <p>Same checkpoint and features in both columns; only the cutoff changes. Verdict: the MSE threshold helps the estimates and costs F1. The IGR size is better in {tp_['igr']['helped']} of 42 cells and worse in {tp_['igr']['hurt']}; F1 is worse in {tp_['f1']['hurt']} and better in {tp_['f1']['helped']}.</p>
  <p>Under APA and on the server-side protocols the fixed threshold of 0.5 removed {rng(hard.fpr_before)} of the genuine users. The MSE threshold removes {rng(hard.fpr_after)}. That is where the IGR size falls most (OLH-Server under APA at β = 0.05: {f('apa', 'OLH_Server', 0.05, pool_fix, 'size')} → {f('apa', 'OLH_Server', 0.05, pool_mse, 'size')}). The IGR size gets worse in {tp_['igr']['hurt']} cells: {hurt_cells(pc, 'thr_pooled', 'igr')}. On HST-User under MGA-A the fixed threshold was already close to perfect removal ({f('mga-a', 'HST_User', 0.2, pool_fix, 'size')} → {f('mga-a', 'HST_User', 0.2, pool_mse, 'size')} at β = 0.20; section 5 removes the loss at high β); on OUE under APA at β = 0.20 ({f('apa', 'OUE', 0.2, pool_fix, 'size')} → {f('apa', 'OUE', 0.2, pool_mse, 'size')}) the stricter cutoff catches fewer fake users (F1 {f('apa', 'OUE', 0.2, pool_fix)} → {f('apa', 'OUE', 0.2, pool_mse)}).</p>
  <p>The fixed-β checkpoint shows the same pattern: IGR size better in {tf_['igr']['helped']} cells and worse in {tf_['igr']['hurt']}, F1 worse in {tf_['f1']['hurt']} (counts in the last table of the cross-dataset section; per-β values in <code>side_by_side/paired_comparisons.md</code>).</p>
  {cols([('before → after', 'Pooled β with the fixed threshold (probability above 0.5) → the same model with the MSE threshold. ' + tol_note), igr_note, migr_note, rate_note, beta_note])}
  {pair_tables(pc, 'thr_pooled')}
</section>

<section>
  <span class="tag warn">2 · Objective</span>
  <h2>Pooled β: IGR threshold against MSE threshold</h2>
  <p>Same checkpoint, and both cutoffs were chosen on the same 9 validation runs per training dataset; only the quantity that is minimized differs. Verdict: close, with the MSE threshold the more cautious one. F1 is the same in {op['f1']['same']} of 42 cells, worse in {op['f1']['hurt']} and better in {op['f1']['helped']}. The IGR size is better in {op['igr']['helped']} and worse in {op['igr']['hurt']} (the target-item error, the MSE threshold's own objective, is better in {op['mse']['helped']} and worse in {op['mse']['hurt']}).</p>
  <p>The two differ by protocol. {'On OUE under APA they pick the same cutoff. ' if oue_apa_same else ''}On the server-side protocols the MSE threshold flags fewer users, which lowers the already low F1 and leaves more of the attack: the IGR size rises in {srv_obj[1]} of the {srv_obj[2]} server-side cells and falls in {srv_obj[0]} (OLH-Server under MGA-A at β = 0.10 is one of the latter: {f('mga-a', 'OLH_Server', 0.1, pool_igr, 'size')} → {f('mga-a', 'OLH_Server', 0.1, pool_mse, 'size')}, against {f('mga-a', 'OLH_Server', 0.1, 'No removal', 'size')} without removal). The fixed-β and the three-feature checkpoint differ there under APA, where their IGR threshold over-removes on OLH-Server and the MSE threshold is ahead in {srv_obj_apa['obj_fixed'][0]} and {srv_obj_apa['obj_3f'][0]} of the {srv_obj_apa['obj_fixed'][2]} server-side APA cells. On HST-User under MGA-A the MSE threshold is {hu_obj} ({f('mga-a', 'HST_User', 0.2, pool_igr, 'size')} → {f('mga-a', 'HST_User', 0.2, pool_mse, 'size')} at β = 0.20).</p>
  <p>The other two checkpoints agree: for fixed β the IGR size is better in {of['igr']['helped']} cells and worse in {of['igr']['hurt']}, for the three-feature model better in {o3['igr']['helped']} and worse in {o3['igr']['hurt']}. The MSE threshold ends above the no-removal IGR in {worse[pool_mse]}, {worse[fix_mse]} and {worse[f3_mse]} cells, the IGR threshold in {worse[pool_igr]}, {worse[fix_igr]} and {worse[f3_igr]}.</p>
  {cols([('before → after', 'Pooled β with the IGR threshold → the same model with the MSE threshold, both chosen on the same validation runs at β = 0.05. ' + tol_note), igr_note, migr_note, rate_note, beta_note])}
  {pair_tables(pc, 'obj_pooled')}
  <h3>The same comparison on the three checkpoints: counts</h3>
  {cols([('Counts', 'Number of cells out of 42 in which the MSE threshold is better than, the same as or worse than the IGR threshold of the same checkpoint.')])}
  {counts_table(pc, ['obj_pooled', 'obj_fixed', 'obj_3f'])}
</section>

{mse_vs_igr(run_dir, out)}

<section>
  <span class="tag">3 · Training β</span>
  <h2>MSE threshold: fixed β against pooled β</h2>
  <p>Both models have four unscaled features and their own MSE threshold from validation runs at β = 0.05. Verdict: pooled β is ahead in F1 (better in {cb['f1']['helped']} of 42 cells, worse in {cb['f1']['hurt']}) and mixed in IGR (better in {cb['igr']['helped']}, worse in {cb['igr']['hurt']}).</p>
  <p>The gain is on OUE under MGA-A away from the training β of the fixed-β model: at β = 0.01 the F1 goes {f('mga-a', 'OUE', 0.01, fix_mse)} → {f('mga-a', 'OUE', 0.01, pool_mse)} and at β = 0.20 the IGR size goes {f('mga-a', 'OUE', 0.2, fix_mse, 'size')} → {f('mga-a', 'OUE', 0.2, pool_mse, 'size')}. The loss is on HST-User under MGA-A at high β ({f('mga-a', 'HST_User', 0.2, fix_mse, 'size')} → {f('mga-a', 'HST_User', 0.2, pool_mse, 'size')} at β = 0.20), where the pooled model's cutoff from β = 0.05 is too strict.</p>
  {cols([('before → after', 'Fixed β with the MSE threshold → pooled β with the MSE threshold. ' + tol_note), igr_note, migr_note, beta_note])}
  {pair_tables(pc, 'beta', fold=True)}
</section>

<section>
  <span class="tag bad">4 · Features</span>
  <h2>Fixed β, MSE threshold: four features against three (no excess_share)</h2>
  <p>Both models were trained on the same simulated runs with the same rows, seed and budget, without per-run scaling, and each has its own MSE threshold. Verdict: no clear winner on the same dataset. F1 is the same in {cf['f1']['same']} of 42 cells, better in {cf['f1']['helped']} and worse in {cf['f1']['hurt']}; the IGR size is better in {cf['igr']['helped']} and worse in {cf['igr']['hurt']}.</p>
  <p>The three-feature model is ahead at β = 0.01 under MGA-A (OUE: F1 {f('mga-a', 'OUE', 0.01, fix_mse)} → {f('mga-a', 'OUE', 0.01, f3_mse)}; HST-User: {f('mga-a', 'HST_User', 0.01, fix_mse)} → {f('mga-a', 'HST_User', 0.01, f3_mse)}) and behind on OUE under MGA-A at every larger β (β = 0.20: F1 {f('mga-a', 'OUE', 0.2, fix_mse)} → {f('mga-a', 'OUE', 0.2, f3_mse)}, IGR size {f('mga-a', 'OUE', 0.2, fix_mse, 'size')} → {f('mga-a', 'OUE', 0.2, f3_mse, 'size')}). Under APA and on the server-side protocols the two differ by at most {feat_max:.2f} in F1. The earlier study found that dropping excess_share cost F1 and gained nothing; that was with the per-run scaling. The case against the three-feature model here is the unseen dataset (cross-dataset section).</p>
  {cols([('before → after', 'Four features → three features, both fixed β, unscaled, with the MSE threshold. ' + tol_note), igr_note, migr_note, beta_note])}
  {pair_tables(pc, 'features', fold=True)}
</section>

<section>
  <span class="tag good">5 · Calibration</span>
  <h2>Pooled β, MSE threshold: calibrated at β = 0.05 against calibrated on every β</h2>
  <p>Same checkpoint. The first cutoff is chosen on the 9 validation settings at β = 0.05, like the fixed-β model's. The second is chosen on one validation run of each of the 14 settings (9 at β = 0.05, one each at 0.01, 0.06, 0.08, 0.10 and 0.20). Verdict: the all-β calibration helps. The IGR size is better in {cc['igr']['helped']} of 42 cells, worse in {cc['igr']['hurt']} and unchanged in {cc['igr']['same']}; F1 is better in {cc['f1']['helped']} and worse in {cc['f1']['hurt']}.</p>
  <p>The gains are under MGA-A at β above the calibration share: HST-User ({f('mga-a', 'HST_User', 0.2, pool_mse, 'size')} → {f('mga-a', 'HST_User', 0.2, pool_all, 'size')} at β = 0.20, F1 {f('mga-a', 'HST_User', 0.2, pool_mse)} → {f('mga-a', 'HST_User', 0.2, pool_all)}) and OUE ({f('mga-a', 'OUE', 0.2, pool_mse, 'size')} → {f('mga-a', 'OUE', 0.2, pool_all, 'size')}, with a lower F1: {f('mga-a', 'OUE', 0.2, pool_mse)} → {f('mga-a', 'OUE', 0.2, pool_all)}). A pooled model is exposed to six attacker shares in training; one cutoff tuned at a single share does not serve all of them, and the validation objective decides which runs matter. The MSE is not divided by β, so in the all-β calibration the runs at large β weigh more than under IGR.</p>
  {cols([('before → after', 'Pooled β with the MSE threshold calibrated at β = 0.05 → the same model with the MSE threshold calibrated on every β. ' + tol_note), igr_note, migr_note, beta_note])}
  {pair_tables(pc, 'calibration', fold=True)}
</section>

<section>
  <span class="tag">Unseen dataset</span>
  <h2>Cross-dataset models: trained on two datasets, tested on the third</h2>
  <p>Every version exists twice: as an in-distribution model (trained on runs of the test dataset) and as a cross-dataset model (trained on the other two datasets, with its thresholds chosen on validation runs of those two). Both are scored on the same held-out runs. The tables compare the two per test dataset.</p>
  <p>The four-feature versions transfer on OUE and HST-User: the largest relative change of F1 is {max(within(v, False)[2] for v in (fix_fix, pool_fix, fix_mse, pool_mse)):.0f}%. The three-feature versions do not transfer on OUE under MGA-A: with the MSE threshold the F1 goes {o('mga-a', 'OUE', 'zipf', f3_mse)} on zipf, {o('mga-a', 'OUE', 'emoji', f3_mse)} on emoji and {o('mga-a', 'OUE', 'fire', f3_mse)} on fire, and on fire the IGR size rises from {n2(overall_value(ov, 'mga-a', 'OUE', 'fire', f3_mse, 'in_dist', 'size'))} to {n2(overall_value(ov, 'mga-a', 'OUE', 'fire', f3_mse, 'cross', 'size'))}. At the fixed threshold it is the same ({o('mga-a', 'OUE', 'fire', f3_fix)} on fire), so the model fails, not the cutoff.</p>
  {cols([('Overall', 'Mean over the 14 held-out runs of one test dataset (9 at β = 0.05; one each at 0.01, 0.06, 0.08, 0.10 and 0.20). The IGR size is the root of the mean squared IGR over the same runs.'),
         ('in-distribution → cross-dataset', 'Green = the cross-dataset model is better, red = worse, grey = the same within the tolerance (F1 within 0.01; mean squared IGR within 10%).'),
         ('Diffstats, No removal, Perfect removal', 'Do not depend on a training dataset, so they have one value per test dataset.')])}
  {transfer_tables(ov)}
  <p class="note">The colours use an absolute tolerance of 0.01 in F1. On the server-side protocols with the MSE threshold the F1 is 0.01 to 0.05, so a change of 0.01 is a large share of the value and says little.</p>

  <h3>Bar figures: same dataset against unseen dataset</h3>
  <p>One figure per version and attack. Light bars: in-distribution model. Dark bars: cross-dataset model. Top: overall F1. Bottom: IGR size, cut at 4. Purple line: Diffstats. Brown dashed line: FIAD (threshold-study runs). Grey dotted line: no removal. A percentage marks a change of F1 of 0.03 or more. All 14 figures are in <code>cross_vs_in_dist/</code>.</p>
  <h3>Transfers: pooled β, MSE threshold, MGA-A</h3>
  {figure('cross_vs_in_dist/pooled_beta_mse_threshold_mga-a.png', 'Overall F1 and IGR size of the in-distribution and the cross-dataset pooled model with MSE threshold under MGA-A, per protocol and test dataset', 'On OUE and HST-User the cross-dataset model matches the in-distribution one on every dataset (HST-User on zipf: F1 ' + o('mga-a', 'HST_User', 'zipf', pool_mse) + '). Its F1 is within 0.05 of Diffstats in ' + str(pool_cross_level_diff) + ' of the six user-side cases and its IGR size is below that of Diffstats in ' + str(pool_cross_below_diff) + ' of them (OUE on fire: ' + n2(overall_value(ov, 'mga-a', 'OUE', 'fire', pool_mse, 'cross', 'size')) + ' against ' + n2(overall_value(ov, 'mga-a', 'OUE', 'fire', 'Diffstats', 'both', 'size')) + '). On the server-side protocols F1 is near 0 for both kinds of model and the IGR size stays at or slightly below the no-removal line.', 6)}
  <h3>OUE does not transfer without excess_share: fixed β, 3 features, MSE threshold, MGA-A</h3>
  {figure('cross_vs_in_dist/fixed_beta_3_features_mse_threshold_mga-a.png', 'Overall F1 and IGR size of the in-distribution and the cross-dataset three-feature model with MSE threshold under MGA-A, per protocol and test dataset', 'OUE drops on every unseen dataset: F1 ' + o('mga-a', 'OUE', 'zipf', f3_mse) + ' on zipf, ' + o('mga-a', 'OUE', 'emoji', f3_mse) + ' on emoji and ' + o('mga-a', 'OUE', 'fire', f3_mse) + ' on fire, where the IGR size rises to ' + n2(overall_value(ov, 'mga-a', 'OUE', 'fire', f3_mse, 'cross', 'size')) + ' against ' + n2(overall_value(ov, 'mga-a', 'OUE', 'fire', 'No removal', 'both', 'size')) + ' without removal. HST-User transfers (zipf: ' + o('mga-a', 'HST_User', 'zipf', f3_mse) + '). The four-feature model with the same threshold holds on OUE (' + o('mga-a', 'OUE', 'fire', fix_mse) + ' on fire).', 7)}

  <h3>All paired comparisons, on the same dataset and on an unseen dataset</h3>
  <p>The verdicts keep their direction for the cross-dataset models: the MSE threshold lowers the IGR size against the fixed threshold in {C['thr_pooled']['cross']['igr']['helped']} (pooled β) and {C['thr_fixed']['cross']['igr']['helped']} (fixed β) of 42 cells, and the all-β calibration lowers it in {C['calibration']['cross']['igr']['helped']} and raises it in {C['calibration']['cross']['igr']['hurt']}. Pooled against fixed β: on an unseen dataset the pooled model has the lower IGR size in {C['beta']['cross']['igr']['helped']} cells and the higher in {C['beta']['cross']['igr']['hurt']} (in distribution {cb['igr']['helped']} and {cb['igr']['hurt']}).</p>
  {cols([('Counts', 'Number of cells out of 42 (attack × protocol × test β) in which the change made F1 or the IGR size better, the same or worse. F1 counts as the same within 0.01, the IGR size within 10% of the mean squared IGR. The same counts on the target-item error are in <code>side_by_side/paired_comparisons.csv</code>.')])}
  {counts_table(pc)}
  <p class="note">Per-β values: <code>side_by_side/paired_comparisons.md</code> and <code>side_by_side/side_by_side_by_test_beta.md</code>.</p>
</section>

<section>
  <span class="tag warn">Limits</span>
  <h2>What limits these comparisons</h2>
  <ul>
    <li><strong>New simulations of the held-out runs.</strong> The earlier simulations kept only the summed report on the targets, not each target item. The validation and held-out runs were therefore simulated again (same settings and seeds: same true frequencies and targets, fresh LDP noise). Numbers differ slightly from the threshold and scaling page; within this page every row is on the same users.</li>
    <li><strong>The reference row is chosen with hindsight.</strong> It is the best of the earlier study's IGR-threshold versions per attack and protocol on these test runs, scaled models included, at the thresholds that study froze on its own simulations of the validation runs.</li>
    <li><strong>What dominates a mean.</strong> IGR is divided by β × r, so in an “overall” value over the 14 runs of a dataset the β = 0.01 run weighs most; the ✕ marks and verdicts use the mean squared IGR of a cell. The MSE, the quantity the MSE threshold minimizes, is not divided by β: there the runs with a large β or a small ε weigh most, which is why the two thresholds can disagree.</li>
    <li><strong>One training per model.</strong> Each checkpoint was trained once. In the earlier study a second training of the same model moved F1 by up to 0.27 at β = 0.01 and 0.13 at β = 0.20, against at most 0.04 in between. Comparisons of two cutoffs on the same checkpoint (sections 1, 2 and 5) are free of this; comparisons of two models (sections 3 and 4) are not.</li>
    <li><strong>Calibration population.</strong> The primary cutoffs are calibrated on 9 validation runs per training dataset at β = 0.05. The all-β variant uses 14 runs, 9 of them at β = 0.05, so the weighting of its objective (IGR: β = 0.01 dominates; MSE: the large-β runs dominate) decides which β it serves. A calibration with equal weight per β is implemented (<code>mse_beta_equal</code>, <code>igr_beta_equal</code>) but has not been run on the server yet.</li>
    <li><strong>β transfer is judged on the tested range only.</strong> One cutoff that holds at β 0.01 to 0.20 is not evidence for a β outside it, and the all-β calibrations saw every test β in calibration. The fixed-β checkpoints with a cutoff from β = 0.05 are the unseen-β case for the other five β values.</li>
    <li><strong>Pooled against fixed β is not a clean test of β alone.</strong> The two also differ in the number of training settings (14 against 9).</li>
    <li><strong>The models are not fully unscaled.</strong> One z-score fitted on the training rows remains, with fixed constants for every run.</li>
    <li><strong>Baselines.</strong> Diffstats ran on the held-out runs. FIAD did not: its values come from the threshold and scaling study's re-simulation of the same settings and seeds, with other LDP noise; FIAD flags nobody in most of those runs. A like-for-like FIAD comparison on this study's runs needs them simulated again with FIAD switched on.</li>
    <li><strong>Hyperparameter test models.</strong> The dropout 0.1 / batch 64 and token-size 128 models of the earlier study were scored here at their existing thresholds only; they have no MSE threshold and are not on this page.</li>
    <li><strong>Code version.</strong> Commit <code>{cfg['git']['commit'][:7]}</code>. The server's working tree had uncommitted changes to tracked files when the run started; I have not seen what they were.</li>
  </ul>
</section>

<section>
  <h2>How it was run</h2>
  <dl>
    <dt>Results</dt>
    <dd><code>results/{name}/</code> (on the server: <code>results/mse_threshold_study/</code>): <code>thresholds/</code>, <code>scores/</code>, <code>logs/</code>, <code>comparison/{{side_by_side,in_dist,cross}}/</code>.</dd>
    <dt>Server command</dt>
    <dd><code>SOURCE=results/threshold_and_scaling_study_20261121_050401 bash scripts/frequency_oracles/run_mse_threshold_study.sh all</code> on GPU 2. Simulation 75 min, thresholds 16 min, scoring 27 min.</dd>
    <dt>Local commands</dt>
    <dd><code>python scripts/plots/make_mse_threshold_figures.py results/{name}</code>, then <code>python scripts/plots/make_mse_threshold_page.py results/{name}</code>. Utility measure on this page: IGR size (the target-item error stays in the CSV tables); figure colours: matplotlib's default cycle.</dd>
    <dt>Models</dt>
    <dd>{n_models} checkpoints of the threshold and scaling study, each verified by SHA-256 before anything was created; none was modified. Three versions (fixed β four features, fixed β three features, pooled β four features, all unscaled) × 7 attack and protocol combinations × 3 datasets × 2 kinds.</dd>
    <dt>Simulated runs</dt>
    <dd>588: the 294 validation runs used for the cutoffs and the 294 held-out runs, each stored with every user's report on each target item.</dd>
    <dt>Thresholds</dt>
    <dd>{n_thr} files named <code>threshold_mse.json</code> and as many named <code>threshold_igr.json</code>. Each records its calibration β values, the runs per β, the weighting and that no test information was used.</dd>
  </dl>
</section>

<section>
  <h2>Next</h2>
  <ol>
    <li><strong>Run the equal-weight-per-β calibration.</strong> The all-β calibration helped although 9 of its 14 runs are at β = 0.05, and section 2b shows that its weighting decides which β it mends. The calibration with equal weight per β is implemented and the direct test of how much one cutoff can serve all attacker shares: <code>RESUME=results/mse_threshold_study bash scripts/frequency_oracles/run_mse_threshold_study.sh check select score table pack</code>.</li>
    <li><strong>A cutoff that depends on the run.</strong> One cutoff per model is too strict at high β on HST-User and removes almost nobody on the server-side protocols. A cutoff chosen from quantities of the run itself (for example the share of users flagged) has not been tried.</li>
    <li><strong>Repeat the training with more seeds</strong> before reading anything into the differences between two models at β = 0.01 and 0.20.</li>
  </ol>
</section>

</main>

{script}'''
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'highlights.html')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(head + page)
    print(path)
    return path


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    build(sys.argv[1])
