"""Summary page of the threshold and scaling study, built from an unpacked run directory after
make_threshold_scaling_figures.py.

    python scripts/plots/make_threshold_scaling_page.py results/threshold_and_scaling_study

Writes results/figures/frequency_oracle/<run name>/highlights.html (same sheet as the earlier
igr_beta_fixed_dynamic_threshold/highlights.html, whose style block it reuses). Tables use the in-distribution
models; "IGR size" is the root of the mean squared IGR over the runs of a cell. The cross-dataset section
compares the in-distribution and the cross-dataset model of every version per test dataset (all 14 held-out runs
of the dataset) and shows the bar figures of cross_vs_in_dist/.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_threshold_scaling_figures import fiad_runs, overall, overall_value  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STYLE_FROM = os.path.join(ROOT, 'results/figures/frequency_oracle/igr_beta_fixed_dynamic_threshold/highlights.html')
BETAS = [0.01, 0.05, 0.06, 0.08, 0.10, 0.20]
CELLS = [('mga-a', 'OUE'), ('mga-a', 'HST_User'), ('mga-a', 'OLH_Server'), ('mga-a', 'HST_Server'),
         ('apa', 'OUE'), ('apa', 'HST_User'), ('apa', 'OLH_Server')]
PLABEL = {'OUE': 'OUE', 'HST_User': 'HST-User', 'OLH_Server': 'OLH-Server', 'HST_Server': 'HST-Server'}
ALABEL = {'mga-a': 'MGA-A', 'apa': 'APA'}
NAMES = {
    'Fixed beta + fixed threshold': 'Fixed β, fixed threshold',
    'Pooled beta + fixed threshold': 'Pooled β, fixed threshold',
    'Fixed beta + utility threshold': 'Fixed β, dynamic threshold',
    'Pooled beta + utility threshold': 'Pooled β, dynamic threshold',
    'Fixed beta, 3 features scaled + utility threshold': 'Fixed β, 3 features, dynamic threshold',
    'Fixed beta, 3 features unscaled + utility threshold': 'Fixed β, 3 features unscaled, dynamic threshold',
    'Diffstats': 'Diffstats', 'No removal': 'No removal', 'FIAD': 'FIAD',
    'Fixed beta, 3 features scaled + fixed threshold': 'Fixed β, 3 features, fixed threshold',
    'Fixed beta, 3 features unscaled + fixed threshold': 'Fixed β, 3 features unscaled, fixed threshold',
    'Fixed beta, 4 features unscaled + fixed threshold': 'Fixed β, 4 features unscaled, fixed threshold',
    'Fixed beta, 4 features unscaled + utility threshold': 'Fixed β, 4 features unscaled, dynamic threshold',
    'Pooled beta, 4 features unscaled + fixed threshold': 'Pooled β, 4 features unscaled, fixed threshold',
    'Pooled beta, 4 features unscaled + utility threshold': 'Pooled β, 4 features unscaled, dynamic threshold',
    'Pooled beta + utility threshold, all-beta calibration': 'Pooled β, dynamic threshold calibrated on every β',
    'Pooled beta, 4 features unscaled + utility threshold, all-beta calibration':
        'Pooled β, 4 features unscaled, dynamic threshold calibrated on every β',
    'Fixed beta, 4 features retrained (control) + fixed threshold': 'Fixed β retrained (control), fixed threshold',
    'Fixed beta, 4 features retrained (control) + utility threshold': 'Fixed β retrained (control), dynamic threshold',
    'Pooled beta, 4 features retrained (control) + fixed threshold': 'Pooled β retrained (control), fixed threshold',
    'Pooled beta, 4 features retrained (control) + utility threshold': 'Pooled β retrained (control), dynamic threshold',
}
MAIN = list(NAMES)[:6]
_M = lambda model: [f'{model} + fixed threshold', f'{model} + utility threshold']
# the twelve versions of the study (six models, each at its fixed and its dynamic threshold) ...
TWELVE = (_M('Fixed beta') + _M('Pooled beta') + _M('Fixed beta, 3 features scaled') + _M('Fixed beta, 3 features unscaled')
          + _M('Fixed beta, 4 features unscaled') + _M('Pooled beta, 4 features unscaled'))
# ... and the rows shown next to them: the all-beta calibrations and the two retrained controls
SIDE = TWELVE + ['Pooled beta + utility threshold, all-beta calibration',
                 'Pooled beta, 4 features unscaled + utility threshold, all-beta calibration'] \
    + _M('Fixed beta, 4 features retrained (control)') + _M('Pooled beta, 4 features retrained (control)')
PAIR_KEYS = ['threshold', 'features', 'scaling', 'scaling4', 'scaling4_fixed', 'features_unscaled', 'pooled_scaling',
             'pooled_scaling_fixed', 'beta_unscaled', 'beta_unscaled_f1']
PAIR_TITLE = {
    'threshold': 'Pooled β: fixed → dynamic threshold', 'features': 'Fixed β: 4 → 3 features (no excess_share)',
    'scaling': 'Fixed β, 3 features: per-run scaling → none',
    'scaling4': 'Fixed β, 4 features, dynamic threshold: per-run scaling → none',
    'scaling4_fixed': 'Fixed β, 4 features, fixed threshold: per-run scaling → none',
    'features_unscaled': 'Fixed β, unscaled, dynamic threshold: 3 → 4 features (excess_share added)',
    'pooled_scaling': 'Pooled β, 4 features, dynamic threshold: per-run scaling → none',
    'pooled_scaling_fixed': 'Pooled β, 4 features, fixed threshold: per-run scaling → none',
    'beta_unscaled': '4 features unscaled, dynamic threshold: fixed β → pooled β',
    'beta_unscaled_f1': '4 features unscaled, best-validation-F1 threshold: fixed β → pooled β',
}
TIGHT = ('<style>\nth.b { text-transform: none; white-space: nowrap; }\nsection h3 { margin-top: 12px; }\n'
         'details { margin: 10px 0 4px; }\ndetails > summary { cursor: pointer; font-weight: 600; }\n'
         'table.kv td, table.kv th { text-align: left; white-space: normal; }\n'
         'table.kv td:first-child { white-space: nowrap; font-weight: 600; }\n</style>')


def n2(x):
    return '–' if x is None or not np.isfinite(x) else f'{x:.2f}'


def pct(x):
    return '–' if not np.isfinite(x) else (f'{100 * x:.1f}%' if x < 0.0995 else f'{100 * x:.0f}%')


def load(run_dir):
    side = os.path.join(run_dir, 'comparison', 'side_by_side')
    t = pd.read_csv(os.path.join(side, 'side_by_side_by_test_beta.csv'))
    t['size'] = np.sqrt(t.igr2)
    t['none'] = np.sqrt(t.no_removal_igr2)
    t['worse'] = t.igr2 > 1.1 * t.no_removal_igr2
    pc = pd.read_csv(os.path.join(side, 'paired_comparisons.csv'))
    pc['key'] = pc.comparison.map(dict(zip(pc.comparison.unique(), PAIR_KEYS)))
    rep = pd.read_csv(os.path.join(side, 'replication_check.csv'))
    cfg = json.load(open(os.path.join(run_dir, 'study_config.json')))
    return t, pc, rep, cfg


def cell(t, attack, protocol, beta, variant, kind='in_dist'):
    r = t[(t.attack == attack) & (t.protocol == protocol) & (t.kind == kind) & (t.variant == variant)
          & np.isclose(t.test_beta, beta)]
    return r.iloc[0] if len(r) else None


def head_betas(first):
    b = ''.join(f'<th class="b">β = {x:g}</th>' for x in BETAS)
    return f'<thead><tr><th>{first}</th>{b}</tr></thead>'


def table(first, rows):
    return f'<div class="scroll"><table>\n{head_betas(first)}\n<tbody>\n' + '\n'.join(rows) + '\n</tbody></table></div>'


def n3(x):
    return '–' if x is None or not np.isfinite(x) else f'{x:.3f}'


def pair_tables(pc, key, kind='in_dist', fold=False):
    """before -> after by test beta, one table per metric: F1, IGR size, precision, recall, false-positive
    rate, false-negative rate. fold: the four rate tables go into a closed block."""
    p = pc[(pc.key == key) & (pc.kind == kind)]
    v = {'helped': 'good', 'hurt': 'bad', 'same': 'same'}
    x = lambda r, w: ' ✕' if r[f'igr2_{w}'] > 1.1 * r.no_removal_igr2 else ''
    specs = [
        ('F1', lambda r: n3(r.f1_before), lambda r: n3(r.f1_after), lambda r: v[r.f1]),
        ('IGR size after removal (✕ = worse than without removal)',
         lambda r: n2(np.sqrt(r.igr2_before)) + x(r, 'before'), lambda r: n2(np.sqrt(r.igr2_after)) + x(r, 'after'),
         lambda r: v[r.utility]),
        ('Precision (share of flagged users who are fake)', lambda r: n3(r.precision_before),
         lambda r: n3(r.precision_after), lambda r: ''),
        ('Recall (share of fake users flagged)', lambda r: n3(r.recall_before), lambda r: n3(r.recall_after),
         lambda r: ''),
        ('False-positive rate (share of genuine users flagged)', lambda r: n3(r.fpr_before), lambda r: n3(r.fpr_after),
         lambda r: ''),
        ('False-negative rate (share of fake users not flagged)', lambda r: n3(1 - r.recall_before),
         lambda r: n3(1 - r.recall_after), lambda r: ''),
    ]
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
    if fold:
        return ('\n  '.join(out[:2]) + '\n  <details><summary>Precision, recall, false-positive rate and false-negative '
                'rate of this comparison (four tables)</summary>\n  ' + '\n  '.join(out[2:]) + '\n  </details>')
    return '\n  '.join(out)


SIDE_METRICS = [  # title, column, FIAD column of the earlier baseline runs, which value is the best of the six
    ('F1', 'f1', 'F1_Score', 'max'),
    ('IGR size after removal (✕ = worse than without removal)', 'size', None, 'min'),
    ('Precision (share of flagged users who are fake)', 'precision', 'Precision', None),
    ('Recall (share of fake users flagged)', 'recall', 'Recall', None),
    ('False-positive rate (share of genuine users flagged)', 'fpr', 'FPR', None),
    ('False-negative rate (share of fake users not flagged)', 'fnr', 'FNR', None),
]


def side_tables(t, fiad, kind='in_dist'):
    """Every version, Diffstats and FIAD by test beta: one table per metric. FIAD: the rows of this study when
    its baselines stage has been run, otherwise the F1 of the earlier baseline runs (MGA-A only)."""
    t = t.assign(fnr=1 - t.recall)
    own_fiad = 'FIAD' in set(t.variant)
    out = []
    for title, col, fiad_col, best in SIDE_METRICS:
        rows = []
        for a, P in CELLS:
            rows.append(f'<tr class="group"><td colspan="7">{ALABEL[a]} · {PLABEL[P]}</td></tr>')
            versions = SIDE + ['Diffstats'] + (['FIAD'] if own_fiad else []) + (['No removal'] if col == 'size' else [])
            got = {v: [cell(t, a, P, b, v, kind) for b in BETAS] for v in versions}
            for v in versions:
                tds = []
                for k in range(len(BETAS)):
                    r = got[v][k]
                    val, klass = r[col], ''
                    txt = n2(val) if col == 'size' else n3(val)
                    if col == 'size' and v != 'No removal' and r.worse:
                        klass, txt = 'bad', txt + ' ✕'
                    elif v in TWELVE and best:
                        ref = (max if best == 'max' else min)(got[m][k][col] for m in TWELVE)
                        if abs(val - ref) < 5e-4 and (best == 'min' or val > 0.005):
                            klass = 'ours'
                    elif v not in TWELVE:
                        klass = 'dim'
                    tds.append(f'<td class="{klass}">{txt}</td>')
                rows.append(f'<tr><td>{NAMES[v]}</td>{"".join(tds)}</tr>')
            d = fiad.get(a)
            if fiad_col and d is not None and not own_fiad:
                g = d[d.protocol == P].groupby(d.attacker_ratio.astype(float))[fiad_col].mean()
                tds = ''.join(f'<td class="dim">{n3(next((y for x, y in g.items() if np.isclose(x, b)), np.nan))}</td>'
                              for b in BETAS)
                rows.append(f'<tr><td>FIAD (earlier runs)</td>{tds}</tr>')
        out.append(f'<h3>{title}</h3>\n' + table('Version', rows))
    return '\n  '.join(out)


DATASETS = ['zipf', 'emoji', 'fire']


def transfer_tables(ov):
    """In-distribution -> cross-dataset model per test dataset, one table for F1 and one for the IGR size."""
    head = ('<thead><tr><th>Version</th>' + ''.join(f'<th class="b">Tested on {ds}</th>' for ds in DATASETS)
            + '</tr></thead>')
    out = []
    for title, col in (('Overall F1: in-distribution → cross-dataset model', 'f1'),
                       ('IGR size: in-distribution → cross-dataset model (✕ = cross-dataset model worse than '
                        'without removal)', 'size')):
        rows = []
        for a, P in CELLS:
            rows.append(f'<tr class="group"><td colspan="4">{ALABEL[a]} · {PLABEL[P]}</td></tr>')
            for v in TWELVE:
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
            for v in ['Diffstats'] + (['No removal'] if col == 'size' else []):
                fmt = n3 if col == 'f1' else n2
                tds = ''.join(f'<td class="dim">{fmt(overall_value(ov, a, P, ds, v, "both", col))}</td>' for ds in DATASETS)
                rows.append(f'<tr><td>{NAMES[v]}</td>{tds}</tr>')
        out.append(f'<h3>{title}</h3>\n<div class="scroll"><table>\n{head}\n<tbody>\n' + '\n'.join(rows)
                   + '\n</tbody></table></div>')
    return '\n  '.join(out)


def transfer_stats(ov):
    """Per version: the 21 cases (attack x protocol x test dataset) with both models."""
    p = ov[ov.kind != 'both'].pivot_table(index=['variant', 'attack', 'protocol', 'dataset_type'], columns='kind',
                                          values=['f1', 'size', 'igr2']).reset_index()
    p.columns = ['_'.join(c).strip('_') for c in p.columns]
    p['d'] = p.f1_cross - p.f1_in_dist
    p['rel'] = 100 * p.d / p.f1_in_dist                 # an absolute tolerance flatters a low F1
    p['server'] = p.protocol.isin(['OLH_Server', 'HST_Server'])
    return p


SWITCHES = {   # two versions that differ in one choice, at both thresholds
    'beta': ('Pooled β', 'Fixed β', [
        ('Fixed threshold', 'Pooled beta + fixed threshold', 'Fixed beta + fixed threshold'),
        ('Dynamic threshold', 'Pooled beta + utility threshold', 'Fixed beta + utility threshold')]),
    'scaling': ('With median/IQR', 'Without median/IQR', [
        ('Fixed threshold', 'Fixed beta, 3 features scaled + fixed threshold',
         'Fixed beta, 3 features unscaled + fixed threshold'),
        ('Dynamic threshold', 'Fixed beta, 3 features scaled + utility threshold',
         'Fixed beta, 3 features unscaled + utility threshold')]),
    'scaling4': ('4 features with median/IQR', '4 features without median/IQR', [
        ('Fixed threshold', 'Fixed beta, 4 features retrained (control) + fixed threshold',
         'Fixed beta, 4 features unscaled + fixed threshold'),
        ('Dynamic threshold', 'Fixed beta, 4 features retrained (control) + utility threshold',
         'Fixed beta, 4 features unscaled + utility threshold')]),
    'beta_unscaled': ('Pooled β, unscaled', 'Fixed β, unscaled', [
        ('Fixed threshold', 'Pooled beta, 4 features unscaled + fixed threshold',
         'Fixed beta, 4 features unscaled + fixed threshold'),
        ('Dynamic threshold', 'Pooled beta, 4 features unscaled + utility threshold',
         'Fixed beta, 4 features unscaled + utility threshold')]),
}


def switch_rows(ov, tp, key):
    """One row per threshold, attack and protocol: both sides of a switch, in-distribution and cross-dataset
    (means over the three test datasets) and the largest relative change of F1 among the three datasets."""
    out = []
    for group, left, right in SWITCHES[key][2]:
        for a, P in CELLS:
            row = {'group': group, 'attack': a, 'protocol': P}
            none = ov[(ov.attack == a) & (ov.protocol == P) & (ov.variant == 'No removal')].igr2.mean()
            for side, v in (('l', left), ('r', right)):
                x = tp[(tp.variant == v) & (tp.attack == a) & (tp.protocol == P)]
                w = x.loc[x.rel.abs().idxmax()]
                row.update({f'{side}_in': x.f1_in_dist.mean(), f'{side}_cross': x.f1_cross.mean(),
                            f'{side}_rel': float(w.rel), f'{side}_ds': w.dataset_type,
                            f'{side}_size_in': np.sqrt(x.igr2_in_dist.mean()),
                            f'{side}_size_cross': np.sqrt(x.igr2_cross.mean()),
                            f'{side}_x_in': x.igr2_in_dist.mean() > 1.1 * none,
                            f'{side}_x_cross': x.igr2_cross.mean() > 1.1 * none})
            out.append(row)
    return pd.DataFrame(out)


def switch_tables(ov, tp, key):
    """F1 table and IGR size table of one switch. Violet = the better side of the switch within a kind of model."""
    L, R, _ = SWITCHES[key]
    rows = switch_rows(ov, tp, key)
    signed = lambda x: '0' if abs(x) < 0.5 else f'{x:+.0f}'.replace('-', '−')
    th = lambda *c: '<thead><tr>' + ''.join(f'<th class="b">{x}</th>' for x in c) + '</tr></thead>'
    change = lambda r, s_: (f'<td class="{"bad" if r[s_ + "_rel"] < -10 else ("good" if r[s_ + "_rel"] > 10 else "same")}">'
                            f'{signed(r[s_ + "_rel"])}% ({r[s_ + "_ds"]})</td>')
    f1, size = [], []
    for group in rows.group.unique():
        f1.append(f'<tr class="group"><td colspan="7">{group}</td></tr>')
        size.append(f'<tr class="group"><td colspan="5">{group}</td></tr>')
        for _, r in rows[rows.group == group].iterrows():
            name = f'<td>{ALABEL[r.attack]} · {PLABEL[r.protocol]}</td>'
            best = {k: ('l' if r[f'l_{k}'] > r[f'r_{k}'] + 0.01 else ('r' if r[f'r_{k}'] > r[f'l_{k}'] + 0.01 else ''))
                    for k in ('in', 'cross')}
            c = lambda s_, k: f'<td class="{"ours" if best[k] == s_ else ""}">{n3(r[f"{s_}_{k}"])}</td>'
            f1.append(f'<tr>{name}{c("l", "in")}{c("l", "cross")}{change(r, "l")}{c("r", "in")}{c("r", "cross")}'
                      f'{change(r, "r")}</tr>')
            low = {k: ('l' if r[f'l_size_{k}'] ** 2 < 0.9 * r[f'r_size_{k}'] ** 2 else
                       ('r' if r[f'r_size_{k}'] ** 2 < 0.9 * r[f'l_size_{k}'] ** 2 else '')) for k in ('in', 'cross')}
            g = lambda s_, k: (f'<td class="{"ours" if low[k] == s_ else ""}">{n2(r[f"{s_}_size_{k}"])}'
                               f'{" ✕" if r[f"{s_}_x_{k}"] else ""}</td>')
            size.append(f'<tr>{name}{g("l", "in")}{g("l", "cross")}{g("r", "in")}{g("r", "cross")}</tr>')
    wrap = lambda head, body: f'<div class="scroll"><table>\n{head}\n<tbody>\n' + '\n'.join(body) + '\n</tbody></table></div>'
    return (f'<h3>F1: {L} against {R}, same dataset and unseen dataset</h3>\n'
            + wrap(th('Attack · protocol', f'{L}: in-distribution F1', f'{L}: cross-dataset F1',
                      f'{L}: largest change', f'{R}: in-distribution F1', f'{R}: cross-dataset F1',
                      f'{R}: largest change'), f1)
            + f'\n  <h3>IGR size: {L} against {R}, same dataset and unseen dataset (✕ = worse than without removal)</h3>\n'
            + wrap(th('Attack · protocol', f'{L}: in-distribution', f'{L}: cross-dataset', f'{R}: in-distribution',
                      f'{R}: cross-dataset'), size))


def f1_threshold_table(t, kind='in_dist'):
    """The scaled and unscaled three-feature models at their fixed (best validation F1) threshold."""
    rows = []
    for a, P in CELLS:
        tds = []
        for b in BETAS:
            x = cell(t, a, P, b, 'Fixed beta, 3 features scaled + fixed threshold', kind).f1
            y = cell(t, a, P, b, 'Fixed beta, 3 features unscaled + fixed threshold', kind).f1
            k = 'good' if y > x + 0.01 else ('bad' if y < x - 0.01 else 'same')
            tds.append(f'<td class="{k}">{n2(x)} → {n2(y)}</td>')
        rows.append(f'<tr><td>{ALABEL[a]} · {PLABEL[P]}</td>{"".join(tds)}</tr>')
    return table('Attack · protocol', rows)


def counts(pc, key, kind):
    p = pc[(pc.key == key) & (pc.kind == kind)]
    return {c: {k: int((p[c] == k).sum()) for k in ('helped', 'same', 'hurt')} for c in ('f1', 'utility')}


def counts_table(pc, keys=None):
    title = PAIR_TITLE
    rows = []
    for key in keys or PAIR_KEYS:
        rows.append(f'<tr class="group"><td colspan="7">{title[key]}</td></tr>')
        for kind, lab in (('in_dist', 'Same dataset (in-distribution)'), ('cross', 'Unseen dataset (cross-dataset)')):
            c = counts(pc, key, kind)
            rows.append(f'<tr><td>{lab}</td><td class="good">{c["f1"]["helped"]}</td><td class="same">{c["f1"]["same"]}</td>'
                        f'<td class="bad">{c["f1"]["hurt"]}</td><td class="good">{c["utility"]["helped"]}</td>'
                        f'<td class="same">{c["utility"]["same"]}</td><td class="bad">{c["utility"]["hurt"]}</td></tr>')
    head = ('<thead><tr><th>Model tested on</th><th>F1 better</th><th>F1 same</th><th>F1 worse</th>'
            '<th>IGR better</th><th>IGR same</th><th>IGR worse</th></tr></thead>')
    return f'<div class="scroll"><table>\n{head}\n<tbody>\n' + '\n'.join(rows) + '\n</tbody></table></div>'


def replication_table(rep):
    rows = []
    for thr, lab in (('fixed', 'Fixed threshold'), ('utility', 'Dynamic threshold')):
        r = rep[rep.threshold == thr]
        for stat, f in (('typical (median)', lambda s: s.abs().median()), ('largest', lambda s: s.abs().max())):
            tds = ''.join(f'<td>{n2(f(r[np.isclose(r.test_beta, b)].f1_diff))}</td>' for b in BETAS)
            rows.append(f'<tr><td>{lab}, {stat}</td>{tds}</tr>')
    return table('F1 difference, retrained vs existing model', rows)


def training_settings(run_dir, cfg):
    """Section with the training settings (study_config.json) and how long the new models trained."""
    import glob
    hp = cfg['train']
    best = [json.load(open(f))['best_epoch'] for f in
            glob.glob(os.path.join(run_dir, 'variants', '*', '*', '*', '*', 'threshold.json'))]
    ran = [len(pd.read_csv(f)) for f in
           glob.glob(os.path.join(run_dir, 'variants', '*', '*', '*', '*', 'training_history.csv'))]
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
        ('Seed', f"{hp['seed']}; one model per case"),
        ('Epochs actually used', f'Best epoch: {int(np.median(best))} at the median ({min(best)} to {max(best)}). '
                                 f'Training ran {int(np.median(ran))} epochs at the median ({min(ran)} to {max(ran)}). '
                                 f'From the {len(best)} models trained in this study.'),
    ]
    body = '\n'.join(f'<tr><td>{a}</td><td>{b}</td></tr>' for a, b in rows)
    return f'''<section>
  <h2>Training settings of every model</h2>
  <p>All models trained in this study use the same settings, whatever the features or the training β. The pooled-β and the existing fixed-β checkpoints were trained earlier with the same settings.</p>
  <div class="scroll"><table class="kv">
<thead><tr><th>Setting</th><th>Value</th></tr></thead>
<tbody>
{body}
</tbody></table></div>
</section>
'''


def figure(src, alt, caption, k):
    return (f'<figure>\n<div class="plate"><img src="{src}" alt="{alt}"></div>\n<div class="figbar">\n'
            f'<figcaption>{caption}</figcaption>\n<button class="zoom" type="button" id="zoom-{k}">Enlarge</button>\n'
            f'</div>\n</figure>')


def cols(items):
    return '<dl class="cols">' + ''.join(f'<dt>{a}</dt><dd>{b}</dd>' for a, b in items) + '</dl>'


def build(run_dir):
    run_dir = run_dir.rstrip('/')
    name = os.path.basename(run_dir)
    out = os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', name)
    t, pc, rep, cfg = load(run_dir)
    cur = open(STYLE_FROM, encoding='utf-8').read()
    a = cur.index('<title>')
    head = cur[:a]
    style = cur[cur.index('<meta name="claude:viewport-fit-sides"'):cur.index('<main class="sheet">')]
    script = cur[cur.rindex('<script>'):]

    C = {k: {kind: counts(pc, k, kind) for kind in ('in_dist', 'cross')} for k in PAIR_KEYS}
    worse = {v: int(t[(t.kind == 'in_dist') & (t.variant == v)].worse.sum()) for v in t.variant.unique()}
    meanf1 = {v: float(t[(t.kind == 'in_dist') & (t.variant == v)].f1.mean()) for v in t.variant.unique()}
    u4f, u4 = 'Fixed beta, 4 features unscaled + fixed threshold', 'Fixed beta, 4 features unscaled + utility threshold'
    pu4f, pu4 = 'Pooled beta, 4 features unscaled + fixed threshold', 'Pooled beta, 4 features unscaled + utility threshold'
    pu4v = 'Pooled beta, 4 features unscaled + validation-F1 threshold'
    pu4a = 'Pooled beta, 4 features unscaled + utility threshold, all-beta calibration'
    c4f = 'Fixed beta, 4 features retrained (control) + fixed threshold'
    pc4f, pc4 = ('Pooled beta, 4 features retrained (control) + fixed threshold',
                 'Pooled beta, 4 features retrained (control) + utility threshold')
    u3fix = 'Fixed beta, 3 features unscaled + fixed threshold'
    dyn4 = ['Fixed beta + utility threshold', 'Pooled beta + utility threshold', u4, pu4]
    sweeps = {(kind, par): pd.read_csv(os.path.join(run_dir, 'comparison', kind, f'sweep_{par}.csv'))
              for kind in ('in_dist', 'cross') for par in ('epsilon', 'test_beta', 'splits')}

    def fp(a_, P, b, v):
        """Share of genuine users flagged in one cell."""
        return pct(cell(t, a_, P, b, v).fpr)

    olh = pc[(pc.key == 'scaling4') & (pc.kind == 'in_dist') & (pc.protocol == 'OLH_Server')]
    olh_hurt = int((olh.utility == 'hurt').sum())

    def sw(par, x, a_, P, v, col='f1', kind='in_dist'):
        """Value of one point of a sweep figure."""
        d = sweeps[(kind, par)]
        r = d[(d.attack == a_) & (d.protocol == P) & (d.variant == v) & np.isclose(d[par], x)].iloc[0]
        return f'{r.igr:+.1f}'.replace('-', '−') if col == 'igr' else n2(r[col])

    def f(a_, P, b, v, col='f1'):
        return n2(cell(t, a_, P, b, v)[col])

    V = MAIN
    pooled_fix, pooled_dyn, fixed_dyn = V[1], V[3], V[2]
    s3, u3 = V[4], V[5]
    ctrl = 'Fixed beta, 4 features retrained (control) + utility threshold'
    allb = 'Pooled beta + utility threshold, all-beta calibration'
    ci, cc = C['threshold']['in_dist'], C['threshold']['cross']
    fi, si = C['features']['in_dist'], C['scaling']['in_dist']
    n_ck = sum(len(r['checkpoints']) for r in cfg['roots'].values())
    q = pc[(pc.key == 'features') & (pc.kind == 'in_dist') & (pc.attack == 'apa')]
    apa_same = int((q.f1 == 'same').sum())
    i = t[t.kind == 'in_dist'].set_index(['attack', 'protocol', 'test_beta'])
    c4, c3u = i[i.variant == ctrl], i[i.variant == u3]
    d = c3u.f1 - c4.f1
    u_vs_4 = {'f1_better': int((d > 0.01).sum()), 'f1_worse': int((d < -0.01).sum()),
              'igr_better': int((c3u.igr2 < 0.9 * c4.igr2).sum()), 'igr_worse': int((c3u.igr2 > 1.1 * c4.igr2).sum()),
              'mean4': c4.f1.mean(), 'mean3u': c3u.f1.mean(), 'mean3s': i[i.variant == s3].f1.mean()}
    print('unscaled 3 features vs 4-feature control (dynamic thresholds):', u_vs_4)
    u_worse = int(i[i.variant == u3].worse.sum())
    th = pc[(pc.key == 'threshold') & (pc.kind == 'in_dist')]
    srv = th[th.protocol.isin(['OLH_Server', 'HST_Server'])]
    usr = th[(th.attack == 'mga-a') & th.protocol.isin(['OUE', 'HST_User'])]
    rng = lambda x: f'{100 * x.min():.0f} to {100 * x.max():.0f}%'
    fiad = {a_: fiad_runs(a_, run_dir) for a_ in ('mga-a', 'apa')}
    fa = pd.concat([d for d in fiad.values() if d is not None], ignore_index=True)
    fiad_none, fiad_n = int((fa.flagged == 0).sum()), len(fa)
    hit = fa[fa.flagged > 0]
    fiad_hit = {P: (len(x), x.recall.mean(), x.fpr.mean(), x.igr.mean())
                for P, x in hit.groupby('protocol')} if len(hit) else {}
    fiad_where = ' and '.join(f'{PLABEL[P]} (FPR {v[2]:.2f}, signed IGR '
                              f'{format(v[3], "+.1f").replace("-", chr(0x2212))})' for P, v in fiad_hit.items())
    fiad_splits = ', '.join(str(x) for x in sorted(set(hit.splits))) if len(hit) else ''
    ov = overall(run_dir)
    tp = transfer_stats(ov)
    n_models = len(glob.glob(os.path.join(run_dir, 'variants', '*', '*', '*', '*', 'model.pt')))
    n_thr = len(glob.glob(os.path.join(run_dir, 'variants', '**', 'threshold_utility.json'), recursive=True))
    n_sweep = len(glob.glob(os.path.join(out, 'in_dist', '*', '*.png'))) + len(glob.glob(os.path.join(out, 'cross', '*', '*.png')))
    n_ver = len(glob.glob(os.path.join(out, 'in_dist', '*')))
    n_bar = len(glob.glob(os.path.join(out, 'cross_vs_in_dist', '*.png')))
    near = {v: int((tp[tp.variant == v].d.abs() <= 0.02).sum()) for v in MAIN}
    med = {v: (tp[tp.variant == v].size_in_dist.median(), tp[tp.variant == v].size_cross.median()) for v in MAIN}
    print('cross-dataset F1 within 0.02 of in-distribution (of 21):', near)

    def within(v, server, attack=None, protocol=None):
        """(cases within 10% relative, cases, largest relative change in %, lowest and highest in-distribution F1)."""
        x = tp[(tp.variant == v) & (tp.server == server)]
        x = x[x.attack == attack] if attack else x
        x = x[x.protocol == protocol] if protocol else x
        return int((x.rel.abs() <= 10).sum()), len(x), x.rel.abs().max(), x.f1_in_dist.min(), x.f1_in_dist.max()

    four = [V[0], pooled_fix, fixed_dyn, pooled_dyn]
    newv = [u4f, u4, pu4f, pu4]
    usrN = [within(v, False) for v in newv]
    srvN = [within(v, True) for v in newv]
    s4, sf4, fu, ps, psf, bu, buf = (C[k]['in_dist'] for k in ('scaling4', 'scaling4_fixed', 'features_unscaled',
                                                               'pooled_scaling', 'pooled_scaling_fixed', 'beta_unscaled',
                                                               'beta_unscaled_f1'))
    usr4 = [within(v, False) for v in four]
    srv4 = [within(v, True) for v in four]
    f4 = tp[tp.variant.isin(four)]
    lo_hi = lambda x: f'{x.f1_in_dist.min():.2f} to {x.f1_in_dist.max():.2f}'
    apa = lambda v, P: within(v, P == 'OLH_Server', 'apa', P)
    apa_max = lambda vs, P: float(np.ceil(max(apa(v, P)[2] for v in vs)))     # 'within x%': round up
    apa4 = tp[tp.variant.isin(MAIN) & (tp.attack == 'apa')]

    def o(a_, P, ds, v, col='f1'):
        """in-distribution -> cross-dataset value of one case."""
        fmt = n2
        return ' → '.join(fmt(overall_value(ov, a_, P, ds, v, k, col)) for k in ('in_dist', 'cross'))

    def o3(a_, P, v, kind='cross', col='f1'):
        return ', '.join(n2(overall_value(ov, a_, P, ds, v, kind, col)) for ds in DATASETS)

    s3f, u3f = 'Fixed beta, 3 features scaled + fixed threshold', 'Fixed beta, 3 features unscaled + fixed threshold'

    tol_note = ('Green = better, red = worse, grey = the same within the tolerance (F1 within 0.01; mean squared IGR '
                'within 10%).')
    igr_note = ('IGR size', 'How far the estimated frequencies of the target items are from the truth after the flagged '
                'users are removed: the root of the mean squared IGR over the runs of the cell. 0 means no attack effect '
                'is left. ✕ = larger than without any removal.')
    fpr_note = ('Recall, precision, false-positive rate, false-negative rate',
                'Recall: share of fake users flagged. Precision: share of flagged users who are fake. False-positive '
                'rate: share of genuine users flagged. False-negative rate: share of fake users not flagged '
                '(1 − recall). Each value is the mean of the per-run values of the cell; a run in which nobody is '
                'flagged counts with precision 0. Only the F1 and IGR tables are coloured.')
    beta_note = ('β columns', 'Share of fake users in the test runs. The models were trained at β 0.05 (fixed β) or on '
                 'all six shares (pooled β). The β 0.05 column averages 27 runs (the ε and r′ sweeps are at this share), '
                 'every other column 3 runs.')

    page = f'''<title>Threshold and Scaling Study</title>
{style}
{TIGHT}
<main class="sheet">

<header>
  <span class="eyebrow">LDP frequency oracles · fake-user detection</span>
  <h1>Dynamic threshold on the pooled model, and what excess_share and per-run scaling contribute</h1>
  <p class="meta">24 Nov 2026 · 1,239 simulated runs of 500,000 users, 294 of them held out for testing · {n_models} models trained · datasets zipf, emoji, fire · results in <code>results/{name}/</code></p>
  <p class="lede">Two experiments on the two main sweeps (MGA-A and APA, models trained around β = 0.05). The first puts the dynamic threshold on the pooled-β model, the combination the earlier page listed as not yet run. The second removes one feature (excess_share) and then the per-run median/IQR scaling from the fixed-β model. Every version is scored on the same held-out users, at each test β separately. A third experiment was added on 23 Nov: the four-feature model without the per-run scaling, trained at β = 0.05 and on all six β, each at its fixed and its dynamic threshold.</p>
  <div class="versions">
    <div><h3>Fixed β, fixed threshold</h3><p>Existing model. Trained on the 9 settings at β = 0.05, four features. A user is removed when the score is above the threshold with the best validation F1.</p></div>
    <div><h3>Pooled β, fixed threshold</h3><p>Existing model. Trained on all 14 settings (six values of β), four features. A user is removed when the probability is above 0.5. Of the two fixed rules of this model, this one has the higher F1.</p></div>
    <div><h3>Fixed β, dynamic threshold</h3><p>The fixed-β model with the threshold that left the lowest IGR² on validation runs (called utility threshold in the file names).</p></div>
    <div><h3>Pooled β, dynamic threshold</h3><p>New. The same pooled checkpoint, features and scaling; only the threshold changes. It is chosen exactly as for the fixed-β model, on the same 9 validation settings at β = 0.05.</p></div>
    <div><h3>Fixed β, 3 features, dynamic threshold</h3><p>New model without excess_share. Keeps block_projection, block_overlap and one_deviation, each still scaled by the median and IQR of its run.</p></div>
    <div><h3>Fixed β, 3 features unscaled, dynamic threshold</h3><p>New model on the same three features without the per-run median/IQR step. One fixed z-score from the training rows remains.</p></div>
    <div><h3>Fixed β, 4 features unscaled</h3><p>Added. All four features, none with the per-run median/IQR step (excess_share never had it). Shown at its fixed threshold (best validation F1) and at its dynamic threshold.</p></div>
    <div><h3>Pooled β, 4 features unscaled</h3><p>Added. The same unscaled features, trained on all 14 settings with the same rows from each. Fixed threshold: probability above 0.5. Dynamic threshold: chosen on the 9 validation settings at β = 0.05.</p></div>
  </div>
  <p class="note">The three-feature models are also shown at their fixed threshold, so every model appears at both thresholds: twelve versions. Two controls are listed with them: the four-feature fixed-β model and the four-feature pooled-β model retrained in this study with the per-run scaling, on the same simulated runs as the unscaled models. They are the like-for-like partners in the scaling comparisons.</p>
  <p class="note">The repository has no experiment called “dynamic β”. The earlier “dynamic threshold” experiment is the fixed-β model with the dynamic threshold, the third version above, and is part of every table here.</p>
  <div class="summary">
    <ol>
      <li><strong>Dynamic threshold on the pooled model: better estimates, lower F1.</strong> IGR improves in {ci['utility']['helped']} of 42 cells and F1 drops in {ci['f1']['hurt']} of 42. With the fixed threshold the pooled model was worse than no removal in {worse[pooled_fix]} cells; with the dynamic threshold in {worse[pooled_dyn]}. Both F1 and IGR improve on OUE under APA at 4 of 6 test β and on HST-User under APA at β = 0.05. The estimates get worse in {ci['utility']['hurt']} cells, 5 of them on HST-User under MGA-A, where the fixed threshold was already close to 0.</li>
      <li><strong>With the dynamic threshold, pooled and fixed-β training give nearly the same result.</strong> Their F1 is within 0.01 in 29 of 42 cells. The pooled model is clearly ahead at β = 0.01 under MGA-A on HST-User (F1 {f('mga-a', 'HST_User', 0.01, pooled_dyn)} against {f('mga-a', 'HST_User', 0.01, fixed_dyn)}).</li>
      <li><strong>Dropping excess_share helps neither F1 nor IGR.</strong> F1 is unchanged in {fi['f1']['same']} of 42 cells and worse in {fi['f1']['hurt']}. Nine of the ten losses are on OUE and HST-User under MGA-A, where the three-feature model stops flagging anyone at high β (OUE at β = 0.20: F1 {f('mga-a', 'OUE', 0.2, ctrl)} → {f('mga-a', 'OUE', 0.2, s3)}). Under APA and on the server-side protocols F1 does not change.</li>
      <li><strong>Removing the per-run scaling helps F1 and often hurts IGR.</strong> F1 improves in {si['f1']['helped']} of 42 cells and drops in {si['f1']['hurt']}; IGR improves in {si['utility']['helped']} and gets worse in {si['utility']['hurt']}. The unscaled model does not collapse at high β (OUE at β = 0.20: F1 {f('mga-a', 'OUE', 0.2, s3)} → {f('mga-a', 'OUE', 0.2, u3)}). The cause is the per-run scaling of one feature, one_deviation: the fake users' scaled value moves with β, and a model trained at one β does not recognize it elsewhere (section 3). Against the four-feature model the unscaled three-feature model is not a clear gain: F1 is better in {u_vs_4['f1_better']} cells and worse in {u_vs_4['f1_worse']}, IGR better in {u_vs_4['igr_better']} and worse in {u_vs_4['igr_worse']}.</li>
      <li><strong>β = 0.01 remains the weak point.</strong> Under APA and on the server-side protocols no version exceeds F1 0.05 there, and every version leaves more than half of the attack effect. Under MGA-A on OUE and HST-User the fixed-β model with its fixed threshold flags almost nobody (F1 {f('mga-a', 'OUE', 0.01, V[0])} and {f('mga-a', 'HST_User', 0.01, V[0])}); the pooled model reaches {f('mga-a', 'OUE', 0.01, pooled_fix)} and {f('mga-a', 'HST_User', 0.01, pooled_fix)}.</li>
      <li><strong>Read differences at β = 0.01 and 0.20 with care.</strong> A second training of the same four-feature model differs from the first by up to 0.27 in F1 at β = 0.01 and 0.13 at β = 0.20, against at most 0.04 in between. Each model was trained once.</li>
    </ol>
    <p><strong>On an unseen dataset.</strong> A cross-dataset model is trained on two of zipf, emoji and fire and tested on the third. Each version gives 21 cases (attack × protocol × test dataset): 12 on OUE and HST-User and 9 on the server-side protocols, compared on the overall F1 of the 14 held-out runs of that dataset. Changes are given relative to the in-distribution F1 where the F1 is low.</p>
    <ol start="7">
      <li><strong>With four features, detection transfers on OUE and HST-User, whatever the threshold or the training β.</strong> There the in-distribution F1 is {lo_hi(f4[~f4.server])}, and the cross-dataset F1 is within 10% of it in {usr4[0][0]}, {usr4[1][0]}, {usr4[2][0]} and {usr4[3][0]} of 12 cases for the four four-feature versions. The exceptions are the pooled model with its fixed threshold on OUE under APA (−15% on zipf, +17% on fire) and a gain (pooled β, dynamic threshold, HST-User under MGA-A on zipf: {o('mga-a', 'HST_User', 'zipf', pooled_dyn)}). The estimates transfer too: with the dynamic threshold the typical IGR size is {n2(med[fixed_dyn][0])} → {n2(med[fixed_dyn][1])} (fixed β) and {n2(med[pooled_dyn][0])} → {n2(med[pooled_dyn][1])} (pooled β).</li>
      <li><strong>On the server-side protocols F1 is low to begin with, so a small absolute change proves little.</strong> The in-distribution F1 is {lo_hi(f4[f4.server])}. No four-feature version changes by more than 0.03, but with the dynamic threshold that is up to {max(srv4[2][2], srv4[3][2]):.0f}% of the F1: only {srv4[2][0]} and {srv4[3][0]} of 9 cases are within 10%. With the fixed thresholds {srv4[0][0]} and {srv4[1][0]} of 9 are.</li>
      <li><strong>The cross-dataset four-feature models stay ahead of Diffstats on OUE and HST-User under MGA-A.</strong> With the fixed threshold they are ahead on all three datasets (pooled β on OUE: {o3('mga-a', 'OUE', pooled_fix)} against {o3('mga-a', 'OUE', 'Diffstats', 'both')} on zipf, emoji, fire). With the dynamic threshold the pooled model is ahead in 5 of the 6 cases.</li>
      <li><strong>Without excess_share the model does not transfer to fire under MGA-A.</strong> Three features, scaled: on HST-User tested on fire F1 goes {o('mga-a', 'HST_User', 'fire', s3)} and the IGR size {o('mga-a', 'HST_User', 'fire', s3, 'size')} (no removal: {n2(overall_value(ov, 'mga-a', 'HST_User', 'fire', 'No removal', 'both', 'size'))}); the cross-dataset model flags nobody in 11 of the 14 runs. Three features, unscaled: on OUE tested on fire F1 goes {o('mga-a', 'OUE', 'fire', u3)}; the model flags 5% of the genuine users and no fake user in 10 of the 14 runs. The four-feature model trained on the same runs holds on fire ({o('mga-a', 'OUE', 'fire', ctrl)} on OUE, {o('mga-a', 'HST_User', 'fire', ctrl)} on HST-User).</li>
      <li><strong>Removing the per-run scaling buys transfer across β and costs transfer across datasets on OUE.</strong> Under MGA-A the unscaled model loses F1 on OUE on every unseen dataset ({o('mga-a', 'OUE', 'zipf', u3)} on zipf, {o('mga-a', 'OUE', 'emoji', u3)} on emoji, {o('mga-a', 'OUE', 'fire', u3)} on fire). On HST-User it transfers and even gains ({o('mga-a', 'HST_User', 'zipf', u3)} on zipf, {o('mga-a', 'HST_User', 'emoji', u3)} on emoji). It is the version that transfers worst: {int((tp[tp.variant == u3].rel.abs() <= 10).sum())} of 21 cases within 10%.</li>
      <li><strong>Under APA the cross-dataset model matches the in-distribution model on OUE and HST-User, at a low F1.</strong> On OUE the in-distribution F1 is {lo_hi(apa4[apa4.protocol == 'OUE'])} and the cross-dataset F1 is within {apa_max([v for v in MAIN if v != pooled_fix], 'OUE'):.0f}% of it, except for the pooled model with its fixed threshold (up to {apa(pooled_fix, 'OUE')[2]:.0f}%). On HST-User the F1 is {lo_hi(apa4[apa4.protocol == 'HST_User'])} and every version is within {apa_max(MAIN, 'HST_User'):.0f}%. On OLH-Server the F1 is {lo_hi(apa4[apa4.protocol == 'OLH_Server'])}: the two fixed-threshold versions are within {apa_max([V[0], pooled_fix], 'OLH_Server'):.0f}%, the dynamic-threshold versions change by up to {apa_max([fixed_dyn, pooled_dyn, s3], 'OLH_Server'):.0f}%, and the unscaled three-feature version drops by {apa(u3, 'OLH_Server')[2]:.0f}% on zipf ({o('apa', 'OLH_Server', 'zipf', u3)}). Matching here means equally weak, not good: no version reaches an overall F1 of 0.5 under APA.</li>
    </ol>
    <p><strong>Added on 23 Nov: four features without the per-run scaling.</strong> Each comparison is between two models trained in this study on the same simulated runs, with the same rows, seed and budget.</p>
    <ol start="12">
      <li><strong>With excess_share kept, removing the scaling is no clear gain for the fixed-β model.</strong> Dynamic threshold: F1 better in {s4['f1']['helped']} of 42 cells and worse in {s4['f1']['hurt']}; IGR better in {s4['utility']['helped']} and worse in {s4['utility']['hurt']}. Fixed threshold: F1 unchanged in {sf4['f1']['same']} cells; IGR better in {sf4['utility']['helped']} and worse in {sf4['utility']['hurt']}. It helps where the scaled model broke down at β = 0.20 (HST-User under APA, fixed threshold: F1 {f('apa', 'HST_User', 0.2, c4f)} → {f('apa', 'HST_User', 0.2, u4f)}; OUE under MGA-A: {f('mga-a', 'OUE', 0.2, c4f)} → {f('mga-a', 'OUE', 0.2, u4f)}) and hurts on OUE under APA at β = 0.20 ({f('apa', 'OUE', 0.2, c4f)} → {f('apa', 'OUE', 0.2, u4f)}) and, with the dynamic threshold, on OLH-Server (IGR worse in {olh_hurt} of {len(olh)} cells).</li>
      <li><strong>The unscaled four-feature model still flags nobody at β = 0.01.</strong> At the fixed threshold its F1 on OUE and HST-User under MGA-A is {f('mga-a', 'OUE', 0.01, u4f)} and {f('mga-a', 'HST_User', 0.01, u4f)}; the unscaled three-feature model reaches {f('mga-a', 'OUE', 0.01, u3fix)} and {f('mga-a', 'HST_User', 0.01, u3fix)}. So the transfer to β = 0.01 that the unscaled three-feature model showed came from leaving out excess_share, not from removing the scaling alone. A likely reason, not tested: excess_share grows with the number of fake users, and a model trained at β = 0.05 reads the small value at β = 0.01 as genuine.</li>
      <li><strong>Adding excess_share to the unscaled model helps where the attack is visible and costs β = 0.01.</strong> Dynamic threshold, three → four unscaled features: on OUE and HST-User under MGA-A F1 is better in 5 of 6 cells each (OUE at β = 0.05: {f('mga-a', 'OUE', 0.05, u3)} → {f('mga-a', 'OUE', 0.05, u4)}) and worse at β = 0.01 ({f('mga-a', 'OUE', 0.01, u3)} → {f('mga-a', 'OUE', 0.01, u4)}). Over all 42 cells F1 is better in {fu['f1']['helped']} and worse in {fu['f1']['hurt']}; IGR is better in {fu['utility']['helped']} and worse in {fu['utility']['hurt']}.</li>
      <li><strong>The pooled-β model does not need the scaling removed.</strong> At the fixed threshold F1 is unchanged in {psf['f1']['same']} of 42 cells. At the dynamic threshold F1 is worse in {ps['f1']['hurt']} cells and better in {ps['f1']['helped']}, and IGR is worse in {ps['utility']['hurt']} and better in {ps['utility']['helped']}. A model that saw six β in training already copes with the shift of the scaled values.</li>
      <li><strong>Without the scaling, pooled β is the better way to train.</strong> Fixed β → pooled β on four unscaled features, both at their best-validation-F1 threshold: F1 is better in {buf['f1']['helped']} cells, worse in {buf['f1']['hurt']} and unchanged in {buf['f1']['same']}, and the pooled model detects at β = 0.01 (OUE under MGA-A: {f('mga-a', 'OUE', 0.01, u4f)} → {f('mga-a', 'OUE', 0.01, pu4v)}; HST-User: {f('mga-a', 'HST_User', 0.01, u4f)} → {f('mga-a', 'HST_User', 0.01, pu4v)}). At the dynamic threshold F1 is better in {bu['f1']['helped']} and worse in {bu['f1']['hurt']}; IGR is better in {bu['utility']['helped']} and worse in {bu['utility']['hurt']}.</li>
      <li><strong>With a dynamic threshold the four four-feature versions end close together.</strong> Mean F1 over the 42 cells: {meanf1[dyn4[0]]:.2f} (fixed β), {meanf1[dyn4[1]]:.2f} (pooled β), {meanf1[u4]:.2f} (fixed β unscaled) and {meanf1[pu4]:.2f} (pooled β unscaled). They are worse than no removal in {worse[dyn4[0]]}, {worse[dyn4[1]]}, {worse[u4]} and {worse[pu4]} cells. No version is best everywhere; the choice of threshold moves the result more than the scaling or the training β.</li>
      <li><strong>On an unseen dataset the unscaled four-feature versions transfer on OUE and HST-User.</strong> The cross-dataset F1 is within 10% of the in-distribution F1 in {usrN[0][0]}, {usrN[1][0]}, {usrN[2][0]} and {usrN[3][0]} of 12 cases (fixed β at its fixed and dynamic threshold, pooled β at its fixed and dynamic threshold); the largest change is {max(x[2] for x in usrN):.0f}%. The unscaled three-feature model lost OUE on every unseen dataset; with excess_share the unscaled model holds (fire, dynamic threshold: {o('mga-a', 'OUE', 'fire', u4)}). On the server-side protocols {srvN[0][0]}, {srvN[1][0]}, {srvN[2][0]} and {srvN[3][0]} of 9 cases are within 10%, on an F1 that is low to begin with.</li>
    </ol>
  </div>
</header>

<section>
  <h2>Terms used in the tables</h2>
  <dl>
    <dt>IGR</dt>
    <dd>Item gain ratio. It measures how far the estimated frequencies of the attacker's target items are from the truth. 0 means the attack has no effect left. Positive: the targets are still overestimated. Negative: so many genuine supporters were removed that the targets are underestimated.</dd>
    <dt>IGR size</dt>
    <dd>The root of the mean squared IGR over the runs of a cell. This is the quantity the dynamic threshold minimizes on validation runs. It weighs large misses more than the plain average of |IGR| used on the earlier page, so the two pages are not directly comparable. The signed IGR and the mean squared IGR are in the table files and the figures.</dd>
    <dt>Fixed and dynamic threshold</dt>
    <dd>Fixed: best validation F1 (fixed-β models) or probability 0.5 (pooled model). Dynamic: the threshold with the lowest mean squared IGR on validation runs, chosen once per model after training. No test run, test label, test β or test target set is used for either.</dd>
    <dt>F1, precision, recall</dt>
    <dd>Detection quality on the fake users. Precision is the share of flagged users who are fake, recall the share of fake users who are flagged, F1 combines the two.</dd>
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

{training_settings(run_dir, cfg)}
<section>
  <span class="tag">Side by side</span>
  <h2>All versions at each test β</h2>
  <p>In-distribution models: trained and tested on the same dataset, on different runs. One table per measure. The first twelve rows of a block are the six models at their fixed and their dynamic threshold; in the F1 and IGR tables violet marks the best of these twelve in a column. The grey rows below them are the two dynamic thresholds calibrated on every β and the two retrained controls. Diffstats and FIAD are listed in every table; both ran on this study's own held-out runs.</p>
  <p>Three patterns stand out. The two fixed-threshold versions have the highest F1 almost everywhere, and they are worse than no removal in {worse[V[0]]} and {worse[pooled_fix]} of the 42 cells, mostly on the server-side protocols and under APA. The two dynamic-threshold versions of the four-feature model are close to each other in nearly every column. The scaled three-feature model drops to an F1 of 0 at β = 0.20 on OUE and HST-User under MGA-A. Among the added versions, the unscaled four-feature fixed-β model flags nobody at β = 0.01 on OUE and HST-User under MGA-A, and the pooled unscaled model with its fixed threshold is worse than no removal in {worse[pu4f]} cells, like the scaled pooled model ({worse[pooled_fix]}).</p>
  {cols([igr_note, beta_note,
         ('Calibrated on every β', 'The dynamic threshold of a pooled model chosen on one validation run of each of the 14 settings instead of the 9 settings at β = 0.05.'),
         ('Retrained (control)', 'The four-feature model with the per-run scaling, trained again in this study on the same simulated runs as the new models: once at β = 0.05 and once on all six β.'),
         ('Diffstats', 'The published baseline detector, run on the same held-out users.'),
         ('FIAD', 'The second published baseline, run on the held-out runs of this study by its baselines stage: both attacks, every protocol, with IGR. The report matrix of a run is not stored, so each run was simulated again from its design and seed for it (same users fake, same targets; the genuine reports come out identical, see the limitations).')])}
  {side_tables(t, fiad)}
  <p class="note">Signed IGR and mean squared IGR for these and the remaining versions (the second pooled fixed rule p &gt; 1 − β, the pooled models trained here at their best-validation-F1 threshold, the all-β calibration of the pooled control): <code>side_by_side/side_by_side_by_test_beta.md</code> and <code>.csv</code>, for both the in-distribution and the cross-dataset models.</p>
</section>

<section>
  <span class="tag">Baselines</span>
  <h2>Against Diffstats and FIAD</h2>
  <p>Each figure shows one version next to the two published detectors and nothing else. Top row: F1. Bottom row: signed IGR, with the attack without removal as a grey band. Left to right: ε, test β and r′, the other two at their default (ε = 1, β = 0.05, r′ = 4). Only the cases worth a look are shown here. All {n_sweep} figures ({n_ver} versions × 7 attack and protocol combinations × 2 model kinds) are in <code>in_dist/&lt;version&gt;/</code> and <code>cross/&lt;version&gt;/</code>.</p>
  <p>Both baselines ran on the held-out runs of this study, so both have an F1 and an IGR line under either attack. FIAD flagged nobody in {fiad_none} of {fiad_n} runs, so its two lines sit on Diffstats' 0 and on the no-removal band almost everywhere. It flags only at r′ = {fiad_splits}, on {fiad_where}: there it catches every fake user and a large share of the genuine ones as well, which pushes the estimates far below the truth.</p>
  <p>Overall: Diffstats detects the attack on OUE and HST-User under MGA-A (F1 0.75 to 0.93 at β ≥ 0.05) and brings the IGR near 0 there, except at β = 0.01, where it removes too many supporters (signed IGR about −0.8). On the server-side protocols and under APA its F1 stays below 0.03 and the IGR is unchanged.</p>
  <p class="note">The β = 0.05 point of a figure is the single default setting (3 runs). The β = 0.05 column of the tables averages all 27 runs at that share, so the two can differ.</p>
  <h3>Ahead of both baselines: pooled β, fixed threshold, OUE under MGA-A</h3>
  {figure('in_dist/pooled_beta_fixed_threshold/mga-a_OUE.png', 'Pooled model with fixed threshold against Diffstats and FIAD on OUE under MGA-A', 'F1 is above Diffstats at every point of the three sweeps (0.89 against 0.79 at the default setting, 0.40 against 0.31 at β = 0.01). At β = 0.01 Diffstats pushes the targets below their true frequency (IGR −0.8); the model does not. At ε = 0.1 the model removes too many supporters (IGR −1.1). FIAD detects nothing except at r′ = 8, where it flags a quarter of the genuine users and drives the IGR to −5.8.', 1)}
  <h3>Collapse at β = 0.20: fixed β, 3 features, dynamic threshold, OUE under MGA-A</h3>
  {figure('in_dist/fixed_beta_3_features_dynamic_threshold/mga-a_OUE.png', 'Three-feature fixed-beta model against Diffstats and FIAD on OUE under MGA-A', 'F1 is below Diffstats along all three sweeps and falls from 0.74 at β = 0.10 to 0 at β = 0.20, where the IGR returns to the no-removal band. The same version on HST-User collapses from β = 0.10 on. Cause: the per-run scaling shifts the fake users’ one_deviation value as β grows, and this model was trained at β = 0.05 only (section 3).', 2)}
  <h3>No collapse without the per-run scaling: fixed β, 3 features unscaled, dynamic threshold, OUE under MGA-A</h3>
  {figure('in_dist/fixed_beta_3_features_unscaled_dynamic_threshold/mga-a_OUE.png', 'Unscaled three-feature fixed-beta model against Diffstats and FIAD on OUE under MGA-A', 'F1 holds at 0.75 at β = 0.20. It is still below Diffstats along ε and β and ahead only at r′ = 8 (0.78 against 0.73). The IGR is as close to 0 as with Diffstats, and at β = 0.01 the model leaves part of the attack (+0.4) where Diffstats overshoots (−0.8).', 3)}
  <h3>Nothing flagged at β = 0.01: fixed β, fixed threshold, HST-User under MGA-A</h3>
  {figure('in_dist/fixed_beta_fixed_threshold/mga-a_HST_User.png', 'Fixed-beta model with fixed threshold against Diffstats and FIAD on HST-User under MGA-A', 'Ahead of Diffstats at every ε (0.85 against 0.78) and more so as r′ grows (0.90 against 0.63 at r′ = 8). At β = 0.01 the model flags nobody: F1 0 and the IGR on the no-removal band, while Diffstats reaches 0.23 and overshoots (IGR −0.8). At ε = 0.1 the model removes too many supporters (IGR −1.6 against −0.3 for Diffstats).', 4)}
  <h3>Detection at the price of the estimates: pooled β, fixed threshold, OUE under APA</h3>
  {figure('in_dist/pooled_beta_fixed_threshold/apa_OUE.png', 'Pooled model with fixed threshold against Diffstats and FIAD on OUE under APA', 'Neither baseline detects APA (F1 at most 0.04 for Diffstats, 0 for FIAD except at r′ = 8) and both stay on the no-removal band. The pooled model detects (F1 0.23 to 0.32 along ε, 0.73 at β = 0.20), but its IGR is below 0 at every point and mostly off the scale (−55 at ε = 0.1, −4.4 at ε = 1): worse than the attack.', 5)}
  <h3>The same model with the dynamic threshold, OUE under APA</h3>
  {figure('in_dist/pooled_beta_dynamic_threshold/apa_OUE.png', 'Pooled model with dynamic threshold against Diffstats on OUE under APA', 'F1 is higher than with the fixed threshold at the default setting (0.48 against 0.32) and reaches 0.79 at r′ ≥ 6. The IGR stays within about 1 of 0 from ε = 0.4 on and across β. At ε ≤ 0.2 it is unstable (−1.6 and +2.2). Diffstats stays on the no-removal band.', 6)}
  <h3>Server-side protocols: fixed β, dynamic threshold, OLH-Server under MGA-A</h3>
  {figure('in_dist/fixed_beta_dynamic_threshold/mga-a_OLH_Server.png', 'Fixed-beta model with dynamic threshold against Diffstats and FIAD on OLH-Server under MGA-A', 'Diffstats and FIAD both stay at F1 0 on this protocol and leave the attack unchanged. The model’s F1 is low too (at most 0.17), but removing the few users it flags moves the IGR from about 0.5 toward 0 at most points. With its fixed threshold the same model reaches F1 up to 0.38 and drives the IGR far below 0 (see the tables).', 7)}
  <h3>Added: nothing flagged at β = 0.01 even without the scaling: fixed β, 4 features unscaled, fixed threshold, OUE under MGA-A</h3>
  {figure('in_dist/fixed_beta_4_features_unscaled_fixed_threshold/mga-a_OUE.png', 'Unscaled four-feature fixed-beta model with fixed threshold against Diffstats and FIAD on OUE under MGA-A', f"Ahead of Diffstats along ε and r′ ({sw('epsilon', 1, 'mga-a', 'OUE', u4f)} against {sw('epsilon', 1, 'mga-a', 'OUE', 'Diffstats')} at the default setting, {sw('splits', 8, 'mga-a', 'OUE', u4f)} against {sw('splits', 8, 'mga-a', 'OUE', 'Diffstats')} at r′ = 8) and at every β from 0.05 on ({sw('test_beta', 0.2, 'mga-a', 'OUE', u4f)} against {sw('test_beta', 0.2, 'mga-a', 'OUE', 'Diffstats')} at β = 0.20). At β = 0.01 it flags nobody: F1 {sw('test_beta', 0.01, 'mga-a', 'OUE', u4f)} and the IGR on the no-removal band, where Diffstats reaches {sw('test_beta', 0.01, 'mga-a', 'OUE', 'Diffstats')}.", 14)}
  <h3>Added: detects at β = 0.01 and is ahead of Diffstats at high β: pooled β, 4 features unscaled, dynamic threshold, OUE under MGA-A</h3>
  {figure('in_dist/pooled_beta_4_features_unscaled_dynamic_threshold/mga-a_OUE.png', 'Unscaled four-feature pooled model with dynamic threshold against Diffstats and FIAD on OUE under MGA-A', f"F1 is above Diffstats at β = 0.01 ({sw('test_beta', 0.01, 'mga-a', 'OUE', pu4)} against {sw('test_beta', 0.01, 'mga-a', 'OUE', 'Diffstats')}) and from β = 0.06 on ({sw('test_beta', 0.1, 'mga-a', 'OUE', pu4)} against {sw('test_beta', 0.1, 'mga-a', 'OUE', 'Diffstats')} at β = 0.10, {sw('test_beta', 0.2, 'mga-a', 'OUE', pu4)} against {sw('test_beta', 0.2, 'mga-a', 'OUE', 'Diffstats')} at β = 0.20), and level with it along ε ({sw('epsilon', 1, 'mga-a', 'OUE', pu4)} against {sw('epsilon', 1, 'mga-a', 'OUE', 'Diffstats')} at the default setting). Along r′ it does not rise as the fixed-threshold models do ({sw('splits', 6, 'mga-a', 'OUE', pu4)} against {sw('splits', 6, 'mga-a', 'OUE', 'Diffstats')} at r′ = 6). The IGR stays within 0.15 of 0 at every point of the three sweeps; at β = 0.01 Diffstats overshoots to {sw('test_beta', 0.01, 'mga-a', 'OUE', 'Diffstats', 'igr')}.", 15)}
</section>

<section>
  <span class="tag good">1 · Threshold</span>
  <h2>Pooled β: fixed threshold against dynamic threshold</h2>
  <p>Same checkpoint, same features, same scaling in both columns. Verdict: the dynamic threshold helps the estimates and costs F1. IGR is better in {ci['utility']['helped']} of 42 cells, worse in {ci['utility']['hurt']}; F1 is worse in {ci['f1']['hurt']}, better in {ci['f1']['helped']}.</p>
  <p>The fixed threshold of 0.5 removed 14 to 57% of the genuine users under APA and on the server-side protocols. The dynamic threshold removes 0.1 to 5%. Because far fewer genuine users are flagged, F1 also rises on OUE under APA up to β = 0.08 ({f('apa', 'OUE', 0.05, pooled_fix)} → {f('apa', 'OUE', 0.05, pooled_dyn)} at β = 0.05). At β = 0.20 under APA the stricter threshold misses most fake users and F1 falls ({f('apa', 'OUE', 0.2, pooled_fix)} → {f('apa', 'OUE', 0.2, pooled_dyn)} on OUE, {f('apa', 'HST_User', 0.2, pooled_fix)} → {f('apa', 'HST_User', 0.2, pooled_dyn)} on HST-User).</p>
  <p>How the errors move differs by protocol group. On OUE and HST-User under MGA-A both thresholds catch practically every fake user (recall {usr.recall_before.min():.3f} or higher before, {usr.recall_after.min():.3f} after); the dynamic threshold flags more genuine users ({rng(usr.fpr_before)} → {rng(usr.fpr_after)}), which is the whole F1 loss. On the server-side protocols it flags only {rng(srv.recall_after)} of the fake users, down from {rng(srv.recall_before)}. The better estimates there come from no longer removing half of the genuine users, not from finding the fake ones.</p>
  <p>The main place where the estimates get worse is HST-User under MGA-A at β ≥ 0.06 (IGR size {f('mga-a', 'HST_User', 0.1, pooled_fix, 'size')} → {f('mga-a', 'HST_User', 0.1, pooled_dyn, 'size')} at β = 0.10). The threshold was calibrated at β = 0.05 only. Calibrating it on one validation run of each of the 14 settings instead removes this loss (IGR size {f('mga-a', 'HST_User', 0.1, allb, 'size')} at β = 0.10, F1 {f('mga-a', 'HST_User', 0.1, allb)}) and changes no other protocol by more than 0.01 in F1.</p>
  {cols([('before → after', 'Pooled β with the fixed threshold (probability above 0.5) → the same model with the dynamic threshold. ' + tol_note), igr_note, fpr_note, beta_note])}
  {pair_tables(pc, 'threshold')}
</section>

<section>
  <span class="tag bad">2 · Features</span>
  <h2>Fixed β: four features against three (no excess_share)</h2>
  <p>Both models were trained in this run on the same simulated training runs, with the same rows, seed and budget, and both use their own dynamic threshold. Verdict: dropping excess_share helps neither. F1 is the same in {fi['f1']['same']} of 42 cells, worse in {fi['f1']['hurt']}, better in {fi['f1']['helped']}. IGR is better in {fi['utility']['helped']}, worse in {fi['utility']['hurt']}.</p>
  <p>All F1 losses but one are on OUE and HST-User under MGA-A. excess_share measures how many more users report a given number of set bits than chance predicts. Under MGA-A on these two protocols every fake user lands on the same number, so the feature singles them out. Without it the model loses F1 at β = 0.05 on OUE ({f('mga-a', 'OUE', 0.05, ctrl)} → {f('mga-a', 'OUE', 0.05, s3)}) and flags nobody at β = 0.20 ({f('mga-a', 'OUE', 0.2, ctrl)} → {f('mga-a', 'OUE', 0.2, s3)} on OUE, {f('mga-a', 'HST_User', 0.2, ctrl)} → {f('mga-a', 'HST_User', 0.2, s3)} on HST-User), so the attack is left as it was. Under APA the fake users match the genuine count distribution and the feature is close to 0: {apa_same} of 18 APA cells are unchanged in F1.</p>
  {cols([('before → after', 'Four features (retrained in this run) → three features, both with the per-run scaling and the dynamic threshold. ' + tol_note), igr_note, fpr_note, beta_note])}
  {pair_tables(pc, 'features')}
</section>

<section>
  <span class="tag warn">3 · Scaling</span>
  <h2>Fixed β, three features: per-run median/IQR scaling against none</h2>
  <p>Same three features, same training runs, rows, seed and budget; each model has its own dynamic threshold from the same validation runs. Verdict: removing the scaling helps F1 and more often hurts the estimates. F1 is better in {si['f1']['helped']} of 42 cells and worse in {si['f1']['hurt']}; IGR is better in {si['utility']['helped']} and worse in {si['utility']['hurt']}.</p>
  <p>The gain is in transfer to other β. The scaled model collapses at high β under MGA-A (HST-User from β = 0.10, OUE at β = 0.20); the unscaled one does not (HST-User at β = 0.10: F1 {f('mga-a', 'HST_User', 0.1, s3)} → {f('mga-a', 'HST_User', 0.1, u3)}; at β = 0.20: {f('mga-a', 'HST_User', 0.2, s3)} → {f('mga-a', 'HST_User', 0.2, u3)}). On HST-User under APA at β = 0.20 it is {f('apa', 'HST_User', 0.2, s3)} → {f('apa', 'HST_User', 0.2, u3)}. The loss is on OLH-Server: the IGR gets worse in 11 of 12 cells, and in {u_worse} of them it ends above the no-removal value.</p>
  <h3>Why the scaled model collapses at high β</h3>
  <p>Under MGA-A on OUE every fake user sets the same number of bits, so before scaling all fake users have one identical one_deviation value (0.044), at every β. The per-run step subtracts the run's median and divides by its IQR, and both are computed over all users of the run, the fake ones included. More fake users pull the median down (0.61 at β = 0.05, 0.59 at 0.10, 0.47 at 0.20), so the fake users' scaled value moves: −0.67, −0.61, −0.46. A model trained at β = 0.05 has seen the fake users only at −0.67 and reads the shifted value as genuine.</p>
  <p>Checked on three newly simulated runs (zipf, OUE, ε = 1, r′ = 4) with the in-distribution three-feature model. At β = 0.20 it flags no fake user at either threshold. Re-scaling one_deviation alone with the median and IQR of the β = 0.05 run brings recall back to 0.93 at the fixed threshold and 1.00 at the dynamic one. Doing the same for block_projection or block_overlap changes nothing. This explains the three other models too: the pooled model saw the value at six β, the four-feature model still has excess_share, and the unscaled model keeps the value at 0.044. HST-User was not checked this way.</p>
  <p>The last table of this section shows the same two models at their fixed threshold, which separates the model from the threshold search. There the unscaled model keeps its F1 across the whole β range on OUE and HST-User under MGA-A, including β = 0.01 ({f('mga-a', 'OUE', 0.01, 'Fixed beta, 3 features unscaled + fixed threshold')} and {f('mga-a', 'HST_User', 0.01, 'Fixed beta, 3 features unscaled + fixed threshold')}, close to the pooled model's {f('mga-a', 'OUE', 0.01, pooled_fix)} and {f('mga-a', 'HST_User', 0.01, pooled_fix)}), although it was trained at β = 0.05 only.</p>
  {cols([('before → after', 'Three features with the per-run median/IQR scaling → the same three features without it, both with the dynamic threshold. ' + tol_note), igr_note, fpr_note, beta_note])}
  {pair_tables(pc, 'scaling')}
  <h3>The same two models at their fixed threshold: F1, scaled → unscaled</h3>
  {f1_threshold_table(t)}
</section>

<section>
  <span class="tag warn">4 · Scaling, four features</span>
  <h2>Fixed β, four features: per-run median/IQR scaling against none</h2>
  <p>The retrained four-feature control against the same four features without the per-run step, both trained on the same simulated runs; shown at the dynamic threshold first and at the fixed threshold below. Verdict: no clear gain. With the dynamic threshold F1 is better in {s4['f1']['helped']} of 42 cells and worse in {s4['f1']['hurt']}; IGR is better in {s4['utility']['helped']} and worse in {s4['utility']['hurt']}. With the fixed threshold F1 is unchanged in {sf4['f1']['same']} cells, better in {sf4['f1']['helped']} and worse in {sf4['f1']['hurt']}.</p>
  <p>Removing the scaling repairs the places where the scaled model failed away from its training β: HST-User under APA at β = 0.20 (dynamic threshold: F1 {f('apa', 'HST_User', 0.2, ctrl)} → {f('apa', 'HST_User', 0.2, u4)}) and HST-User under MGA-A at high β ({f('mga-a', 'HST_User', 0.2, ctrl)} → {f('mga-a', 'HST_User', 0.2, u4)}, IGR size {f('mga-a', 'HST_User', 0.2, ctrl, 'size')} → {f('mga-a', 'HST_User', 0.2, u4, 'size')}). It costs on OUE: under MGA-A at β = 0.20 the dynamic threshold of the unscaled model leaves more of the attack (F1 {f('mga-a', 'OUE', 0.2, ctrl)} → {f('mga-a', 'OUE', 0.2, u4)}, IGR size {f('mga-a', 'OUE', 0.2, ctrl, 'size')} → {f('mga-a', 'OUE', 0.2, u4, 'size')}), and under APA F1 falls at β = 0.20 ({f('apa', 'OUE', 0.2, ctrl)} → {f('apa', 'OUE', 0.2, u4)}). On OLH-Server the IGR is worse in {olh_hurt} of {len(olh)} cells, for opposite reasons. Under MGA-A the unscaled model's dynamic threshold flags fewer users (genuine users flagged at β = 0.05: {fp('mga-a', 'OLH_Server', 0.05, ctrl)} → {fp('mga-a', 'OLH_Server', 0.05, u4)}) and leaves more of the attack (IGR size {f('mga-a', 'OLH_Server', 0.05, ctrl, 'size')} → {f('mga-a', 'OLH_Server', 0.05, u4, 'size')}). Under APA it flags more ({fp('apa', 'OLH_Server', 0.05, ctrl)} → {fp('apa', 'OLH_Server', 0.05, u4)}) and the IGR size grows ({f('apa', 'OLH_Server', 0.05, ctrl, 'size')} → {f('apa', 'OLH_Server', 0.05, u4, 'size')}).</p>
  <p>Neither model detects at β = 0.01 on OUE and HST-User under MGA-A at its fixed threshold ({f('mga-a', 'OUE', 0.01, c4f)} and {f('mga-a', 'OUE', 0.01, u4f)} on OUE). The unscaled three-feature model did ({f('mga-a', 'OUE', 0.01, u3fix)}), so that gain belongs to the missing excess_share (section 5).</p>
  {cols([('before → after', 'Four features with the per-run median/IQR scaling (retrained control) → the same four features without it, both fixed β with the dynamic threshold. ' + tol_note), igr_note, beta_note])}
  {pair_tables(pc, 'scaling4', fold=True)}
  <h3>The same two models at their fixed threshold</h3>
  {pair_tables(pc, 'scaling4_fixed', fold=True)}
</section>

<section>
  <span class="tag">5 · Features, unscaled</span>
  <h2>Fixed β, unscaled: three features against four (excess_share added)</h2>
  <p>Both models have no per-run scaling and their own dynamic threshold. Verdict: excess_share helps where the attack is visible in the counts and costs the smallest β. F1 is better in {fu['f1']['helped']} of 42 cells and worse in {fu['f1']['hurt']}; IGR is better in {fu['utility']['helped']} and worse in {fu['utility']['hurt']}.</p>
  <p>On OUE and HST-User under MGA-A the four-feature model is ahead from β = 0.05 on (OUE at β = 0.05: F1 {f('mga-a', 'OUE', 0.05, u3)} → {f('mga-a', 'OUE', 0.05, u4)}; HST-User at β = 0.20: {f('mga-a', 'HST_User', 0.2, u3)} → {f('mga-a', 'HST_User', 0.2, u4)}, IGR size {f('mga-a', 'HST_User', 0.2, u3, 'size')} → {f('mga-a', 'HST_User', 0.2, u4, 'size')}). At β = 0.01 it is behind (OUE: {f('mga-a', 'OUE', 0.01, u3)} → {f('mga-a', 'OUE', 0.01, u4)}; HST-User: {f('mga-a', 'HST_User', 0.01, u3)} → {f('mga-a', 'HST_User', 0.01, u4)}). Under APA and on the server-side protocols the four-feature model loses up to 0.11 in F1 (OLH-Server under MGA-A at β = 0.20: {f('mga-a', 'OLH_Server', 0.2, u3)} → {f('mga-a', 'OLH_Server', 0.2, u4)}), on values that are low to begin with. The larger argument for excess_share is the unseen dataset: the three-feature model lost OUE on every unseen dataset, the four-feature model does not (cross-dataset section).</p>
  {cols([('before → after', 'Three unscaled features → four unscaled features (excess_share added), both fixed β with the dynamic threshold. ' + tol_note), igr_note, beta_note])}
  {pair_tables(pc, 'features_unscaled', fold=True)}
</section>

<section>
  <span class="tag">6 · Scaling, pooled β</span>
  <h2>Pooled β, four features: per-run median/IQR scaling against none</h2>
  <p>Both pooled models were trained in this study on the training runs of all 14 settings, with the same rows from each setting. Verdict: the pooled model gains nothing from removing the scaling. At the fixed threshold (probability above 0.5) F1 is unchanged in {psf['f1']['same']} of 42 cells. At the dynamic threshold F1 is worse in {ps['f1']['hurt']} cells and better in {ps['f1']['helped']}; IGR is worse in {ps['utility']['hurt']} and better in {ps['utility']['helped']}.</p>
  <p>With the dynamic threshold the unscaled pooled model is behind on HST-User under MGA-A ({f('mga-a', 'HST_User', 0.2, pc4)} → {f('mga-a', 'HST_User', 0.2, pu4)} at β = 0.20) and on OLH-Server, and ahead on OUE under MGA-A at β 0.06 to 0.10 ({f('mga-a', 'OUE', 0.1, pc4)} → {f('mga-a', 'OUE', 0.1, pu4)} at β = 0.10) and on HST-User under APA at β = 0.20 ({f('apa', 'HST_User', 0.2, pc4)} → {f('apa', 'HST_User', 0.2, pu4)}). The loss on HST-User disappears when the threshold is calibrated on every β: the unscaled pooled model then reaches {f('mga-a', 'HST_User', 0.2, pu4a)} at β = 0.20 with an IGR size of {f('mga-a', 'HST_User', 0.2, pu4a, 'size')}.</p>
  {cols([('before → after', 'Pooled β with the per-run median/IQR scaling (retrained control) → pooled β without it, both with the dynamic threshold calibrated at β = 0.05. ' + tol_note), igr_note, beta_note])}
  {pair_tables(pc, 'pooled_scaling', fold=True)}
  <h3>The same two models at their fixed threshold (probability above 0.5)</h3>
  {pair_tables(pc, 'pooled_scaling_fixed', fold=True)}
</section>

<section>
  <span class="tag good">7 · Training β, unscaled</span>
  <h2>Four features unscaled: fixed β against pooled β</h2>
  <p>The same unscaled features, trained on the 9 settings at β = 0.05 or on all 14 settings. Shown at the dynamic threshold first; below, both at the threshold with the best validation F1, which is the like-for-like fixed rule for the two. Verdict: pooled β is the better training for the unscaled features. At the best-validation-F1 threshold F1 is better in {buf['f1']['helped']} of 42 cells, worse in {buf['f1']['hurt']} and unchanged in {buf['f1']['same']}. At the dynamic threshold F1 is better in {bu['f1']['helped']} and worse in {bu['f1']['hurt']}; IGR is better in {bu['utility']['helped']} and worse in {bu['utility']['hurt']}.</p>
  <p>The pooled model detects at β = 0.01, where the fixed-β model flags nobody (best-validation-F1 threshold, OUE under MGA-A: {f('mga-a', 'OUE', 0.01, u4f)} → {f('mga-a', 'OUE', 0.01, pu4v)}; HST-User: {f('mga-a', 'HST_User', 0.01, u4f)} → {f('mga-a', 'HST_User', 0.01, pu4v)}). With the dynamic threshold it is ahead on OUE under MGA-A at every β except 0.05 ({f('mga-a', 'OUE', 0.2, u4)} → {f('mga-a', 'OUE', 0.2, pu4)} at β = 0.20, IGR size {f('mga-a', 'OUE', 0.2, u4, 'size')} → {f('mga-a', 'OUE', 0.2, pu4, 'size')}) and behind on HST-User under MGA-A from β = 0.05 on ({f('mga-a', 'HST_User', 0.2, u4)} → {f('mga-a', 'HST_User', 0.2, pu4)} at β = 0.20). Calibrating the pooled model's threshold on every β removes that loss ({f('mga-a', 'HST_User', 0.2, pu4a)} at β = 0.20).</p>
  {cols([('before → after', 'Fixed β → pooled β, both four unscaled features with the dynamic threshold. ' + tol_note), igr_note, beta_note])}
  {pair_tables(pc, 'beta_unscaled', fold=True)}
  <h3>The same two models at their best-validation-F1 threshold</h3>
  {pair_tables(pc, 'beta_unscaled_f1', fold=True)}
</section>

<section>
  <span class="tag">Unseen dataset</span>
  <h2>Cross-dataset models: trained on two datasets, tested on the third</h2>
  <p>Every version exists twice: as an in-distribution model (trained on runs of the test dataset) and as a cross-dataset model (trained on the other two datasets, with its thresholds chosen on validation runs of those two). Both are scored on the same held-out runs. The tables and bar figures below compare the two per test dataset; the last part repeats the three paired comparisons for the cross-dataset models.</p>
  <p>Three cases stand out. The four-feature versions transfer: F1 and IGR size stay close on every dataset, and the cross-dataset models remain ahead of Diffstats on OUE and HST-User under MGA-A. The two three-feature versions fail on fire under MGA-A (scaled: HST-User; unscaled: OUE). And the unscaled version loses F1 on OUE on all three unseen datasets while it gains on HST-User.</p>
  {cols([('Overall', 'Mean over the 14 held-out runs of one test dataset (9 at β = 0.05; one each at 0.01, 0.06, 0.08, 0.10 and 0.20). IGR size is the root of the mean squared IGR over the same runs; the runs at ε ≤ 0.2 weigh most in it.'),
         ('in-distribution → cross-dataset', 'Green = the cross-dataset model is better, red = worse, grey = the same within the tolerance (F1 within 0.01; mean squared IGR within 10%).'),
         ('Diffstats, No removal', 'Do not depend on a training dataset, so they have one value per test dataset.')])}
  {transfer_tables(ov)}
  <p class="note">The colours use an absolute tolerance of 0.01 in F1. Where the F1 is low to begin with (server-side protocols, 0.03 to 0.16; HST-User under APA, about 0.2 to 0.3) a change of 0.01 to 0.03 is 10 to 30% of the value, so read those rows in relative terms.</p>
  <p class="note">Under APA and on the server-side protocols, the IGR size at the fixed thresholds is dominated by the runs at ε ≤ 0.2 and is far above the no-removal value for both kinds of model; differences between the two kinds say little there.</p>

  <h3>Two switches, on the same dataset and on an unseen dataset</h3>
  <p>The next four tables put the two sides of a switch next to each other: pooled β against fixed β (four features), and the three-feature model with against without the per-run median/IQR scaling. Each side is shown as in-distribution model and as cross-dataset model, at the fixed and at the dynamic threshold.</p>
  {cols([('In-distribution F1, cross-dataset F1', 'Overall F1, mean over the three test datasets (14 held-out runs each).'),
         ('Largest change', 'Of the three test datasets, the one where the cross-dataset F1 differs most from the in-distribution F1, as (cross − in-distribution) / in-distribution. Red: a drop of more than 10%. Green: a gain of more than 10%.'),
         ('Violet', 'The better side of the switch for that kind of model: F1 higher by more than 0.01, or mean squared IGR lower by more than 10%.'),
         ('IGR size', 'Root of the mean squared IGR over the 42 held-out runs of the three datasets. ✕ = larger than without removal.')])}
  {switch_tables(ov, tp, 'beta')}
  <p>Pooled against fixed β changes little, on the same dataset and on an unseen one. At the fixed threshold the two sides are within 0.03 of each other on OUE and HST-User under MGA-A and on the server-side protocols; under APA the fixed-β model is ahead on OUE (0.45 against 0.34) and HST-User (0.28 against 0.23) in both kinds of model, and its IGR size is far smaller. At the dynamic threshold the in-distribution models are within 0.01 except on HST-User under MGA-A (0.74 against 0.76). On an unseen dataset the pooled model is ahead on OUE under MGA-A (0.78 against 0.75) and leaves less of the attack on OUE and HST-User (IGR size 0.12 against 0.32, 0.04 against 0.15). Neither side transfers worse than the other: the largest drops are on the server-side protocols with the dynamic threshold (22 to 34%), where the F1 is below 0.1 for both.</p>
  {switch_tables(ov, tp, 'scaling')}
  <p>Under MGA-A, removing the scaling raises the in-distribution F1 on OUE and HST-User at both thresholds (fixed threshold: 0.66 → 0.84 and 0.69 → 0.83). On an unseen dataset the gain stays on HST-User only: the scaled model fails there on fire at both thresholds (−81%), the unscaled one holds (0.83 at the fixed threshold, 0.78 at the dynamic one). On OUE both sides fail on fire at the fixed threshold (−92% and −91%) and end at the same cross-dataset F1 (0.42 against 0.41); at the dynamic threshold the scaled model keeps more of its F1 (largest drop 20%) than the unscaled one (82%). Under APA the two sides are close on OUE and HST-User in both kinds of model; on OLH-Server with the dynamic threshold the unscaled model is the less stable one (−72% on zipf).</p>

  <h3>The added versions: two more switches</h3>
  <p>The same layout for the four-feature model with against without the per-run scaling (fixed β), and for pooled β against fixed β on the unscaled features.</p>
  {switch_tables(ov, tp, 'scaling4')}
  {switch_tables(ov, tp, 'beta_unscaled')}

  <h3>Bar figures: same dataset against unseen dataset</h3>
  <p>One figure per version and attack. Light bars: in-distribution model. Dark bars: cross-dataset model. Top: overall F1. Bottom: IGR size, cut at 4. Green line: Diffstats. Orange dashed line: FIAD. Grey dotted line: no removal. A percentage marks a change of F1 of 0.03 or more. All {n_bar} figures are in <code>cross_vs_in_dist/</code>.</p>
  <h3>Transfers: pooled β, dynamic threshold, MGA-A</h3>
  {figure('cross_vs_in_dist/pooled_beta_dynamic_threshold_mga-a.png', 'Overall F1 and IGR size of the in-distribution and the cross-dataset pooled model with dynamic threshold under MGA-A, per protocol and test dataset', 'On OUE and HST-User the cross-dataset model is as good as the in-distribution one on every dataset, or better (HST-User on zipf ' + o('mga-a', 'HST_User', 'zipf', pooled_dyn) + ', OUE on fire ' + o('mga-a', 'OUE', 'fire', pooled_dyn) + '). It is above Diffstats in 5 of the 6 cases, and its IGR size is below that of Diffstats in 5 and equal in the sixth (OUE on emoji, 0.13 against 0.12). On the server-side protocols F1 is low for both kinds of model and the IGR size stays well below the no-removal line.', 8)}
  <h3>Breaks on fire: fixed β, 3 features, dynamic threshold, MGA-A</h3>
  {figure('cross_vs_in_dist/fixed_beta_3_features_dynamic_threshold_mga-a.png', 'Overall F1 and IGR size of the in-distribution and the cross-dataset three-feature model under MGA-A, per protocol and test dataset', 'HST-User tested on fire: F1 ' + o('mga-a', 'HST_User', 'fire', s3) + ' and the IGR size rises to the no-removal line (' + o('mga-a', 'HST_User', 'fire', s3, 'size') + '). The dynamic threshold of this cross-dataset model sits at +3.9 (in-distribution: −16.6) and flags nobody in 11 of 14 runs. On OUE the model loses 14% and 20% on zipf and emoji. At its fixed threshold the same model fails on fire on both protocols (OUE ' + o('mga-a', 'OUE', 'fire', s3f) + ', HST-User ' + o('mga-a', 'HST_User', 'fire', s3f) + '), so the threshold is not the only cause. On OUE and HST-User both kinds of model are below Diffstats.', 9)}
  <h3>OUE does not transfer without the per-run scaling: fixed β, 3 features unscaled, dynamic threshold, MGA-A</h3>
  {figure('cross_vs_in_dist/fixed_beta_3_features_unscaled_dynamic_threshold_mga-a.png', 'Overall F1 and IGR size of the in-distribution and the cross-dataset unscaled three-feature model under MGA-A, per protocol and test dataset', 'OUE drops on every unseen dataset: −24% on zipf, −30% on emoji, −82% on fire, where the IGR size rises from 0.41 to 1.90. On fire the cross-dataset model flags about 5% of the genuine users and no fake user in 10 of 14 runs. The loss is in the model, not in the threshold: at the fixed threshold OUE goes ' + o('mga-a', 'OUE', 'zipf', u3f) + ' on zipf, ' + o('mga-a', 'OUE', 'emoji', u3f) + ' on emoji and ' + o('mga-a', 'OUE', 'fire', u3f) + ' on fire. HST-User transfers and gains on zipf and emoji. OLH-Server moves in both directions.', 10)}
  <h3>APA: F1 transfers; with the fixed threshold both kinds are worse than no removal</h3>
  {figure('cross_vs_in_dist/pooled_beta_fixed_threshold_apa.png', 'Overall F1 and IGR size of the in-distribution and the cross-dataset pooled model with fixed threshold under APA, per protocol and test dataset', 'The largest F1 changes under APA: OUE −15% on zipf, −9% on emoji, +17% on fire; HST-User and OLH-Server do not move. Diffstats detects nothing. The IGR size is 14 to 25 for both kinds of model (cut at the axis limit, values on the bars), against 1 to 3 without removal: this is the fixed threshold, not the transfer. With the dynamic threshold the same models stay below the no-removal line on every dataset (table above).', 11)}

  <h3>Cross-dataset model against Diffstats and FIAD</h3>
  <p>The same figures as in the baseline section, for the cross-dataset models: one version, Diffstats and FIAD along ε, test β and r′, averaged over the three test datasets. All {n_sweep // 2} are in <code>cross/&lt;version&gt;/</code>.</p>
  <h3>Still ahead of both baselines on an unseen dataset: pooled β, fixed threshold, OUE under MGA-A</h3>
  {figure('cross/pooled_beta_fixed_threshold/mga-a_OUE.png', 'Cross-dataset pooled model with fixed threshold against Diffstats and FIAD on OUE under MGA-A', 'The cross-dataset model is above Diffstats at every point of the three sweeps (0.89 against 0.79 at the default setting, 0.38 against 0.31 at β = 0.01, 0.92 against 0.73 at r′ = 8). Its IGR is slightly below 0 (down to −0.4) and reaches −1.25 at ε = 0.1; at β = 0.01 it is +0.2 where Diffstats overshoots to −0.8.', 12)}
  <h3>Below Diffstats on an unseen dataset: fixed β, 3 features unscaled, dynamic threshold, OUE under MGA-A</h3>
  {figure('cross/fixed_beta_3_features_unscaled_dynamic_threshold/mga-a_OUE.png', 'Cross-dataset unscaled three-feature model against Diffstats and FIAD on OUE under MGA-A', 'F1 is 0.30 to 0.54 along ε against 0.78 for Diffstats, and about 0.3 at every r′. The IGR stays above 0 at every β (+0.3 to +0.4): part of the attack is left, while Diffstats is at 0 from β = 0.05 on. The in-distribution model of this version reached 0.75 at β = 0.20; the cross-dataset one reaches 0.54.', 13)}

  <h3>All paired comparisons on the same dataset and on an unseen dataset</h3>
  <p>The verdicts keep their direction for the threshold and for excess_share. For the scaling they weaken: on an unseen dataset the unscaled model gains F1 in {C['scaling']['cross']['f1']['helped']} cells and loses it in {C['scaling']['cross']['f1']['hurt']}, against {si['f1']['helped']} and {si['f1']['hurt']} on the same dataset. The bar figure above shows where the losses come from: OUE under MGA-A. A likely reason, not tested here: unscaled features keep the frequency level of the training datasets.</p>
  {cols([('Counts', 'Number of cells out of 42 (attack × protocol × test β) in which the change made F1 or IGR better, the same or worse. F1 counts as the same within 0.01, IGR within 10% of the mean squared IGR.')])}
  {counts_table(pc)}
  <p class="note">Per-β values: <code>side_by_side/paired_comparisons.md</code> and <code>side_by_side/side_by_side_by_test_beta.md</code>.</p>
</section>

<section>
  <span class="tag warn">Limits</span>
  <h2>What limits these comparisons</h2>
  <ul>
    <li><strong>Cross-dataset cases rest on few models.</strong> Each case is one cross-dataset model against one in-distribution model, each trained once, on 14 held-out runs. Changes of a few hundredths of F1 are within training noise; the failures on fire (F1 down by 0.47 and 0.56) are not. Why fire is the dataset that fails was not examined.</li>
    <li><strong>One training per model.</strong> The four-feature model was trained twice: the existing one, and again in this run as the control for comparisons 2 and 3. The table below shows how far the two are apart. At β 0.05 to 0.10 they agree; at β = 0.01 and 0.20 single cells differ by 0.13 to 0.27. Differences of that size at those two β are within training noise. The collapses to F1 0 are well outside it.</li>
    <li><strong>Different simulations.</strong> The existing models were trained on the stored datasets. The models trained in this study were trained on new simulations of the same training runs (same settings and seeds, fresh LDP noise), because the server no longer holds the datasets. Comparisons 2 to 7 are between models trained in this study only.</li>
    <li><strong>Calibration runs.</strong> “Fixed β, dynamic threshold” uses its existing threshold, calibrated on an earlier simulation of the validation runs. Every other dynamic threshold was calibrated on this run's simulation of the same runs.</li>
    <li><strong>Calibration population of the pooled model.</strong> 9 validation runs per training dataset, all at β = 0.05, each counted once, although the model saw six values of β in training. The all-β variant uses 14 runs (9 at β 0.05, one each at 0.01, 0.06, 0.08, 0.10, 0.20), each counted once; IGR is divided by β, so the β = 0.01 run weighs most.</li>
    <li><strong>Pooled against fixed β is not a clean test of β alone.</strong> The two also differ in training settings (14 against 9), validation rows and the final z-score.</li>
    <li><strong>The unscaled model is not fully unscaled.</strong> One z-score fitted on its training rows remains, with fixed constants for every run.</li>
    <li><strong>HST-Server under MGA-A.</strong> The pooled checkpoints for this protocol are the ones trained on the APA-root data, where HST-Server runs MGA-A with a separate target subset per fake user. The copies in the server's <code>oat_v3_n500k_v3f</code> folder come from an earlier generator and were not used. Earlier IGR tables for this protocol may have scored those older copies.</li>
    <li><strong>Baselines.</strong> Both ran on the held-out runs of this study. Diffstats ran on the study's own simulation of a run; FIAD was added later, and the report matrix of a run is not stored, so each run was simulated again from its design and seed for it. The genuine reports come out identical on all 294 runs; the attack's own reports are redrawn on OUE and on OLH-Server under MGA-A (126 of 294 runs), which moves the no-removal IGR of a run by a median 0.3% and at most 2.3% (<code>side_by_side/baseline_resimulation_check.csv</code>).</li>
    <li><strong>Hyperparameter check.</strong> The small test with dropout 0.1 and batch size 64, and with token size 128, is not part of this page. Its models and tables are in <code>results/hyperparameter_check/</code>, with its own page.</li>
    <li><strong>Code version.</strong> Commit <code>{cfg['git']['commit'][:7]}</code>; the versions added on 23 Nov with commit <code>{cfg['extensions'][-1]['git']['commit'][:7] if cfg.get('extensions') else ''}</code>. The server's working tree had uncommitted changes to tracked files when the run started; I have not seen what they were.</li>
  </ul>
  {cols([('Rows', 'Absolute F1 difference between the four-feature model retrained in this run and the existing one, on the same held-out users, over all attacks, protocols and both model kinds (14 cells per column and threshold).')])}
  {replication_table(rep)}
</section>

<section>
  <h2>How it was run</h2>
  <dl>
    <dt>Results</dt>
    <dd><code>results/{name}/</code> (on the server: <code>results/threshold_and_scaling_study_20261121_050401/</code>). One subfolder per new version under <code>variants/</code>, with checkpoint, scaler, thresholds and split manifest; <code>scores/</code>, <code>logs/</code>, <code>comparison/{{side_by_side,in_dist,cross}}/</code>.</dd>
    <dt>Server command</dt>
    <dd><code>bash scripts/frequency_oracles/run_threshold_scaling_study.sh all</code> on GPU 2. Simulation 114 min, training 267 min, thresholds 10 min, scoring 8 min. The added versions: <code>RESUME=&lt;run directory&gt; bash scripts/frequency_oracles/run_threshold_scaling_study.sh extend simulate train select score table pack</code>. Simulation of 273 more runs 48 min, training 314 min, thresholds 13 min, scoring of every model again 15 min.</dd>
    <dt>Local commands</dt>
    <dd><code>python scripts/plots/make_threshold_scaling_figures.py results/{name}</code>, then <code>python scripts/plots/make_threshold_scaling_page.py results/{name}</code>.</dd>
    <dt>Reused checkpoints</dt>
    <dd>{n_ck} files, each verified by SHA-256 before anything was created; none was modified. Pooled β: <code>results/oat_v3_n500k_v3f/{{in_dist,cross}}/*/model.pt</code> (OUE, HST-User, OLH-Server; 18) and <code>results/oat_apa_n500k_v3f/{{in_dist,cross}}/*/model.pt</code> (24, including the 6 HST-Server models used under MGA-A). Fixed β: <code>results/oat_v3_n500k_bfix/{{in_dist,cross}}/*/model.pt</code> (24) and <code>results/oat_apa_n500k_bfix/{{in_dist,cross}}/*/model.pt</code> (18), with their two threshold files.</dd>
    <dt>New models</dt>
    <dd>{n_models}: six versions × 7 attack and protocol combinations × 3 datasets × 2 kinds (fixed β: four features control, three features, three features unscaled, four features unscaled; pooled β: four features control, four features unscaled). 500,000 training rows each, half fake, 10% held for validation, seed 42, the settings of the existing fixed-β model. The pooled models take the same number of rows from each of the 14 settings.</dd>
    <dt>Dynamic thresholds</dt>
    <dd>{n_thr} files named <code>threshold_utility.json</code>. Each records its calibration β values, the runs per β, the weighting and that no test information was used.</dd>
  </dl>
</section>

<section>
  <h2>Next</h2>
  <ol>
    <li><strong>Why excess_share blocks β = 0.01.</strong> The unscaled four-feature model, now run, flags nobody at β = 0.01 while the unscaled three-feature model does. Whether excess_share scaled by a quantity that does not depend on β keeps both the transfer to β = 0.01 and the transfer to unseen datasets is untested.</li>
    <li><strong>Calibrate the dynamic threshold on every training β for the pooled model.</strong> With the in-distribution models it was never worse than the β = 0.05 calibration and fixed the one protocol where the dynamic threshold hurt (HST-User under MGA-A); in the other 36 of 42 cells the two calibrations give the same F1 and IGR size. With the cross-dataset models it changes four cells, two each way. That variant still has 9 of its 14 runs at β = 0.05; a calibration with equal weight per β has not been run.</li>
    <li><strong>Repeat the training with more seeds</strong> before reading anything into differences at β = 0.01 and 0.20.</li>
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
