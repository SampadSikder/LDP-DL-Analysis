"""Figures and tables of the reference-beta ("beta-fixed") run -> results/figures/frequency_oracle/beta_fixed_train/.

Reads results/<root>_bfix/ (scripts/frequency_oracles/run_beta_fixed.sh ... pack, then untar here) and, for comparison, the
previous runs of the same experiments in results/archive/<root>_v3f/ (same held-out configs and seeds, models
trained on every share of the sweep, p > 0.5; their IGR rows also carry the 1 - beta_train cut-off).

  thresholds.csv                  both frozen thresholds (F1-selected, utility-selected) and their validation
                                  metrics, for every model
  split_counts.csv                eligible configs, selected rows and source runs per split, per model
  <root>/                         F1 figures (make_figures_v6.py: fig1 per protocol, cross, gap, metrics)
  run_<root>.png                  those F1 figures tiled
  igr/                            IGR and F1 sweeps on the re-simulated held-out runs (igr_figures.py)
  igr/run_igr_<root>.png          IGR sweeps tiled;  igr/run_f1_<root>.png  F1 sweeps tiled
  compare_<root>.png              new vs previous model, F1 and IGR along the swept parameter
  compare_f1.csv, compare_igr.csv the numbers behind it (every held-out point)

    python scripts/plots/make_beta_fixed_figures.py [--roots oat_v3_n500k_bfix ...] [--out FOLDER]
    python scripts/plots/make_beta_fixed_figures.py --out igr_beta_fixed_dynamic_threshold   # utility-threshold run
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from make_sheet import make_sheet  # noqa: E402

RESULTS = os.environ.get('BFIX_RESULTS') or os.path.join(ROOT, 'results')     # override for tests
ARCHIVE = os.path.join(RESULTS, 'archive')
OUT = os.path.join(RESULTS, 'figures', 'frequency_oracle', 'beta_fixed_train')
ENV = dict(os.environ, LDP_RESULTS=RESULTS, IGR_RESULTS=RESULTS)
PROTOCOLS = ['HST_Server', 'HST_User', 'OLH_Server', 'OUE']
DATASETS = ['zipf', 'emoji', 'fire']
LABEL = {'OUE': 'OUE', 'OLH_Server': 'OLH-Server', 'HST_Server': 'HST-Server', 'HST_User': 'HST-User'}

# new root -> (previous root, make_figures_v6 options)
ROOTS = {
    'oat_v3_n500k_bfix':         ('oat_v3_n500k_v3f', ['--baselines', 'measured']),
    'oat_apa_n500k_bfix':        ('oat_apa_n500k_v3f', ['--baselines', 'apa-zero']),
    'oat_b010_mga-a_n500k_bfix': ('oat_b010_mga-a_n500k_v3f', ['--baselines', 'measured', '--keep-eps2']),
    'oat_b015_mga-a_n500k_bfix': ('oat_b015_mga-a_n500k_v3f', ['--baselines', 'measured', '--keep-eps2']),
}
BLUE, ORANGE, AQUA, GRAY, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#898781', '#4a3aa7'
IGR_LIM = 3.0            # IGR axes: linear, -IGR_LIM .. +IGR_LIM; points beyond sit at the edge as triangles
UTILITY = True           # --f1-threshold-only: leave the utility-threshold results out
F1_RUNS = 'igr_runs_f1threshold.csv'     # IGR table of the F1-threshold run (kept by run_beta_fixed.sh igr)


def igr_runs_name(root):
    if not UTILITY and os.path.exists(os.path.join(RESULTS, root, 'igr', F1_RUNS)):
        return F1_RUNS
    return 'igr_runs.csv'


def clipped(ax, x, y, lim, color, marker, ls, label, ms=3.5, lw=1.5):
    """Line inside +-lim; a point beyond it is drawn at the edge as a triangle pointing outwards."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    edge = 0.97 * lim
    yc = np.clip(y, -edge, edge)
    ax.plot(x, yc, color=color, ls=ls, lw=lw, label=label)
    inside = np.abs(y) <= edge
    ax.plot(x[inside], yc[inside], color=color, ls='none', marker=marker, ms=ms)
    for sel, mk in ((y > edge, '^'), (y < -edge, 'v')):
        if sel.any():
            ax.plot(x[sel], yc[sel], color=color, ls='none', marker=mk, ms=ms + 2.5, clip_on=False)


def prev_dir(old):
    for base in (ARCHIVE, RESULTS):
        if os.path.isdir(os.path.join(base, old)):
            return os.path.join(base, old)
    return None


def model_dirs(root):
    return sorted(glob.glob(os.path.join(RESULTS, root, 'in_dist', '*')) +
                  glob.glob(os.path.join(RESULTS, root, 'cross', '*')))


def _cell(d):
    kind, name = d.split(os.sep)[-2:]
    if kind == 'in_dist':
        ds, proto = name.split('_', 1)
    else:
        proto, ds = name[:-len('_test')].rsplit('_', 1)
    return kind, proto, ds.lower()


# ------------------------------------------------------------------------------------------
# tables
# ------------------------------------------------------------------------------------------

def threshold_table(roots):
    rows, counts = [], []
    for root in roots:
        for d in model_dirs(root):
            p = os.path.join(d, 'threshold.json')
            kind, proto, ds = _cell(d)
            if not os.path.exists(p):
                rows.append({'root': root, 'model': kind, 'protocol': proto, 'dataset': ds, 'status': 'missing'})
                continue
            t = json.load(open(p))
            tr = pd.read_csv(os.path.join(d, 'test_results.csv')).iloc[0]
            rows.append({'root': root, 'model': kind, 'protocol': proto, 'dataset': ds, 'status': 'complete',
                         'source_beta': t['source_beta'], 'threshold_reference_beta': t['threshold_reference_beta'],
                         'threshold_logit': t['threshold'], 'threshold_probability': t['threshold_probability'],
                         'operating_point': t['operating_point'], 'best_epoch': t['best_epoch'],
                         'val_f1': t['validation_f1'], 'val_precision': t['validation_precision'],
                         'val_recall': t['validation_recall'], 'val_fpr': t['validation_fpr'],
                         'val_f1_at_p0.5': t['validation_f1_at_p0.5'],
                         'test60k_f1': tr['F1_Score'], 'test60k_precision': tr['Precision'],
                         'test60k_recall': tr['Recall'], 'checkpoint_sha256': t['model']['checkpoint_sha256'][:16]})
            up = os.path.join(d, 'threshold_utility.json')
            if UTILITY and os.path.exists(up):
                u = json.load(open(up))
                rows[-1].update({'utility_threshold_logit': u['threshold'],
                                 'utility_threshold_probability': u['threshold_probability'],
                                 'utility_val_mean_igr2': u['validation_mean_igr2'],
                                 'utility_val_mean_igr': u['validation_mean_igr'],
                                 'utility_val_flagged_share': u['validation_flagged_share'],
                                 'utility_val_f1': u['validation_f1'], 'utility_val_fpr': u['validation_fpr'],
                                 'f1thr_val_mean_igr2': u['reference']['at_f1_threshold']['mean_igr2'],
                                 'nodefense_val_mean_igr2': u['reference']['no_defense']['mean_igr2'],
                                 'utility_val_runs': u['validation_runs']})
                tu = os.path.join(d, 'test_results_utility.csv')
                if os.path.exists(tu):
                    rows[-1]['test60k_f1_utility'] = float(pd.read_csv(tu).iloc[0]['F1_Score'])
            m = json.load(open(os.path.join(d, 'split_manifest.json')))
            counts.append({'root': root, 'model': kind, 'protocol': proto, 'dataset': ds,
                           'eligible_configs': len(m['eligible_configs']),
                           'excluded_training_betas': ' '.join(f'{b:g}' for b in m['excluded_training_betas']),
                           **m['budget'], 'optimization_runs': m['optimization_run_count'],
                           'validation_runs': m['validation_run_count'], 'test_runs': len(m['test_runs']),
                           'test_sample_rows': m['test_sample_rows'], 'heldout_rows': m['heldout_rows']})
    return pd.DataFrame(rows), pd.DataFrame(counts)


def _sens(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df = df[df.Parameter_Type != 'overall'].copy()
    df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
    return df


def compare_f1(root):
    """F1 at every held-out sweep point: this run (frozen threshold) vs the previous model (p > 0.5)."""
    old = prev_dir(ROOTS[root][0])
    rows = []
    for d in model_dirs(root):
        kind, proto, ds = _cell(d)
        new = _sens(os.path.join(d, 'sensitivity_test_results.csv'))
        prv = _sens(os.path.join(old, kind, os.path.basename(d), 'sensitivity_test_results.csv')) if old else None
        if new is None:
            continue
        m = new[['Parameter_Type', 'Value', 'F1_Score', 'Precision', 'Recall', 'Count', 'Attackers']]
        if prv is not None:
            m = m.merge(prv[['Parameter_Type', 'Value', 'F1_Score', 'Precision', 'Recall']],
                        on=['Parameter_Type', 'Value'], how='left', suffixes=('', '_previous'))
        uti = _sens(os.path.join(d, 'sensitivity_test_results_utility.csv'))
        if UTILITY and uti is not None:
            m = m.merge(uti[['Parameter_Type', 'Value', 'F1_Score', 'Precision', 'Recall']],
                        on=['Parameter_Type', 'Value'], how='left', suffixes=('', '_utility'))
        m.insert(0, 'dataset', ds), m.insert(0, 'protocol', proto), m.insert(0, 'model', kind)
        m.insert(0, 'root', root)
        rows.append(m)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def compare_igr(root):
    new_p = os.path.join(RESULTS, root, 'igr', igr_runs_name(root))
    if not os.path.exists(new_p):
        return pd.DataFrame()
    new = pd.read_csv(new_p, keep_default_na=False)
    old = prev_dir(ROOTS[root][0])
    frames = [new.assign(source='this run')]
    if old and os.path.exists(os.path.join(old, 'igr', 'igr_runs.csv')):
        frames.append(pd.read_csv(os.path.join(old, 'igr', 'igr_runs.csv'), keep_default_na=False)
                      .assign(source='previous'))
    df = pd.concat(frames, ignore_index=True)
    df['series'] = np.select(
        [df.variant == 'frozen', df.variant == 'frozen_utility', df.variant == 'original', df.variant == 'prior'],
        [df.detector + ' (β_src, validation threshold)', df.detector + ' (β_src, utility threshold)',
         df.detector + ' (previous, p>0.5)', df.detector + ' (previous, p>1-β_train)'],
        df.detector + ' [' + df.source + ']')
    return df


# ------------------------------------------------------------------------------------------
# comparison figure
# ------------------------------------------------------------------------------------------

def compare_figure(root, f1, ig, design):
    sweeps = {p: v for p, v in design.get('sweeps', {}).items() if len(v) > 1}
    param = 'attacker_ratio' if 'attacker_ratio' in sweeps else 'epsilon'
    dflt = design['defaults']
    others = {k: v for k, v in dflt.items() if k != param}
    protos = [p for p in PROTOCOLS if p in set(f1.protocol)] if len(f1) else []
    if not protos:
        return None
    fig, axes = plt.subplots(len(protos), 6, figsize=(21, 2.5 * len(protos) + 1.2), squeeze=False)
    for i, proto in enumerate(protos):
        for j, ds in enumerate(DATASETS):
            ax = axes[i, j]
            s = f1[(f1.protocol == proto) & (f1.dataset == ds) & (f1.model == 'in_dist') &
                   (f1.Parameter_Type == param)].sort_values('Value')
            if len(s):
                if 'F1_Score_previous' in s:
                    ax.plot(s.Value, s.F1_Score_previous, color=BLUE, marker='o', ms=3.5, lw=1.6, label='previous (all β, p>0.5)')
                ax.plot(s.Value, s.F1_Score, color=ORANGE, marker='s', ms=3.5, lw=1.8, label='this run (β_src, F1 threshold)')
                if 'F1_Score_utility' in s:
                    ax.plot(s.Value, s.F1_Score_utility, color=VIOLET, marker='D', ms=3.5, lw=1.8,
                            label='this run (β_src, utility threshold)')
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f'{LABEL[proto]} · {ds} · F1', loc='left', fontsize=9)
            ax = axes[i, 3 + j]
            if len(ig):
                g = ig[(ig.protocol == proto) & (ig.dataset_type == ds)]
                for k, v in others.items():
                    g = g[np.isclose(g[k].astype(float), float(v))]
                for series, color, mk, ls in ((('ours_in_dist (previous, p>0.5)'), BLUE, 'o', '-'),
                                              (('ours_in_dist (previous, p>1-β_train)'), BLUE, 'D', ':'),
                                              (('ours_in_dist (β_src, validation threshold)'), ORANGE, 's', '-'),
                                              (('ours_in_dist (β_src, utility threshold)'), VIOLET, 'D', '-'),
                                              (('no_defense [this run]'), GRAY, 'x', '-'),
                                              (('diffstats [this run]'), AQUA, '^', ':')):
                    h = g[g.series == series].groupby(param, as_index=False).igr.mean().sort_values(param)
                    if len(h):
                        clipped(ax, h[param], h.igr, IGR_LIM, color, mk, ls,
                                series.replace('ours_in_dist ', 'ours ').replace(' [this run]', '')
                                .replace('validation threshold', 'F1 threshold'))
                ax.set_ylim(-IGR_LIM, IGR_LIM)
                ax.set_yticks(np.arange(-int(IGR_LIM), int(IGR_LIM) + 1))
                ax.axhline(0, color='#c3c2b7', lw=1.0)
            ax.set_title(f'{LABEL[proto]} · {ds} · IGR (▲/▼ beyond ±{IGR_LIM:g})', loc='left', fontsize=9)
        for ax in axes[i]:
            if param == 'attacker_ratio':
                ax.set_xscale('log')
                ax.axvline(float(dflt['attacker_ratio']), color='#c3c2b7', lw=0.8, ls='--')
            ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel('test β' if param == 'attacker_ratio' else 'ε')
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 3].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc='lower center', ncol=4, fontsize=8.5, frameon=False)
    src = 'β_src = ' + f"{dflt['attacker_ratio']:g}"
    fig.suptitle(f'{root}: in-distribution model, new ({src} training, frozen validation threshold) vs previous; '
                 f'other parameters at {others}', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0.6 / fig.get_figheight(), 1, 1 - 0.35 / fig.get_figheight()))
    path = os.path.join(OUT, f'compare_{root}.png')
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------------------

def main():
    global OUT, UTILITY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--roots', nargs='+', choices=list(ROOTS))
    ap.add_argument('--out', default=os.path.basename(OUT),
                    help='folder under results/figures/frequency_oracle/ (default %(default)s). The run with the '
                         'utility-selected thresholds goes to igr_beta_fixed_dynamic_threshold')
    ap.add_argument('--f1-threshold-only', action='store_true',
                    help='the run before the utility thresholds: no utility columns / series, IGR from '
                         f'{F1_RUNS} when a root has it (use with the default --out beta_fixed_train)')
    a = ap.parse_args()
    OUT = os.path.join(os.path.dirname(OUT), a.out)
    UTILITY = not a.f1_threshold_only
    roots = a.roots or [r for r in ROOTS if os.path.isdir(os.path.join(RESULTS, r))]
    if not roots:
        print(f'no results/<root>_bfix folders; unpack beta_fixed_results.tar.gz in the repo folder first')
        return 1
    os.makedirs(os.path.join(OUT, 'igr'), exist_ok=True)
    py = sys.executable

    thr, counts = threshold_table(roots)
    thr.to_csv(os.path.join(OUT, 'thresholds.csv'), index=False)
    counts.to_csv(os.path.join(OUT, 'split_counts.csv'), index=False)
    print(f'thresholds.csv: {int((thr.get("status") == "complete").sum()) if len(thr) else 0} complete models, '
          f'{int((thr.get("status") == "missing").sum()) if len(thr) else 0} missing')

    igr_roots = [r for r in roots if os.path.exists(os.path.join(RESULTS, r, 'igr', 'igr_runs.csv'))]
    for name in sorted({igr_runs_name(r) for r in igr_roots}):
        subprocess.run([py, os.path.join(ROOT, 'scripts', 'igr', 'igr_figures.py'), '--roots',
                        *[r for r in igr_roots if igr_runs_name(r) == name], '--runs-name', name,
                        '--igr-lim', str(IGR_LIM), '--out', os.path.join(OUT, 'igr')], check=True, cwd=ROOT, env=ENV)

    f1_all, igr_all = [], []
    for root in roots:
        old, opts = ROOTS[root]
        out = os.path.join(OUT, root)
        if os.path.isdir(os.path.join(RESULTS, root, 'in_dist')):
            base = prev_dir(old)
            extra = (['--baseline-root', os.path.relpath(base, RESULTS)]
                     if base and opts[1] == 'measured' else [])
            if opts[1] == 'measured' and not extra:
                opts = ['--baselines', 'none'] + opts[2:]
            subprocess.run([py, os.path.join(HERE, 'make_figures_v6.py'), '--root', root, '--out', out,
                            *opts, *extra], check=True, cwd=ROOT, env=ENV)
            names = ([f'fig1_{p}_f1_score.png' for p in PROTOCOLS] + ['fig6_cross_f1_score.png',
                     f'fig3_gap_{root}.png'] + [f'fig_metric_{m}.png' for m in ('accuracy', 'precision', 'recall')])
            print(make_sheet([os.path.join(out, n) for n in names], os.path.join(OUT, f'run_{root}.png'),
                             f'{root}: F1 at the frozen validation threshold'))
        if root in igr_roots:
            for kind, title in (('igr', 'IGR'), ('f1', 'F1')):
                names = [f'{kind}_{root}_{p}.png' for p in PROTOCOLS] + ([f'igr_{root}_default.png'] if kind == 'igr' else [])
                print(make_sheet([os.path.join(OUT, 'igr', n) for n in names],
                                 os.path.join(OUT, 'igr', f'run_{kind}_{root}.png'),
                                 f'{root}: {title} on re-simulated held-out runs (frozen validation threshold)'))
        f1 = compare_f1(root)
        ig = compare_igr(root)
        f1_all.append(f1), igr_all.append(ig)
        design_p = glob.glob(os.path.join(RESULTS, root, 'igr', 'design_*.json'))
        if design_p:
            print(compare_figure(root, f1, ig, json.load(open(design_p[0]))))
    pd.concat(f1_all, ignore_index=True).to_csv(os.path.join(OUT, 'compare_f1.csv'), index=False)
    if any(len(x) for x in igr_all):
        pd.concat([x for x in igr_all if len(x)], ignore_index=True).to_csv(
            os.path.join(OUT, 'compare_igr.csv'), index=False)
    print(f'-> {OUT}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
