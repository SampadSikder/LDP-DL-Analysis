"""Figures, tables and README of the feature analysis (attacker_detector/feature_analysis.py), made locally from an
unpacked run directory:

    python scripts/plots/make_feature_analysis_figures.py results/feature_analysis [output directory]

Output (default results/figures/frequency_oracle/feature_analysis/):
  README.md                                     the path from the sixteen initial features to the current four,
                                                with the numbers behind each step
  correlation/redundancy_initial.png            mean |Spearman| between the initial features (+ overlap_count)
  correlation/redundancy_<protocol>.png         the same per protocol
  correlation/label_<attack>.png                point-biserial r of every feature with the label
  correlation/dataset_shift_<attack>.png        between-dataset KS of genuine users next to attacker-vs-genuine KS
  xgboost/auc_<attack>.png                      test AUC per feature set, in-distribution and cross-dataset
  xgboost/<kind>/<set>_<attack>.png             XGBoost total-gain share and permutation AUC drop
  ft/<kind>/<family>_<attack>.png               FT-Transformer CLS attention rollout and permutation AUC drop
  overlap_to_block/selection_<attack>.png       items the overlap features and the block step pick, targets marked
  overlap_to_block/separation_<attack>.png      single-feature AUC of the two overlap and the two block features
  overlap_to_block/pair_transfer_<attack>.png   XGBoost on each pair alone, in-distribution and cross-dataset
  tables/*.csv                                  the numbers behind the README tables
Colours: matplotlib's default cycle (style.TAB) for series; Blues for magnitudes; coolwarm (grey midpoint) for signed
values.
"""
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
sys.path.insert(0, ROOT)
import style  # noqa: E402
from attacker_detector import feature_analysis as fa  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', 'feature_analysis')
PROTO = ['OUE', 'HST_User', 'OLH_User', 'OLH_Server', 'HST_Server']
PLABEL = {'OUE': 'OUE', 'HST_User': 'HST-User', 'OLH_User': 'OLH-User', 'OLH_Server': 'OLH-Server',
          'HST_Server': 'HST-Server'}
ALABEL = {'mga-a': 'MGA-A', 'apa': 'APA'}
KLABEL = {'cross': 'cross-dataset', 'in_dist': 'in-distribution'}
FAMILIES = [('v2', 'v2_14_features', '14-feature models'), ('current', 'fixed_beta', 'current four features, fixed β'),
            ('current', 'pooled_beta', 'current four features, pooled β')]
SETS = ['initial', 'initial_plus', 'v2', 'v3_per_run', 'current', 'overlap_pair', 'block_pair']
SET_LABEL = {'initial': 'initial 16', 'initial_plus': 'initial 16 + overlap_count + block pair + excess_share',
             'v2': 'v2 (14)', 'v3_per_run': '4, per-run median/IQR', 'current': 'current 4',
             'overlap_pair': 'overlap pair', 'block_pair': 'block pair'}
SET_SHORT = {'initial': 'initial\n16', 'initial_plus': 'all\n20', 'v2': 'v2\n14', 'v3_per_run': '4, per-run\nmedian/IQR',
             'current': 'current\n4', 'overlap_pair': 'overlap\npair', 'block_pair': 'block\npair'}


def cols_of(df, attack):
    """(protocol, dataset) columns present for an attack, in protocol and dataset order."""
    have = set(map(tuple, df[df.attack == attack][['protocol', 'dataset']].drop_duplicates().values))
    return [(P, D) for P in PROTO for D in fa.DATASETS if (P, D) in have]


def heat(ax, M, rows, cols, title, cmap='Blues', vmin=0.0, vmax=None, fmt='{:.2f}', center=None):
    M = np.asarray(M, dtype=float)
    finite = M[np.isfinite(M)]
    if center is not None:
        span = np.nanmax(np.abs(finite - center)) if finite.size else 1.0
        vmin, vmax = center - span, center + span
    elif vmax is None:
        vmax = max(float(np.nanmax(finite)) if finite.size else 1.0, 1e-9)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad('#eeeeee')
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=vmin, vmax=vmax, aspect='auto')
    ax.grid(False)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f'{PLABEL.get(P, P)}\n{D}' for P, D in cols] if cols and isinstance(cols[0], tuple)
                       else cols, rotation=90, fontsize=6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=7)
    ax.set_title(title, fontsize=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
                light = frac > 0.6 if center is None else abs(v - center) > 0.6 * (vmax - center)
                ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=5,
                        color='white' if light else '#222222')
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)


def matrix(df, rows, cols, value):
    t = df.set_index(['feature', 'protocol', 'dataset'])[value]
    return np.array([[t.get((f, P, D), np.nan) for P, D in cols] for f in rows], dtype=float)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ correlation
def correlation_figures(T, out, notes):
    corr, sig, shift = T['correlation'], T['label_signal'], T['dataset_shift']
    feats = fa.INITIAL + ['overlap_count']
    sp = corr[(corr.method == 'spearman') & corr.feature_a.isin(feats) & corr.feature_b.isin(feats)].copy()
    sp['abs_r'] = sp.r.abs()

    def mean_abs(sub):
        M = np.full((len(feats), len(feats)), np.nan)
        g = sub.groupby(['feature_a', 'feature_b']).abs_r.mean()
        for (a, b), v in g.items():
            i, j = feats.index(a), feats.index(b)
            M[i, j] = M[j, i] = v
        varies = ~np.all(np.isnan(np.where(np.eye(len(feats), dtype=bool), np.nan, M)), axis=1)
        np.fill_diagonal(M, np.where(varies, 1.0, np.nan))      # grey row = constant in every run
        return M
    fig, ax = plt.subplots(figsize=(9, 7.5), layout='constrained')
    heat(ax, mean_abs(sp), feats, feats, 'Mean |Spearman ρ| between the initial features, all held-out runs (grey: constant)', vmax=1.0)
    save(fig, os.path.join(out, 'correlation', 'redundancy_initial.png'))
    for P in [p for p in PROTO if p in set(sp.protocol)]:
        fig, ax = plt.subplots(figsize=(9, 7.5), layout='constrained')
        heat(ax, mean_abs(sp[sp.protocol == P]), feats, feats, f'Mean |Spearman ρ|, {PLABEL[P]}', vmax=1.0)
        save(fig, os.path.join(out, 'correlation', f'redundancy_{P}.png'))
    # redundant pairs: |rho| >= 0.95 in at least 90% of the runs where both vary
    red = sp.dropna(subset=['r']).groupby(['feature_a', 'feature_b']).agg(
        runs=('abs_r', 'size'), share=('abs_r', lambda s: float((s >= 0.95).mean())), mean_abs=('abs_r', 'mean'))
    red = red[red.share >= 0.9].reset_index().sort_values('mean_abs', ascending=False)
    red.to_csv(os.path.join(out, 'tables', 'redundant_pairs.csv'), index=False)
    notes['redundant_pairs'] = red
    const = sig.groupby('feature').constant.mean()
    notes['constant_share'] = const
    rows = fa.CORR_FEATURES
    for attack in sorted(set(sig.attack)):
        s = sig[sig.attack == attack]
        cols = cols_of(s, attack)
        fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(cols), 7), layout='constrained')
        heat(ax, matrix(s, rows, cols, 'point_biserial_r'), rows, cols,
             f'Point-biserial r with the attacker label, {ALABEL[attack]} (held-out runs)', cmap='coolwarm', center=0.0)
        save(fig, os.path.join(out, 'correlation', f'label_{attack}.png'))
        sh = shift[shift.attack == attack].groupby(['protocol', 'feature']).ks_genuine.max().reset_index()
        ks = s.groupby(['protocol', 'feature']).ks_attackers_vs_genuine.mean().reset_index()
        protos = [P for P in PROTO if P in set(s.protocol)]
        A = sh.set_index(['feature', 'protocol']).ks_genuine
        B = ks.set_index(['feature', 'protocol']).ks_attackers_vs_genuine
        MA = np.array([[A.get((f, P), np.nan) for P in protos] for f in rows])
        MB = np.array([[B.get((f, P), np.nan) for P in protos] for f in rows])
        fig, axs = plt.subplots(1, 2, figsize=(11, 7), layout='constrained')
        plabels = [PLABEL[P] for P in protos]
        heat(axs[0], MA, rows, plabels, 'Genuine users: largest KS between two datasets', vmax=1.0)
        heat(axs[1], MB, rows, plabels, 'Attackers vs genuine users: KS (mean over datasets)', vmax=1.0)
        fig.suptitle(f'Dataset shift and attacker signal per feature, {ALABEL[attack]}', fontsize=11)
        save(fig, os.path.join(out, 'correlation', f'dataset_shift_{attack}.png'))


# ------------------------------------------------------------------ XGBoost
def xgboost_figures(T, out, notes):
    met, imp = T['xgb_metrics'], T['xgb_importance']
    for attack in sorted(set(met.attack)):
        m = met[met.attack == attack]
        protos = [P for P in PROTO if P in set(m.protocol)]
        fig, axs = plt.subplots(1, len(protos), figsize=(3.2 * len(protos), 3.6), sharey=True, squeeze=False, layout='constrained')
        for ax, P in zip(axs[0], protos):
            g = m[m.protocol == P].groupby(['feature_set', 'kind']).auc.mean()
            x = np.arange(len(SETS))
            for k, (kind, col, off) in enumerate((('in_dist', style.TAB_LIGHT[0], -0.2), ('cross', style.TAB[0], 0.2))):
                ax.bar(x + off, [g.get((s, kind), np.nan) for s in SETS], 0.38, color=col, label=KLABEL[kind])
            ax.set_xticks(x)
            ax.set_xticklabels([SET_SHORT[s] for s in SETS], fontsize=6)
            ax.set_ylim(0.4, 1.0)
            ax.axhline(0.5, color=style.MUTED, lw=0.8, ls=':')
            ax.set_title(PLABEL[P], fontsize=10)
            ax.grid(axis='x', visible=False)
        axs[0][0].set_ylabel('test AUC (mean over test datasets)')
        axs[0][0].legend(fontsize=7, loc='lower left')
        fig.suptitle(f'XGBoost test AUC per feature set, {ALABEL[attack]}', fontsize=11)
        save(fig, os.path.join(out, 'xgboost', f'auc_{attack}.png'))
        for kind in fa.KINDS:
            for s in ('initial', 'initial_plus', 'v2', 'current'):
                d = imp[(imp.attack == attack) & (imp.kind == kind) & (imp.feature_set == s)]
                if d.empty:
                    continue
                cols, rows = cols_of(d, attack), fa.FEATURE_SETS[s]
                fig, axs = plt.subplots(1, 2, figsize=(2 + 1.1 * len(cols), 0.8 + 0.42 * len(rows)), layout='constrained')
                heat(axs[0], matrix(d, rows, cols, 'total_gain'), rows, cols, 'Total-gain share')
                heat(axs[1], matrix(d, rows, cols, 'perm_auc_drop'), rows, cols, 'Permutation importance (AUC drop)')
                fig.suptitle(f'XGBoost feature importance, {SET_LABEL[s]}, {ALABEL[attack]}, {KLABEL[kind]} '
                             f'(test: held-out run at ε=1, β=0.05, r\'=4)', fontsize=10)
                save(fig, os.path.join(out, 'xgboost', kind, f'{s}_{attack}.png'))
    # AUC table: mean over test datasets, in-dist vs cross, relative change in %
    g = met.groupby(['attack', 'protocol', 'feature_set', 'kind']).auc.mean().unstack('kind').reset_index()
    g['relative_change_pct'] = 100 * (g['cross'] - g['in_dist']) / g['in_dist']
    g.to_csv(os.path.join(out, 'tables', 'xgb_auc_by_set.csv'), index=False)
    notes['xgb_auc'] = g
    top = (imp[imp.feature_set == 'initial_plus'].groupby(['attack', 'kind', 'feature']).perm_auc_drop.mean()
           .reset_index())
    top.to_csv(os.path.join(out, 'tables', 'xgb_all_features_mean_auc_drop.csv'), index=False)
    notes['xgb_top'] = top


# ------------------------------------------------------------------ FT-Transformer
def ft_figures(T, out, notes):
    imp, met = T['ft_importance'], T['ft_metrics']
    if imp.empty:
        return
    for fam, var, label in FAMILIES:
        for attack in sorted(set(imp.attack)):
            for kind in fa.KINDS:
                d = imp[(imp.family == fam) & (imp.variant == var) & (imp.attack == attack) & (imp.kind == kind)]
                if d.empty:
                    continue
                cols = cols_of(d, attack)
                rows = fa.V2 if fam == 'v2' else fa.CURRENT
                fig, axs = plt.subplots(1, 2, figsize=(2 + 1.1 * len(cols), 1.0 + 0.45 * len(rows)), layout='constrained')
                heat(axs[0], matrix(d, rows, cols, 'rollout_all'), rows, cols, 'CLS attention rollout')
                heat(axs[1], matrix(d, rows, cols, 'perm_auc_drop'), rows, cols, 'Permutation importance (AUC drop)')
                fig.suptitle(f'FT-Transformer feature importance, {label}, {ALABEL[attack]}, {KLABEL[kind]} '
                             f'(test: held-out run at ε=1, β=0.05, r\'=4)', fontsize=10)
                save(fig, os.path.join(out, 'ft', kind, f'{fam}_{var}_{attack}.png'))
    # rank consistency: Spearman between importance vectors (per family, protocol, dataset)
    rows = []
    for (fam, var), d in imp.groupby(['family', 'variant']):
        for measure in ('rollout_all', 'perm_auc_drop'):
            t = d.pivot_table(index=['attack', 'protocol', 'dataset', 'kind'], columns='feature', values=measure)
            for (a, P, D), _ in d.groupby(['attack', 'protocol', 'dataset']):
                if (a, P, D, 'cross') in t.index and (a, P, D, 'in_dist') in t.index:
                    rows.append({'family': fam, 'variant': var, 'measure': measure, 'comparison': 'cross vs in-dist',
                                 'attack': a, 'protocol': P, 'dataset': D,
                                 'spearman': t.loc[(a, P, D, 'cross')].corr(t.loc[(a, P, D, 'in_dist')],
                                                                            method='spearman')})
            for (P, D, k), _ in d.groupby(['protocol', 'dataset', 'kind']):
                if ('mga-a', P, D, k) in t.index and ('apa', P, D, k) in t.index:
                    rows.append({'family': fam, 'variant': var, 'measure': measure, 'comparison': f'MGA-A vs APA ({k})',
                                 'attack': 'both', 'protocol': P, 'dataset': D,
                                 'spearman': t.loc[('mga-a', P, D, k)].corr(t.loc[('apa', P, D, k)], method='spearman')})
    rc = pd.DataFrame(rows)
    rc.to_csv(os.path.join(out, 'tables', 'ft_rank_consistency.csv'), index=False)
    notes['ft_rank'] = rc
    s = (imp.groupby(['family', 'variant', 'attack', 'kind', 'feature'])[['rollout_all', 'perm_auc_drop']].mean()
         .reset_index())
    s.to_csv(os.path.join(out, 'tables', 'ft_mean_importance.csv'), index=False)
    notes['ft_mean'] = s
    g = met.groupby(['family', 'variant', 'attack', 'protocol', 'kind']).auc.mean().unstack('kind').reset_index()
    if {'cross', 'in_dist'} <= set(g.columns):
        g['relative_change_pct'] = 100 * (g['cross'] - g['in_dist']) / g['in_dist']
    g.to_csv(os.path.join(out, 'tables', 'ft_auc.csv'), index=False)
    notes['ft_auc'] = g
    grp = T['ft_group_importance']
    if not grp.empty:
        gg = grp.groupby(['family', 'variant', 'attack', 'kind', 'group']).perm_auc_drop.mean().reset_index()
        gg.to_csv(os.path.join(out, 'tables', 'ft_group_importance_mean.csv'), index=False)
        notes['ft_group'] = gg


# ------------------------------------------------------------------ overlap -> block
def block_figures(T, out, notes):
    dg = T['block_diagnostics']
    dg = dg[dg.role == 'heldout_test']
    sig, met = T['label_signal'], T['xgb_metrics']
    for attack in sorted(set(dg.attack)):
        d = dg[dg.attack == attack]
        cols = cols_of(d, attack)
        t = d.set_index(['protocol', 'dataset'])
        x = np.arange(len(cols))
        fig, axs = plt.subplots(2, 1, figsize=(max(6, 0.45 * len(cols) + 2), 6.5), sharex=True, layout='constrained')
        for ax, (tg, other, title) in zip(axs, (
                ('targets_in_anomalous', 'nontarget_anomalous_items',
                 'Overlap features: "anomalous" items (count > 1.5 × uniform)'),
                ('targets_in_candidates', None, 'Block step: the 16 top-z candidate items'))):
            a = np.array([t.loc[c, tg] for c in cols], dtype=float)
            b = (np.array([t.loc[c, other] for c in cols], dtype=float) if other else
                 np.array([t.loc[c, 'block_candidates'] - t.loc[c, tg] for c in cols], dtype=float))
            ax.bar(x, a, 0.7, color=style.TAB[0], label='target items')
            ax.bar(x, b, 0.7, bottom=a, color=style.TAB[1], label='other items')
            ax.set_xticks(x)
            ax.set_xticklabels([f'{PLABEL[P]}\n{D}' for P, D in cols], rotation=90, fontsize=6)
            ax.set_title(title, fontsize=9)
            ax.set_ylabel('items')
            ax.set_ylim(0, max(16, float(np.nanmax(a + b)) if len(a) else 16) * 1.08)
            ax.grid(axis='x', visible=False)
            for xi, (ai, bi) in enumerate(zip(a, b)):
                if ai + bi == 0:
                    ax.text(xi, 0.3, 'empty', ha='center', va='bottom', rotation=90, fontsize=6, color=style.MUTED)
        axs[0].legend(fontsize=7)
        fig.suptitle(f'Which items each feature family looks at, {ALABEL[attack]} (held-out runs, r = 10 targets)',
                     fontsize=10)
        save(fig, os.path.join(out, 'overlap_to_block', f'selection_{attack}.png'))
        rows = ['overlap_anomalous_items_ratio', 'overlap_count', 'block_projection', 'block_overlap']
        s = sig[sig.attack == attack]
        fig, ax = plt.subplots(figsize=(1.5 + 0.5 * len(cols), 2.6), layout='constrained')
        heat(ax, matrix(s, rows, cols, 'auc'), rows, cols, f'Single-feature AUC (0.5 = no signal), {ALABEL[attack]}',
             cmap='coolwarm', center=0.5)
        save(fig, os.path.join(out, 'overlap_to_block', f'separation_{attack}.png'))
        m = met[(met.attack == attack) & met.feature_set.isin(['overlap_pair', 'block_pair'])]
        protos = [P for P in PROTO if P in set(m.protocol)]
        g = m.groupby(['protocol', 'feature_set', 'kind']).auc.mean()
        fig, ax = plt.subplots(figsize=(1.6 * len(protos) + 2, 3.4), layout='constrained')
        x = np.arange(len(protos))
        series = [('overlap_pair', 'in_dist', style.TAB_LIGHT[1]), ('overlap_pair', 'cross', style.TAB[1]),
                  ('block_pair', 'in_dist', style.TAB_LIGHT[0]), ('block_pair', 'cross', style.TAB[0])]
        for k, (sset, kind, col) in enumerate(series):
            ax.bar(x + (k - 1.5) * 0.2, [g.get((P, sset, kind), np.nan) for P in protos], 0.19, color=col,
                   label=f'{SET_LABEL[sset]}, {KLABEL[kind]}')
        ax.axhline(0.5, color=style.MUTED, lw=0.8, ls=':')
        ax.set_xticks(x)
        ax.set_xticklabels([PLABEL[P] for P in protos])
        ax.set_ylim(0.4, 1.0)
        ax.set_ylabel('XGBoost test AUC (mean over test datasets)')
        ax.legend(fontsize=7, ncol=2, loc='upper right')
        ax.grid(axis='x', visible=False)
        ax.set_title(f'Overlap pair vs block pair on their own, {ALABEL[attack]}', fontsize=10)
        save(fig, os.path.join(out, 'overlap_to_block', f'pair_transfer_{attack}.png'))
    keep = ['attack', 'protocol', 'dataset', 'anomalous_items', 'targets_in_anomalous', 'nontarget_anomalous_items',
            'nontarget_anomalous_true_mass', 'genuine_true_item_anomalous', 'genuine_with_overlap',
            'attackers_with_overlap', 'block_candidates', 'targets_in_candidates', 'target_loading_share',
            'target_z_rank_max', 'target_frequency_ratio_min']
    dg[[c for c in keep if c in dg.columns]].to_csv(os.path.join(out, 'tables', 'overlap_vs_block_selection.csv'),
                                                    index=False)
    notes['diag'] = dg


# ------------------------------------------------------------------ README
def fmt_table(df, cols, header, digits=3):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f'{v:.{digits}f}' if isinstance(v, (float, np.floating)) and np.isfinite(v)
                         else ('' if isinstance(v, float) else str(v)))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def readme(run_dir, cfg, T, notes, out):
    runs = fa.plan(cfg)
    n = runs[0]['n']
    L = []
    w = L.append
    w('# Feature analysis: from the sixteen initial features to the current four\n')
    w(f'Source: `{os.path.relpath(run_dir, ROOT)}/`. Built with `python scripts/plots/make_feature_analysis_figures.py '
      f'{os.path.relpath(run_dir, ROOT)}`. Method: `attacker_detector/feature_analysis.py`; server launcher '
      '`scripts/run_feature_analysis.sh`.\n')
    w('## What was run\n')
    att = ', '.join(f'{ALABEL[a]} ({", ".join(PLABEL[P] for P in cfg["protocols"][a])})' for a in cfg['attacks'])
    w(f'- **Runs.** Per attack, protocol and dataset ({", ".join(cfg["datasets"])}): one training run and one held-out '
      f'run at the default point (ε = 1, β = 0.05, r = 10 targets, r\' = 4), {n:,} users each. Seeds are those of '
      'the threshold and scaling study: same true items and targets, fresh LDP noise. Attacks and protocols: '
      f'{att}. HST-Server has no APA in the generator.')
    w(f'- **Training grid for XGBoost:** `{cfg["train_grid"]}` (`default` = the training run at the default point '
      'only; `source_beta` = every β = 0.05 configuration). Training rows: every attacker plus as many genuine '
      'users. Cross-dataset = trained on the other two datasets. Test: every user of the held-out run.')
    fam = pd.DataFrame(cfg['models']).groupby(['family', 'variant']).size() if cfg['models'] else pd.Series(dtype=int)
    w('- **FT-Transformer checkpoints** (read only, sha256 in `analysis_config.json`): ' +
      ', '.join(f'{v} {k[1]}' for k, v in fam.items()) + '. The 14-feature models are the original roots '
      '(one global z-score of their dataset); the current models are the fixed-β and pooled-β four-feature '
      'unscaled models of the threshold and scaling study and its OLH-User run. No 14-feature model exists for '
      'OLH-User.')
    w('- **Permutation importance:** AUC drop on the held-out run when one feature, or one feature group with its '
      f'rows permuted together, is shuffled across users. Rows: every attacker plus genuine users up to '
      f'{cfg["perm_cap"]:,}; mean of {cfg["perm_repeats"]} shuffles.')
    w('- **CLS attention rollout:** per layer 0.5 × (attention averaged over heads) + 0.5 × identity, rows '
      'renormalized, multiplied over the layers. The CLS row over the feature tokens, renormalized to 1, is '
      'averaged over the users of the held-out run. Rollout says where the CLS token reads from. It does not say '
      'which feature the decision needs; permutation importance does.\n')

    w('## The path\n')
    w('| Step | Features | What changed |')
    w('|---|---|---|')
    w('| Initial | 16 | count features (num_ones_scaled ... js_divergence_k), target features '
      '(overlap_anomalous_items_ratio, max/mean_item_freq_ratio), report shape (user_theoretical_deviation, '
      'support_entropy_scaled, max_support_value) |')
    w('| v2 | 14 | dropped k_theoretical_frequency_scaled, log_likelihood, wasserstein_distance_scaled, '
      'js_divergence_k (fixed functions of the user\'s count k); added block_projection, block_overlap |')
    w('| v3 | 4 | kept block_projection, block_overlap, one_deviation; added excess_share; per-run median/IQR on the '
      'first three |')
    w('| Current | 4 | the same four without the per-run median/IQR; one global z-score fitted on the training rows |\n')

    w('## 1. Correlation: which initial features repeat each other\n')
    w('![](correlation/redundancy_initial.png)\n')
    red = notes.get('redundant_pairs')
    if red is not None and len(red):
        w('Pairs with |Spearman ρ| ≥ 0.95 in at least 90% of the held-out runs where both vary '
          '(`tables/redundant_pairs.csv`):\n')
        w(fmt_table(red.head(25), ['feature_a', 'feature_b', 'mean_abs', 'share', 'runs'],
                    ['feature', 'feature', 'mean |ρ|', 'share of runs ≥ 0.95', 'runs']))
        w('')
    cs = notes.get('constant_share')
    if cs is not None and (cs > 0).any():
        w('Features that are constant within a run (no information in that run), share of held-out runs: ' +
          ', '.join(f'{f} {v:.0%}' for f, v in cs[cs > 0].sort_values(ascending=False).items()) + '.\n')
    for a in cfg['attacks']:
        w(f'![](correlation/label_{a}.png)\n')
        w(f'![](correlation/dataset_shift_{a}.png)\n')
    w('Left panel of the shift figures: how far the genuine users\' values move from one dataset to another '
      '(largest KS over the three dataset pairs). A feature that moves more between datasets than it separates '
      'attackers from genuine users (right panel) cannot be learned on two datasets and applied to the third.\n')

    w('## 2. XGBoost importance\n')
    g = notes.get('xgb_auc')
    if g is not None and len(g):
        for a in cfg['attacks']:
            w(f'![](xgboost/auc_{a}.png)\n')
        w('Test AUC, mean over the three test datasets; relative change = (cross − in-distribution) / '
          'in-distribution (`tables/xgb_auc_by_set.csv`):\n')
        t = g.copy()
        t['_o'] = (t.attack.map({a: i for i, a in enumerate(fa.ATTACKS)}) * 100
                   + t.protocol.map({P: i for i, P in enumerate(PROTO)}) * 10 + t.feature_set.map(SETS.index))
        t = t.sort_values('_o')
        t['protocol'] = t.protocol.map(PLABEL)
        t['attack'] = t.attack.map(ALABEL)
        t['feature_set'] = t.feature_set.map(SET_LABEL)
        t['relative_change_pct'] = t.relative_change_pct.map(lambda v: f'{v:+.1f}%')
        w(fmt_table(t, ['attack', 'protocol', 'feature_set', 'in_dist', 'cross', 'relative_change_pct'],
                    ['attack', 'protocol', 'feature set', 'AUC in-dist', 'AUC cross', 'relative change']))
        w('')
    top = notes.get('xgb_top')
    if top is not None and len(top):
        w('All twenty features in one model (`initial_plus`): the five largest mean permutation AUC drops over '
          'protocols and test datasets:\n')
        for (a, k), d in top.groupby(['attack', 'kind']):
            d = d.sort_values('perm_auc_drop', ascending=False).head(5)
            w(f'- **{ALABEL[a]}, {KLABEL[k]}:** ' + ', '.join(f'{r.feature} {r.perm_auc_drop:.3f}'
                                                            for r in d.itertuples()))
        w('')
    w('Figures per feature set: `xgboost/<kind>/<set>_<attack>.png` (total-gain share next to permutation AUC '
      'drop). Trees ignore any monotone rescaling of a feature, so the global z-score plays no role here; the '
      'per-run median/IQR does, because it rescales each run differently.\n')
    for k in fa.KINDS:
        for a in cfg['attacks']:
            p = os.path.join('xgboost', k, f'initial_{a}.png')
            if os.path.exists(os.path.join(out, p)):
                w(f'![]({p})\n')

    w('## 3. From overlap_anomalous_items_ratio and overlap_count to block_projection and block_overlap\n')
    w('**How the overlap features pick items.** An item is "anomalous" when its report count is above 1.5 times '
      'the count a uniform item distribution would give (n × p_binomial). overlap_count is the number of the '
      'user\'s reported items in that set; overlap_anomalous_items_ratio divides it by the user\'s number of '
      'reported items. Three things go wrong. The 1.5 threshold is fixed, while the shift a 5% attacker share puts '
      'on a target depends on ε and the protocol\'s p and q, so the targets may never cross it. The set also takes '
      'every genuinely popular item, so it encodes the dataset\'s popularity curve. And dividing by the number of '
      'reported items ties the ratio to the domain size.\n')
    w('**How the block step picks items.** Each item\'s report count gets a z-score against the binomial null. The '
      'top 16 items with z > 0 are candidates. The leading eigenvector of their off-diagonal co-occurrence '
      'covariance is the block: every fake user reports several targets together, while a genuine user holds one '
      'item, so the targets co-occur and popular items do not. block_projection is the user\'s centred candidate '
      'reports projected onto that eigenvector, divided by its standard deviation in the run. block_overlap is the '
      'share of the eigenvector\'s positive loading that the user reports. It is a weighted overlap count: weights '
      'from co-occurrence instead of a 0/1 "anomalous" flag, candidates by z-rank instead of a fixed ratio, '
      'normalized by the block\'s mass instead of the user\'s number of reports.\n')
    dg = notes.get('diag')
    if dg is not None and len(dg):
        tot = len(dg)
        w(f'**Measured on the {tot} held-out runs** (`tables/overlap_vs_block_selection.csv`):\n')
        w(f'- **Anomalous set:** median {dg.anomalous_items.median():.0f} items; it is empty in '
          f'{int((dg.anomalous_items == 0).sum())} runs. It holds all 10 targets in '
          f'{int((dg.targets_in_anomalous == 10).sum())} runs and no target in '
          f'{int((dg.targets_in_anomalous == 0).sum())}.')
        if 'genuine_with_overlap' in dg:
            w(f'- **Users with overlap_count > 0:** genuine median {dg.genuine_with_overlap.median():.1%}, attackers '
              f'median {dg.attackers_with_overlap.median():.1%}.')
        w(f'- **Block candidates:** all 10 targets among the 16 candidates in {int((dg.targets_in_candidates == 10).sum())} '
          f'of {tot} runs; median {dg.targets_in_candidates.median():.0f}.')
        if 'target_loading_share' in dg:
            w(f'- **Eigenvector loading on the targets:** median {dg.target_loading_share.median():.0%} of the '
              f'positive loading mass; lowest {dg.target_loading_share.min():.0%} '
              f'({", ".join(f"{PLABEL[r.protocol]} {r.dataset}" for r in dg.nsmallest(2, "target_loading_share").itertuples())}).')
        w('')
    for a in cfg['attacks']:
        for f in ('selection', 'separation', 'pair_transfer'):
            w(f'![](overlap_to_block/{f}_{a}.png)\n')
    w('Known limit of the block step (checked 2026-11-17 on HST-User, zipf): at β = 0.01 only some targets reach the '
      '16 candidates and the eigenvector becomes the popularity component, so the block features then score '
      'popularity. These runs are at β = 0.05.\n')

    w('## 4. FT-Transformer: CLS attention rollout and permutation importance\n')
    w('Cross-dataset first: models trained on two datasets and tested on the held-out run of the third. The '
      'in-distribution figures follow for comparison.\n')
    for kind in fa.KINDS:
        for fam, var, label in FAMILIES:
            for a in cfg['attacks']:
                p = os.path.join('ft', kind, f'{fam}_{var}_{a}.png')
                if os.path.exists(os.path.join(out, p)):
                    w(f'**{label}, {ALABEL[a]}, {KLABEL[kind]}**\n\n![]({p})\n')
    rc = notes.get('ft_rank')
    if rc is not None and len(rc):
        s = rc.groupby(['family', 'variant', 'measure', 'comparison']).spearman.agg(['median', 'min', 'size']
                                                                                   ).reset_index()
        w('Agreement of the importance ranking (Spearman ρ between the feature importance vectors of two models on '
          'the same protocol and test dataset; `tables/ft_rank_consistency.csv`):\n')
        w(fmt_table(s, ['family', 'variant', 'measure', 'comparison', 'median', 'min', 'size'],
                    ['family', 'variant', 'measure', 'comparison', 'median ρ', 'lowest ρ', 'pairs'], 2))
        w('')
    gg = notes.get('ft_group')
    if gg is not None and len(gg):
        w('Group permutation (both members shuffled together), mean AUC drop over protocols and test datasets '
          '(`tables/ft_group_importance_mean.csv`):\n')
        t = gg.copy()
        t['attack'] = t.attack.map(ALABEL)
        t['kind'] = t.kind.map(KLABEL)
        w(fmt_table(t, ['family', 'variant', 'attack', 'kind', 'group', 'perm_auc_drop'],
                    ['family', 'variant', 'attack', 'kind', 'group', 'AUC drop']))
        w('')
    fa_auc = notes.get('ft_auc')
    if fa_auc is not None and len(fa_auc) and 'relative_change_pct' in fa_auc:
        t = fa_auc.copy()
        t['attack'] = t.attack.map(ALABEL)
        t['protocol'] = t.protocol.map(PLABEL)
        t['relative_change_pct'] = t.relative_change_pct.map(lambda v: f'{v:+.1f}%' if np.isfinite(v) else '')
        w('FT-Transformer test AUC on these held-out runs, mean over test datasets (`tables/ft_auc.csv`):\n')
        w(fmt_table(t, ['family', 'variant', 'attack', 'protocol', 'in_dist', 'cross', 'relative_change_pct'],
                    ['family', 'variant', 'attack', 'protocol', 'AUC in-dist', 'AUC cross', 'relative change']))
        w('')

    w('## Caveats\n')
    w('- **HST-User sign leak.** The HST-User generator still counts a user\'s +1 signs instead of the support size '
      '(`attacks.py`, `HST_Users`). Count features of the initial set and of v2 on HST-User carry that leak, and '
      'support_entropy_scaled reads it. The four current features do not (checked 2026-11-15).')
    w('- **One run per cell.** Every importance value comes from one held-out run per protocol and test dataset.')
    w('- **Correlated features share importance.** Permuting one of two near-copies leaves the other in place, '
      'so both can show a small AUC drop. The group rows remove the whole family at once.')
    with open(os.path.join(out, 'README.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


def main(run_dir, out=OUT):
    cfg = fa.load_cfg(run_dir)
    tables = os.path.join(run_dir, 'tables')
    T = {}
    for name in ('correlation', 'label_signal', 'dataset_shift', 'xgb_metrics', 'xgb_importance',
                 'xgb_group_importance', 'ft_metrics', 'ft_importance', 'ft_group_importance', 'block_diagnostics'):
        p = os.path.join(tables, f'{name}.csv')
        T[name] = pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 1 else pd.DataFrame()
    os.makedirs(os.path.join(out, 'tables'), exist_ok=True)
    style.apply()
    notes = {}
    if not T['correlation'].empty:
        correlation_figures(T, out, notes)
    if not T['xgb_metrics'].empty:
        xgboost_figures(T, out, notes)
    ft_figures(T, out, notes)
    if not T['block_diagnostics'].empty:
        block_figures(T, out, notes)
    for name in ('xgb_metrics', 'ft_metrics', 'label_signal', 'block_candidates'):
        p = os.path.join(tables, f'{name}.csv')
        if os.path.exists(p):
            pd.read_csv(p).to_csv(os.path.join(out, 'tables', f'{name}.csv'), index=False)
    readme(run_dir, cfg, T, notes, out)
    print(f'wrote {out}')


if __name__ == '__main__':
    main(sys.argv[1], *(sys.argv[2:3] or []))
