"""Figures, tables and README of the feature analysis (attacker_detector/frequency_oracles/studies/feature_analysis/study.py), made locally from an
unpacked run directory:

    python scripts/plots/make_feature_analysis_figures.py results/feature_analysis [output directory] [--extra]

Output (default results/figures/frequency_oracle/feature_analysis/): four figures, every one with all twenty features
(the sixteen initial ones, overlap_count, block_projection, block_overlap, excess_share) and one panel per attack:
  correlation_in_dist.png   point-biserial r of every feature with the attacker label, within each dataset's run
  correlation_cross.png     the same r over the users of the other two datasets pooled (what a cross-dataset model
                            is trained on)
  xgboost_in_dist.png       XGBoost on all twenty features, trained and tested on the same dataset: total-gain share
                            and permutation AUC drop
  xgboost_cross.png         the same, trained on the other two datasets
  README.md, tables/*.csv   the numbers behind the figures
With --extra the earlier detailed set (feature-set comparison, overlap-to-block, FT-Transformer rollout, redundancy)
is also written, to <output directory>/extra/ with its own README.
Colours: Blues for magnitudes; coolwarm (grey midpoint) for signed values.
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
from attacker_detector.frequency_oracles.studies.feature_analysis import study as fa  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'figures', 'frequency_oracle', 'feature_analysis')
CURRENT4 = ['one_deviation', 'excess_share', 'block_projection', 'block_overlap']
FT_VARIANT = 'pooled_beta'        # the FT-Transformer shown in the attention figures (the baseline model)
PROTO = ['OUE', 'HST_User', 'OLH_User', 'OLH_Server', 'HST_Server']
PLABEL = {'OUE': 'OUE', 'HST_User': 'HST-User', 'OLH_User': 'OLH-User', 'OLH_Server': 'OLH-Server',
          'HST_Server': 'HST-Server'}
ALABEL = {'mga-a': 'MGA-A', 'apa': 'APA'}
KLABEL = {'cross': 'cross-dataset', 'in_dist': 'in-distribution'}
FAMILIES = [('v2', 'v2_14_features', '14-feature models'), ('current', 'fixed_beta', 'current four features, fixed β'),
            ('current', 'pooled_beta', 'current four features, pooled β')]
TITLE = 8        # font size of every figure and panel title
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


def heat(ax, M, rows, cols, title, cmap='Blues', vmin=0.0, vmax=None, fmt='{:.2f}', center=None, span=None,
         ylabels=True, cbar=True):
    M = np.asarray(M, dtype=float)
    finite = M[np.isfinite(M)]
    if center is not None:
        if span is None:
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
    ax.set_yticklabels(rows if ylabels else [], fontsize=7)
    ax.set_title(title, fontsize=TITLE)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
                light = frac > 0.6 if center is None else abs(v - center) > 0.6 * (vmax - center)
                ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=5,
                        color='white' if light else '#222222')
    if cbar:
        plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02).ax.tick_params(labelsize=6)
    return im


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
        fig.suptitle(f'Dataset shift and attacker signal per feature, {ALABEL[attack]}', fontsize=TITLE)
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
            ax.set_title(PLABEL[P], fontsize=TITLE)
            ax.grid(axis='x', visible=False)
        axs[0][0].set_ylabel('test AUC (mean over test datasets)')
        axs[0][0].legend(fontsize=7, loc='lower left')
        fig.suptitle(f'XGBoost test AUC per feature set, {ALABEL[attack]}', fontsize=TITLE)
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
                             f'(test: held-out run at ε=1, β=0.05, r\'=4)', fontsize=TITLE)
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
                             f'(test: held-out run at ε=1, β=0.05, r\'=4)', fontsize=TITLE)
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
            ax.set_title(title, fontsize=TITLE)
            ax.set_ylabel('items')
            ax.set_ylim(0, max(16, float(np.nanmax(a + b)) if len(a) else 16) * 1.08)
            ax.grid(axis='x', visible=False)
            for xi, (ai, bi) in enumerate(zip(a, b)):
                if ai + bi == 0:
                    ax.text(xi, 0.3, 'empty', ha='center', va='bottom', rotation=90, fontsize=6, color=style.MUTED)
        axs[0].legend(fontsize=7)
        fig.suptitle(f'Which items each feature family looks at, {ALABEL[attack]} (held-out runs, r = 10 targets)',
                     fontsize=TITLE)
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
        ax.set_title(f'Overlap pair vs block pair on their own, {ALABEL[attack]}', fontsize=TITLE)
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


def readme_extra(run_dir, cfg, T, notes, out):
    runs = fa.plan(cfg)
    n = runs[0]['n']
    L = []
    w = L.append
    w('# Feature analysis: from the sixteen initial features to the current four\n')
    w(f'Source: `{os.path.relpath(run_dir, ROOT)}/`. Built with `python scripts/plots/make_feature_analysis_figures.py '
      f'{os.path.relpath(run_dir, ROOT)}`. Method: `attacker_detector/frequency_oracles/studies/feature_analysis/study.py`; server launcher '
      '`scripts/frequency_oracles/run_feature_analysis.sh`.\n')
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
    has_v2 = any(k[0] == 'v2' for k in fam.index)
    missing = cfg.get('models_missing') or []
    w('- **FT-Transformer checkpoints** (read only, sha256 in `analysis_config.json`): ' +
      ', '.join(f'{v} {k[1]}' for k, v in fam.items()) + '. The current models are the fixed-β and pooled-β '
      'four-feature unscaled models of the threshold and scaling study and its OLH-User run. ' +
      ('The 14-feature models are the original roots (one global z-score of their dataset). No 14-feature model '
       'exists for OLH-User.' if has_v2 else
       f'**The 14-feature models are not in this run:** their {len(missing)} checkpoints or normalization files '
       'were not found on the server (`models_missing` in `analysis_config.json`), so section 4 covers the current '
       'four-feature models only. XGBoost on the 14 features (set v2) is in section 2.'))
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


# ------------------------------------------------------------------ the four figures
def cross_label_r(sig, diag):
    """Point-biserial r of every feature with the label over the users of the other two datasets pooled, per
    attack, protocol and held-out dataset. Exact, from each run's statistics: with p the attacker share of a run,
    cov(x, y) = p (1 - p) (attackers' mean - genuine mean), var(y) = p (1 - p), var(x) = cov^2 / (r^2 var(y));
    runs are then pooled through their means and second moments. nan: the feature is constant over the pooled users,
    or one run has cov = 0 with the feature varying (its variance cannot be recovered)."""
    size = diag[diag.role == 'heldout_test'].set_index(['attack', 'protocol', 'dataset'])[['n', 'attackers']]
    rows = []
    for (a, P, f), g in sig.groupby(['attack', 'protocol', 'feature']):
        st = {}
        for r in g.itertuples():
            n, att = size.loc[(a, P, r.dataset)]
            p = att / n
            cov = p * (1 - p) * (r.attackers_mean - r.genuine_mean)
            if r.constant:
                var = 0.0
            elif np.isfinite(r.point_biserial_r) and r.point_biserial_r != 0:
                var = (cov / r.point_biserial_r) ** 2 / (p * (1 - p))
            else:
                var = np.nan
            st[r.dataset] = (n, p, p * r.attackers_mean + (1 - p) * r.genuine_mean, cov, var)
        for D in st:
            other = [st[d] for d in st if d != D]
            if len(other) < 2:
                continue
            w = np.array([o[0] for o in other], float)
            w /= w.sum()
            py, mx, cov, var = (np.array([o[i] for o in other]) for i in (1, 2, 3, 4))
            c = float(w @ (cov + mx * py) - (w @ mx) * (w @ py))
            vx = float(w @ (var + mx ** 2) - (w @ mx) ** 2)
            vy = float((w @ py) * (1 - w @ py))
            scale = max(1.0, float(np.abs(mx).max())) ** 2
            rows.append({'attack': a, 'protocol': P, 'dataset': D, 'feature': f,
                         'r': c / np.sqrt(vx * vy) if np.isfinite(vx) and vx > 1e-18 * scale else np.nan})
    return pd.DataFrame(rows)


def attack_grid(title, panels, attacks, colsets, rows, path):
    """One figure: a row of panels per measure, a column per attack. panels: [(label, {attack: matrix}, heat
    keywords)]; one colour bar per row."""
    width = [len(colsets[a]) for a in attacks]
    fig, axs = plt.subplots(len(panels), len(attacks), squeeze=False, layout='constrained', width_ratios=width,
                            figsize=(2.2 + 0.47 * sum(width), 0.9 + (1.0 + 0.25 * len(rows)) * len(panels)))
    for i, (label, mats, kw) in enumerate(panels):
        for j, a in enumerate(attacks):
            im = heat(axs[i][j], mats[a], rows, colsets[a], ALABEL[a] + (f': {label}' if label else ''),
                      ylabels=j == 0, cbar=False, **kw)
            if i < len(panels) - 1:
                axs[i][j].set_xticklabels([])
        fig.colorbar(im, ax=list(axs[i]), fraction=0.012, pad=0.01).ax.tick_params(labelsize=6)
    fig.suptitle(title, fontsize=TITLE)
    save(fig, path)


def main_figures(T, cfg, out, notes):
    """The four figures: label correlation and XGBoost importance, in-distribution and cross-dataset, all twenty
    features, one panel per attack."""
    rows = fa.CORR_FEATURES
    sig, imp, met = T['label_signal'], T['xgb_importance'], T['xgb_metrics']
    attacks = [a for a in cfg['attacks'] if (sig.attack == a).any()]
    colsets = {a: cols_of(sig, a) for a in attacks}
    if not sig.empty:
        r = pd.concat([sig.assign(kind='in_dist', r=sig.point_biserial_r)[['attack', 'protocol', 'dataset', 'feature', 'kind', 'r']],
                       cross_label_r(sig, T['block_diagnostics']).assign(kind='cross')], ignore_index=True)
        r.to_csv(os.path.join(out, 'tables', 'label_correlation.csv'), index=False)
        notes['label_r'] = r
        notes['constant_share'] = sig.groupby('feature').constant.mean()
        span = float(np.nanmax(np.abs(r.r)))
        for kind, what in (('in_dist', "in-distribution: within each dataset's held-out run"),
                           ('cross', 'cross-dataset: users of the other two datasets pooled (axis: the held-out dataset)')):
            d = r[r.kind == kind]
            mats = {a: matrix(d[d.attack == a], rows, colsets[a], 'r') for a in attacks}
            attack_grid(f'Correlation of each feature with the attacker label (point-biserial r), {what}. Grey: constant.',
                        [('', mats, dict(cmap='coolwarm', center=0.0, span=span))], attacks, colsets, rows,
                        os.path.join(out, f'correlation_{kind}.png'))
    x = imp[imp.feature_set == 'initial_plus'] if not imp.empty else imp
    if len(x):
        x[['attack', 'protocol', 'dataset', 'kind', 'feature', 'total_gain', 'perm_auc_drop', 'perm_auc_drop_sd']].to_csv(
            os.path.join(out, 'tables', 'xgb_importance_all_features.csv'), index=False)
        vmax = float(x.perm_auc_drop.max())
        for kind, what in (('in_dist', 'in-distribution (trained and tested on the same dataset)'),
                           ('cross', 'cross-dataset (trained on the other two datasets; axis: the test dataset)')):
            d = x[x.kind == kind]
            panels = [(lab, {a: matrix(d[d.attack == a], rows, colsets[a], col) for a in attacks}, kw)
                      for lab, col, kw in (('total-gain share', 'total_gain', dict(vmax=1.0)),
                                           ('permutation importance (AUC drop)', 'perm_auc_drop', dict(vmax=vmax)))]
            attack_grid(f'XGBoost on all {len(rows)} features, {what}', panels, attacks, colsets, rows,
                        os.path.join(out, f'xgboost_{kind}.png'))
        g = (met[met.feature_set == 'initial_plus'].groupby(['attack', 'protocol', 'kind']).auc.mean().unstack('kind')
             .reset_index())
        g['relative_change_pct'] = 100 * (g['cross'] - g['in_dist']) / g['in_dist']
        g.to_csv(os.path.join(out, 'tables', 'xgb_auc_all_features.csv'), index=False)
        notes['xgb_auc'] = g
        notes['xgb_top'] = x.groupby(['attack', 'kind', 'feature'])[['total_gain', 'perm_auc_drop']].mean().reset_index()
    ft = T['ft_importance']
    ft = ft[(ft.family == 'current')] if not ft.empty else ft
    if len(ft):
        ft[['variant', 'attack', 'protocol', 'dataset', 'kind', 'feature', 'rollout_all', 'rollout_attackers',
            'rollout_genuine', 'perm_auc_drop', 'perm_auc_drop_sd']].to_csv(
            os.path.join(out, 'tables', 'ft_attention_importance.csv'), index=False)
        notes['ft'] = ft
        f = ft[ft.variant == FT_VARIANT]
        fsets = {a: cols_of(f, a) for a in attacks}
        vr, vp = float(f.rollout_all.max()), float(f.perm_auc_drop.max())
        for kind, what in (('in_dist', 'within-source (trained on the test dataset)'),
                           ('cross', 'cross-source (trained on the other two datasets; axis: the test dataset)')):
            d = f[f.kind == kind]
            panels = [(lab, {a: matrix(d[d.attack == a], CURRENT4, fsets[a], col) for a in attacks}, kw)
                      for lab, col, kw in (('attention rollout share', 'rollout_all', dict(vmax=vr)),
                                           ('permutation importance (AUC drop)', 'perm_auc_drop', dict(vmax=vp)))]
            attack_grid(f'FT-Transformer (pooled β) on the four features, {what}', panels, attacks, fsets, CURRENT4,
                        os.path.join(out, f'attention_{kind}.png'))


def story(T, notes, w):
    """The analysis in the order of the paper's story, with this run's numbers and where the data qualifies it."""
    r, x, ft = notes.get('label_r'), notes.get('xgb_top'), notes.get('ft')
    w('## Summary\n')
    w('The detector started from sixteen per-user features (`FEATURE_NAMES`, '
      '`attacker_detector/frequency_oracles/generation/features.py`). Four candidate features were analysed with them: overlap_count, '
      'block_projection, block_overlap and excess_share; all twenty appear in sections 1 and 2.\n')
    if r is not None:
        m = r.assign(a=r.r.abs())
        m['rank'] = m.groupby(['attack', 'protocol', 'dataset', 'kind']).a.rank(ascending=False)
        g = m[m.kind == 'in_dist'].groupby(['attack', 'feature'])[['a', 'rank']].mean()
        v = lambda a, f, c='a': g.loc[(a, f), c] if (a, f) in g.index else np.nan
        gm = g.loc['mga-a'].a.sort_values(ascending=False)
        second = [f for f in gm.index if f != 'excess_share'][0]
        w(f'1. **Linear relationship with the label (section 1).** Pearson r between each feature and the attacker '
          f'label (point-biserial), over every protocol and dataset. Under MGA-A, excess_share has the largest mean '
          f'|r| of the twenty ({v("mga-a", "excess_share"):.3f}, {second} {gm[second]:.3f} next; mean rank '
          f'{v("mga-a", "excess_share", "rank"):.1f}). '
          f'Under APA it carries almost no linear signal (|r| {v("apa", "excess_share"):.3f}); there the block pair '
          f'leads (block_projection {v("apa", "block_projection"):.3f}, block_overlap {v("apa", "block_overlap"):.3f}).')
    if x is not None:
        q = x[x.kind == 'in_dist'].set_index(['attack', 'feature']).perm_auc_drop
        v = lambda a, f: q.get((a, f), np.nan)
        w(f'2. **Non-linear importance (section 2).** XGBoost on all twenty features. Permutation AUC drop: '
          f'one_deviation {v("mga-a", "one_deviation"):.3f} under MGA-A (largest of the twenty), '
          f'{v("apa", "one_deviation"):.3f} under APA; block_overlap {v("mga-a", "block_overlap"):.3f} / '
          f'{v("apa", "block_overlap"):.3f} and block_projection {v("mga-a", "block_projection"):.3f} / '
          f'{v("apa", "block_projection"):.3f} (MGA-A / APA; the two largest under APA). excess_share gets almost no '
          f'tree importance ({v("mga-a", "excess_share"):.3f} / {v("apa", "excess_share"):.3f}): its count '
          f'information is also in one_deviation, which the trees split on, so it is the linear and one_deviation '
          f'the non-linear view of the same channel.')
    if ft is not None and len(ft):
        k = ft.pivot_table(index=['variant', 'attack', 'protocol', 'dataset', 'feature'], columns='kind',
                           values='rollout_all').reset_index().dropna()
        cc = k.groupby(['variant', 'attack', 'protocol', 'dataset'])[['in_dist', 'cross']].apply(
            lambda t: float(np.corrcoef(t.in_dist, t.cross)[0, 1]))
        d = (k.in_dist - k.cross).abs()
        notes['ft_consistency'] = {'r_mean': float(cc.mean()), 'r_min': float(cc.min()), 'n': int(len(cc)),
                                   'diff_mean': float(d.mean()), 'diff_max': float(d.max())}
        p = ft[ft.variant == FT_VARIANT].groupby(['attack', 'kind', 'feature']).rollout_all.mean()
        v = lambda a, kd, f: p.get((a, kd, f), np.nan)
        w(f'3. **Attention importance, within-source and cross-source (section 3).** The four features through the '
          f'FT-Transformer. The rollout shares of a within-source and a cross-source model agree: correlation of the '
          f'four shares {cc.mean():.2f} on average (lowest {cc.min():.2f}), mean absolute difference '
          f'{d.mean():.3f}. Pooled β, MGA-A: excess_share {v("mga-a", "in_dist", "excess_share"):.2f} within / '
          f'{v("mga-a", "cross", "excess_share"):.2f} cross; APA: block_projection + block_overlap '
          f'{v("apa", "in_dist", "block_projection") + v("apa", "in_dist", "block_overlap"):.2f} / '
          f'{v("apa", "cross", "block_projection") + v("apa", "cross", "block_overlap"):.2f}.')
    w('')
    w('Where the data qualifies the summary: the strong linear signal of excess_share and the strong tree importance '
      'of one_deviation hold under MGA-A, not under APA, where the block pair carries both. In the FT-Transformer the '
      'count channel goes through excess_share instead: one_deviation keeps a rollout share of 0.12 to 0.19 but its '
      'permutation AUC drop is about 0 (section 3). The overlap features are constant at the default point (ε = 1), '
      'so they get no importance anywhere.\n')


def readme(run_dir, cfg, T, notes, out):
    runs = fa.plan(cfg)
    rows = fa.CORR_FEATURES
    L = []
    w = L.append
    rel = os.path.relpath(run_dir, ROOT)
    w('# Feature analysis: from the feature candidates to the four features\n')
    w(f'Source: `{rel}/`. Built with `python scripts/plots/make_feature_analysis_figures.py {rel}`. Method: '
      '`attacker_detector/frequency_oracles/studies/feature_analysis/study.py`; server launcher `scripts/frequency_oracles/run_feature_analysis.sh`.\n')
    story(T, notes, w)
    w('## What was run\n')
    att = ', '.join(f'{ALABEL[a]} ({", ".join(PLABEL[P] for P in cfg["protocols"][a])})' for a in cfg['attacks'])
    w(f'- **Runs.** Per attack, protocol and dataset ({", ".join(cfg["datasets"])}): one training run and one held-out '
      f'run at the default point (ε = 1, β = 0.05, r = 10 targets, r\' = 4), {runs[0]["n"]:,} users each. Attacks and '
      f'protocols: {att}. HST-Server has no APA in the generator.')
    w(f'- **Features ({len(rows)}):** {", ".join(rows)}. Sections 1 and 2 show all of them; section 3 the '
      'four features of the current models.')
    w('- **In-distribution / cross-dataset.** Correlation: in-distribution = point-biserial r between the feature and '
      'the attacker label over the users of one dataset\'s held-out run; cross-dataset = the same r over the users of '
      'the other two datasets\' held-out runs pooled, which is what a cross-dataset model is trained on (computed '
      'exactly from each run\'s r, class means and attacker share). XGBoost: in-distribution = trained on the '
      'dataset\'s training run; cross-dataset = trained on the other two datasets; both tested on every user of the '
      'held-out run. Training rows: every attacker plus as many genuine users.')
    w('- **XGBoost importance.** Total-gain share (each feature\'s share of the loss reduction over all splits) and '
      f'permutation importance: AUC drop on the held-out run when the feature is shuffled across users (every '
      f'attacker plus genuine users up to {cfg["perm_cap"]:,} rows; mean of {cfg["perm_repeats"]} shuffles).\n')

    w('## 1. Correlation with the label\n')
    w('![](correlation_in_dist.png)\n')
    w('![](correlation_cross.png)\n')
    r = notes.get('label_r')
    if r is not None:
        t = r.assign(a=r.r.abs()).groupby(['attack', 'kind', 'feature']).a.mean().unstack('kind').reset_index()
        t['relative_change_pct'] = 100 * (t['cross'] - t['in_dist']) / t['in_dist']
        w('Mean absolute r over protocols and datasets; relative change = (cross − in-distribution) / in-distribution '
          '(`tables/label_correlation.csv` has every cell):\n')
        for a in cfg['attacks']:
            d = t[t.attack == a].set_index('feature').reindex(rows).reset_index()
            d['relative_change_pct'] = d.relative_change_pct.map(lambda v: f'{v:+.1f}%' if np.isfinite(v) else '')
            w(f'**{ALABEL[a]}**\n')
            w(fmt_table(d, ['feature', 'in_dist', 'cross', 'relative_change_pct'],
                        ['feature', 'mean abs. r, in-dist', 'mean abs. r, cross', 'relative change']))
            w('')
    cs = notes.get('constant_share')
    if cs is not None and (cs > 0).any():
        w('Features that are constant within a run (grey in the in-distribution figure), share of held-out runs: ' +
          ', '.join(f'{f} {v:.0%}' for f, v in cs[cs > 0].sort_values(ascending=False).items()) + '.\n')

    w('## 2. XGBoost importance\n')
    w('![](xgboost_in_dist.png)\n')
    w('![](xgboost_cross.png)\n')
    top = notes.get('xgb_top')
    if top is not None and len(top):
        w('The five largest mean permutation AUC drops over protocols and test datasets '
          '(`tables/xgb_importance_all_features.csv` has every cell):\n')
        for a in cfg['attacks']:
            for k in ('in_dist', 'cross'):
                d = top[(top.attack == a) & (top.kind == k)].sort_values('perm_auc_drop', ascending=False).head(5)
                w(f'- **{ALABEL[a]}, {KLABEL[k]}:** ' + ', '.join(f'{x.feature} {x.perm_auc_drop:.3f}'
                                                                for x in d.itertuples()))
        w('')
    g = notes.get('xgb_auc')
    if g is not None and len(g):
        t = g.copy()
        t['_o'] = t.attack.map({a: i for i, a in enumerate(cfg['attacks'])}) * 10 + t.protocol.map(PROTO.index)
        t = t.sort_values('_o')
        t['protocol'], t['attack'] = t.protocol.map(PLABEL), t.attack.map(ALABEL)
        t['relative_change_pct'] = t.relative_change_pct.map(lambda v: f'{v:+.1f}%')
        w('Test AUC of the model on all features, mean over the three test datasets (`tables/xgb_auc_all_features.csv`):\n')
        w(fmt_table(t, ['attack', 'protocol', 'in_dist', 'cross', 'relative_change_pct'],
                    ['attack', 'protocol', 'AUC in-dist', 'AUC cross', 'relative change']))
        w('')

    ft = notes.get('ft')
    if ft is not None and len(ft):
        w('## 3. Attention importance of the four features, within-source and cross-source\n')
        w('FT-Transformer models on the four features (one_deviation, excess_share, block_projection, block_overlap, '
          'unscaled, one global z-score), the models of the threshold and scaling study (and of the OLH-User run). '
          '**Attention rollout share**: attention rollout to the CLS token (0.5 attention + 0.5 identity per layer, '
          'multiplied over the layers), the share each feature token gets, mean over the held-out users. '
          '**Permutation importance**: AUC drop on the held-out run when the feature is shuffled across users. '
          'Within-source = trained on the test dataset; cross-source = trained on the other two datasets. The figures '
          'show the pooled-β models; the tables have fixed β as well (`tables/ft_attention_importance.csv` has every cell).\n')
        w('![](attention_in_dist.png)\n')
        w('![](attention_cross.png)\n')
        for col, lab in (('rollout_all', 'Attention rollout share'), ('perm_auc_drop', 'Permutation AUC drop')):
            t = ft.groupby(['variant', 'attack', 'kind', 'feature'])[col].mean().unstack('feature').reset_index()
            t['model'] = [f'{"Pooled β" if v == "pooled_beta" else "Fixed β"}, {ALABEL[a]}, '
                          f'{"within-source" if k == "in_dist" else "cross-source"}' for v, a, k in zip(t.variant, t.attack, t.kind)]
            t = t.sort_values(['variant', 'attack', 'kind'], ascending=[False, False, False])
            w(f'**{lab}, mean over protocols and test datasets**\n')
            w(fmt_table(t, ['model'] + CURRENT4, ['model'] + CURRENT4))
            w('')
        c = notes.get('ft_consistency')
        if c is not None:
            w(f'**Consistency.** Per model variant, attack, protocol and test dataset, the correlation between the four '
              f'rollout shares of the within-source and of the cross-source model: mean {c["r_mean"]:.2f}, lowest '
              f'{c["r_min"]:.2f} ({c["n"]} pairs); mean absolute difference of a share {c["diff_mean"]:.3f}, largest '
              f'{c["diff_max"]:.3f}.\n')

    w('## Caveats\n')
    w('- **HST-User sign leak.** The HST-User generator still counts a user\'s +1 signs instead of the support size '
      '(`attacks.py`, `HST_Users`). The count features of the initial sixteen carry that leak on HST-User, and '
      'support_entropy_scaled reads it. block_projection, block_overlap, one_deviation and excess_share do not '
      '(checked 2026-11-15).')
    w('- **One run per cell.** Every value comes from one held-out run per protocol and dataset.')
    w('- **Correlated features share importance.** Permuting one of two near-copies leaves the other in place, so '
      'both can show a small AUC drop; the gain share goes to whichever copy the trees split on.')
    w('- **Correlation is linear and per feature.** A feature with r near 0 can still matter to a tree through a '
      'threshold or together with another feature; compare with the permutation panel.\n')
    w('The earlier detailed set (feature-set comparison, overlap-to-block, FT-Transformer rollout, redundancy) is '
      'written to `extra/` with `--extra`.')
    with open(os.path.join(out, 'README.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


def main(run_dir, out=OUT, extra=False):
    cfg = fa.load_cfg(run_dir)
    if not os.path.isdir(cfg.get('design_dir') or ''):      # a run made on the server: its designs are this repository's
        cfg['design_dir'] = fa.DESIGN_DIR
    tables = os.path.join(run_dir, 'tables')
    T = {}
    for name in ('correlation', 'label_signal', 'dataset_shift', 'xgb_metrics', 'xgb_importance',
                 'xgb_group_importance', 'ft_metrics', 'ft_importance', 'ft_group_importance', 'block_diagnostics'):
        p = os.path.join(tables, f'{name}.csv')
        T[name] = pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 1 else pd.DataFrame()
    os.makedirs(os.path.join(out, 'tables'), exist_ok=True)
    style.apply()
    notes = {}
    main_figures(T, cfg, out, notes)
    readme(run_dir, cfg, T, notes, out)
    print(f'wrote {out}')
    if extra:
        extra_figures(run_dir, cfg, T, os.path.join(out, 'extra'))


def extra_figures(run_dir, cfg, T, out):
    tables = os.path.join(run_dir, 'tables')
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
    readme_extra(run_dir, cfg, T, notes, out)
    print(f'wrote {out}')


if __name__ == '__main__':
    argv = [a for a in sys.argv[1:] if a != '--extra']
    main(argv[0], *argv[1:2], extra='--extra' in sys.argv)
