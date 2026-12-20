"""Feature analysis on the frequency oracles: how the detector's input went from the sixteen initial features
to the current four, measured on the same simulated LDP runs.

Feature sets (columns of attacker_detector/frequency_oracles/generation/features.py unless noted):
  initial        the sixteen initial features (FEATURE_NAMES)
  initial_plus   those sixteen plus overlap_count, block_projection, block_overlap and excess_share: every
                 feature the detector ever had, ranked together
  v2             twelve of the sixteen plus block_projection and block_overlap (FEATURE_NAMES_V2): the four
                 analytic k-features dropped, the two target-block features added
  v3_per_run     block_projection, block_overlap, one_deviation centred on the run's median and divided by its
                 IQR, plus excess_share (apply_feature_set_v3)
  current        block_projection, block_overlap, one_deviation as the extractor gives them (no per-run
                 median/IQR) and excess_share: the input of the models of the MSE threshold and scaling study
  overlap_pair   overlap_anomalous_items_ratio and overlap_count
  block_pair     block_projection and block_overlap
overlap_count is the number of the user's reported items whose report count is above 1.5 times the count a
uniform item distribution would give (the "anomalous" items); overlap_anomalous_items_ratio is that count over
the user's number of reported items. The extractor computes the count and keeps only the ratio.

Runs: per attack, protocol and dataset, the threshold and scaling study's training run (train_source,
replicate 0) and held-out run (heldout_test) at the default point (epsilon 1, beta 0.05, r 10, r' 4), simulated
again from its reference designs with the same seeds (same true items and targets, fresh LDP noise). With
--train-grid source_beta every source-beta configuration of the design gets its training run (the fixed-beta
models' training grid). Protocols: OUE, HST-User, OLH-User, OLH-Server, HST-Server (MGA-A only: the generator
has no APA for HST-Server).

Stages (one run directory, results/feature_analysis by default; existing results are only read):
  init         create the run directory, find the FT-Transformer checkpoints (sha256 recorded), check the
               planned seeds against the threshold and scaling study's plan
  plan         list the runs
  simulate     simulate the runs; store every feature column, the labels and the target-block diagnostics
  correlation  feature-feature correlation (Pearson, Spearman) and feature-label signal (point-biserial r,
               AUC, KS) per held-out run; shift of each feature's genuine-user distribution between datasets
  xgboost      per attack, protocol, test dataset, in-distribution / cross-dataset and feature set: XGBoost
               trained on the training runs (attackers plus as many genuine users), scored on the held-out run:
               AUC, F1, gain importance, permutation importance (AUC drop), grouped permutation importance
  attention    FT-Transformer checkpoints on the held-out runs: CLS attention rollout and permutation
               importance (AUC drop). 14-feature models of the original roots (global z-score of their dataset)
               and the current four-feature models (fixed beta and pooled beta) of the threshold and scaling
               study and its OLH-User run; cross-dataset and in-distribution
  table        collect everything into <run dir>/tables/*.csv

Driver: scripts/frequency_oracles/run_feature_analysis.sh. Figures and README: scripts/plots/make_feature_analysis_figures.py.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from attacker_detector.frequency_oracles.analysis import igr
from attacker_detector import reference_beta as refbeta
from attacker_detector.paths import REPO_ROOT
from attacker_detector.frequency_oracles.generation.features import FEATURE_NAMES, FEATURE_NAMES_V2

ROOT = REPO_ROOT
MARKER = 'analysis_config.json'
DATASETS = ('zipf', 'emoji', 'fire')
ATTACKS = ('mga-a', 'apa')
PROTOCOLS = {'mga-a': ('OUE', 'HST_User', 'OLH_User', 'OLH_Server', 'HST_Server'),
             'apa': ('OUE', 'HST_User', 'OLH_User', 'OLH_Server')}
KINDS = ('cross', 'in_dist')
ROLES = ('train_source', 'heldout_test')
DESIGN_DIR = os.path.join(ROOT, 'scripts', 'threshold_scaling_study', 'reference', 'designs')
DESIGN_ROOT = {'mga-a': 'oat_v3_n500k', 'apa': 'oat_apa_n500k'}          # design roots of the main study
OLH_USER_ROOT = {'mga-a': 'olh_user_mga-a', 'apa': 'olh_user_apa'}       # and of its OLH-User run
BASE_SEED = 42                                                          # threshold and scaling study base_seed
DEFAULT_KEYS = ('epsilon', 'attacker_ratio', 'target_set_size', 'splits')

# ------------------------------------------------------------------------------------------
# feature columns and sets
# ------------------------------------------------------------------------------------------

INITIAL = list(FEATURE_NAMES)
ANALYTIC = [f for f in INITIAL if f not in FEATURE_NAMES_V2]    # the four k-features v2 dropped
V2 = list(FEATURE_NAMES_V2)
CURRENT = ['block_projection', 'block_overlap', 'one_deviation', 'excess_share']
RUN_SCALED = ['block_projection_run', 'block_overlap_run', 'one_deviation_run', 'excess_share']
COLUMNS = INITIAL + ['overlap_count', 'block_projection', 'block_overlap', 'excess_share',
                     'block_projection_run', 'block_overlap_run', 'one_deviation_run']
# within one run the per-run median/IQR is an affine map, so the *_run columns have the same within-run
# correlation as their unscaled columns and are left out of the correlation stage
CORR_FEATURES = INITIAL + ['overlap_count', 'block_projection', 'block_overlap', 'excess_share']

FEATURE_SETS = {
    'initial': INITIAL,
    'initial_plus': INITIAL + ['overlap_count', 'block_projection', 'block_overlap', 'excess_share'],
    'v2': V2,
    'v3_per_run': RUN_SCALED,
    'current': CURRENT,
    'overlap_pair': ['overlap_anomalous_items_ratio', 'overlap_count'],
    'block_pair': ['block_projection', 'block_overlap'],
}
SET_NOTES = {
    'initial': 'the sixteen initial features',
    'initial_plus': 'the sixteen plus overlap_count, block_projection, block_overlap, excess_share',
    'v2': 'twelve of the sixteen plus block_projection, block_overlap (the 14-feature models)',
    'v3_per_run': 'block_projection, block_overlap, one_deviation with per-run median/IQR, excess_share',
    'current': 'block_projection, block_overlap, one_deviation, excess_share, no per-run median/IQR',
    'overlap_pair': 'overlap_anomalous_items_ratio, overlap_count',
    'block_pair': 'block_projection, block_overlap',
}
# feature families for grouped permutation (the user-facing grouping A / B / C plus the block features);
# a group is permuted as one block of columns, so features that carry the same information are removed together
GROUPS = {
    'count': ['num_ones_scaled', 'one_deviation', 'k_discrepancy_scaled', 'k_observed_frequency_scaled',
              'k_theoretical_frequency_scaled', 'freq_ratio', 'is_anomalous_k', 'log_likelihood',
              'wasserstein_distance_scaled', 'js_divergence_k', 'excess_share', 'one_deviation_run'],
    'target_items': ['overlap_anomalous_items_ratio', 'overlap_count', 'max_item_freq_ratio',
                     'mean_item_freq_ratio'],
    'report_shape': ['user_theoretical_deviation', 'support_entropy_scaled', 'max_support_value'],
    'block': ['block_projection', 'block_overlap', 'block_projection_run', 'block_overlap_run'],
}
XGB_PARAMS = {'n_estimators': 400, 'max_depth': 6, 'learning_rate': 0.1, 'subsample': 0.8,
              'colsample_bytree': 1.0, 'min_child_weight': 1.0, 'tree_method': 'hist',
              'eval_metric': 'logloss', 'early_stopping_rounds': 30}
# the current four-feature models (threshold and scaling study variants), short label
CURRENT_VARIANTS = {'fixed_beta__four_features_unscaled': 'fixed_beta',
                    'pooled_beta__four_features_unscaled': 'pooled_beta'}
V2_VARIANT = 'v2_14_features'


def say(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def _read(path):
    with open(path) as f:
        return json.load(f)


def cell(dataset, protocol, kind='in_dist'):
    """Model directory name of the original roots and the threshold and scaling study."""
    D = dataset.capitalize()
    return f'{D}_{protocol}' if kind == 'in_dist' else f'{protocol}_{D}_test'


def train_datasets(cfg, kind, dataset):
    return [dataset] if kind == 'in_dist' else [d for d in cfg['datasets'] if d != dataset]


def groups_of(features):
    """Feature groups of a feature set with at least two members (a one-member group is its single
    permutation)."""
    out = {}
    for g, members in GROUPS.items():
        m = [f for f in features if f in members]
        if len(m) >= 2:
            out[g] = m
    return out


def _git():
    try:
        rev = subprocess.run(['git', '-C', ROOT, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', ROOT, 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True).stdout.strip()
        return {'commit': rev, 'uncommitted_changes': bool(dirty)}
    except OSError:
        return {'commit': None}


# ------------------------------------------------------------------------------------------
# plan
# ------------------------------------------------------------------------------------------

def design_of(cfg, attack, protocol):
    root = OLH_USER_ROOT[attack] if protocol == 'OLH_User' else DESIGN_ROOT[attack]
    return root, os.path.join(cfg.get('design_dir') or DESIGN_DIR, root, f'design_{protocol}.json')


def _is_default(g, defaults):
    return all(math.isclose(float(g[k]), float(defaults[k]), abs_tol=1e-9) for k in DEFAULT_KEYS)


def plan(cfg):
    """Every run of the analysis: per attack, protocol and dataset the held-out run at the default point and
    the training run(s), with the threshold and scaling study's seeds."""
    from attacker_detector.frequency_oracles.config import DATASET_CONFIGS
    from attacker_detector.frequency_oracles.generation.design import ATTACK_H_AO, _oat_seed
    runs = []
    for attack in cfg['attacks']:
        for P in cfg['protocols'][attack]:
            root, path = design_of(cfg, attack, P)
            design = _read(path)
            base = int(design.get('seed') or BASE_SEED)
            defaults = design['defaults']
            src = float(defaults['attacker_ratio'])
            for D in cfg['datasets']:
                rows = [g for g in design['runs'] if g['dataset_type'] == D]
                n_default = sum(_is_default(g, defaults) for g in rows)
                if n_default != 1:
                    raise RuntimeError(f'{path}: {n_default} default-point configurations for {D}')
                for g in rows:
                    default = _is_default(g, defaults)
                    at_src = math.isclose(float(g['attacker_ratio']), src, abs_tol=1e-9)
                    reps = []
                    if default:
                        reps.append(('heldout_test', int(g.get('train', 0))))      # first held-out replicate
                    if default or (cfg['train_grid'] == 'source_beta' and at_src):
                        reps += [('train_source', j) for j in range(int(g.get('train', 1)))]
                    for role, rep in reps:
                        runs.append({
                            'attack': attack, 'design_root': root, 'role': role, 'dataset_type': D, 'protocol': P,
                            'epsilon': g['epsilon'], 'attacker_ratio': g['attacker_ratio'],
                            'target_set_size': g['target_set_size'], 'splits': g['splits'], 'replicate': rep,
                            'default_point': default, 'n': int(cfg.get('n') or design['n']),
                            'domain': DATASET_CONFIGS[D]['domain'], 'h_ao': ATTACK_H_AO[attack],
                            'block_candidates': int(design.get('block_candidates', 16)),
                            'seed': _oat_seed(base, D, P, g['epsilon'], g['attacker_ratio'], g['target_set_size'],
                                              g['splits'], rep)})
    order = {r: i for i, r in enumerate(ROLES)}
    runs.sort(key=lambda r: (order[r['role']], r['attack'], r['protocol'], r['dataset_type'],
                             float(r['epsilon']), int(r['splits'])))
    return runs


def runs_of(cfg, attack, role, protocol, datasets):
    return [r for r in plan(cfg) if r['attack'] == attack and r['role'] == role and r['protocol'] == protocol
            and r['dataset_type'] in datasets]


def heldout_run(cfg, attack, protocol, dataset):
    rs = runs_of(cfg, attack, 'heldout_test', protocol, [dataset])
    if len(rs) != 1:
        raise RuntimeError(f'{len(rs)} held-out runs planned for {attack} {protocol} {dataset}')
    return rs[0]


def run_path(cfg, run):
    return os.path.join(cfg['run_dir'], 'runs', run['attack'], run['role'],
                        igr.cell_name(run['dataset_type'], run['protocol']), igr.run_tag(run) + '.npz')


def seed_check(cfg, runs):
    """Planned seeds against the plans of the threshold and scaling study runs (same designs, same seeds)."""
    from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st

    def key(r, root):
        return (root, r['role'], r['protocol'], r['dataset_type'], round(float(r['epsilon']), 9),
                round(float(r['attacker_ratio']), 9), int(r['splits']), int(r['replicate']))
    out = {}
    for ts_run in cfg['ts_runs']:
        try:
            tcfg = st.load_cfg(ts_run)
            for root, rc in tcfg['roots'].items():      # design paths of another machine -> the repository copy
                rc['design'] = {P: p if os.path.exists(p) else
                                os.path.join(cfg.get('design_dir') or DESIGN_DIR, root, os.path.basename(p))
                                for P, p in rc['design'].items()}
            ts = {key(r, r['root']): int(r['seed']) for r in st.plan(tcfg)}
        except Exception as e:                  # e.g. design paths of another machine
            out[ts_run] = f'not checked: {e}'
            continue
        same = [r for r in runs if ts.get(key(r, r['design_root'])) == int(r['seed'])]
        diff = [r for r in runs if key(r, r['design_root']) in ts and ts[key(r, r['design_root'])] != int(r['seed'])]
        out[ts_run] = {'same_seed': len(same), 'different_seed': len(diff)}
        if diff:
            raise SystemExit(f'{len(diff)} planned runs have another seed than in {ts_run} '
                             f'(first: {diff[0]["protocol"]} {diff[0]["dataset_type"]} {diff[0]["role"]})')
    return out


# ------------------------------------------------------------------------------------------
# simulation: every feature column of one run plus the target-block diagnostics
# ------------------------------------------------------------------------------------------

def analytic_columns(one_list, run):
    """The four analytic k-features of the initial set, as the extractor computes them for feature set v1."""
    from attacker_detector.frequency_oracles.generation import features as F
    from attacker_detector.frequency_oracles.protocols import theory
    d = int(run['domain'])
    p_binomial = theory.p_binomial(run['protocol'], float(run['epsilon']), d)
    table, k_index, _ = F._k_lookup_table(np.asarray(one_list, dtype=np.float64), d, p_binomial,
                                          with_analytic=True)
    return {name: table[name][k_index] for name in ANALYTIC}


def item_diagnostics(support, run, targets, X, labels, block_candidates, cols):
    """overlap_count of every user and what the overlap features and the block features select in this run.

    The anomalous items and the block step are computed as attacker_detector/frequency_oracles/generation/features.py
    computes them; the recomputed block_projection / block_overlap and overlap ratio are compared with the
    extractor's columns (cols), so the diagnostics describe the features the detector saw."""
    from attacker_detector.frequency_oracles.generation import features as F
    from attacker_detector.frequency_oracles.protocols import theory
    n, d = support.shape
    p_binomial = theory.p_binomial(run['protocol'], float(run['epsilon']), d)
    chunks = F._row_chunks(n, d)
    reported_counts = np.zeros(d, dtype=np.float64)
    for a, b in chunks:
        S = np.asarray(support[a:b], dtype=np.float64)
        reported_counts = F._add_rows(reported_counts, (S > 0).astype(np.float64))
    ratio = reported_counts / (n * p_binomial + 1e-10)
    anomalous = ratio > F.ANOMALY_THRESHOLD
    overlap_count = np.empty(n, dtype=np.float64)
    num_reported = np.empty(n, dtype=np.float64)
    for a, b in chunks:
        R = np.asarray(support[a:b]) > 0
        overlap_count[a:b] = (R & anomalous).sum(axis=1)
        num_reported[a:b] = R.sum(axis=1)
    ratio_dev = float(np.abs(overlap_count / (num_reported + 1e-10) - cols['overlap_anomalous_items_ratio']).max())

    targets = np.asarray(targets, dtype=np.int64)
    is_target = np.zeros(d, dtype=bool)
    is_target[targets] = True
    labels = np.asarray(labels)
    n_gen = int((labels == 0).sum())
    genuine_first = bool((labels[:n_gen] == 0).all())         # every generator puts the genuine users first
    true_items = np.asarray(X[:n_gen], dtype=np.int64) if genuine_first else None
    true_freq = np.bincount(true_items, minlength=d)[:d] / max(n_gen, 1) if genuine_first else np.full(d, np.nan)
    pop_rank = np.empty(d, dtype=np.int64)
    pop_rank[np.argsort(-true_freq, kind='stable')] = np.arange(1, d + 1)

    null_sd = math.sqrt(max(n * p_binomial * (1.0 - p_binomial), 1e-12))
    z = (reported_counts - n * p_binomial) / null_sd
    order_all = np.argsort(-z)
    order = order_all[:block_candidates]
    cand = order[z[order] > 0]
    z_rank = np.empty(d, dtype=np.int64)
    z_rank[order_all] = np.arange(1, d + 1)
    nt_anom = anomalous & ~is_target
    diag = {
        'n': int(n), 'domain': int(d), 'attackers': int((labels == 1).sum()), 'r': int(len(targets)),
        'p_binomial': float(p_binomial), 'anomaly_threshold': float(F.ANOMALY_THRESHOLD),
        'anomalous_items': int(anomalous.sum()),
        'targets_in_anomalous': int(anomalous[targets].sum()),
        'nontarget_anomalous_items': int(nt_anom.sum()),
        'nontarget_anomalous_true_mass': float(true_freq[nt_anom].sum()),
        'nontarget_anomalous_median_popularity_rank': (float(np.median(pop_rank[nt_anom])) if nt_anom.any()
                                                       else None),
        'genuine_true_item_anomalous': (float(np.mean(anomalous[true_items])) if genuine_first else None),
        'genuine_with_overlap': float(np.mean(overlap_count[labels == 0] > 0)),
        'attackers_with_overlap': float(np.mean(overlap_count[labels == 1] > 0)),
        'genuine_overlap_count_mean': float(overlap_count[labels == 0].mean()),
        'attackers_overlap_count_mean': float(overlap_count[labels == 1].mean()),
        'genuine_reported_mean': float(num_reported[labels == 0].mean()),
        'attackers_reported_mean': float(num_reported[labels == 1].mean()),
        'target_frequency_ratio': ratio[targets].tolist(),
        'target_z_rank': z_rank[targets].tolist(),
        'block_candidates_max': int(block_candidates),
        'block_candidates': int(len(cand)),
        'targets_in_candidates': int(is_target[cand].sum()),
        'overlap_ratio_check_max_abs_diff': ratio_dev,
    }
    if len(cand) >= 2:
        Xs = (np.asarray(support[:, cand], dtype=np.float64) > 0).astype(np.float64)
        Xc = Xs - Xs.mean(axis=0)
        cov = Xc.T @ Xc / n
        np.fill_diagonal(cov, 0.0)
        w, vecs = np.linalg.eigh(cov)
        v = vecs[:, -1]
        if v.sum() < 0:
            v = -v
        proj = Xc @ v
        sd = proj.std()
        bp = proj / sd if sd > 1e-12 else np.zeros(n)
        v_pos = np.clip(v, 0.0, None)
        mass = v_pos.sum()
        bo = Xs @ v_pos / mass if mass > 1e-12 else np.zeros(n)
        block_dev = float(max(np.abs(bp - cols['block_projection']).max(), np.abs(bo - cols['block_overlap']).max()))
        tgt = is_target[cand]
        diag.update({
            'target_loading_share': float(v_pos[tgt].sum() / mass) if mass > 1e-12 else None,
            'eigenvalue_top': float(w[-1]), 'eigenvalue_second': float(w[-2]),
            'candidates': [{'item': int(c), 'target': bool(is_target[c]), 'z': float(z[c]),
                            'frequency_ratio': float(ratio[c]), 'anomalous': bool(anomalous[c]),
                            'loading': float(v[i]), 'true_frequency': float(true_freq[c]),
                            'popularity_rank': int(pop_rank[c])} for i, c in enumerate(cand)],
            'block_check_max_abs_diff': block_dev,
        })
        if block_dev > 1e-4:
            raise RuntimeError(f'block features not reproduced (max abs diff {block_dev:.2e})')
    if ratio_dev > 1e-6:
        raise RuntimeError(f'overlap ratio not reproduced (max abs diff {ratio_dev:.2e})')
    return overlap_count, diag


def simulate_run(run, processors=4):
    """One LDP run -> (n, len(COLUMNS)) float32 feature matrix, labels (int8), diagnostics."""
    from attacker_detector.frequency_oracles.generation.features import extract_user_level_features_diffstats_style
    X, targets, support, labels, _, one_list = igr.simulate(run, processors)
    n, d = len(labels), int(run['domain'])
    labels = np.asarray(labels).astype(np.int8)
    v2 = np.asarray(extract_user_level_features_diffstats_style(
        support_list=support, one_list=one_list, epsilon=float(run['epsilon']), protocol=run['protocol'],
        domain=d, n=n, feature_set='v2', block_candidates=int(run['block_candidates'])), dtype=np.float64)
    cols = {name: v2[:, j] for j, name in enumerate(V2)}
    cols.update(analytic_columns(one_list, run))
    cols['overlap_count'], diag = item_diagnostics(support, run, targets, X, labels, int(run['block_candidates']),
                                                   cols)
    del support
    v3 = igr.v3_features(v2, run, labels)          # per-run median/IQR on three columns, then excess_share
    cols.update({'block_projection_run': v3[:, 0], 'block_overlap_run': v3[:, 1], 'one_deviation_run': v3[:, 2],
                 'excess_share': v3[:, 3]})
    return np.column_stack([cols[c] for c in COLUMNS]).astype(np.float32), labels, diag


def save_run(path, feats, labels, run, diag):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    refbeta._write_json(path[:-4] + '.diag.json', {'run': run, **diag})
    tmp = f'{path}.{os.getpid()}.tmp.npz'
    np.savez(tmp, X=feats, labels=labels, columns=np.asarray(COLUMNS),
             run=json.dumps(run, default=refbeta._jsonable))
    os.replace(tmp, path)


def load_run(cfg, run):
    path = run_path(cfg, run)
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} is missing; run the simulate stage first')
    with np.load(path, allow_pickle=False) as z:
        if list(z['columns']) != COLUMNS:
            raise RuntimeError(f'{path}: stored columns differ from COLUMNS')
        stored = json.loads(str(z['run']))
        if int(stored['seed']) != int(run['seed']) or stored['role'] != run['role']:
            raise RuntimeError(f'{path} does not hold the planned run')
        return {'X': z['X'], 'labels': z['labels'].astype(np.int8), 'run': stored}


# ------------------------------------------------------------------------------------------
# shared scoring helpers
# ------------------------------------------------------------------------------------------

def scores(y, s, cut):
    """AUC, average precision and the flags score > cut."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    f = s > cut
    tp, fp, fn = int((f & (y == 1)).sum()), int((f & (y == 0)).sum()), int((~f & (y == 1)).sum())
    return {'auc': float(roc_auc_score(y, s)), 'average_precision': float(average_precision_score(y, s)),
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            'precision': tp / (tp + fp) if tp + fp else 0.0, 'recall': tp / (tp + fn) if tp + fn else 0.0,
            'flagged_share': float(f.mean())}


def balanced_rows(labels, rng):
    """Every attacker of a run plus as many genuine users drawn at random (50/50 training rows)."""
    att, gen = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    return np.sort(np.concatenate([att, rng.choice(gen, min(len(gen), len(att)), replace=False)]))


def test_subsample(labels, cap, seed):
    """Rows for permutation importance: every attacker plus genuine users drawn at random up to cap rows
    (AUC does not depend on the class share)."""
    if cap is None or len(labels) <= cap:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    att, gen = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    k = min(len(gen), max(cap - len(att), 0))
    return np.sort(np.concatenate([att, rng.choice(gen, k, replace=False)]))


def permutation_importance(score_fn, X, y, names, groups, repeats, seed):
    """AUC drop when a column (or a group of columns, rows permuted jointly) is shuffled across users.
    Returns base AUC, {feature: (mean, sd)}, {group: (mean, sd)}."""
    from sklearn.metrics import roc_auc_score
    base = float(roc_auc_score(y, score_fn(X)))
    rng = np.random.default_rng(seed)
    Z = np.array(X, copy=True)

    def drop(cols):
        out = []
        for _ in range(repeats):
            keep = Z[:, cols].copy()
            Z[:, cols] = Z[rng.permutation(len(Z))][:, cols]
            out.append(base - float(roc_auc_score(y, score_fn(Z))))
            Z[:, cols] = keep
        return float(np.mean(out)), float(np.std(out))
    single = {name: drop([j]) for j, name in enumerate(names)}
    grouped = {g: drop([names.index(m) for m in members]) for g, members in groups.items()}
    return base, single, grouped


# ------------------------------------------------------------------------------------------
# correlation
# ------------------------------------------------------------------------------------------

def corr_matrix(M):
    """Pearson correlation of the columns of M; nan for a column that is constant."""
    M = np.asarray(M, dtype=np.float64)
    C = M - M.mean(axis=0)
    sd = np.sqrt((C ** 2).mean(axis=0))
    ok = sd > 1e-12 * np.maximum(1.0, np.abs(M).max(axis=0))
    C[:, ok] /= sd[ok]
    R = C.T @ C / len(M)
    R[~ok, :] = np.nan
    R[:, ~ok] = np.nan
    np.fill_diagonal(R, np.where(ok, 1.0, np.nan))
    return np.clip(R, -1.0, 1.0)


def cmd_correlation(args):
    from scipy.stats import ks_2samp, rankdata
    from sklearn.metrics import roc_auc_score
    cfg = load_cfg(args.run_dir)
    idx = [COLUMNS.index(f) for f in CORR_FEATURES]
    names = CORR_FEATURES + ['label']
    pairs, signal, shift = [], [], []
    rng = np.random.default_rng(0)
    for attack in cfg['attacks']:
        for P in cfg['protocols'][attack]:
            gen_sample, att_sample = {}, {}
            for D in cfg['datasets']:
                t0 = time.time()
                u = load_run(cfg, heldout_run(cfg, attack, P, D))
                X = u['X'][:, idx].astype(np.float64)
                y = u['labels'].astype(np.float64)
                M = np.column_stack([X, y])
                for method, R in (('pearson', corr_matrix(M)), ('spearman', corr_matrix(rankdata(M, axis=0)))):
                    for i in range(len(names)):
                        for j in range(i + 1, len(names)):
                            pairs.append((attack, P, D, method, names[i], names[j], R[i, j]))
                yi = u['labels'] == 1
                for j, f in enumerate(CORR_FEATURES):
                    x = X[:, j]
                    const = np.ptp(x) <= 1e-12 * max(1.0, np.abs(x).max())
                    signal.append({'attack': attack, 'protocol': P, 'dataset': D, 'feature': f,
                                   'point_biserial_r': float(corr_matrix(np.column_stack([x, y]))[0, 1]),
                                   'auc': 0.5 if const else float(roc_auc_score(yi, x)),
                                   'ks_attackers_vs_genuine': float(ks_2samp(x[yi], x[~yi]).statistic),
                                   'genuine_mean': float(x[~yi].mean()), 'attackers_mean': float(x[yi].mean()),
                                   'genuine_median': float(np.median(x[~yi])),
                                   'attackers_median': float(np.median(x[yi])), 'constant': bool(const)})
                g, a = np.flatnonzero(~yi), np.flatnonzero(yi)
                gen_sample[D] = X[rng.choice(g, min(len(g), args.shift_sample), replace=False)]
                att_sample[D] = X[rng.choice(a, min(len(a), args.shift_sample), replace=False)]
                say(f'correlation {attack} {P} {D}: {len(y):,} users, {time.time() - t0:.0f}s')
            ds = list(gen_sample)
            for j, f in enumerate(CORR_FEATURES):
                for i1 in range(len(ds)):
                    for i2 in range(i1 + 1, len(ds)):
                        shift.append({'attack': attack, 'protocol': P, 'feature': f,
                                      'dataset_a': ds[i1], 'dataset_b': ds[i2],
                                      'ks_genuine': float(ks_2samp(gen_sample[ds[i1]][:, j],
                                                                   gen_sample[ds[i2]][:, j]).statistic),
                                      'ks_attackers': float(ks_2samp(att_sample[ds[i1]][:, j],
                                                                     att_sample[ds[i2]][:, j]).statistic)})
    out = os.path.join(cfg['run_dir'], 'tables')
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(pairs, columns=['attack', 'protocol', 'dataset', 'method', 'feature_a', 'feature_b', 'r']
                 ).to_csv(os.path.join(out, 'correlation.csv'), index=False)
    pd.DataFrame(signal).to_csv(os.path.join(out, 'label_signal.csv'), index=False)
    pd.DataFrame(shift).to_csv(os.path.join(out, 'dataset_shift.csv'), index=False)
    say(f'correlation: {len(pairs):,} pairs, {len(signal)} feature-label rows, {len(shift)} shift rows -> {out}')
    return 0


# ------------------------------------------------------------------------------------------
# XGBoost
# ------------------------------------------------------------------------------------------

def xgb_jobs(cfg):
    return [(a, P, D, k) for a in cfg['attacks'] for P in cfg['protocols'][a] for D in cfg['datasets'] for k in KINDS]


def xgb_path(cfg, attack, protocol, dataset, kind):
    return os.path.join(cfg['run_dir'], 'xgboost', attack, kind, cell(dataset, protocol, kind) + '.json')


def xgb_job(cfg, attack, P, D, kind, threads):
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier
    tr_runs = runs_of(cfg, attack, 'train_source', P, train_datasets(cfg, kind, D))
    te_run = heldout_run(cfg, attack, P, D)
    Xs, ys = [], []
    for r in tr_runs:
        u = load_run(cfg, r)
        rows = balanced_rows(u['labels'], np.random.default_rng(int(r['seed'])))
        Xs.append(u['X'][rows])
        ys.append(u['labels'][rows])
    Xtr, ytr = np.concatenate(Xs), np.concatenate(ys).astype(int)
    te = load_run(cfg, te_run)
    Xte, yte = te['X'], te['labels'].astype(int)
    sub = test_subsample(yte, cfg['perm_cap'], int(te_run['seed']))
    seed = int(te_run['seed']) % (2 ** 31)
    params = {**XGB_PARAMS, **(cfg.get('xgb_params') or {})}
    rec = {'attack': attack, 'protocol': P, 'dataset': D, 'kind': kind,
           'train_datasets': train_datasets(cfg, kind, D),
           'train_runs': [{'dataset_type': r['dataset_type'], 'epsilon': r['epsilon'], 'splits': r['splits'],
                           'seed': r['seed']} for r in tr_runs],
           'train_rows': int(len(ytr)), 'train_attackers': int(ytr.sum()),
           'test_run_seed': int(te_run['seed']), 'test_users': int(len(yte)), 'test_attackers': int(yte.sum()),
           'permutation_rows': int(len(sub)), 'permutation_repeats': int(cfg['perm_repeats']),
           'params': params, 'sets': {}}
    for name, feats in FEATURE_SETS.items():
        t0 = time.time()
        idx = [COLUMNS.index(f) for f in feats]
        Xa, Xv, ya, yv = train_test_split(Xtr[:, idx], ytr, test_size=0.1, stratify=ytr, random_state=seed)
        clf = XGBClassifier(**params, n_jobs=threads, random_state=seed)
        clf.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)

        def proba(Z):
            return clf.predict_proba(Z)[:, 1]
        met = scores(yte, proba(Xte[:, idx]), 0.5)
        booster = clf.get_booster()
        imp = {}
        for t in ('gain', 'total_gain', 'weight'):
            sc = booster.get_score(importance_type=t)
            v = np.array([sc.get(f'f{j}', 0.0) for j in range(len(feats))], dtype=np.float64)
            imp[t] = (v / v.sum() if v.sum() > 0 else v).tolist()
        base, single, grouped = permutation_importance(proba, Xte[sub][:, idx], yte[sub], feats, groups_of(feats),
                                                       cfg['perm_repeats'], seed)
        rec['sets'][name] = {'features': feats, **met, 'permutation_base_auc': base,
                             'best_iteration': int(getattr(clf, 'best_iteration', -1) or -1),
                             'importance': {f: {**{t: imp[t][j] for t in imp},
                                                'perm_auc_drop': single[f][0], 'perm_auc_drop_sd': single[f][1]}
                                            for j, f in enumerate(feats)},
                             'group_importance': {g: {'members': groups_of(feats)[g], 'perm_auc_drop': v[0],
                                                      'perm_auc_drop_sd': v[1]} for g, v in grouped.items()},
                             'seconds': round(time.time() - t0, 1)}
        say(f'  {attack} {kind} {cell(D, P, kind)} {name}: AUC {met["auc"]:.3f} F1 {met["f1"]:.3f} '
            f'({time.time() - t0:.0f}s)')
    return rec


def cmd_xgboost(args):
    cfg = load_cfg(args.run_dir)
    jobs = xgb_jobs(cfg)[args.shard::args.num_shards]
    say(f'xgboost shard {args.shard}/{args.num_shards}: {len(jobs)} jobs, {args.threads} threads each')
    failed = 0
    for i, (a, P, D, k) in enumerate(jobs, 1):
        path = xgb_path(cfg, a, P, D, k)
        if os.path.exists(path):
            say(f'[{i}/{len(jobs)}] {a} {k} {cell(D, P, k)} (done)')
            continue
        try:
            say(f'[{i}/{len(jobs)}] {a} {k} {cell(D, P, k)}')
            rec = xgb_job(cfg, a, P, D, k, args.threads)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            refbeta._write_json(path, rec)
        except Exception as e:
            import traceback
            failed += 1
            say(f'[{i}/{len(jobs)}] {a} {k} {cell(D, P, k)} FAILED: {e}\n{traceback.format_exc()}')
    say(f'xgboost shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


# ------------------------------------------------------------------------------------------
# FT-Transformer: CLS attention rollout and permutation importance
# ------------------------------------------------------------------------------------------

def forward_with_attention(model, x):
    """FTTransformer.forward with each block's attention weights kept (mean over heads): (logits, [(B, T, T)])."""
    import torch
    h = torch.cat([model.cls_token.expand(x.shape[0], -1, -1), model.tokenizer(x)], dim=1)
    atts = []
    for blk in model.blocks:
        normed = blk.norm_attn(h)
        out, w = blk.attention(normed, normed, normed, need_weights=True, average_attn_weights=True)
        h = h + blk.dropout_attn(out)
        h = h + blk.dropout_ffn(blk.ffn(blk.norm_ffn(h)))
        atts.append(w)
    return model.head(h[:, 0, :]).reshape(-1), atts


def rollout(atts):
    """Attention rollout (Abnar and Zuidema 2020): per layer 0.5 A + 0.5 I for the residual path, rows
    renormalized, multiplied from the first layer up; the CLS row over the feature tokens, renormalized to 1."""
    import torch
    T = atts[0].shape[-1]
    eye = torch.eye(T, device=atts[0].device, dtype=atts[0].dtype)
    R = eye.expand(atts[0].shape[0], T, T)
    for A in atts:
        A = 0.5 * A + 0.5 * eye
        A = A / A.sum(dim=-1, keepdim=True)
        R = A @ R
    c = R[:, 0, 1:]
    return c / c.sum(dim=-1, keepdim=True)


def ft_attention(model, X, device, batch=16_384):
    """Logits, rollout and last-layer CLS attention (feature tokens, renormalized) of every row of X."""
    import torch
    n, k = X.shape
    logits = np.empty(n, dtype=np.float32)
    roll = np.empty((n, k), dtype=np.float32)
    last = np.empty((n, k), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, n, batch):
            x = torch.from_numpy(np.ascontiguousarray(X[a:a + batch])).to(device)
            lg, atts = forward_with_attention(model, x)
            if a == 0:                       # the re-implemented forward pass is the model's
                ref = model(x).reshape(-1)
                dev = float((ref - lg).abs().max())
                if dev > 1e-4 * max(1.0, float(ref.abs().max())):
                    raise RuntimeError(f'forward_with_attention differs from the model by {dev:.2e}')
            logits[a:a + len(x)] = lg.cpu().numpy()
            roll[a:a + len(x)] = rollout(atts).cpu().numpy()
            c = atts[-1][:, 0, 1:]
            last[a:a + len(x)] = (c / c.sum(dim=-1, keepdim=True)).cpu().numpy()
    return logits, roll, last


def find_models(cfg):
    """FT-Transformer checkpoints analysed: (found, missing). 14-feature models of the original roots (input =
    the 14 extractor columns z-scored with their dataset's norm_stats.json) and the current four-feature models
    of the threshold and scaling study runs (input = the four unscaled columns z-scored with scaler.json)."""
    found, missing, seen = [], [], set()
    for attack in cfg['attacks']:
        root, data = (cfg.get('v2_roots') or {}).get(attack), (cfg.get('v2_data') or {}).get(attack)
        if not root:
            continue
        for P in cfg['protocols'][attack]:
            if P == 'OLH_User':                      # no 14-feature model was trained for OLH-User
                continue
            norm_path = os.path.join(data or '', P, 'norm_stats.json')
            norm = _read(norm_path) if os.path.exists(norm_path) else None
            if norm is not None and list(norm.get('feature_names', [])) != V2:
                missing.append(f'{norm_path}: columns are not the 14 features')
                norm = None
            for D in cfg['datasets']:
                for kind in KINDS:
                    d = os.path.join(root, kind, cell(D, P, kind))
                    if not os.path.exists(os.path.join(d, 'model.pt')):
                        missing.append(os.path.join(d, 'model.pt'))
                        continue
                    if norm is None:
                        missing.append(norm_path)
                        continue
                    found.append({'family': 'v2', 'variant': V2_VARIANT, 'attack': attack, 'protocol': P,
                                  'dataset': D, 'kind': kind, 'dir': d, 'features': V2,
                                  'norm': {'mean': norm['mean'], 'std': norm['std']}, 'norm_source': norm_path,
                                  'ft_spec': dict(igr.FT_SPEC)})
    for ts_run in cfg.get('ts_runs') or []:
        tcfg = _read(os.path.join(ts_run, 'study_config.json'))
        for root, rc in tcfg['roots'].items():
            attack = rc['attack']
            if attack not in cfg['attacks']:
                continue
            for P in rc['protocols']:
                if P not in cfg['protocols'][attack]:
                    continue
                for variant, short in CURRENT_VARIANTS.items():
                    spec = tcfg['trained_variants'].get(variant)
                    if not spec:
                        continue
                    if list(spec['features']) != CURRENT or spec.get('source') != 'raw':
                        missing.append(f'{ts_run} {variant}: not the four unscaled features')
                        continue
                    ft_spec = {**igr.FT_SPEC, **{k: v for k, v in (spec.get('train') or {}).items()
                                                 if k in igr.FT_SPEC}}
                    for D in cfg['datasets']:
                        for kind in KINDS:
                            d = os.path.join(ts_run, 'variants', variant, root, kind, cell(D, P, kind))
                            key = (short, attack, P, D, kind)
                            if key in seen:
                                continue
                            if not all(os.path.exists(os.path.join(d, f)) for f in ('model.pt', 'scaler.json')):
                                missing.append(os.path.join(d, 'model.pt'))
                                continue
                            sc = refbeta.load_scaler(d)
                            if list(sc['feature_names']) != CURRENT:
                                missing.append(f'{d}: scaler columns differ')
                                continue
                            seen.add(key)
                            found.append({'family': 'current', 'variant': short, 'attack': attack, 'protocol': P,
                                          'dataset': D, 'kind': kind, 'dir': d, 'features': CURRENT,
                                          'norm': {'mean': sc['mean'], 'std': sc['std']},
                                          'norm_source': os.path.join(d, 'scaler.json'), 'ft_spec': ft_spec,
                                          'ts_run': ts_run, 'ts_variant': variant, 'ts_root': root})
    for m in found:
        m['sha256'] = refbeta.file_sha256(os.path.join(m['dir'], 'model.pt'))
    return found, missing


def ft_path(cfg, m):
    return os.path.join(cfg['run_dir'], 'attention', f"{m['family']}__{m['variant']}", m['attack'], m['kind'],
                        cell(m['dataset'], m['protocol'], m['kind']) + '.json')


def ft_job(cfg, m, device):
    import torch
    path = os.path.join(m['dir'], 'model.pt')
    if refbeta.file_sha256(path) != m['sha256']:
        raise RuntimeError(f'{path} changed since init')
    ck = torch.load(path, map_location='cpu')
    model = igr.build_ft(len(m['features']), m['ft_spec'],
                         ck['model_state_dict'] if 'model_state_dict' in ck else ck, device)
    run = heldout_run(cfg, m['attack'], m['protocol'], m['dataset'])
    u = load_run(cfg, run)
    y = u['labels'].astype(int)
    cols = [COLUMNS.index(f) for f in m['features']]
    X = ((u['X'][:, cols].astype(np.float64) - np.asarray(m['norm']['mean'])) / np.asarray(m['norm']['std'])
         ).astype(np.float32)
    logits, roll, last = ft_attention(model, X, device)
    att = y == 1
    sub = test_subsample(y, cfg['perm_cap'], int(run['seed']))

    def score_fn(Z):
        return igr.ft_logits(model, np.ascontiguousarray(Z, dtype=np.float32), device)
    base, single, grouped = permutation_importance(score_fn, X[sub], y[sub], m['features'], groups_of(m['features']),
                                                   cfg['perm_repeats'], int(run['seed']) % (2 ** 31))
    g = groups_of(m['features'])
    return {**{k: m[k] for k in ('family', 'variant', 'attack', 'protocol', 'dataset', 'kind', 'dir', 'sha256',
                                 'norm_source')},
            'test_run_seed': int(run['seed']), 'test_users': int(len(y)), 'test_attackers': int(att.sum()),
            'permutation_rows': int(len(sub)), 'permutation_repeats': int(cfg['perm_repeats']),
            **scores(y, logits, 0.0), 'permutation_base_auc': base,
            'importance': {f: {'rollout_all': float(roll[:, j].mean()),
                               'rollout_attackers': float(roll[att, j].mean()),
                               'rollout_genuine': float(roll[~att, j].mean()),
                               'last_layer_cls_all': float(last[:, j].mean()),
                               'perm_auc_drop': single[f][0], 'perm_auc_drop_sd': single[f][1]}
                           for j, f in enumerate(m['features'])},
            'group_importance': {k: {'members': g[k], 'perm_auc_drop': v[0], 'perm_auc_drop_sd': v[1]}
                                 for k, v in grouped.items()}}


def cmd_attention(args):
    import torch
    cfg = load_cfg(args.run_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    jobs = cfg['models'][args.shard::args.num_shards]
    say(f'attention shard {args.shard}/{args.num_shards}: {len(jobs)} models on {device}')
    failed = 0
    for i, m in enumerate(jobs, 1):
        path = ft_path(cfg, m)
        desc = f"[{i}/{len(jobs)}] {m['family']} {m['variant']} {m['attack']} {m['kind']} " \
               f"{cell(m['dataset'], m['protocol'], m['kind'])}"
        if os.path.exists(path):
            say(f'{desc} (done)')
            continue
        try:
            t0 = time.time()
            rec = ft_job(cfg, m, device)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            refbeta._write_json(path, rec)
            top = max(rec['importance'], key=lambda f: rec['importance'][f]['perm_auc_drop'])
            say(f"{desc}: AUC {rec['auc']:.3f} F1 {rec['f1']:.3f}, largest AUC drop {top} "
                f"{rec['importance'][top]['perm_auc_drop']:.3f} ({time.time() - t0:.0f}s)")
        except Exception as e:
            import traceback
            failed += 1
            say(f'{desc} FAILED: {e}\n{traceback.format_exc()}')
    say(f'attention shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


# ------------------------------------------------------------------------------------------
# tables
# ------------------------------------------------------------------------------------------

def _json_files(base):
    for dirpath, _, files in os.walk(base):
        for f in sorted(files):
            if f.endswith('.json') and '.tmp' not in f:
                yield os.path.join(dirpath, f)


def cmd_table(args):
    cfg = load_cfg(args.run_dir)
    out = os.path.join(cfg['run_dir'], 'tables')
    os.makedirs(out, exist_ok=True)
    keys = ('attack', 'protocol', 'dataset', 'kind')
    met, imp, grp = [], [], []
    for p in _json_files(os.path.join(cfg['run_dir'], 'xgboost')):
        rec = _read(p)
        for name, s in rec['sets'].items():
            base = {**{k: rec[k] for k in keys}, 'feature_set': name}
            met.append({**base, **{k: s[k] for k in ('auc', 'average_precision', 'f1', 'precision', 'recall',
                                                     'flagged_share', 'permutation_base_auc', 'best_iteration')},
                        'train_rows': rec['train_rows'], 'train_datasets': '+'.join(rec['train_datasets'])})
            imp += [{**base, 'feature': f, **v} for f, v in s['importance'].items()]
            grp += [{**base, 'group': g, 'members': '+'.join(v['members']), 'perm_auc_drop': v['perm_auc_drop'],
                     'perm_auc_drop_sd': v['perm_auc_drop_sd']} for g, v in s['group_importance'].items()]
    for name, rows in (('xgb_metrics', met), ('xgb_importance', imp), ('xgb_group_importance', grp)):
        pd.DataFrame(rows).to_csv(os.path.join(out, f'{name}.csv'), index=False)
    met, imp, grp = [], [], []
    for p in _json_files(os.path.join(cfg['run_dir'], 'attention')):
        rec = _read(p)
        base = {k: rec[k] for k in ('family', 'variant') + keys}
        met.append({**base, **{k: rec[k] for k in ('auc', 'average_precision', 'f1', 'precision', 'recall',
                                                   'flagged_share', 'permutation_base_auc')},
                    'test_users': rec['test_users'], 'test_attackers': rec['test_attackers']})
        imp += [{**base, 'feature': f, **v} for f, v in rec['importance'].items()]
        grp += [{**base, 'group': g, 'members': '+'.join(v['members']), 'perm_auc_drop': v['perm_auc_drop'],
                 'perm_auc_drop_sd': v['perm_auc_drop_sd']} for g, v in rec['group_importance'].items()]
    for name, rows in (('ft_metrics', met), ('ft_importance', imp), ('ft_group_importance', grp)):
        pd.DataFrame(rows).to_csv(os.path.join(out, f'{name}.csv'), index=False)
    diag, cands = [], []
    for r in plan(cfg):
        p = run_path(cfg, r)[:-4] + '.diag.json'
        if not os.path.exists(p):
            continue
        d = _read(p)
        flat = {k: v for k, v in d.items() if not isinstance(v, (list, dict))}
        flat.update({'attack': r['attack'], 'protocol': r['protocol'], 'dataset': r['dataset_type'],
                     'role': r['role'], 'epsilon': r['epsilon'], 'splits': r['splits'], 'seed': r['seed'],
                     'target_z_rank_max': max(d['target_z_rank']),
                     'target_frequency_ratio_min': min(d['target_frequency_ratio'])})
        diag.append(flat)
        cands += [{'attack': r['attack'], 'protocol': r['protocol'], 'dataset': r['dataset_type'], 'role': r['role'],
                   'epsilon': r['epsilon'], 'splits': r['splits'], **c} for c in d.get('candidates', [])]
    pd.DataFrame(diag).to_csv(os.path.join(out, 'block_diagnostics.csv'), index=False)
    pd.DataFrame(cands).to_csv(os.path.join(out, 'block_candidates.csv'), index=False)
    say(f'table: {out} ({len(os.listdir(out))} files)')
    return 0


# ------------------------------------------------------------------------------------------
# configuration
# ------------------------------------------------------------------------------------------

def load_cfg(run_dir):
    path = os.path.join(run_dir, MARKER)
    if not os.path.exists(path):
        raise SystemExit(f'{run_dir} is not a run directory of the feature analysis (no {MARKER}); run init first')
    cfg = _read(path)
    cfg['run_dir'] = run_dir
    return cfg


def _pairs(items, what):
    out = {}
    for it in items or []:
        if '=' not in it:
            raise SystemExit(f'{what}: expected attack=path, got {it!r}')
        k, v = it.split('=', 1)
        if k not in ATTACKS:
            raise SystemExit(f'{what}: unknown attack {k!r}')
        out[k] = os.path.abspath(v) if v else ''
    return out


def cmd_init(args):
    run_dir = args.run_dir
    if os.path.exists(run_dir):
        raise SystemExit(f'{run_dir} already exists; continue it with its own stages, or choose another directory')
    attacks = [a for a in ATTACKS if a in (args.attacks or ATTACKS)]
    protocols = {a: [P for P in PROTOCOLS[a] if not args.protocols or P in args.protocols] for a in attacks}
    cfg = {'analysis': 'feature_analysis', 'created': time.strftime('%F %T'), 'git': _git(),
           'command': ' '.join(sys.argv), 'attacks': attacks, 'protocols': protocols,
           'datasets': [d for d in DATASETS if d in (args.datasets or DATASETS)],
           'train_grid': args.train_grid, 'n': args.n, 'design_dir': os.path.abspath(args.design_dir),
           'ts_runs': [os.path.abspath(p) for p in args.ts_run or []],
           'v2_roots': _pairs(args.v2_root, '--v2-root'), 'v2_data': _pairs(args.v2_data, '--v2-data'),
           'perm_repeats': args.perm_repeats, 'perm_cap': args.perm_cap,
           'xgb_params': {**XGB_PARAMS, **({'n_estimators': args.xgb_estimators} if args.xgb_estimators else {})},
           'feature_sets': FEATURE_SETS, 'feature_set_notes': SET_NOTES, 'groups': GROUPS, 'columns': COLUMNS,
           'default_point': 'epsilon 1, beta 0.05, r 10, splits 4 (the designs\' defaults)',
           'rollout': 'Abnar and Zuidema (2020): per layer 0.5 * head-averaged attention + 0.5 * identity, rows '
                      'renormalized, product over layers; CLS row over the feature tokens renormalized to 1; mean over '
                      'users of the held-out run',
           'permutation': 'AUC drop on the held-out run when a feature (or a group, rows permuted jointly) is '
                          'shuffled across users; every attacker plus genuine users drawn at random up to perm_cap '
                          'rows; mean and sd over perm_repeats shuffles'}
    for ts in cfg['ts_runs']:
        if not os.path.exists(os.path.join(ts, 'study_config.json')):
            raise SystemExit(f'--ts-run {ts} is not a threshold and scaling study run directory')
    runs = plan({**cfg, 'run_dir': run_dir})
    cfg['seed_check'] = seed_check(cfg, runs)
    found, missing = find_models(cfg)
    cfg['models'], cfg['models_missing'] = found, missing
    os.makedirs(os.path.join(run_dir, 'logs'))
    refbeta._write_json(os.path.join(run_dir, MARKER), cfg)
    by = pd.DataFrame(found).groupby(['family', 'variant', 'kind']).size() if found else 'none'
    say(f'init: {run_dir}: {len(runs)} runs to simulate; {len(found)} FT-Transformer checkpoints\n{by}')
    for ts, res in cfg['seed_check'].items():
        say(f'  seed check against {ts}: {res}')
    if missing:
        say(f'  {len(missing)} checkpoints or normalization files not found (first: {missing[0]}); they are left out')
    return 0


def cmd_plan(args):
    cfg = load_cfg(args.run_dir)
    df = pd.DataFrame(plan(cfg))
    print(df.groupby(['attack', 'role', 'protocol']).size().unstack('role').fillna(0).astype(int).to_string())
    done = sum(os.path.exists(run_path(cfg, r)) for r in plan(cfg))
    print(f'{len(df)} runs ({done} stored); n = {int(df.n.iloc[0]):,} users per run; '
          f'{len(xgb_jobs(cfg))} XGBoost jobs; {len(cfg["models"])} FT-Transformer checkpoints')
    print(f'TOTALS runs={len(df)} xgboost={len(xgb_jobs(cfg))} models={len(cfg["models"])}')
    return 0


def cmd_simulate(args):
    cfg = load_cfg(args.run_dir)
    runs = plan(cfg)
    mine = runs[args.shard::args.num_shards]
    say(f'simulate shard {args.shard}/{args.num_shards}: {len(mine)} of {len(runs)} runs')
    failed = 0
    for i, run in enumerate(mine, 1):
        path = run_path(cfg, run)
        desc = f"[{i}/{len(mine)}] {run['attack']} {run['role']} " \
               f"{igr.cell_name(run['dataset_type'], run['protocol'])} {igr.run_tag(run)}"
        if os.path.exists(path):
            say(f'{desc} (done)')
            continue
        try:
            t0 = time.time()
            feats, labels, diag = simulate_run(run, args.processors)
            save_run(path, feats, labels, run, diag)
            say(f"{desc} {time.time() - t0:.0f}s: {diag['anomalous_items']} anomalous items "
                f"({diag['targets_in_anomalous']} targets), {diag['targets_in_candidates']}/{diag['r']} targets "
                f"among {diag['block_candidates']} block candidates")
        except Exception as e:
            import traceback
            failed += 1
            say(f'{desc} FAILED: {e}\n{traceback.format_exc()}')
    say(f'simulate shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['init', 'plan', 'simulate', 'correlation', 'xgboost', 'attention', 'table'])
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--ts-run', action='append', help='threshold and scaling study run directory (repeatable)')
    ap.add_argument('--v2-root', action='append', help='attack=results directory of the 14-feature models')
    ap.add_argument('--v2-data', action='append', help='attack=data directory holding <protocol>/norm_stats.json')
    ap.add_argument('--design-dir', default=DESIGN_DIR)
    ap.add_argument('--attacks', nargs='*')
    ap.add_argument('--protocols', nargs='*')
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--train-grid', choices=['default', 'source_beta'], default='default')
    ap.add_argument('--n', type=int, default=None, help='users per run (default: the design\'s n)')
    ap.add_argument('--perm-repeats', type=int, default=5)
    ap.add_argument('--perm-cap', type=int, default=200_000)
    ap.add_argument('--xgb-estimators', type=int, default=None)
    ap.add_argument('--shift-sample', type=int, default=100_000)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--processors', type=int, default=4)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args(argv)
    return {'init': cmd_init, 'plan': cmd_plan, 'simulate': cmd_simulate, 'correlation': cmd_correlation,
            'xgboost': cmd_xgboost, 'attention': cmd_attention, 'table': cmd_table}[args.stage](args)


if __name__ == '__main__':
    sys.exit(main())
