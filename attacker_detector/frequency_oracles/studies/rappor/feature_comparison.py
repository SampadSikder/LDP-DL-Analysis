"""Stage 3 of the Bloom-filter RAPPOR extension: seven ways to select candidates and estimate the target block
(F1 to F7 of attacker_detector/frequency_oracles/generation/rappor_features.py), compared on stored stage 1 runs before
any classifier is trained. Nothing is trained and no attack is changed.

    python -m attacker_detector.frequency_oracles.studies.rappor.feature_comparison --runs results/rappor_validation/runs \\
        results/rappor_validation_large_n/runs --output results/rappor_feature_comparison

Per stored run: the complete rows are put in a random order (row_permutation stream), the features are
extracted from the detector-visible part alone, in sample and cross-fitted (--folds), and ground truth
(labels, target items) is used only afterwards, to measure. Statistics use the independent replicate as the
unit: means, standard deviations and 95% confidence intervals (Student t) over replicates; methods are compared
on the same stored runs (paired).

Output directory (tables/*.csv, comparison_report.md, histograms.npz for the figures, settings.json):
  candidate_selection, candidate_summary     target recall and precision of the candidates, per run / over
                                             replicates (items: top 16; Bloom positions: top 16 * h per cohort)
  method_metrics, method_summary             per method and fit: AUROC of block_projection and block_overlap,
                                             class means and standardized difference, target energy of the
                                             block, eigenvalues, correlations of the four features
  count_feature_metrics, count_feature_summary    one_deviation and excess_share (the same for every method)
  method_comparisons                         paired differences between methods (F6 against the second moments,
                                             selection against selection, E1 / E2 / E3, item coordinates
                                             against one eigenvector per cohort)
  cross_fit_gap                              in sample minus cross-fitted, per method, paired
  feature_distributions                      genuine and fake reports pooled over replicates: mean, sd,
                                             quantiles; AUROC with one threshold for all replicates
  feature_correlation                        Pearson and Spearman correlation of the four features
  beta_0.05_by_population_size               everything at attacker fraction 0.05 against N
Figures: scripts/plots/make_rappor_feature_figures.py.
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from attacker_detector.frequency_oracles.generation import rappor_correction as RC
from attacker_detector.frequency_oracles.generation import rappor_features as RF
from attacker_detector.frequency_oracles.generation import rappor_run
from attacker_detector.frequency_oracles.protocols import rappor
from attacker_detector.frequency_oracles.protocols.rappor import RapporConfig
from attacker_detector.paths import RESULTS_DIR
from attacker_detector.frequency_oracles.studies.rappor.correction_validation import describe, paired, run_seed, summarise
from attacker_detector.frequency_oracles.studies.rappor.validation import markdown_table

KEYS = ['dataset', 'n', 'replicate', 'attack', 'beta']
SETTING = ['dataset', 'n', 'attack', 'beta']
FITS = ('in_sample', 'cross_fitted')
SELECTIONS = ('bit_excess', 'item_excess', 'item_bit_excess')
SHORT = {'block_projection': 'projection', 'block_overlap': 'overlap', 'one_deviation': 'one_deviation',
         'excess_share': 'excess_share'}
FEATURE_PAIRS = [(a, b) for i, a in enumerate(RF.FEATURES) for b in RF.FEATURES[i + 1:]]
# feature -> (low, high, bins) of the pooled histograms; values outside go to the first / last bin
HISTOGRAM = {'block_projection': (-8.0, 12.0, 200), 'block_overlap': (0.0, 1.0, 100),
             'one_deviation': (0.0, 12.0, 120), 'excess_share': (-0.05, 0.25, 150)}
COMPARISONS = [
    ('F4', 'F6', 'E2 against marginal frequencies (item candidates)'),
    ('F5', 'F6', 'E3 against marginal frequencies (item candidates)'),
    ('F7', 'F6', 'E1 against marginal frequencies (item candidates)'),
    ('F5', 'F4', 'E3 against E2 (item candidates)'),
    ('F4', 'F7', 'E2 against E1 (item candidates)'),
    ('F2', 'F1', 'E2 against E1 (bit candidates)'),
    ('F3', 'F2', 'E3 against E2 (bit candidates)'),
    ('F7', 'F1', 'item against bit candidates (E1)'),
    ('F4', 'F2', 'item against bit candidates (E2)'),
    ('F5', 'F3', 'item against bit candidates (E3)'),
    ('F4', 'F4c', 'item coordinates against one eigenvector per cohort (E2)'),
    ('F5', 'F5c', 'item coordinates against one eigenvector per cohort (E3)'),
    ('F7', 'F7c', 'item coordinates against one eigenvector per cohort (E1)'),
]
COMPARED = ('auroc_block_projection', 'auroc_block_overlap', 'target_energy')
REFERENCE = 'true_targets'      # not a method: equal weights on the true target positions, for the scale of AUROC
CANDIDATE_MEASURES = ('item_recall', 'item_precision', 'position_recall', 'position_precision', 'candidates',
                      'target_z', 'target_rank')
METHOD_MEASURES = ('auroc_block_projection', 'auroc_block_overlap', 'cohen_d_block_projection',
                   'cohen_d_block_overlap', 'target_energy', 'target_energy_item', 'energy_reference',
                   'eig_max', 'eigengap', 'degenerate', 'target_position_share')


# ---------------------------------------------------------------------------------------------------------
# Measurements (ground truth enters here, never before)
# ---------------------------------------------------------------------------------------------------------

def auroc(values, labels) -> float:
    """P(value of a fake report > value of a genuine report), ties count half. NaN without both classes."""
    labels = np.asarray(labels).astype(bool)
    fake, genuine = int(labels.sum()), int((~labels).sum())
    if not fake or not genuine:
        return np.nan
    ranks = stats.rankdata(values)
    return float((ranks[labels].sum() - fake * (fake + 1) / 2) / (fake * genuine))


def class_statistics(values, labels) -> dict:
    """Mean and sd of the genuine and the fake reports and d = (fake - genuine) / root mean variance."""
    labels = np.asarray(labels).astype(bool)
    g, f = values[~labels], values[labels]
    out = dict(mean_genuine=float(g.mean()) if len(g) else np.nan, sd_genuine=float(g.std()) if len(g) else np.nan,
               mean_fake=float(f.mean()) if len(f) else np.nan, sd_fake=float(f.std()) if len(f) else np.nan,
               cohen_d=np.nan)
    if len(g) and len(f):
        spread = np.sqrt((out['sd_genuine'] ** 2 + out['sd_fake'] ** 2) / 2)
        out['cohen_d'] = float((out['mean_fake'] - out['mean_genuine']) / spread) if spread > 1e-12 else np.nan
    return out


def histogram(values, feature: str) -> np.ndarray:
    low, high, bins = HISTOGRAM[feature]
    index = np.clip(((np.asarray(values) - low) / (high - low) * bins).astype(np.int64), 0, bins - 1)
    return np.bincount(index, minlength=bins)


def target_bits(config: RapporConfig, targets) -> np.ndarray:
    """(C, B) bool: Bloom positions of the target items. Ground truth."""
    return rappor.encoding(config).A[:, np.asarray(targets, dtype=np.int64), :].any(axis=1)


def _position_scores(positions, target_position) -> dict:
    hit = (positions & target_position).sum(axis=1).astype(np.float64)
    size = positions.sum(axis=1).astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        return dict(position_recall=float(np.mean(hit / target_position.sum(axis=1))),
                    position_precision=float(np.nanmean(np.where(size > 0, hit / size, np.nan)))
                    if (size > 0).any() else np.nan)


def candidate_metrics(fit: RF.Fit, targets, config: RapporConfig) -> list:
    """Recall and precision of the candidates of one fit against the true targets, per selection.

    Items: recall = targets among the candidate items / targets, precision = the same / candidate items.
    Bloom positions (bit_excess and, for comparison, the positions of the candidate items): the same counts on
    positions, mean over cohorts. For bit_excess an item counts as selected in a cohort when all of its
    positions are candidates: item_recall is the share of targets selected that way, item_precision the share
    of targets among all dictionary items selected that way.
    """
    targets = np.asarray(targets, dtype=np.int64)
    encoded = rappor.encoding(config).A.astype(bool)
    target_position = target_bits(config, targets)
    is_target = np.zeros(config.d, dtype=bool)
    is_target[targets] = True
    out = []
    for selection in SELECTIONS:
        z, picked = fit.selected(selection)
        if selection == 'bit_excess':
            positions = np.zeros((config.C, config.B), dtype=bool)
            for c in range(config.C):
                positions[c, picked[c]] = True
            covered = ~(encoded & ~positions[:, None, :]).any(axis=2)             # (C, d)
            covered_targets = covered[:, targets].sum(axis=1).astype(np.float64)
            covered_items = covered.sum(axis=1).astype(np.float64)
            with np.errstate(invalid='ignore', divide='ignore'):
                precision = np.where(covered_items > 0, covered_targets / covered_items, np.nan)
            in_target = np.where(target_position, z, np.nan)
            row = dict(item_recall=float(np.mean(covered_targets / len(targets))),
                       item_precision=float(np.nanmean(precision)) if (covered_items > 0).any() else np.nan,
                       candidates=float(positions.sum(axis=1).mean()), target_z=float(np.nanmean(in_target)),
                       target_rank=np.nan)
        else:
            positions = encoded[:, picked, :].any(axis=1)
            hits = int(is_target[picked].sum())
            rank = np.empty(config.d)
            rank[np.argsort(-z, kind='stable')] = np.arange(1, config.d + 1)
            row = dict(item_recall=hits / len(targets), item_precision=hits / len(picked) if len(picked) else np.nan,
                       candidates=float(len(picked)), target_z=float(z[targets].mean()),
                       target_rank=float(np.median(rank[targets])))
        out.append(dict(selection=selection, **row, **_position_scores(positions, target_position)))
    return out


def block_energy(block: RF.Block, target_position, targets) -> dict:
    """Share of the block's squared weight on target positions (mean over cohorts with a defined block) and,
    where the block has item weights, on target items. energy_reference: what weights spread evenly over the
    candidate positions would give. Degenerate eigenvectors are left out."""
    squared = block.weights ** 2
    total = squared.sum(axis=1)
    status = block.status if len(block.status) == len(total) else block.status * len(total)
    use = (total > 0) & np.array([s == 'ok' for s in status])
    size = block.positions.sum(axis=1)
    out = dict(target_energy=np.nan, target_energy_item=np.nan, energy_reference=np.nan,
               eig_max=float(np.nanmean(block.eig_max)) if np.isfinite(block.eig_max).any() else np.nan,
               eigengap=float(np.nanmean(block.eigengap)) if np.isfinite(block.eigengap).any() else np.nan,
               degenerate=float(np.mean([s == 'degenerate' for s in block.status])))
    if use.any():
        out['target_energy'] = float(((squared * target_position).sum(axis=1)[use] / total[use]).mean())
        out['energy_reference'] = float(((block.positions & target_position).sum(axis=1)[use] / size[use]).mean())
    if block.item_weights is not None and block.status[0] == 'ok' and len(block.item_weights):
        u2 = block.item_weights ** 2
        if u2.sum() > 0:
            out['target_energy_item'] = float(u2[np.isin(block.items, targets)].sum() / u2.sum())
    return out


def _mean_dicts(rows: list) -> dict:
    out = {}
    for key in rows[0]:
        values = np.array([r[key] for r in rows], dtype=np.float64)
        out[key] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
    return out


def correlations(matrix) -> dict:
    """Pearson and Spearman correlation of the four features over the reports of a run."""
    out = {}
    ranks = np.column_stack([stats.rankdata(matrix[:, j]) for j in range(matrix.shape[1])])
    with np.errstate(invalid='ignore', divide='ignore'):
        for name, data in (('pearson', matrix), ('spearman', ranks)):
            c = np.corrcoef(data, rowvar=False)
            for a, b in FEATURE_PAIRS:
                out[f'{name}_{SHORT[a]}_{SHORT[b]}'] = float(c[RF.FEATURES.index(a), RF.FEATURES.index(b)])
    return out


# ---------------------------------------------------------------------------------------------------------
# One stored run, one population
# ---------------------------------------------------------------------------------------------------------

def evaluate_run(run, key: dict, seed: int, folds: int, item_candidates: int = RF.ITEM_CANDIDATES) -> dict:
    """Features of a stored run from its visible part, then every measurement against its ground truth."""
    visible, truth = RC.permuted_run(run, rappor_run.stream(seed, 'row_permutation'))
    config = RapporConfig(**visible.parameters)
    in_sample, cross_fitted = RF.extract_features(
        visible.reports, visible.cohorts, config, visible.bit_count_pmf, visible.bit_count_mean,
        visible.bit_count_var, methods=tuple(RF.ALL_METHODS), folds=folds, seed=seed,
        item_candidates=item_candidates)

    labels, targets = truth.labels, run.truth.targets
    fake = labels.astype(bool)
    target_position = target_bits(config, targets)
    out = dict(candidates=[], methods=[], counts=[], histograms={})

    def add_histograms(method, fit_name, feature, values):
        for cls, rows in (('genuine', ~fake), ('fake', fake)):
            if rows.any():
                out['histograms'][(method, fit_name, feature, cls)] = histogram(values[rows], feature)

    for fit_name, features in zip(FITS, (in_sample, cross_fitted)):
        if features is None:
            continue
        per_fit = [candidate_metrics(fit, targets, config) for fit in features.fits]
        for i, selection in enumerate(SELECTIONS):
            row = _mean_dicts([{k: v for k, v in rows[i].items() if k != 'selection'} for rows in per_fit])
            out['candidates'].append(dict(key, fit=fit_name, selection=selection, **row))
        for method in RF.ALL_METHODS:
            row = dict(key, method=method, fit=fit_name, target_position_share=float(target_position.mean()),
                       **_mean_dicts([block_energy(b, target_position, targets) for b in features.blocks(method)]))
            for column, feature in enumerate(('block_projection', 'block_overlap')):
                values = features.block[method][:, column]
                row[f'auroc_{feature}'] = auroc(values, labels)
                row.update({f'{k}_{feature}': v for k, v in class_statistics(values, labels).items()})
                add_histograms(method, fit_name, feature, values)
            row.update(correlations(features.matrix(method)))
            out['methods'].append(row)
        if fit_name == 'in_sample':                        # what the features reach with the targets known
            known = RF.Block(target_position.astype(np.float64), target_position)
            scores = RF.score_reports(visible.reports, visible.cohorts,
                                      RF.fit_scorer(features.fits[0].sums, known))
            row = dict(key, method=REFERENCE, fit=fit_name)
            for column, feature in enumerate(('block_projection', 'block_overlap')):
                row[f'auroc_{feature}'] = auroc(scores[:, column], labels)
                row.update({f'{k}_{feature}': v for k, v in class_statistics(scores[:, column], labels).items()})
                add_histograms(REFERENCE, fit_name, feature, scores[:, column])
            out['methods'].append(row)
        for feature in ('one_deviation', 'excess_share'):
            if feature == 'one_deviation' and fit_name == 'cross_fitted':
                continue                                   # no estimate enters it: identical to in sample
            values = getattr(features, feature)
            out['counts'].append(dict(key, feature=feature, fit=fit_name, auroc=auroc(values, labels),
                                      **class_statistics(values, labels)))
            add_histograms('all', fit_name, feature, values)
    return out


def process_population(task: dict) -> dict:
    """The genuine-only run of one stored population and the attacked runs built on it."""
    result = dict(candidates=[], methods=[], counts=[], histograms={},
                  key=(task['dataset'], task['n'], task['replicate']))
    runs = [('none', 0.0)] + [(attack, beta) for attack in task['attacks'] for beta in task['ratios']]
    for attack, beta in runs:
        name = rappor_run.run_name(task['dataset'], task['n'], task['replicate'], attack, beta)
        run = rappor_run.load_run(task['runs_dir'], name)
        key = dict(dataset=task['dataset'], n=task['n'], replicate=task['replicate'], attack=attack, beta=beta)
        measured = evaluate_run(run, key, run_seed(task['seed'], name), task['folds'], task['item_candidates'])
        for part in ('candidates', 'methods', 'counts'):
            result[part] += measured[part]
        for (method, fit_name, feature, cls), counts in measured['histograms'].items():
            result['histograms'][(task['dataset'], task['n'], attack, beta, method, fit_name, feature, cls)] = counts
    return result


# ---------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------

def histogram_statistics(counts, feature: str) -> dict:
    low, high, bins = HISTOGRAM[feature]
    centres = low + (np.arange(bins) + 0.5) * (high - low) / bins
    total = counts.sum()
    mean = float((counts * centres).sum() / total)
    cumulative = np.cumsum(counts) / total
    out = dict(reports=int(total), mean=mean, sd=float(np.sqrt((counts * (centres - mean) ** 2).sum() / total)))
    for q in (0.05, 0.25, 0.50, 0.75, 0.95):
        out[f'q{int(q * 100):02d}'] = float(centres[min(np.searchsorted(cumulative, q), bins - 1)])
    return out


def histogram_auroc(fake, genuine) -> float:
    """AUROC from two histograms on the same bins (reports in the same bin count as ties)."""
    below = np.cumsum(genuine) - genuine
    return float((fake * (below + 0.5 * genuine)).sum() / (fake.sum() * genuine.sum()))


def build_tables(results: list, histograms: dict) -> dict:
    candidates = pd.DataFrame([r for result in results for r in result['candidates']])
    methods = pd.DataFrame([r for result in results for r in result['methods']])
    counts = pd.DataFrame([r for result in results for r in result['counts']])
    tables = dict(candidate_selection=candidates, method_metrics=methods, count_feature_metrics=counts)
    tables['candidate_summary'] = summarise(candidates, SETTING + ['fit', 'selection'], list(CANDIDATE_MEASURES))
    tables['method_summary'] = summarise(methods, SETTING + ['method', 'fit'], list(METHOD_MEASURES))
    tables['count_feature_summary'] = summarise(counts, SETTING + ['feature', 'fit'],
                                                ['auroc', 'cohen_d', 'mean_genuine', 'mean_fake'])

    attacked = methods[methods.attack != 'none']
    wide = attacked.set_index(KEYS + ['fit', 'method'])[list(COMPARED)].unstack('method')
    rows = []
    for key, part in wide.groupby(SETTING + ['fit'], sort=False):
        for a, b, label in COMPARISONS:
            for measure in COMPARED:
                rows.append(dict(zip(SETTING + ['fit'], key), method_a=a, method_b=b, comparison=label,
                                 measurement=measure, **paired(part[(measure, a)], part[(measure, b)])))
    tables['method_comparisons'] = pd.DataFrame(rows)

    rows = []
    wide = attacked.set_index(KEYS + ['method', 'fit'])[list(COMPARED)].unstack('fit')
    if 'cross_fitted' in wide.columns.get_level_values(1):
        for key, part in wide.groupby(SETTING + ['method'], sort=False):
            if key[-1] == REFERENCE:
                continue
            for measure in COMPARED:
                rows.append(dict(zip(SETTING + ['method'], key), measurement=measure,
                                 **paired(part[(measure, 'in_sample')], part[(measure, 'cross_fitted')])))
    tables['cross_fit_gap'] = pd.DataFrame(rows)

    rows = []
    for (dataset, n, attack, beta, method, fit_name, feature, cls), count in histograms.items():
        row = dict(dataset=dataset, n=n, attack=attack, beta=beta, method=method, fit=fit_name, feature=feature,
                   reports_of='fake' if cls == 'fake' else 'genuine', **histogram_statistics(count, feature),
                   pooled_auroc=np.nan)
        other = histograms.get((dataset, n, attack, beta, method, fit_name, feature, 'genuine'))
        if cls == 'fake' and other is not None:
            row['pooled_auroc'] = histogram_auroc(count, other)
        rows.append(row)
    tables['feature_distributions'] = pd.DataFrame(rows).sort_values(
        ['dataset', 'n', 'attack', 'beta', 'method', 'fit', 'feature', 'reports_of'], kind='stable')

    names = [c for c in methods.columns if c.startswith(('pearson_', 'spearman_'))]
    correlation = summarise(methods, SETTING + ['method', 'fit'], names)
    correlation.insert(len(SETTING) + 2, 'statistic', correlation.measurement.str.split('_').str[0])
    correlation['measurement'] = correlation.measurement.str.split('_', n=1).str[1]
    tables['feature_correlation'] = correlation.rename(columns={'measurement': 'features'})

    low = min((b for b in methods.beta.unique() if b > 0), default=None)
    frames = []
    for name, by in (('candidate_summary', 'selection'), ('method_summary', 'method'),
                     ('count_feature_summary', 'feature')):
        part = tables[name][np.isclose(tables[name].beta, low)] if low is not None else tables[name].iloc[:0]
        frames.append(part.rename(columns={by: 'subject'}).assign(table=name))
    tables['beta_0.05_by_population_size'] = pd.concat(frames, ignore_index=True)[
        ['table', 'dataset', 'attack', 'beta', 'subject', 'fit', 'measurement', 'n', 'mean', 'sd', 'ci_low',
         'ci_high', 'replicates']].sort_values(['table', 'dataset', 'attack', 'subject', 'fit', 'measurement', 'n'],
                                               kind='stable')
    return tables


# ---------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------

def _cell(row) -> str:
    if not np.isfinite(row['mean']):
        return 'n/a'
    if not np.isfinite(row['ci_low']):
        return f"{row['mean']:.3f}"
    return f"{row['mean']:.3f} ± {(row['ci_high'] - row['ci_low']) / 2:.3f}"


def cross_table(summary: pd.DataFrame, rows: list, columns: str, **where) -> pd.DataFrame:
    """Wide table of 'mean ± half width of the 95% interval' cells."""
    part = summary
    for column, value in where.items():
        if isinstance(value, float):
            part = part[np.isclose(part[column], value)]
        elif isinstance(value, (list, tuple)):
            part = part[part[column].isin(value)]
        else:
            part = part[part[column] == value]
    if part.empty:
        return pd.DataFrame()
    if columns == 'beta' and 'attack' in rows:          # the genuine-only run is the beta = 0 of every attack
        baseline = part[part.attack == 'none']
        attacks = [a for a in part.attack.unique() if a != 'none']
        part = pd.concat([part[part.attack != 'none']] + [baseline.assign(attack=a) for a in attacks])
    part = part.assign(cell=part.apply(_cell, axis=1))
    wide = part.pivot_table(index=rows, columns=columns, values='cell', aggfunc='first', sort=False)
    wide = wide[sorted(wide.columns)]
    wide.columns = [f'{c:g}' if isinstance(c, float) else str(c) for c in wide.columns]
    return wide.reset_index().fillna('n/a')


def write_report(path, args, config, tables, counts, elapsed):
    w = []
    add = w.append
    candidate, method = tables['candidate_summary'], tables['method_summary']
    low = min(b for b in method.beta.unique() if b > 0)
    sizes = sorted(method.n.unique())
    stored = [n for n in sizes if (method[(method.n == n)].beta.nunique() > 2)] or sizes
    largest = max(stored)
    datasets, attacks = list(method.dataset.unique()), [a for a in method.attack.unique() if a != 'none']
    methods = list(RF.METHODS)
    label = {m: f'{m}: {RF.SELECTION_LABEL[s].lower()}, {RF.RELATION_LABEL[r].lower()}'
             for m, (s, r, _) in RF.METHODS.items()}

    add('# Bloom-filter RAPPOR, stage 3: candidate selection and block estimation, F1 to F7\n')
    add(f"{counts['runs']} stored runs ({counts['populations']} populations), {elapsed:.0f} s; configuration "
        f"d = {config.d}, B = {config.B}, h = {config.h}, C = {config.C}, f = {config.f}, p = {config.p}, "
        f"q = {config.q}. Stored runs: {', '.join(args.runs)}. Nothing was trained.\n")
    add('Cells are the mean over replicates (one replicate = one independent population) ± the half width of '
        'the 95% Student-t interval. AUROC: fake against genuine reports of the same experimental round; values '
        'below 0.5 mean fake reports score lower. "In sample": candidates and block estimated from all reports '
        f'of the round. "Cross-fitted": {args.folds} folds, a report is scored with candidates, block, centre and '
        'scale estimated without its fold.\n')
    add('| Method | Candidate selection | Relationship estimation | Combined over cohorts |\n|---|---|---|---|')
    for m, (s, r, pooling) in RF.ALL_METHODS.items():
        add(f"| {m} | {RF.SELECTION_LABEL[s]} | {RF.RELATION_LABEL[r]} | "
            f"{'item coordinates' if pooling == 'item' else 'no, one eigenvector per cohort'} |")
    add('')

    add('## 1. Candidates: target recall and precision\n')
    add(f'Items: the {args.item_candidates} items with the largest support excess summed over cohorts '
        f'(item_excess; item_bit_excess sums the one-counts of the positions instead). Bloom positions: the '
        f'{args.item_candidates * config.h} positions with the largest excess in each cohort (bit_excess); for '
        'them an item counts as selected when all of its positions are candidates. Attacker fraction 0 gives the '
        'level without an attack (the population\'s target set is drawn but unused).\n')
    for measure, title in (('item_recall', 'Target recall (share of the target items selected)'),
                           ('item_precision', 'Candidate precision (share of the selected items that are targets)'),
                           ('position_recall', 'Recall of target Bloom positions'),
                           ('position_precision', 'Precision on Bloom positions')):
        add(f'**{title}, in sample, N = {largest}**\n')
        add(markdown_table(cross_table(candidate, ['dataset', 'attack', 'selection'], 'beta', fit='in_sample',
                                       measurement=measure, n=largest)))
        add('')
    add(f'**Target recall at attacker fraction {low:g} against N, in sample**\n')
    add(markdown_table(cross_table(candidate, ['dataset', 'attack', 'selection'], 'n', fit='in_sample',
                                   measurement='item_recall', beta=float(low))))
    add('')
    add(f'**Candidate precision at attacker fraction {low:g} against N, in sample**\n')
    add(markdown_table(cross_table(candidate, ['dataset', 'attack', 'selection'], 'n', fit='in_sample',
                                   measurement='item_precision', beta=float(low))))
    add('')

    add('## 2. Target energy of the block\n')
    share = float(method[method.measurement == 'target_position_share']['mean'].mean())
    add('Share of the squared block weights on target Bloom positions (leading eigenvector for F1 to F5 and F7, '
        'excess weights for F6). energy_reference in method_summary.csv is the value of weights spread evenly '
        f'over the candidate positions; a random direction over all positions gives {share:.3f} on average '
        '(the share of positions that are target positions).\n')
    for fit_name in FITS:
        table = cross_table(method, ['dataset', 'attack', 'method'], 'n', fit=fit_name,
                            measurement='target_energy', beta=float(low), method=methods)
        if len(table):
            add(f'**Attacker fraction {low:g}, {fit_name.replace("_", " ")}**\n')
            add(markdown_table(table))
            add('')
    add(f'**N = {largest}, in sample, against the attacker fraction**\n')
    add(markdown_table(cross_table(method, ['dataset', 'attack', 'method'], 'beta', fit='in_sample',
                                   measurement='target_energy', n=largest, method=methods)))
    add('')

    add('## 3. AUROC of the block features\n')
    add(f'{REFERENCE} is not a method: equal weights on the true target positions (ground truth), in sample, '
        'to show what the two features reach when the block is known.\n')
    for feature in ('block_projection', 'block_overlap'):
        for fit_name in FITS:
            table = cross_table(method, ['dataset', 'attack', 'method'], 'n', fit=fit_name,
                                measurement=f'auroc_{feature}', beta=float(low),
                                method=list(RF.ALL_METHODS) + [REFERENCE])
            if len(table):
                add(f'**{feature}, attacker fraction {low:g}, {fit_name.replace("_", " ")}, against N**\n')
                add(markdown_table(table))
                add('')
        add(f'**{feature}, N = {largest}, cross-fitted, against the attacker fraction**\n')
        add(markdown_table(cross_table(method[method.attack != 'none'], ['dataset', 'attack', 'method'], 'beta',
                                       fit=FITS[1] if args.folds >= 2 else FITS[0],
                                       measurement=f'auroc_{feature}', n=largest, method=methods)))
        add('')

    add('## 4. What the second moment adds to marginal frequencies (F6)\n')
    add('Paired difference in AUROC of block_projection on the same stored runs, cross-fitted; d_z = mean '
        'difference / sd of the differences.\n')
    comparison = tables['method_comparisons']
    part = comparison[(comparison.method_b == 'F6') & (comparison.measurement == 'auroc_block_projection')
                      & (comparison.fit == (FITS[1] if args.folds >= 2 else FITS[0]))]
    add(markdown_table(part[['dataset', 'n', 'attack', 'beta', 'method_a', 'mean_a', 'mean_b', 'difference_mean',
                             'difference_ci_low', 'difference_ci_high', 'effect_size_dz']],
                       formats={'n': '{:.0f}', 'beta': '{:g}', 'effect_size_dz': '{:.2f}'}))
    add('')

    add('## 5. Genuine and fake feature distributions\n')
    add('Standardized difference d = (mean of fake − mean of genuine reports) / root mean variance, per run, '
        f'cross-fitted, attacker fraction {low:g}. Pooled quantiles and the AUROC with one threshold for all '
        'replicates: feature_distributions.csv.\n')
    for feature in ('block_projection', 'block_overlap'):
        table = cross_table(method, ['dataset', 'attack', 'method'], 'n',
                            fit=FITS[1] if args.folds >= 2 else FITS[0], measurement=f'cohen_d_{feature}',
                            beta=float(low), method=methods)
        add(f'**{feature}**\n')
        add(markdown_table(table))
        add('')
    add('**one_deviation and excess_share (the same for every method): AUROC against the attacker fraction, '
        f'N = {largest}, in sample**\n')
    add(markdown_table(cross_table(tables['count_feature_summary'], ['dataset', 'attack', 'feature'], 'beta',
                                   fit='in_sample', measurement='auroc', n=largest)))
    add('')

    add('## 6. Correlation between the four features\n')
    add(f'Spearman correlation over all reports of a run, cross-fitted, N = {largest}, attacker fraction '
        f'{low:g}; mean over replicates. Pearson and every other setting: feature_correlation.csv.\n')
    correlation = tables['feature_correlation']
    for attack in attacks:
        part = correlation[(correlation.statistic == 'spearman') & (correlation.n == largest)
                           & (correlation.attack == attack) & np.isclose(correlation.beta, low)
                           & (correlation.fit == (FITS[1] if args.folds >= 2 else FITS[0]))
                           & correlation.method.isin(methods)]
        wide = part.pivot_table(index=['dataset', 'method'], columns='features', values='mean', sort=False)
        add(f'**{attack}**\n')
        add(markdown_table(wide.reset_index(), default='{:.2f}'))
        add('')

    add('## 7. Cross-fitting\n')
    gap = tables['cross_fit_gap']
    if len(gap):
        add(f'In sample minus cross-fitted AUROC of block_projection, paired, attacker fraction {low:g}.\n')
        part = gap[(gap.measurement == 'auroc_block_projection') & np.isclose(gap.beta, low)
                   & gap.method.isin(methods)]
        part = part.assign(cell=[f"{m:+.3f} ± {(h - l) / 2:.3f}" for m, l, h in
                                 zip(part.difference_mean, part.difference_ci_low, part.difference_ci_high)])
        wide = part.pivot_table(index=['dataset', 'attack', 'method'], columns='n', values='cell',
                                aggfunc='first', sort=False)
        wide.columns = [str(c) for c in wide.columns]
        add(markdown_table(wide.reset_index()))
    else:
        add('Not run (--folds below 2).')
    add('')
    add('## Methods\n')
    for m in methods:
        add(f'- {label[m]}')
    add('')
    with open(path, 'w') as f:
        f.write('\n'.join(w))


# ---------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--runs', nargs='+', default=[os.path.join(RESULTS_DIR, 'rappor_validation', 'runs')],
                    help='directories of stored stage 1 runs (each next to its settings.json)')
    ap.add_argument('--output', '-o', default=os.path.join(RESULTS_DIR, 'rappor_feature_comparison'))
    ap.add_argument('--datasets', nargs='+', default=None, help='default: those of the stored runs')
    ap.add_argument('--n', nargs='+', type=int, default=None)
    ap.add_argument('--ratios', nargs='+', type=float, default=None)
    ap.add_argument('--attacks', nargs='+', default=None)
    ap.add_argument('--experiments', type=int, default=None, help='replicates to use (the first ones)')
    ap.add_argument('--folds', type=int, default=5, help='folds of the cross-fitted features (below 2 = skip)')
    ap.add_argument('--item-candidates', type=int, default=RF.ITEM_CANDIDATES,
                    help='candidate items; Bloom-position candidates per cohort are this times h')
    ap.add_argument('--seed', type=int, default=42, help='seed of the row permutation and the folds')
    ap.add_argument('--processes', type=int, default=4)
    return ap.parse_args(argv)


def stored_tasks(args) -> tuple:
    """(tasks, configuration, target set size) of every stored population the filters keep."""
    tasks, config, target_size, seen = [], None, None, set()
    for runs_dir in args.runs:
        with open(os.path.join(os.path.dirname(os.path.normpath(runs_dir)), 'settings.json')) as f:
            stage1 = json.load(f)
        if config is not None and RapporConfig(**stage1['config']) != config:
            raise SystemExit(f'{runs_dir}: another RAPPOR configuration than {args.runs[0]}')
        config, target_size = RapporConfig(**stage1['config']), stage1['target_size']

        def keep(name):
            chosen = getattr(args, name)
            return [v for v in stage1[name] if chosen is None or v in chosen]
        experiments = min(stage1['experiments'], args.experiments or stage1['experiments'])
        for dataset in keep('datasets'):
            for n in keep('n'):
                if (dataset, n) in seen:
                    raise SystemExit(f'{runs_dir}: {dataset}, N = {n} is already in another run directory')
                seen.add((dataset, n))
                tasks += [dict(runs_dir=runs_dir, dataset=dataset, n=n, replicate=rep, ratios=keep('ratios'),
                               attacks=keep('attacks'), seed=args.seed, folds=args.folds,
                               item_candidates=args.item_candidates)
                          for rep in range(experiments)]
    return tasks, config, target_size


def main(argv=None):
    args = parse_args(argv)
    tasks, config, args.target_size = stored_tasks(args)
    if not tasks:
        raise SystemExit('no stored run matches the filters')
    tables_dir = os.path.join(args.output, 'tables')
    os.makedirs(tables_dir, exist_ok=True)
    runs = sum(1 + len(t['ratios']) * len(t['attacks']) for t in tasks)
    print(f"Bloom-filter RAPPOR feature comparison F1-F7 -> {args.output}")
    print(f"  stored runs: {', '.join(args.runs)}")
    print(f"  {len(tasks)} populations, {runs} runs, {args.folds} folds, {args.processes} processes")

    start, results = time.time(), []
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ.setdefault(name, '1')
    pool = Pool(args.processes) if args.processes > 1 else None
    try:
        iterator = pool.imap_unordered(process_population, tasks) if pool else map(process_population, tasks)
        for done, result in enumerate(iterator, 1):
            results.append(result)
            if done % 20 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] populations done, {time.time() - start:.0f} s", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()

    order = {name: i for i, name in enumerate(dict.fromkeys(t['dataset'] for t in tasks))}
    results.sort(key=lambda r: (order[r['key'][0]], r['key'][1], r['key'][2]))      # not the order of arrival
    histograms = {}
    for result in results:
        for key, counts in result['histograms'].items():
            histograms[key] = histograms.get(key, 0) + counts
    tables = build_tables(results, histograms)
    for name, frame in tables.items():
        if 'dataset' in frame and len(frame):
            by = [c for c in ('n', 'replicate', 'attack', 'beta') if c in frame]
            frame = frame.assign(_order=frame.dataset.map(order)).sort_values(['_order'] + by, kind='stable')
            tables[name] = frame = frame.drop(columns='_order')
        frame.to_csv(os.path.join(tables_dir, f'{name}.csv'), index=False)
    np.savez_compressed(
        os.path.join(args.output, 'histograms.npz'),
        keys=np.array(['|'.join(map(str, key)) for key in histograms]),
        **{f'h{i}': counts for i, counts in enumerate(histograms.values())})
    elapsed = time.time() - start
    with open(os.path.join(args.output, 'settings.json'), 'w') as f:
        json.dump(dict(vars(args), config=config.as_dict(), methods={m: list(v) for m, v in RF.ALL_METHODS.items()},
                       histogram=HISTOGRAM, features=list(RF.FEATURES)), f, indent=2)
    write_report(os.path.join(args.output, 'comparison_report.md'), args, config, tables,
                 dict(runs=runs, populations=len(tasks)), elapsed)
    print(f"  tables: {tables_dir}")
    print(f"  report: {os.path.join(args.output, 'comparison_report.md')}")
    print(f"Done in {elapsed:.0f} s")


if __name__ == '__main__':
    main()
