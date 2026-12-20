"""Stage 2 validation of the compatibility correction for Bloom-filter RAPPOR
(attacker_detector/frequency_oracles/generation/rappor_correction.py) on the stored stage 1 runs. Nothing is simulated
again except the diagnostic budget-matched control reports; no model is trained.

    python -m attacker_detector.frequency_oracles.studies.rappor.correction_validation --runs results/rappor_validation/runs \\
        --output results/rappor_correction

Per stored run: the complete rows are put in a random order (row_permutation stream), then every matrix is
computed per cohort. Statistics use the independent replicate as the unit: a run's value is the mean over its
cohorts, and means, standard deviations and 95% confidence intervals (Student t) are taken over replicates.
Methods are compared on the same stored runs (paired).

Populations ("kind") a matrix is computed on:
  genuine         the N reports of a genuine-only run
  mixed           all reports of an attacked run (what the server has)
  malicious       its fake reports only            genuine_rows    its genuine reports only
  control         budget-matched random reports: for every fake report one with the same number of one bits
                  placed uniformly at random (same cohort, no target), replacing it row for row
  mixed_control   the genuine reports of the run with the controls in place of the fake reports
Target positions T_c and the pair groups A (both positions in T_c), B (one), C (none) come from the true target
set and are used to measure, never to compute a matrix.

Output directory (tables/*.csv, validation_report.md, examples.npz for the heatmaps, settings.json):
  compatibility_check        structure of M_c and agreement with the stage 1 pair counts
  genuine_cohort_metrics     section 4 measurements per genuine-only run, cohort, method and pair set
  genuine_metrics_summary    the same over replicates
  pairwise_expectation       per fixed pair: expectation estimated over replicates, against its noise floor
  pairwise_expectation_histogram
  e2_expectation_check       E2 against delta^2 A^T diag(item frequencies) A
  noise_scaling              genuine residual RMS against cohort size
  variance_inflation         randomized retention: three empirical variance ratios against 1 / pi
  retention_draws, variance_decomposition    repeated retention draws on fixed runs; population vs retention
  run_metrics                every measurement per run, kind and method (mean over cohorts)
  cohort_attack_metrics      per cohort of attacked runs: beta_c, group residuals, leading eigenvalue
  group_residuals            groups A, B, C per kind, with the paired difference from the genuine-only run
  mixed_vs_prediction        mixed residual against beta_c * E[R_malicious]
  budget_control             attacks against budget-matched controls; analytic moment given K
  spectral_summary           eigenvalues, eigengap, target alignment and energy
  method_comparisons         E1 vs E3, E2 vs E3, E3 vs E4, E3 vs E5, paired
  method_signal              the same pairs on the gain of an attacked run over its matched genuine-only run
  separation                 attacked against matched genuine-only runs, per method
  beta_trend                 slope of target residuals and leading eigenvalue in the attacker fraction
Figures: scripts/plots/make_rappor_correction_figures.py.
"""

import argparse
import json
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from attacker_detector.frequency_oracles.generation import rappor_correction as RC
from attacker_detector.frequency_oracles.generation import rappor_run
from attacker_detector.frequency_oracles.protocols import rappor, theory
from attacker_detector.frequency_oracles.protocols.rappor import RapporConfig
from attacker_detector.paths import RESULTS_DIR
from attacker_detector.frequency_oracles.studies.rappor.validation import markdown_table

PAIR_SETS = ('all', 'compatible', 'eligible')
ATTACKED_KINDS = ('mixed', 'malicious', 'genuine_rows', 'control', 'mixed_control')
TRI_METHODS = RC.METHODS + ('E2_minus_expectation',)
SPECTRAL = ('eig_max', 'eig_second', 'eigengap', 'spectral_radius', 'frobenius', 'alignment', 'target_energy',
            'target_reference', 'target_size')
KEYS = ['dataset', 'n', 'replicate']


# ---------------------------------------------------------------------------------------------------------
# One cohort
# ---------------------------------------------------------------------------------------------------------

def run_seed(base: int, name: str) -> int:
    """Seed of the analysis streams of one stored run (row permutation, controls, retention)."""
    return (int(base) + zlib.crc32(name.encode())) % (2 ** 32 - 1)


def cohort_populations(reports, control, fake, p0, comp, cohort, seed, attacked, chunk_rows=256,
                       squares=False):
    """kind -> method -> matrix for one cohort's rows, and (with squares) the per-user second moments of the
    kept products on the eligible pairs.

    reports: the cohort's reports; control: the same rows with every fake report replaced by its budget-matched
    control; fake: boolean row mask (ground truth, used only to split the rows into the kinds). E4 and E5 use
    one set of retention draws per user for every kind, so kinds differ by their reports only.
    """
    bloom_bits = reports.shape[1]
    pairs = comp.pairs(cohort)
    n, m = len(reports), int(fake.sum())
    sets = ({'mixed': reports, 'malicious': reports[fake], 'genuine_rows': reports[~fake],
             'control': control[fake], 'mixed_control': control} if attacked else {'genuine': reports})
    out = {}
    for kind, y in sets.items():
        second = RC.background_second_moment(y, p0)
        out[kind] = {'E1': RC.empirical_covariance(y), 'E2': second,
                     'E3': RC.compatibility_corrected(second, comp.M[cohort])}

    def matrix(total, size):
        if size == 0:
            return np.full((bloom_bits, bloom_bits), np.nan)
        return RC.matrix_from_pairs(total / size, pairs, bloom_bits)

    z = reports.astype(np.float32) - np.float32(p0)
    zc = control.astype(np.float32) - np.float32(p0)
    everyone = np.ones(n, dtype=bool)
    second_moments = {}
    for method, pi in RC.RETENTION.items():
        rng = RC.retention_stream(seed, method, cohort)
        variants = [(z, np.vstack([everyone, fake])), (zc, fake[None, :])]
        result = RC.randomized_pair_sums(variants, pairs, pi, rng, chunk_rows, squares=squares)
        sums, square_sums = result if squares else (result, None)
        total, fake_total, control_total = sums[0][0], sums[0][1], sums[1][0]
        if attacked:
            out['mixed'][method] = matrix(total, n)
            out['malicious'][method] = matrix(fake_total, m)
            out['genuine_rows'][method] = matrix(total - fake_total, n - m)
            out['control'][method] = matrix(control_total, m)
            out['mixed_control'][method] = matrix(total - fake_total + control_total, n)
        else:
            out['genuine'][method] = matrix(total, n)
        if squares:
            second_moments[method] = square_sums[0][0] / n
    return out, second_moments


def matrix_metrics(matrix, method, comp, cohort, positions, groups, compatible_pairs) -> dict:
    """Every run-level measurement of one matrix. E1 and E2 are measured with their diagonal set to zero
    (comparable with E3 to E5) and, as *_raw, with it."""
    primary = RC.zero_diagonal(matrix) if method in ('E1', 'E2') else matrix
    spectral = RC.spectral_summary(primary, positions)
    row = {k: spectral[k] for k in SPECTRAL}
    row['ok'] = float(spectral['status'] == 'ok')
    finite = bool(np.isfinite(primary).all())
    iu, ju = comp.pairs(cohort)
    values = primary[iu, ju]
    eligible = RC.residual_summary(values)
    row.update(elig_mean=eligible['mean'], elig_mean_abs=eligible['mean_abs'], elig_rms=eligible['rms'],
               elig_variance=eligible['variance'],
               elig_max_abs=float(np.abs(values).max()) if finite else np.nan,
               all_mean=float(primary[comp.all_pairs].mean()) if finite else np.nan)
    if method in ('E1', 'E2'):
        compatible = RC.residual_summary(primary[compatible_pairs])
        raw = RC.spectral_summary(matrix)
        row.update(comp_mean=compatible['mean'], comp_rms=compatible['rms'], eig_max_raw=raw['eig_max'],
                   spectral_radius_raw=raw['spectral_radius'], frobenius_raw=raw['frobenius'])
    for group, index in groups.items():
        summary = RC.residual_summary(values[index])
        row.update({f'{group}_mean': summary['mean'], f'{group}_mean_abs': summary['mean_abs'],
                    f'{group}_rms': summary['rms'], f'{group}_variance': summary['variance'],
                    f'{group}_pairs': summary['pairs']})
    return row


def _mean_rows(rows: list) -> dict:
    """Mean over cohorts of every measurement (cohorts where it is undefined are left out)."""
    frame = pd.DataFrame(rows)
    return frame.mean(axis=0, skipna=True, numeric_only=True).to_dict()


# ---------------------------------------------------------------------------------------------------------
# One population: its genuine-only run and every attacked run stored for it
# ---------------------------------------------------------------------------------------------------------

def process_population(task: dict) -> dict:
    dataset, total, replicate = task['dataset'], task['n'], task['replicate']
    specs = [('none', 0.0)] + [(attack, beta) for beta in task['ratios'] for attack in task['attacks']]
    run_rows, cohort_rows, genuine_rows, examples = [], [], [], {}
    tri = variance_rows = expectation_rows = None
    for attack, beta in specs:
        name = rappor_run.run_name(dataset, total, replicate, attack, beta)
        run = rappor_run.load_run(task['runs_dir'], name)
        config = RapporConfig(**run.visible.parameters)
        comp, enc = RC.compatibility(config), rappor.encoding(config)
        p1, p0, delta = config.effective
        seed = run_seed(task['seed'], name)
        visible, rows = RC.permuted_run(run, rappor_run.stream(seed, 'row_permutation'))
        attacked = attack != 'none'
        fake = rows.labels == 1
        control = visible.reports.copy()
        if fake.any():
            control[fake] = RC.budget_matched_controls(visible.reports[fake],
                                                       rappor_run.stream(seed, 'budget_control'))
        base = dict(dataset=dataset, n=total, replicate=replicate, attack=attack, beta=beta)
        per_kind = {}
        if not attacked:
            tri = np.zeros((len(TRI_METHODS), config.C, len(comp.all_pairs[0])), dtype=np.float32)
            variance_rows, expectation_rows = [], []
        for c in range(config.C):
            index = np.flatnonzero(visible.cohorts == c)
            reports_c, fake_c = visible.reports[index], fake[index]
            matrices, second_moments = cohort_populations(
                reports_c, control[index], fake_c, p0, comp, c, seed, attacked, task['chunk_rows'],
                squares=not attacked)
            positions = RC.target_positions(config, run.truth.targets, c)          # diagnosis only
            groups = RC.target_pair_groups(comp, c, positions)
            compatible_mask = comp.compatible_mask(c)
            compatible_pairs = np.nonzero(np.triu(compatible_mask, 1))
            n_c, m_c = len(index), int(fake_c.sum())
            sizes = {'genuine': n_c, 'mixed': n_c, 'mixed_control': n_c, 'malicious': m_c, 'control': m_c,
                     'genuine_rows': n_c - m_c}
            ones = {'genuine': reports_c, 'mixed': reports_c, 'mixed_control': control[index],
                    'malicious': reports_c[fake_c], 'control': control[index][fake_c],
                    'genuine_rows': reports_c[~fake_c]}
            for kind, by_method in matrices.items():
                k = ones[kind].sum(axis=1)
                budget_moment = (float(theory.rappor_budget_pair_moment(k, config.B, p0).mean())
                                 if len(k) else np.nan)
                for method, matrix in by_method.items():
                    row = matrix_metrics(matrix, method, comp, c, positions, groups, compatible_pairs)
                    row.update(n_c=sizes[kind], m_c=m_c, beta_c=m_c / n_c if n_c else np.nan,
                               budget_moment=budget_moment)
                    per_kind.setdefault((kind, method), []).append(row)
                    if kind in ('genuine', 'mixed', 'malicious', 'mixed_control'):
                        cohort_rows.append(dict(
                            base, kind=kind, method=method, cohort=c, n_c=n_c, m_c=m_c,
                            beta_c=m_c / n_c if n_c else np.nan, target_size=row['target_size'],
                            A_mean=row['A_mean'], B_mean=row['B_mean'], C_mean=row['C_mean'],
                            elig_rms=row['elig_rms'], eig_max=row['eig_max'],
                            target_energy=row['target_energy']))

            if not attacked:
                # section 4 on the genuine-only run; item frequencies are ground truth, validation only
                masks = {'all': ~np.eye(config.B, dtype=bool), 'compatible': compatible_mask,
                         'eligible': comp.M[c].astype(bool)}
                for m_index, method in enumerate(RC.METHODS):
                    primary = (RC.zero_diagonal(matrices['genuine'][method]) if method in ('E1', 'E2')
                               else matrices['genuine'][method])
                    tri[m_index, c] = primary[comp.all_pairs]
                    for pair_set, mask in masks.items():
                        if pair_set == 'compatible' and method not in ('E1', 'E2'):
                            continue                                # structurally masked: not an estimate
                        genuine_rows.append(dict(base, cohort=c, n_c=n_c, method=method, pair_set=pair_set,
                                                 **RC.pair_set_metrics(primary, mask)))
                frequencies = np.bincount(rows.items[index], minlength=config.d) / n_c
                a = enc.A[c].astype(np.float64)
                expectation = delta ** 2 * (a.T * frequencies) @ a
                e2 = RC.zero_diagonal(matrices['genuine']['E2'])
                deviation = RC.zero_diagonal(e2 - expectation)
                tri[len(RC.METHODS), c] = deviation[comp.all_pairs]
                ce, ct = e2[compatible_pairs], expectation[compatible_pairs]
                expectation_rows.append(dict(
                    cohort=c, rms_e2_compatible=np.sqrt((ce ** 2).mean()),
                    rms_expectation_compatible=np.sqrt((ct ** 2).mean()),
                    rms_deviation_compatible=np.sqrt(((ce - ct) ** 2).mean()),
                    rms_deviation_eligible=np.sqrt((deviation[comp.pairs(c)] ** 2).mean()),
                    rms_deviation_all=np.sqrt((deviation[comp.all_pairs] ** 2).mean()),
                    slope_compatible=float((ce * ct).sum() / (ct ** 2).sum()),
                    correlation_compatible=float(np.corrcoef(ce, ct)[0, 1])))
                # per-user variance of the kept product, eligible pairs
                z = reports_c.astype(np.float64) - p0
                iu, ju = comp.pairs(c)
                second = ((z ** 2).T @ (z ** 2) / n_c)[iu, ju]
                first = matrices['genuine']['E3'][iu, ju]
                row = dict(cohort=c, E3=float((second - first ** 2).mean()))
                for method in RC.RETENTION:
                    kept_mean = matrices['genuine'][method][iu, ju]
                    row[method] = float((second_moments[method] - kept_mean ** 2).mean())
                variance_rows.append(row)

            if task['example'] and c == 0:
                key = f'{dataset}_{attack}_{beta:g}'
                for kind, by_method in matrices.items():
                    for method in ('E1', 'E2', 'E3'):
                        if kind in ('genuine', 'mixed', 'malicious', 'control') and (
                                method == 'E3' or kind == 'genuine'):
                            examples[f'{key}_{kind}_{method}'] = by_method[method].astype(np.float32)
                examples[f'{key}_targets'] = positions
        for (kind, method), rows_ in per_kind.items():
            run_rows.append(dict(base, kind=kind, method=method, **_mean_rows(rows_)))
    extras = dict(dataset=dataset, n=total, replicate=replicate)
    return dict(
        key=(dataset, total, replicate), run_rows=run_rows, cohort_rows=cohort_rows,
        genuine_rows=genuine_rows, tri=tri, examples=examples,
        variance=dict(extras, **pd.DataFrame(variance_rows).drop(columns='cohort').mean().to_dict()),
        expectation=dict(extras, **pd.DataFrame(expectation_rows).drop(columns='cohort').mean().to_dict()))


def retention_draws(task: dict) -> list:
    """Repeated independent retention draws on one stored run (reports fixed): the variance the dropping adds,
    against its theoretical value (1 / pi - 1) * sum_u W_u^2 / n^2, and the mean of the draws against E3."""
    run = rappor_run.load_run(task['runs_dir'], task['name'])
    config = RapporConfig(**run.visible.parameters)
    comp, p0 = RC.compatibility(config), config.effective.p0
    seed = run_seed(task['seed'], task['name'])
    visible, _ = RC.permuted_run(run, rappor_run.stream(seed, 'row_permutation'))
    out = []
    for method, pi in RC.RETENTION.items():
        per_cohort = []
        for c in range(config.C):
            reports = visible.reports[visible.cohorts == c]
            n_c = len(reports)
            z = reports.astype(np.float64) - p0
            iu, ju = comp.pairs(c)
            fixed = (z.T @ z / n_c)[iu, ju]
            theoretical = (1 / pi - 1) * ((z ** 2).T @ (z ** 2))[iu, ju] / n_c ** 2
            z32 = z.astype(np.float32)
            draws = np.empty((task['draws'], len(iu)))
            for k in range(task['draws']):
                rng = rappor_run.stream(seed, 'retention_draw', method, c, k)
                sums, = RC.randomized_pair_sums([(z32, np.ones((1, n_c), dtype=bool))], (iu, ju), pi, rng,
                                                task['chunk_rows'])
                draws[k] = sums[0] / n_c
            per_cohort.append(dict(
                retention_variance=float(draws.var(axis=0, ddof=1).mean()),
                retention_variance_theory=float(theoretical.mean()),
                rms_mean_minus_e3=float(np.sqrt(((draws.mean(axis=0) - fixed) ** 2).mean())),
                rms_expected=float(np.sqrt(theoretical.mean() / task['draws'])),
                e3_mean_square=float((fixed ** 2).mean())))
        out.append(dict(dataset=task['dataset'], n=task['n'], replicate=task['replicate'], attack=task['attack'],
                        beta=task['beta'], method=method, pi=pi, draws=task['draws'],
                        **pd.DataFrame(per_cohort).mean().to_dict()))
    return out


# ---------------------------------------------------------------------------------------------------------
# Statistics over replicates
# ---------------------------------------------------------------------------------------------------------

def describe(values) -> dict:
    """Mean, standard deviation, 95% confidence interval (Student t) and count of finite values."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return dict(mean=np.nan, sd=np.nan, ci_low=np.nan, ci_high=np.nan, replicates=0)
    mean = float(v.mean())
    if n == 1:
        return dict(mean=mean, sd=np.nan, ci_low=np.nan, ci_high=np.nan, replicates=1)
    sd = float(v.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return dict(mean=mean, sd=sd, ci_low=mean - half, ci_high=mean + half, replicates=n)


def paired(a, b) -> dict:
    """a - b on the same replicates: mean, sd, 95% CI, effect size d_z = mean / sd, t test."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    diff = a[keep] - b[keep]
    out = {f'difference_{k}' if k != 'replicates' else k: v for k, v in describe(diff).items()}
    out.update(mean_a=float(a[keep].mean()) if keep.any() else np.nan,
               mean_b=float(b[keep].mean()) if keep.any() else np.nan, effect_size_dz=np.nan, t=np.nan,
               p_value=np.nan)
    if len(diff) > 1 and diff.std(ddof=1) > 0:
        test = stats.ttest_1samp(diff, 0.0)
        out.update(effect_size_dz=float(diff.mean() / diff.std(ddof=1)), t=float(test.statistic),
                   p_value=float(test.pvalue))
    return out


def summarise(frame: pd.DataFrame, by: list, columns: list) -> pd.DataFrame:
    """Long table: one row per group and measurement with mean, sd, 95% CI and replicates."""
    out = []
    for key, part in frame.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for column in columns:
            if column in part:
                out.append(dict(zip(by, key), measurement=column, **describe(part[column])))
    return pd.DataFrame(out)


def pairwise_expectation(tri: np.ndarray, masks: dict) -> list:
    """Expectation of every fixed pair estimated over replicates (same encoding), per pair set.

    tri: (replicates, cohorts, pairs) entries of one method. Under a zero expectation the estimate of a pair
    is pure noise with variance s^2 / R, so its RMS over pairs is compared with that noise floor, and
    mean(estimate^2 - s^2 / R) is an unbiased estimate of the mean squared expectation (jackknife over
    replicates for its interval; it can be negative).
    """
    replicates = tri.shape[0]
    t_crit = stats.t.ppf(0.975, replicates - 1)
    out = []
    for pair_set, mask in masks.items():
        x = tri[:, mask].astype(np.float64)                     # (replicates, selected pairs)
        if x.shape[1] == 0:
            continue
        estimate, variance = x.mean(axis=0), x.var(axis=0, ddof=1)
        standard_error = np.sqrt(variance / replicates)
        t = np.divide(estimate, standard_error, out=np.zeros_like(estimate), where=standard_error > 0)

        def debiased(sample):
            r = sample.shape[0]
            return float((sample.mean(axis=0) ** 2 - sample.var(axis=0, ddof=1) / r).mean())

        full = debiased(x)
        leave_one_out = np.array([debiased(np.delete(x, r, axis=0)) for r in range(replicates)])
        jackknife_se = float(np.sqrt((replicates - 1) / replicates
                                     * ((leave_one_out - leave_one_out.mean()) ** 2).sum()))
        per_replicate_mean = describe(x.mean(axis=1))
        quantiles = np.quantile(estimate, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        out.append(dict(
            pair_set=pair_set, pairs=x.shape[1], replicates=replicates,
            mean_signed=per_replicate_mean['mean'], mean_signed_ci_low=per_replicate_mean['ci_low'],
            mean_signed_ci_high=per_replicate_mean['ci_high'],
            mean_abs_estimate=float(np.abs(estimate).mean()), rms_estimate=float(np.sqrt((estimate ** 2).mean())),
            noise_floor_rms=float(np.sqrt((variance / replicates).mean())),
            rms_over_noise_floor=float(np.sqrt((estimate ** 2).mean() / (variance / replicates).mean())),
            debiased_mean_square=full, debiased_ci_low=full - t_crit * jackknife_se,
            debiased_ci_high=full + t_crit * jackknife_se,
            debiased_rms=float(np.sqrt(max(full, 0.0))),
            share_ci_excludes_zero=float((np.abs(t) > t_crit).mean()), t_sd=float(t.std()),
            max_abs_estimate=float(np.abs(estimate).max()),
            **{f'estimate_q{int(q * 100):02d}': float(v)
               for q, v in zip([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], quantiles)},
            _estimate=estimate, _pair_variance=variance))
    return out


def area_under_curve(attacked, genuine) -> float:
    """P(attacked value > genuine value) over all pairs of replicates (ties count half)."""
    a, g = np.asarray(attacked, dtype=np.float64), np.asarray(genuine, dtype=np.float64)
    a, g = a[np.isfinite(a)], g[np.isfinite(g)]
    if not len(a) or not len(g):
        return np.nan
    return float(((a[:, None] > g[None, :]).mean() + 0.5 * (a[:, None] == g[None, :]).mean()))


# ---------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------

def build_tables(results, draws, config, args) -> dict:
    comp = RC.compatibility(config)
    p1, p0, delta = config.effective
    runs = pd.DataFrame([row for r in results for row in r['run_rows']])
    cohorts = pd.DataFrame([row for r in results for row in r['cohort_rows']])
    genuine_cohorts = pd.DataFrame([row for r in results for row in r['genuine_rows']])
    metric_names = ['mean', 'mean_abs', 'rms', 'max_abs', 'frobenius', 'eig_max', 'spectral_radius']
    tables = {'compatibility_check': pd.DataFrame(RC.check_compatibility(comp)), 'run_metrics': runs,
              'cohort_attack_metrics': cohorts, 'genuine_cohort_metrics': genuine_cohorts}

    # section 4: measurements on genuine-only runs (run value = mean over cohorts)
    genuine_runs = genuine_cohorts.groupby(KEYS + ['method', 'pair_set'], sort=False)[
        metric_names + ['n_c']].mean().reset_index()
    tables['genuine_metrics_summary'] = summarise(genuine_runs, ['dataset', 'n', 'method', 'pair_set'],
                                                  metric_names)

    # section 4: expectation of every fixed pair over replicates
    masks = {'all': np.ones((config.C, len(comp.all_pairs[0])), dtype=bool)}
    masks['eligible'] = np.stack([comp.M[c][comp.all_pairs].astype(bool) for c in range(config.C)])
    masks['compatible'] = ~masks['eligible']
    stacks, expectation_rows, histogram_rows, pair_variance = {}, [], [], {}
    for r in results:
        stacks.setdefault(r['key'][:2], []).append(r['tri'])
    for (dataset, n), parts in stacks.items():
        tri = np.stack(parts)                                   # (replicates, methods, cohorts, pairs)
        for m_index, method in enumerate(TRI_METHODS):
            masked = method in RC.RETENTION or method == 'E3'      # only eligible entries are estimates
            for row in pairwise_expectation(tri[:, m_index],
                                            {'eligible': masks['eligible']} if masked else masks):
                estimate, variance = row.pop('_estimate'), row.pop('_pair_variance')
                if masked:
                    pair_variance[(dataset, n, method)] = variance
                expectation_rows.append(dict(dataset=dataset, n=n, method=method, **row))
                if row['pair_set'] == 'eligible':
                    counts, edges = np.histogram(estimate, bins=41)
                    histogram_rows += [dict(dataset=dataset, n=n, method=method, pair_set='eligible',
                                            bin_low=edges[i], bin_high=edges[i + 1], pairs=int(counts[i]))
                                       for i in range(len(counts))]
    tables['pairwise_expectation'] = pd.DataFrame(expectation_rows)
    tables['pairwise_expectation_histogram'] = pd.DataFrame(histogram_rows)

    # section 4: E2 against its conditional expectation
    expectation = pd.DataFrame([r['expectation'] for r in results])
    tables['e2_expectation_check'] = summarise(
        expectation, ['dataset', 'n'], [c for c in expectation.columns if c not in KEYS])

    # sections 4 and 9: noise against cohort size
    eligible = genuine_runs[genuine_runs.pair_set == 'eligible']
    scaling = []
    for (dataset, method), part in eligible.groupby(['dataset', 'method'], sort=False):
        if part.n_c.nunique() < 2:
            continue                                            # one cohort size: no slope
        fit = stats.linregress(np.log(part.n_c), np.log(part.rms))
        half = stats.t.ppf(0.975, len(part) - 2) * fit.stderr
        scaling.append(dict(dataset=dataset, method=method, slope_log_rms_on_log_cohort_size=fit.slope,
                            ci_low=fit.slope - half, ci_high=fit.slope + half, expected_slope=-0.5,
                            runs=len(part)))
    tables['noise_scaling'] = pd.DataFrame(scaling, columns=[
        'dataset', 'method', 'slope_log_rms_on_log_cohort_size', 'ci_low', 'ci_high', 'expected_slope', 'runs'])

    # section 5: variance inflation of randomized retention
    variance = pd.DataFrame([r['variance'] for r in results])
    rms = eligible.pivot_table(index=KEYS, columns='method', values='rms').reset_index()
    inflation = []
    for (dataset, n), part in variance.groupby(['dataset', 'n'], sort=False):
        squares = rms[(rms.dataset == dataset) & (rms.n == n)]
        for method in ('E3', 'E4', 'E5'):
            pi = RC.RETENTION.get(method, 1.0)
            per_user = describe(part[method] / part['E3'])
            per_run = describe(squares[method] ** 2 / squares['E3'] ** 2)
            across = pair_variance[(dataset, n, method)].mean() / pair_variance[(dataset, n, 'E3')].mean()
            inflation.append(dict(
                dataset=dataset, n=n, method=method, pi=pi, theory=1 / pi,
                per_user_ratio=per_user['mean'], per_user_ci_low=per_user['ci_low'],
                per_user_ci_high=per_user['ci_high'],
                squared_rms_ratio=per_run['mean'], squared_rms_ci_low=per_run['ci_low'],
                squared_rms_ci_high=per_run['ci_high'],
                across_replicates_ratio=float(across), replicates=per_user['replicates']))
    tables['variance_inflation'] = pd.DataFrame(inflation)
    draws = pd.DataFrame(draws)
    tables['retention_draws'] = draws
    decomposition = []
    if len(draws):
        for (dataset, n, method), part in draws[draws.attack == 'none'].groupby(['dataset', 'n', 'method'],
                                                                                 sort=False):
            population = float(pair_variance[(dataset, n, 'E3')].mean())
            total = float(pair_variance[(dataset, n, method)].mean())
            retention = float(part.retention_variance.mean())
            decomposition.append(dict(
                dataset=dataset, n=n, method=method, pi=RC.RETENTION[method], runs_with_draws=len(part),
                population_variance=population, retention_variance=retention,
                retention_variance_theory=float(part.retention_variance_theory.mean()),
                population_plus_retention=population + retention, total_variance_observed=total,
                retention_over_population=retention / population, theory_retention_over_population=(
                    1 / RC.RETENTION[method] - 1),
                total_over_population=total / population, theory_total_over_population=1 / RC.RETENTION[method]))
    tables['variance_decomposition'] = pd.DataFrame(decomposition)

    # section 6: groups A, B, C per kind, with the paired difference from the matched genuine-only run
    genuine = runs[runs.kind == 'genuine'].set_index(KEYS + ['method'])
    attacked = runs[runs.kind != 'genuine']
    group_rows, prediction_rows = [], []
    for (dataset, n, beta, attack, kind, method), part in attacked.groupby(
            ['dataset', 'n', 'beta', 'attack', 'kind', 'method'], sort=False):
        control = genuine.loc[[(dataset, n, r, method) for r in part.replicate]]
        for group in 'ABC':
            row = dict(dataset=dataset, n=n, beta=beta, attack=attack, kind=kind, method=method, group=group,
                       pairs=float(part[f'{group}_pairs'].mean()))
            for name in ('mean', 'mean_abs', 'rms', 'variance'):
                d = describe(part[f'{group}_{name}'])
                row.update({name: d['mean'], f'{name}_sd': d['sd'], f'{name}_ci_low': d['ci_low'],
                            f'{name}_ci_high': d['ci_high']})
            difference = paired(part[f'{group}_mean'].to_numpy(), control[f'{group}_mean'].to_numpy())
            row.update(genuine_only_mean=difference['mean_b'], difference_mean=difference['difference_mean'],
                       difference_ci_low=difference['difference_ci_low'],
                       difference_ci_high=difference['difference_ci_high'],
                       effect_size_dz=difference['effect_size_dz'], p_value=difference['p_value'],
                       replicates=difference['replicates'])
            group_rows.append(row)
    tables['group_residuals'] = pd.DataFrame(group_rows)

    # section 6: mixed residual against beta_c * E[R_malicious] (expectation from the other replicates)
    for (dataset, n, beta, attack, method), part in attacked[attacked.kind == 'mixed'].groupby(
            ['dataset', 'n', 'beta', 'attack', 'method'], sort=False):
        fake = attacked[(attacked.kind == 'malicious') & (attacked.dataset == dataset) & (attacked.n == n)
                        & (attacked.beta == beta) & (attacked.attack == attack) & (attacked.method == method)]
        fake = fake.set_index('replicate').loc[part.replicate]
        control = genuine.loc[[(dataset, n, r, method) for r in part.replicate]]
        for group in 'ABC':
            fake_mean = fake[f'{group}_mean'].to_numpy()
            count = np.isfinite(fake_mean).sum()
            leave_one_out = (np.nansum(fake_mean) - np.nan_to_num(fake_mean)) / np.maximum(
                count - np.isfinite(fake_mean), 1)
            predicted = part.beta_c.to_numpy() * leave_one_out
            observed = part[f'{group}_mean'].to_numpy() - control[f'{group}_mean'].to_numpy()
            d_obs, d_pred, gap = describe(observed), describe(predicted), paired(observed, predicted)
            prediction_rows.append(dict(
                dataset=dataset, n=n, beta=beta, attack=attack, method=method, group=group,
                mean_beta_c=float(part.beta_c.mean()), malicious_expectation=float(np.nanmean(fake_mean)),
                observed_mixed_minus_genuine=d_obs['mean'], observed_ci_low=d_obs['ci_low'],
                observed_ci_high=d_obs['ci_high'], predicted=d_pred['mean'],
                observed_minus_predicted=gap['difference_mean'], gap_ci_low=gap['difference_ci_low'],
                gap_ci_high=gap['difference_ci_high'], gap_p_value=gap['p_value'],
                replicates=gap['replicates']))
    tables['mixed_vs_prediction'] = pd.DataFrame(prediction_rows)

    # section 7: attacks against budget-matched controls
    budget_rows = []
    measures = ['A_mean', 'B_mean', 'C_mean', 'elig_mean', 'all_mean', 'eig_max', 'target_energy']
    for (dataset, n, beta, attack, method), part in attacked.groupby(
            ['dataset', 'n', 'beta', 'attack', 'method'], sort=False):
        by_kind = {kind: sub.set_index('replicate') for kind, sub in part.groupby('kind')}
        for actual, control_kind in (('malicious', 'control'), ('mixed', 'mixed_control')):
            a, b = by_kind[actual], by_kind[control_kind].loc[by_kind[actual].index]
            for measure in measures:
                comparison = paired(a[measure].to_numpy(), b[measure].to_numpy())
                budget_rows.append(dict(
                    dataset=dataset, n=n, beta=beta, attack=attack, method=method, population=actual,
                    measurement=measure, attack_mean=comparison['mean_a'], control_mean=comparison['mean_b'],
                    analytic_given_k=(float(b.budget_moment.mean())
                                      if control_kind == 'control' and method in ('E2',)
                                      and measure in ('all_mean', 'elig_mean') else np.nan),
                    difference=comparison['difference_mean'], ci_low=comparison['difference_ci_low'],
                    ci_high=comparison['difference_ci_high'], effect_size_dz=comparison['effect_size_dz'],
                    p_value=comparison['p_value'], replicates=comparison['replicates']))
    tables['budget_control'] = pd.DataFrame(budget_rows)

    # section 8: spectra
    spectral_columns = ['eig_max', 'eig_second', 'eigengap', 'spectral_radius', 'frobenius', 'alignment',
                        'target_energy', 'target_reference', 'target_size', 'ok', 'eig_max_raw',
                        'spectral_radius_raw', 'frobenius_raw']
    tables['spectral_summary'] = summarise(runs, ['dataset', 'n', 'beta', 'attack', 'kind', 'method'],
                                           spectral_columns)

    # section 9: paired method comparisons on the same runs
    comparison_rows = []
    wide = runs[runs.kind.isin(['genuine', 'mixed'])]
    for (dataset, n, beta, attack), part in wide.groupby(['dataset', 'n', 'beta', 'attack'], sort=False):
        by_method = {m: sub.set_index('replicate') for m, sub in part.groupby('method')}
        for first, second in (('E1', 'E3'), ('E2', 'E3'), ('E3', 'E4'), ('E3', 'E5')):
            a, b = by_method[first], by_method[second].loc[by_method[first].index]
            for measure in ('elig_rms', 'elig_mean', 'eig_max', 'eigengap', 'spectral_radius', 'target_energy',
                            'A_mean', 'C_mean'):
                comparison_rows.append(dict(
                    dataset=dataset, n=n, beta=beta, attack=attack, comparison=f'{first} vs {second}',
                    measurement=measure, **paired(a[measure].to_numpy(), b[measure].to_numpy())))
    tables['method_comparisons'] = pd.DataFrame(comparison_rows)

    # section 9: the same comparisons on what an attack adds. gain = attacked run - its matched genuine-only
    # run, per replicate; shift = mean gain in units of the genuine-only sd across replicates
    signal_rows = []
    mixed_runs = runs[runs.kind == 'mixed']
    for (dataset, n, beta, attack), part in mixed_runs.groupby(['dataset', 'n', 'beta', 'attack'], sort=False):
        gains, shifts = {}, {}
        for method, sub in part.groupby('method'):
            sub = sub.set_index('replicate')
            base = genuine.loc[[(dataset, n, r, method) for r in sub.index]]
            gains[method], shifts[method] = {}, {}
            for measure in ('eig_max', 'eigengap', 'target_energy', 'A_mean'):
                gain = sub[measure].to_numpy() - base[measure].to_numpy()
                noise = np.nanstd(base[measure].to_numpy(), ddof=1)
                gains[method][measure] = pd.Series(gain, index=sub.index)
                shifts[method][measure] = float(np.nanmean(gain) / noise) if noise > 0 else np.nan
        for first, second in (('E1', 'E3'), ('E2', 'E3'), ('E3', 'E4'), ('E3', 'E5')):
            for measure in ('eig_max', 'eigengap', 'target_energy', 'A_mean'):
                a = gains[first][measure]
                b = gains[second][measure].loc[a.index]
                comparison = paired(a.to_numpy(), b.to_numpy())
                signal_rows.append(dict(
                    dataset=dataset, n=n, beta=beta, attack=attack, comparison=f'{first} vs {second}',
                    measurement=measure, gain_a=comparison['mean_a'], gain_b=comparison['mean_b'],
                    difference=comparison['difference_mean'], ci_low=comparison['difference_ci_low'],
                    ci_high=comparison['difference_ci_high'], effect_size_dz=comparison['effect_size_dz'],
                    p_value=comparison['p_value'], shift_a=shifts[first][measure],
                    shift_b=shifts[second][measure], replicates=comparison['replicates']))
    tables['method_signal'] = pd.DataFrame(signal_rows)

    # sections 6 and 9: separation of attacked runs from their matched genuine-only runs
    separation_rows = []
    for (dataset, n, beta, attack, kind, method), part in attacked[
            attacked.kind.isin(['mixed', 'mixed_control'])].groupby(
            ['dataset', 'n', 'beta', 'attack', 'kind', 'method'], sort=False):
        control = genuine.loc[[(dataset, n, r, method) for r in part.replicate]]
        for measure in ('eig_max', 'eigengap', 'target_energy', 'A_mean', 'elig_mean', 'elig_rms'):
            a, g = part[measure].to_numpy(), control[measure].to_numpy()
            comparison = paired(a, g)
            pooled = np.sqrt((np.nanvar(a, ddof=1) + np.nanvar(g, ddof=1)) / 2)
            separation_rows.append(dict(
                dataset=dataset, n=n, beta=beta, attack=attack, kind=kind, method=method, measurement=measure,
                attacked_mean=comparison['mean_a'], genuine_mean=comparison['mean_b'],
                difference=comparison['difference_mean'], ci_low=comparison['difference_ci_low'],
                ci_high=comparison['difference_ci_high'], effect_size_dz=comparison['effect_size_dz'],
                cohens_d=(comparison['mean_a'] - comparison['mean_b']) / pooled if pooled > 0 else np.nan,
                auc=area_under_curve(a, g), p_value=comparison['p_value'], replicates=comparison['replicates']))
    tables['separation'] = pd.DataFrame(separation_rows)

    # section 9: trend in the attacker fraction, one slope per population (its four matched runs)
    trend_rows = []
    mixed = runs[runs.kind.isin(['mixed', 'genuine'])]
    for (dataset, n, method), part in mixed.groupby(['dataset', 'n', 'method'], sort=False):
        base = part[part.kind == 'genuine'].set_index('replicate')
        for attack in args.attacks:
            sub = part[part.attack == attack]
            for measure in ('A_mean', 'B_mean', 'C_mean', 'eig_max', 'target_energy'):
                slopes = []
                for replicate, rows_ in sub.groupby('replicate'):
                    x = np.r_[0.0, rows_.beta_c.to_numpy()]
                    y = np.r_[base.loc[replicate, measure], rows_[measure].to_numpy()]
                    keep = np.isfinite(x) & np.isfinite(y)
                    if keep.sum() >= 3:
                        slopes.append(np.polyfit(x[keep], y[keep], 1)[0])
                d = describe(slopes)
                test = stats.ttest_1samp(slopes, 0.0) if len(slopes) > 1 else None
                trend_rows.append(dict(
                    dataset=dataset, n=n, attack=attack, method=method, measurement=measure,
                    slope_per_unit_beta=d['mean'], sd=d['sd'], ci_low=d['ci_low'], ci_high=d['ci_high'],
                    effect_size_dz=d['mean'] / d['sd'] if d['sd'] else np.nan,
                    p_value=float(test.pvalue) if test else np.nan, replicates=d['replicates']))
    tables['beta_trend'] = pd.DataFrame(trend_rows)
    return tables


# ---------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------

def write_report(path, args, config, tables, counts, elapsed):
    p1, p0, delta = config.effective
    large, small = max(args.n), min(args.n)
    beta_max = max(args.ratios)
    f4, f5, sci = '{:.4f}', '{:.5f}', '{:.2e}'

    def pick(name, **where):
        frame = tables[name]
        for column, value in where.items():
            frame = frame[frame[column].isin(value) if isinstance(value, (list, tuple)) else frame[column] == value]
        return frame

    check = tables['compatibility_check']
    summary = tables['genuine_metrics_summary']
    eligible = summary[(summary.pair_set == 'eligible') & summary.measurement.isin(['mean', 'rms', 'eig_max'])]
    eligible = eligible.pivot_table(index=['dataset', 'n', 'method'], columns='measurement',
                                    values='mean', sort=False).reset_index()
    pairwise = pick('pairwise_expectation', n=large)[[
        'dataset', 'method', 'pair_set', 'pairs', 'mean_signed', 'rms_estimate', 'noise_floor_rms',
        'rms_over_noise_floor', 'debiased_mean_square', 'debiased_ci_low', 'debiased_ci_high',
        'share_ci_excludes_zero']]
    groups = pick('group_residuals', n=large, beta=beta_max, method='E3', kind=['mixed', 'malicious', 'control'])[[
        'dataset', 'attack', 'kind', 'group', 'pairs', 'mean', 'mean_ci_low', 'mean_ci_high', 'rms',
        'genuine_only_mean', 'difference_mean', 'effect_size_dz']]
    prediction = pick('mixed_vs_prediction', n=large, method='E3', group='A')[[
        'dataset', 'beta', 'attack', 'mean_beta_c', 'malicious_expectation', 'observed_mixed_minus_genuine',
        'predicted', 'observed_minus_predicted', 'gap_ci_low', 'gap_ci_high']]
    budget = pick('budget_control', n=large, beta=beta_max, method='E3',
                  measurement=['A_mean', 'C_mean', 'eig_max', 'target_energy'])[[
        'dataset', 'attack', 'population', 'measurement', 'attack_mean', 'control_mean', 'difference',
        'ci_low', 'ci_high', 'effect_size_dz']]
    analytic = pick('budget_control', n=large, method='E2', population='malicious',
                    measurement=['all_mean', 'elig_mean'])[[
        'dataset', 'beta', 'attack', 'measurement', 'control_mean', 'analytic_given_k', 'attack_mean']]
    spectral = tables['spectral_summary']
    spectral = spectral[(spectral.kind.isin(['genuine', 'mixed'])) & (spectral.n == large)
                        & spectral.measurement.isin(['eig_max', 'eigengap', 'target_energy', 'target_reference'])]
    spectral = spectral.pivot_table(index=['dataset', 'attack', 'beta', 'method'], columns='measurement',
                                    values='mean', sort=False).reset_index()
    separation = pick('separation', kind='mixed', measurement='eig_max', method=['E1', 'E2', 'E3', 'E4', 'E5'])
    separation = separation.pivot_table(index=['dataset', 'n', 'attack', 'beta'], columns='method',
                                        values='auc', sort=False).reset_index()
    energy = pick('separation', kind='mixed', measurement='target_energy', method=['E1', 'E2', 'E3', 'E4', 'E5'])
    energy = energy.pivot_table(index=['dataset', 'n', 'attack', 'beta'], columns='method',
                                values='auc', sort=False).reset_index()
    comparisons = pick('method_comparisons', n=large, beta=[0.0, beta_max],
                       measurement=['elig_rms', 'eig_max', 'target_energy'])[[
        'dataset', 'attack', 'beta', 'comparison', 'measurement', 'mean_a', 'mean_b', 'difference_mean',
        'difference_ci_low', 'difference_ci_high', 'effect_size_dz', 'p_value']]
    signal = pick('method_signal', n=large, measurement=['eig_max', 'target_energy'])[[
        'dataset', 'attack', 'beta', 'comparison', 'measurement', 'gain_a', 'gain_b', 'difference', 'ci_low',
        'ci_high', 'shift_a', 'shift_b']]
    within = pick('group_residuals', n=large, beta=beta_max, kind='malicious', group='A',
                  method=['E1', 'E2', 'E3'])[[
        'dataset', 'attack', 'method', 'pairs', 'mean', 'mean_ci_low', 'mean_ci_high']]
    trend = pick('beta_trend', n=large, method='E3')[[
        'dataset', 'attack', 'measurement', 'slope_per_unit_beta', 'ci_low', 'ci_high', 'effect_size_dz']]

    text = [
        '# Bloom-filter RAPPOR, stage 2: compatibility correction of the second-moment matrix', '',
        'Written by `attacker_detector/frequency_oracles/studies/rappor/correction_validation.py` from the stored stage 1 runs. Every '
        'number is in `tables/*.csv`; this file shows the slices that answer the questions of the stage. '
        'No model is trained.', '',
        '## Setting', '',
        f'- stored runs: `{args.runs}` ({counts["runs"]} runs of {counts["populations"]} populations; none '
        'regenerated)',
        f'- d = {config.d}, B = {config.B}, h = {config.h}, C = {config.C}; p1 = {p1:.6g}, p0 = {p0:.6g}, '
        f'delta = {delta:.6g}',
        f'- methods: E1 empirical covariance, E2 background-centred second moment, E3 = M * E2, '
        f'E4 / E5 randomized retention with pi = {RC.RETENTION["E4"]} / {RC.RETENTION["E5"]}. E2 to E5 are not '
        'covariance matrices.',
        '- every matrix is computed inside one cohort; rows are randomly permuted before processing',
        f'- unit of every interval: the replicate ({args.experiments_note}); a run value is the mean over its '
        f'{config.C} cohorts',
        f'- analysis seed {args.seed}; {elapsed:.0f} s', '',
        '## 1. Compatibility matrix', '',
        markdown_table(check[['cohort', 'symmetric', 'zero_diagonal',
                              'retained_pairs_incompatible_with_every_item', 'eligible_pairs',
                              'stage1_never_jointly_activated', 'compatible_pairs', 'matches_stage1']]), '',
        '## 2. Genuine reports: do the corrected matrices vanish?', '',
        'Eligible pairs only (masked zeros are not counted). Mean over replicates of the signed mean entry, the '
        'RMS entry and the largest algebraic eigenvalue. The RMS and the eigenvalue are finite-sample noise and '
        'shrink with the cohort size; they are not bias.', '',
        markdown_table(eligible, {'mean': sci, 'rms': f5, 'eig_max': f4}), '',
        'RMS against cohort size (log-log slope, expected -0.5):', '',
        markdown_table(tables['noise_scaling'], {'slope_log_rms_on_log_cohort_size': '{:.3f}',
                                                 'ci_low': '{:.3f}', 'ci_high': '{:.3f}',
                                                 'expected_slope': '{:.1f}'}), '',
        f'### Expectation of every fixed pair, estimated over replicates (N = {large})', '',
        '`rms_estimate` is the RMS over pairs of the per-pair mean over replicates; `noise_floor_rms` is what '
        'that RMS is when every expectation is zero. `debiased_mean_square` estimates the mean squared '
        'expectation without the noise (jackknife interval over replicates; zero inside the interval = no '
        'detectable expectation). `share_ci_excludes_zero` is 0.05 under zero expectations.', '',
        markdown_table(pairwise, {'mean_signed': sci, 'rms_estimate': sci, 'noise_floor_rms': sci,
                                  'rms_over_noise_floor': '{:.3f}', 'debiased_mean_square': sci,
                                  'debiased_ci_low': sci, 'debiased_ci_high': sci,
                                  'share_ci_excludes_zero': '{:.3f}'}), '',
        '### E2 against delta^2 A^T diag(item frequencies) A', '',
        markdown_table(tables['e2_expectation_check'][['dataset', 'n', 'measurement', 'mean', 'ci_low',
                                                       'ci_high', 'replicates']],
                       {'mean': f5, 'ci_low': f5, 'ci_high': f5}), '',
        '## 3. Randomized retention', '',
        'Variance of the randomized estimator relative to E3 on eligible genuine pairs. `per_user_ratio`: '
        'variance over users of the kept, reweighted product. `squared_rms_ratio`: squared RMS entry of the '
        'matrix, per run. `across_replicates_ratio`: variance of a fixed entry across replicates.', '',
        markdown_table(tables['variance_inflation'][[
            'dataset', 'n', 'method', 'theory', 'per_user_ratio', 'per_user_ci_low', 'per_user_ci_high',
            'squared_rms_ratio', 'squared_rms_ci_low', 'squared_rms_ci_high', 'across_replicates_ratio']],
            {c: '{:.3f}' for c in ['theory', 'per_user_ratio', 'per_user_ci_low', 'per_user_ci_high',
                                   'squared_rms_ratio', 'squared_rms_ci_low', 'squared_rms_ci_high',
                                   'across_replicates_ratio']}), '',
        'Two sources of variation kept apart: `population_variance` is the variance of an E3 entry across '
        'replicates; `retention_variance` is the variance across repeated retention draws on fixed reports.', '',
        markdown_table(tables['variance_decomposition'], {
            'population_variance': sci, 'retention_variance': sci, 'retention_variance_theory': sci,
            'population_plus_retention': sci, 'total_variance_observed': sci,
            'retention_over_population': '{:.3f}', 'theory_retention_over_population': '{:.3f}',
            'total_over_population': '{:.3f}', 'theory_total_over_population': '{:.3f}', 'pi': '{:.2f}'})
        if len(tables['variance_decomposition']) else '(no retention draws were requested)', '',
        f'## 4. Fake users: residuals by target group (E3, N = {large}, beta = {beta_max:g})', '',
        'A: both positions in T_c; B: one; C: none. `difference_mean` = this population minus the matched '
        'genuine-only run. Target positions come from ground truth and are used for this table only.', '',
        markdown_table(groups, {'pairs': '{:.0f}', 'mean': f5, 'mean_ci_low': f5, 'mean_ci_high': f5,
                                'rms': f5, 'genuine_only_mean': f5, 'difference_mean': f5,
                                'effect_size_dz': '{:.2f}'}), '',
        f'### Mixed population against beta_c * E[R_malicious] (E3, group A, N = {large})', '',
        'The identity mixed = (1 - beta_c) genuine + beta_c malicious holds for E2 to E5. It says how much of '
        'the fake reports\' matrix reaches the mixed matrix; it does not by itself show that fake users can be '
        'detected.', '',
        markdown_table(prediction, {'beta': '{:g}', 'mean_beta_c': f4, 'malicious_expectation': f5,
                                    'observed_mixed_minus_genuine': f5, 'predicted': f5,
                                    'observed_minus_predicted': f5, 'gap_ci_low': f5, 'gap_ci_high': f5}), '',
        f'### Fake reports only, target-target pairs: covariance against background-centred moment '
        f'(N = {large}, beta = {beta_max:g})', '',
        'E1 is centred at the fake reports\' own mean, E2 and E3 at p0. A positive E2 / E3 entry with a '
        'non-positive E1 entry means the target positions are jointly raised above the background rate; it is '
        'not co-occurrence within single fake reports beyond their marginals.', '',
        markdown_table(within, {'pairs': '{:.0f}', 'mean': f5, 'mean_ci_low': f5, 'mean_ci_high': f5}), '',
        f'## 5. Support-budget control (E3, N = {large}, beta = {beta_max:g})', '',
        '`control` = reports with the same number of one bits placed at random.', '',
        markdown_table(budget, {'attack_mean': f5, 'control_mean': f5, 'difference': f5, 'ci_low': f5,
                                'ci_high': f5, 'effect_size_dz': '{:.2f}'}), '',
        f'Analytic moment given K (E2, fake reports only, N = {large}): the mean over all pairs equals '
        'K(K-1)/(B(B-1)) - 2 p0 K/B + p0^2 for any report with K one bits; for the random controls the mean over '
        'eligible pairs has the same expectation.', '',
        markdown_table(analytic, {'beta': '{:g}', 'control_mean': '{:.6f}', 'analytic_given_k': '{:.6f}',
                                  'attack_mean': '{:.6f}'}), '',
        f'## 6. Spectrum (mixed population, N = {large})', '',
        'Zero-diagonal E1 and E2. `target_reference` = |T_c| / B, the target energy of a random direction.', '',
        markdown_table(spectral, {'beta': '{:g}', 'eig_max': f4, 'eigengap': f4, 'target_energy': '{:.3f}',
                                  'target_reference': '{:.3f}'}), '',
        '### Separation of attacked runs from genuine-only runs by the largest eigenvalue (AUC over replicates)',
        '', '0.5 = no separation, 1 = every attacked run above every genuine-only run.', '',
        markdown_table(separation, {'beta': '{:g}', **{m: '{:.3f}' for m in RC.METHODS}}), '',
        '### The same separation by the target energy of the leading eigenvector', '',
        'The target energy needs the true target positions: it says where the leading eigenvector points, it is '
        'not something a detector can compute.', '',
        markdown_table(energy, {'beta': '{:g}', **{m: '{:.3f}' for m in RC.METHODS}}), '',
        f'## 7. Paired method comparisons (N = {large})', '',
        markdown_table(comparisons, {'beta': '{:g}', 'mean_a': f5, 'mean_b': f5, 'difference_mean': f5,
                                     'difference_ci_low': f5, 'difference_ci_high': f5,
                                     'effect_size_dz': '{:.2f}', 'p_value': '{:.1e}'}), '',
        '### What an attack adds, method against method', '',
        '`gain` = attacked run minus its matched genuine-only run (mean over replicates); `difference` = gain_a '
        '- gain_b, paired by replicate; `shift` = mean gain divided by the standard deviation of the '
        'genuine-only runs across replicates.', '',
        markdown_table(signal, {'beta': '{:g}', 'gain_a': f5, 'gain_b': f5, 'difference': f5, 'ci_low': f5,
                                'ci_high': f5, 'shift_a': '{:.2f}', 'shift_b': '{:.2f}'}), '',
        f'## 8. Trend in the attacker fraction (E3, N = {large})', '',
        'Slope per unit of the actual attacker fraction, one fit per population over its matched runs.', '',
        markdown_table(trend, {'slope_per_unit_beta': f4, 'ci_low': f4, 'ci_high': f4,
                               'effect_size_dz': '{:.2f}'}), '',
    ]
    with open(path, 'w') as f:
        f.write('\n'.join(text))


# ---------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--runs', default=os.path.join(RESULTS_DIR, 'rappor_validation', 'runs'),
                    help='directory of the stored stage 1 runs')
    ap.add_argument('--output', '-o', default=os.path.join(RESULTS_DIR, 'rappor_correction'))
    ap.add_argument('--datasets', nargs='+', default=None, help='default: those of the stage 1 settings')
    ap.add_argument('--n', nargs='+', type=int, default=None)
    ap.add_argument('--ratios', nargs='+', type=float, default=None)
    ap.add_argument('--attacks', nargs='+', default=None)
    ap.add_argument('--experiments', type=int, default=None, help='replicates to use (the first ones)')
    ap.add_argument('--retention-draws', type=int, default=20,
                    help='independent retention draws per run of the retention study (0 = skip)')
    ap.add_argument('--retention-replicates', type=int, default=2,
                    help='genuine-only replicates per population and N used for the retention study')
    ap.add_argument('--chunk-rows', type=int, default=256, help='users per chunk of the randomized methods')
    ap.add_argument('--seed', type=int, default=42, help='seed of row permutation, controls and retention')
    ap.add_argument('--processes', type=int, default=4)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with open(os.path.join(os.path.dirname(os.path.normpath(args.runs)), 'settings.json')) as f:
        stage1 = json.load(f)
    for name, key in (('datasets', 'datasets'), ('n', 'n'), ('ratios', 'ratios'), ('attacks', 'attacks'),
                      ('experiments', 'experiments')):
        if getattr(args, name) is None:
            setattr(args, name, stage1[key])
    config = RapporConfig(**stage1['config'])
    args.experiments_note = f'{args.experiments} per population, N and attacker fraction'
    tables_dir = os.path.join(args.output, 'tables')
    os.makedirs(tables_dir, exist_ok=True)
    largest = max(args.n)
    tasks = [dict(runs_dir=args.runs, dataset=dataset, n=n, replicate=rep, ratios=list(args.ratios),
                  attacks=list(args.attacks), seed=args.seed, chunk_rows=args.chunk_rows,
                  example=(rep == 0 and n == largest))
             for dataset in args.datasets for n in args.n for rep in range(args.experiments)]
    draw_tasks = []
    if args.retention_draws > 0:
        middle = sorted(args.n)[len(args.n) // 2]
        for dataset in args.datasets:
            for n in args.n:
                for rep in range(min(args.retention_replicates, args.experiments)):
                    draw_tasks.append(dict(dataset=dataset, n=n, replicate=rep, attack='none', beta=0.0))
            for attack in args.attacks:
                draw_tasks.append(dict(dataset=dataset, n=middle, replicate=0, attack=attack,
                                       beta=sorted(args.ratios)[len(args.ratios) // 2]))
        for task in draw_tasks:
            task.update(runs_dir=args.runs, seed=args.seed, chunk_rows=args.chunk_rows,
                        draws=args.retention_draws,
                        name=rappor_run.run_name(task['dataset'], task['n'], task['replicate'], task['attack'],
                                                 task['beta']))
    per_population = 1 + len(args.ratios) * len(args.attacks)
    print(f"Bloom-filter RAPPOR compatibility correction -> {args.output}")
    print(f"  stored runs: {args.runs}")
    print(f"  {len(tasks)} populations x {per_population} runs = {len(tasks) * per_population} runs, "
          f"{len(draw_tasks)} runs with {args.retention_draws} retention draws, {args.processes} processes")
    failed = [c for c in RC.check_compatibility(RC.compatibility(config))
              if not (c['symmetric'] and c['zero_diagonal'] and c['matches_stage1']
                      and c['retained_pairs_incompatible_with_every_item'])]
    if failed:
        raise SystemExit(f'compatibility matrix failed its checks: {failed}')
    print(f"  compatibility matrix: symmetric, zero diagonal, no retained pair shared by an item, "
          f"pair counts equal stage 1 in all {config.C} cohorts")

    start, results, draws = time.time(), [], []
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ.setdefault(name, '1')
    pool = Pool(args.processes) if args.processes > 1 else None
    try:
        iterator = pool.imap_unordered(process_population, tasks) if pool else map(process_population, tasks)
        for done, result in enumerate(iterator, 1):
            results.append(result)
            if done % 10 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] populations done, {time.time() - start:.0f} s", flush=True)
        iterator = pool.imap_unordered(retention_draws, draw_tasks) if pool else map(retention_draws, draw_tasks)
        for done, result in enumerate(iterator, 1):
            draws += result
            if done % 4 == 0 or done == len(draw_tasks):
                print(f"  [{done}/{len(draw_tasks)}] retention-draw runs done, {time.time() - start:.0f} s",
                      flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    results.sort(key=lambda r: (args.datasets.index(r['key'][0]), r['key'][1], r['key'][2]))
    draws.sort(key=lambda r: (args.datasets.index(r['dataset']), r['n'], r['attack'], r['replicate'],
                              r['method']))

    tables = build_tables(results, draws, config, args)
    for name, frame in tables.items():
        frame.to_csv(os.path.join(tables_dir, f'{name}.csv'), index=False)
    examples = {}
    for r in results:
        examples.update(r['examples'])
    comp = RC.compatibility(config)
    for dataset in args.datasets:                       # mean over replicates: the fixed-pair expectation
        stack = np.stack([r['tri'] for r in results if r['key'][:2] == (dataset, largest)])
        for m_index, method in enumerate(RC.METHODS[:3]):
            examples[f'{dataset}_mean_{method}'] = RC.matrix_from_pairs(
                stack[:, m_index, 0].mean(axis=0), comp.all_pairs, config.B).astype(np.float32)
    np.savez_compressed(os.path.join(args.output, 'examples.npz'), **examples)
    elapsed = time.time() - start
    with open(os.path.join(args.output, 'settings.json'), 'w') as f:
        json.dump(dict(vars(args), config=config.as_dict(), methods=list(RC.METHODS), retention=RC.RETENTION,
                       example_n=largest), f, indent=2)
    write_report(os.path.join(args.output, 'validation_report.md'), args, config, tables,
                 dict(runs=len(tasks) * per_population, populations=len(tasks)), elapsed)
    print(f"  tables: {tables_dir}")
    print(f"  report: {os.path.join(args.output, 'validation_report.md')}")
    print(f"Done in {elapsed:.0f} s")


if __name__ == '__main__':
    main()
