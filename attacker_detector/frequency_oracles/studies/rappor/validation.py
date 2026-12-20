"""Stage 1 validation of Bloom-filter RAPPOR: mechanism, theoretical distributions and the Bloom-filter RAPPOR
adaptations of MGA-A and APA. No classifier is trained and no feature definition is touched.

    python -m attacker_detector.frequency_oracles.studies.rappor.validation --output results/rappor_validation

Design. For every population (uniform, zipf), total size N and replicate, one population of N genuine users is
simulated once (frequency_oracles/generation/rappor_run.py). Its N reports are the genuine-only run. For every
attacker fraction beta > 0 and attack, the last m = round(beta * N) users are replaced by fake users, so every
attacked run shares the genuine reports, cohorts and target set of its genuine-only run (matched comparison).

Groups in the tables:
  genuine            the N reports of the genuine-only run
  malicious          the m fake reports of an attacked run (attack mga-a or apa)
  genuine_replaced   the m reports the replaced users sent as genuine users: a genuine sample of the same size
                     and in the same cohorts as the fake reports, the noise floor of every distance below

Output directory:
  tables/per_run_metrics.csv          one row per run and group (sections B and C)
  tables/mechanism_per_run.csv        theoretical and empirical rates, means, variances per genuine-only run (A)
  tables/mechanism_correctness.csv    the same pooled per population and N
  tables/item_support_probability.csv empirical rate against p1^t * p0^(a - t), per overlap class (A)
  tables/distribution_matching.csv    mean over replicates of section B
  tables/attack_effectiveness.csv     mean over replicates of section C
  tables/cohort_encoding.csv          signatures, collisions and bit pairs of every cohort (D)
  tables/cohort_reports.csv           reports, fake reports and attacker fraction per cohort and run (D)
  tables/histograms.csv               pooled bit-support and item-support histograms (figures 1 to 3)
  tables/theoretical_bit_support.csv  theoretical PMF of K, public dictionary and true prior
  runs/                               every run, detector-visible and ground-truth parts in separate files
  validation_report.md, settings.json
Figures: scripts/plots/make_rappor_validation_figures.py.
"""

import argparse
import json
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from attacker_detector.frequency_oracles.generation import rappor_run
from attacker_detector.frequency_oracles.protocols import rappor
from attacker_detector.frequency_oracles.protocols.theory import rappor_epsilon, rappor_max_epsilon
from attacker_detector.frequency_oracles.protocols.rappor import RapporConfig
from attacker_detector.paths import RESULTS_DIR

GROUP_LABEL = {'genuine': 'Genuine', 'genuine_replaced': 'Genuine, same size as fake', 'mga-a': 'MGA-A',
               'apa': 'APA'}


# ---------------------------------------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------------------------------------

def _normalise(counts):
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    return counts / total if total > 0 else counts


def total_variation(p, q) -> float:
    """Total variation distance of two histograms (normalised here), in [0, 1]."""
    p, q = _normalise(p), _normalise(q)
    return float(0.5 * np.abs(p - q).sum())


def jensen_shannon(p, q) -> float:
    """Jensen-Shannon divergence in bits (base 2), in [0, 1]."""
    p, q = _normalise(p), _normalise(q)
    mid = 0.5 * (p + q)

    def kl(a, b):
        keep = a > 0
        return float((a[keep] * np.log2(a[keep] / b[keep])).sum())

    return 0.5 * kl(p, mid) + 0.5 * kl(q, mid)


def _histogram(values, size: int) -> np.ndarray:
    return np.bincount(np.asarray(values, dtype=np.int64), minlength=size)[:size]


# ---------------------------------------------------------------------------------------------------------
# One population: genuine-only run and every attacked run built on it
# ---------------------------------------------------------------------------------------------------------

def population_seed(base: int, dataset: str, n_total: int, replicate: int) -> int:
    """Seed of one population, from the base seed and its key (the rule of design._oat_seed)."""
    return (base + zlib.crc32(f"rappor|{dataset}|{n_total}|{replicate}".encode())) % (2 ** 32 - 1)


def _support_class_counts(pop, support) -> np.ndarray:
    """(successes, trials) of S[u, y] per class code = own * 100 + a_y * 10 + t_xy over genuine users."""
    out = np.zeros((200, 2))
    for c in np.unique(pop.cohorts):
        rows = np.flatnonzero(pop.cohorts == c)
        overlap = pop.enc.overlap(int(c))
        t = overlap[pop.items[rows]]                                    # (rows, d)
        code = pop.enc.distinct[c][None, :] * 10 + t
        code = code + 100 * (np.arange(pop.config.d)[None, :] == pop.items[rows][:, None])
        out[:, 0] += np.bincount(code.ravel(), weights=support[rows].ravel(), minlength=200)[:200]
        out[:, 1] += np.bincount(code.ravel(), minlength=200)[:200]
    return out


def _expected_item_count(pop) -> float:
    """Theoretical mean of K_item given the users' items and cohorts: mean over users of sum_y P[x_u, y]."""
    total = 0.0
    for c in np.unique(pop.cohorts):
        rows = pop.cohorts == c
        total += rappor.item_support_reference(pop.enc, int(c)).sum(axis=1)[pop.items[rows]].sum()
    return total / pop.n_total


def _group_row(base, group, attack, beta, bits, items, support, targets, refs, genuine=None):
    """Sections B and C of one group of reports. genuine = (bit histogram, item histogram, target rate) of the
    run's genuine reports, the empirical reference."""
    B, d = refs['B'], refs['d']
    bit_hist, item_hist = _histogram(bits, B + 1), _histogram(items, d + 1)
    is_target = np.zeros(d, dtype=bool)
    is_target[targets] = True
    row = dict(base, group=group, attack=attack, beta=beta, reports=len(bits),
               k_mean=float(np.mean(bits)), k_sd=float(np.std(bits, ddof=1)) if len(bits) > 1 else np.nan,
               k_item_mean=float(np.mean(items)),
               k_item_sd=float(np.std(items, ddof=1)) if len(items) > 1 else np.nan,
               bit_tv_theory_public=total_variation(bit_hist, refs['pmf_public']),
               bit_js_theory_public=jensen_shannon(bit_hist, refs['pmf_public']),
               bit_tv_theory_prior=total_variation(bit_hist, refs['pmf_prior']),
               bit_js_theory_prior=jensen_shannon(bit_hist, refs['pmf_prior']),
               target_support_rate=float(support[:, is_target].mean()),
               nontarget_support_rate=float(support[:, ~is_target].mean()))
    if genuine is not None:
        row.update(bit_tv_genuine=total_variation(bit_hist, genuine[0]),
                   bit_js_genuine=jensen_shannon(bit_hist, genuine[0]),
                   item_tv_genuine=total_variation(item_hist, genuine[1]),
                   item_js_genuine=jensen_shannon(item_hist, genuine[1]),
                   target_support_gain=row['target_support_rate'] - genuine[2])
    return row, bit_hist, item_hist


def run_population(task: dict) -> dict:
    """Everything of one (population, N, replicate): rows of every table and the pooled histograms."""
    config = RapporConfig(**task['config'])
    dataset, total, replicate, seed = task['dataset'], task['n'], task['replicate'], task['seed']
    prior = rappor_run.synthetic_prior(dataset, config.d, task['zipf_exponent'])
    pop = rappor_run.simulate_population(config, total, prior, seed, task['target_set_size'])
    enc, B, d = pop.enc, config.B, config.d
    p1, p0, _ = config.effective
    base = dict(dataset=dataset, n=total, replicate=replicate, seed=seed)
    save = task['save_dir'] if (task['save_runs'] == 'all' or (task['save_runs'] == 'first' and replicate == 0)) \
        else None

    genuine_run = rappor_run.simulate_run(pop, 0.0, 'none', task['splits'])
    if save:
        rappor_run.save_run(genuine_run, save, rappor_run.run_name(dataset, total, replicate, 'none', 0.0))
    reports = pop.reports
    support = rappor.item_support(reports, pop.cohorts, enc)
    bits, items = reports.sum(axis=1, dtype=np.int64), support.sum(axis=1, dtype=np.int64)
    refs = dict(B=B, d=d, pmf_public=genuine_run.visible.bit_count_pmf,
                pmf_prior=genuine_run.truth.bit_count_pmf_prior)

    # A. mechanism correctness on the genuine-only run (uses ground truth: Bloom and PRR vectors)
    on, permanent_on = pop.bloom == 1, pop.permanent == 1
    mechanism = dict(
        base,
        p1_theory=p1, p1_empirical=float(reports[on].mean()), p1_bits=int(on.sum()),
        p0_theory=p0, p0_empirical=float(reports[~on].mean()), p0_bits=int((~on).sum()),
        prr_one_given_one_theory=1 - config.f / 2, prr_one_given_one_empirical=float(pop.permanent[on].mean()),
        prr_one_given_zero_theory=config.f / 2, prr_one_given_zero_empirical=float(pop.permanent[~on].mean()),
        irr_one_given_one_theory=config.q, irr_one_given_one_empirical=float(reports[permanent_on].mean()),
        irr_one_given_zero_theory=config.p, irr_one_given_zero_empirical=float(reports[~permanent_on].mean()),
        k_mean_theory_prior=genuine_run.truth.bit_count_mean_prior,
        k_mean_theory_public=genuine_run.visible.bit_count_mean, k_mean_empirical=float(bits.mean()),
        k_var_theory_prior=genuine_run.truth.bit_count_var_prior,
        k_var_theory_public=genuine_run.visible.bit_count_var, k_var_empirical=float(bits.var(ddof=1)),
        k_item_mean_theory=_expected_item_count(pop), k_item_mean_empirical=float(items.mean()),
        k_item_var_empirical=float(items.var(ddof=1)),
        within_item_collision_rate_users=float((enc.distinct[pop.cohorts, pop.items] < config.h).mean()))

    rows, cohort_rows, histograms = [], [], {}
    row, bit_hist, item_hist = _group_row(base, 'genuine', 'none', 0.0, bits, items, support, pop.targets, refs)
    rows.append(row)
    histograms[('genuine', 0.0)] = (bit_hist, item_hist)
    per_cohort = np.bincount(pop.cohorts, minlength=config.C)
    cohort_rows += [dict(base, beta=0.0, cohort=c, reports=int(per_cohort[c]), malicious=0,
                         attacker_fraction=0.0) for c in range(config.C)]

    for beta in task['ratios']:
        m = int(round(total * beta))
        n = total - m
        genuine_ref = (_histogram(bits[:n], B + 1), _histogram(items[:n], d + 1),
                       float(support[:n][:, pop.targets].mean()))
        replaced, bit_hist, item_hist = _group_row(
            base, 'genuine_replaced', 'none', beta, bits[n:], items[n:], support[n:], pop.targets, refs,
            genuine_ref)
        rows.append(replaced)
        histograms[('genuine_replaced', beta)] = (bit_hist, item_hist)
        fake_per_cohort = np.bincount(pop.cohorts[n:], minlength=config.C)
        cohort_rows += [dict(base, beta=beta, cohort=c, reports=int(per_cohort[c]),
                             malicious=int(fake_per_cohort[c]),
                             attacker_fraction=float(fake_per_cohort[c] / max(per_cohort[c], 1)))
                        for c in range(config.C)]
        for attack in task['attacks']:
            run = rappor_run.simulate_run(pop, beta, attack, task['splits'], task['infeasible_policy'],
                                          task['apa_reference'])
            if save:
                rappor_run.save_run(run, save, rappor_run.run_name(dataset, total, replicate, attack, beta))
            fake = run.visible.reports[n:]
            fake_support = rappor.item_support(fake, pop.cohorts[n:], enc)
            row, bit_hist, item_hist = _group_row(
                base, 'malicious', attack, beta, fake.sum(axis=1, dtype=np.int64),
                fake_support.sum(axis=1, dtype=np.int64), fake_support, pop.targets, refs, genuine_ref)
            truth = run.truth
            gain_replaced = row['target_support_rate'] - replaced['target_support_rate']
            row.update(requested_targets_mean=float(truth.requested_targets.mean()),
                       realized_targets_mean=float(truth.realized_targets.mean()),
                       union_size_mean=float(truth.union_size.mean()),
                       infeasible_fraction=float(truth.infeasible.mean()),
                       budget_exact=bool((fake.sum(axis=1) == truth.budgets).all()),
                       target_support_gain_vs_replaced=gain_replaced,
                       population_target_support_gain=gain_replaced * m / total,
                       attacker_fraction=m / total)
            rows.append(row)
            histograms[(attack, beta)] = (bit_hist, item_hist)

    return dict(key=(dataset, total, replicate), rows=rows, mechanism=mechanism, cohort_rows=cohort_rows,
                histograms=histograms, support_classes=_support_class_counts(pop, support))


# ---------------------------------------------------------------------------------------------------------
# Tables and report
# ---------------------------------------------------------------------------------------------------------

def _mean_se(frame, by, columns):
    """Mean and standard error over replicates of `columns`, grouped by `by`."""
    grouped = frame.groupby(by, sort=False)
    out = grouped[columns].mean()
    se = grouped[columns].sem().add_suffix('_se')
    return pd.concat([out, se, grouped.size().rename('replicates')], axis=1).reset_index()


def mechanism_table(per_run: pd.DataFrame) -> pd.DataFrame:
    """Theory against the mean over replicates, per population and N, in long form."""
    quantities = [
        ('p1', 'p1_theory', 'p1_empirical'), ('p0', 'p0_theory', 'p0_empirical'),
        ('PRR P(1 | Bloom 1) = 1 - f/2', 'prr_one_given_one_theory', 'prr_one_given_one_empirical'),
        ('PRR P(1 | Bloom 0) = f/2', 'prr_one_given_zero_theory', 'prr_one_given_zero_empirical'),
        ('IRR P(1 | PRR 1) = q', 'irr_one_given_one_theory', 'irr_one_given_one_empirical'),
        ('IRR P(1 | PRR 0) = p', 'irr_one_given_zero_theory', 'irr_one_given_zero_empirical'),
        ('mean of K (true item prior)', 'k_mean_theory_prior', 'k_mean_empirical'),
        ('mean of K (public dictionary)', 'k_mean_theory_public', 'k_mean_empirical'),
        ('variance of K (true item prior)', 'k_var_theory_prior', 'k_var_empirical'),
        ('variance of K (public dictionary)', 'k_var_theory_public', 'k_var_empirical'),
        ('mean of K_item (given items and cohorts)', 'k_item_mean_theory', 'k_item_mean_empirical'),
    ]
    out = []
    for (dataset, n), part in per_run.groupby(['dataset', 'n'], sort=False):
        for label, theory, empirical in quantities:
            values = part[empirical].to_numpy()
            se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
            target = part[theory].mean()
            out.append(dict(dataset=dataset, n=n, quantity=label, theory=target, empirical=values.mean(),
                            difference=values.mean() - target, standard_error=se,
                            z=(values.mean() - target) / se if se and se > 0 else np.nan,
                            replicates=len(values)))
    return pd.DataFrame(out)


def support_probability_table(classes: dict, config: RapporConfig) -> pd.DataFrame:
    """Empirical item-support rate per (own item, a_y, t_xy) class against p1^t * p0^(a - t)."""
    p1, p0, _ = config.effective
    out = []
    for dataset, counts in classes.items():
        for code in np.flatnonzero(counts[:, 1]):
            own, a, t = code // 100, (code % 100) // 10, code % 10
            theory = p1 ** t * p0 ** (a - t)
            hits, trials = counts[code]
            rate = hits / trials
            out.append(dict(dataset=dataset, candidate='own item' if own else 'other item',
                            candidate_positions_a=int(a), shared_positions_t=int(t), theory=theory,
                            empirical=rate, difference=rate - theory, trials=int(trials),
                            z=(rate - theory) / np.sqrt(theory * (1 - theory) / trials)))
    return pd.DataFrame(out)


def markdown_table(frame: pd.DataFrame, formats: dict = None, default: str = '{:.4f}') -> str:
    formats = formats or {}

    def cell(column, value):
        if isinstance(value, (bool, np.bool_)):
            return 'yes' if value else 'no'
        if isinstance(value, (int, np.integer)):
            return f'{value:,}' if abs(value) >= 10000 else str(value)
        if isinstance(value, (float, np.floating)):
            return '' if np.isnan(value) else formats.get(column, default).format(value)
        return str(value)

    lines = ['| ' + ' | '.join(str(c) for c in frame.columns) + ' |',
             '|' + '|'.join('---' if frame[c].dtype == object else '---:' for c in frame.columns) + '|']
    for values in zip(*[frame[c].tolist() for c in frame.columns]):          # column-wise: integers stay integers
        lines.append('| ' + ' | '.join(cell(c, v) for c, v in zip(frame.columns, values)) + ' |')
    return '\n'.join(lines)


def write_report(path, args, config, tables, elapsed):
    p1, p0, delta = config.effective
    enc = rappor.encoding(config)
    _, mean_public, var_public = rappor.bit_count_reference(enc)
    mech, support, matching, effect = (tables['mechanism_correctness'], tables['item_support_probability'],
                                       tables['distribution_matching'], tables['attack_effectiveness'])
    cohort_encoding, cohort_summary = tables['cohort_encoding'], tables['cohort_summary']
    largest = max(args.n)
    text = [
        '# Bloom-filter RAPPOR: stage 1 validation', '',
        'Mechanism, theoretical distributions and the Bloom-filter RAPPOR adaptations of MGA-A and APA. '
        'No classifier is trained. Written by `attacker_detector/frequency_oracles/studies/rappor/validation.py`; every number comes '
        'from the CSV files in `tables/`.', '',
        '## Setting', '',
        f'- d = {config.d}, B = {config.B}, h = {config.h}, C = {config.C}, f = {config.f}, p = {config.p}, '
        f'q = {config.q}, hash key {config.hash_key}',
        f'- effective rates: p1 = {p1:.6g}, p0 = {p0:.6g}, delta = {delta:.6g}',
        f'- privacy bound of one report, h log(p1 (1 - p0) / (p0 (1 - p1))): epsilon = '
        f'{rappor_epsilon(config.f, config.p, config.q, config.h):.4f} ('
        + (f'requested {args.epsilon:g}' if args.epsilon is not None
           else 'no epsilon requested: the setting is defined by f, p, q') + ')',
        f'- theoretical K (public dictionary): mean {mean_public:.4f}, variance {var_public:.4f}; '
        f'MGA-A support budget {rappor.mga_a_budget(enc)}',
        f'- populations {", ".join(args.datasets)} (Zipf exponent {args.zipf_exponent}); N = '
        f'{", ".join(str(n) for n in args.n)}; beta = 0, {", ".join(f"{b:g}" for b in args.ratios)}; '
        f'{args.experiments} replicates; r = {args.target_size}, r\' = {args.splits}',
        f'- infeasible-report policy `{args.infeasible_policy}`, APA histogram `{args.apa_reference}`, '
        f'base seed {args.seed}',
        f'- runs: {tables["n_runs"]} ({tables["n_populations"]} genuine-only, simulated once each, and '
        f'{tables["n_runs"] - tables["n_populations"]} attacked runs built on them); {elapsed:.0f} s', '',
        'Groups: `genuine` = the N reports of a genuine-only run; `malicious` = the m fake reports of an '
        'attacked run; `genuine_replaced` = the m reports the replaced users sent as genuine users (same '
        'users, same cohorts, same sample size as the fake reports), the noise floor of every distance.', '',
        '## A. Mechanism correctness', '',
        'Mean over replicates against theory. `z` = difference / standard error over replicates.', '',
        f'### Rates and moments at N = {largest}', '',
        markdown_table(mech[mech.n == largest].drop(columns=['n']), {'z': '{:+.2f}', 'difference': '{:+.5f}',
                                                                      'standard_error': '{:.5f}'}), '',
        f'Largest |z| over every population, N and quantity: {mech.z.abs().max():.2f} '
        f'({len(mech)} comparisons; all rows in `tables/mechanism_correctness.csv`).', '',
        '### Item-support probability', '',
        'P(S_u[y] = 1 | X_u = x, cohort) = p1^t * p0^(a_y - t), pooled over the genuine-only runs of a '
        'population. `z` treats the trials as independent, which they are not exactly (candidates of one '
        'report can share Bloom positions).', '',
        markdown_table(support, {'z': '{:+.2f}', 'difference': '{:+.5f}'}), '',
        '### Hash collisions (public dictionary)', '',
        f'- within-item collision rate (item-cohort encodings with fewer than h distinct positions): '
        f'{enc.within_item_collision_rate():.4f} '
        f'({int((enc.distinct < config.h).sum())} of {enc.distinct.size})',
        f'- between-item signature collision rate (item pairs of a cohort with identical signatures): '
        f'{cohort_encoding.item_pairs_identical_signature.sum() / cohort_encoding.item_pairs.sum():.6f} '
        f'({int(cohort_encoding.item_pairs_identical_signature.sum())} of '
        f'{int(cohort_encoding.item_pairs.sum())} pairs)',
        f'- item pairs of a cohort sharing at least one position: '
        f'{cohort_encoding.item_pairs_sharing_a_position.sum() / cohort_encoding.item_pairs.sum():.4f}', '',
        '## B. Distribution matching', '',
        'Mean over replicates. Bit-support count K against the theoretical PMF (public dictionary); '
        'item-support count K_item against the genuine reports of the same run (no exact theoretical PMF of '
        'K_item is established). TV = total variation, JS = Jensen-Shannon divergence in bits.', '',
        markdown_table(matching, {'beta': '{:g}', 'k_mean': '{:.2f}', 'k_sd': '{:.2f}', 'k_item_mean': '{:.2f}',
                                  'k_item_sd': '{:.2f}', 'reports': '{:.0f}'}), '',
        '## C. Attack effectiveness', '',
        'Mean over replicates. Target / non-target item-support rate = share of (report, item) pairs with '
        'S = 1. Gain = fake reports minus the genuine reports of the same run; `gain_vs_replaced` = fake '
        'reports minus the reports the same users sent as genuine users; `population_gain` = change of the '
        'target item-support rate over all N reports of the run. These are item-support gains, not decoded '
        'frequency gains: the project has no RAPPOR frequency decoder, so no reconstructed target frequency '
        'gain is reported.', '',
        markdown_table(effect, {'beta': '{:g}', 'requested': '{:.2f}', 'realized': '{:.2f}'}), '',
        '## D. Cohort statistics', '',
        '### Encoding of every cohort (public dictionary)', '',
        markdown_table(cohort_encoding[[
            'cohort', 'distinct_signatures', 'items_with_within_item_collision',
            'item_pairs_identical_signature', 'item_pairs_sharing_a_position',
            'bit_pairs_jointly_activated_by_an_item', 'bit_pairs_never_jointly_activated']]), '',
        f'Bit pairs per cohort: {config.B * (config.B - 1) // 2}.', '',
        '### Reports per cohort', '',
        'Over cohorts and replicates of every (N, beta); both populations pooled (cohorts are assigned '
        'independently of the item).', '',
        markdown_table(cohort_summary, {'beta': '{:g}', 'reports_mean': '{:.1f}', 'malicious_mean': '{:.1f}'}),
        '', 'Per run and cohort: `tables/cohort_reports.csv`.', '',
    ]
    with open(path, 'w') as f:
        f.write('\n'.join(text))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--output', '-o', default=os.path.join(RESULTS_DIR, 'rappor_validation'))
    ap.add_argument('--domain', type=int, default=rappor.PILOT.d, help='d: domain size')
    ap.add_argument('--bloom-bits', type=int, default=rappor.PILOT.B, help='B: Bloom-filter length')
    ap.add_argument('--hashes', type=int, default=rappor.PILOT.h, help='h: hash functions')
    ap.add_argument('--cohorts', type=int, default=rappor.PILOT.C, help='C: cohorts')
    ap.add_argument('--f', type=float, default=rappor.PILOT.f, help='permanent randomized response parameter')
    ap.add_argument('--p', type=float, default=rappor.PILOT.p, help='IRR: P(report 1 | permanent bit 0)')
    ap.add_argument('--q', type=float, default=rappor.PILOT.q, help='IRR: P(report 1 | permanent bit 1)')
    ap.add_argument('--hash-key', type=int, default=rappor.PILOT.hash_key, help='public key of the hash functions')
    ap.add_argument('--epsilon', type=float,
                    help='privacy budget: p and q are resolved from it (symmetric IRR) under the given d, B, h, C, f '
                         'and replace --p / --q; without it the setting is the one --f, --p, --q define')
    ap.add_argument('--datasets', nargs='+', default=['uniform', 'zipf'], choices=['uniform', 'zipf'])
    ap.add_argument('--zipf-exponent', type=float, default=1.1)
    ap.add_argument('--n', nargs='+', type=int, default=[2048, 4096, 8192], help='total users N per run')
    ap.add_argument('--ratios', nargs='+', type=float, default=[0.05, 0.10, 0.20],
                    help='attacker fractions beta > 0 (the genuine-only run is always made)')
    ap.add_argument('--attacks', nargs='+', default=['mga-a', 'apa'], choices=['mga-a', 'apa'])
    ap.add_argument('--target-size', type=int, default=10, help='r: size of the common target set')
    ap.add_argument('--splits', type=int, default=4, help="r': targets each fake user selects")
    ap.add_argument('--experiments', type=int, default=30, help='independent replicates per configuration')
    ap.add_argument('--infeasible-policy', default='reduce_targets', choices=rappor.INFEASIBLE_POLICIES)
    ap.add_argument('--apa-reference', default='pooled', choices=rappor.APA_REFERENCES)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--save-runs', default='all', choices=['all', 'first', 'none'],
                    help='store every run, replicate 0 only, or none (runs can be rebuilt from their seed)')
    ap.add_argument('--processes', type=int, default=4)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if any(not 0 < b < 1 for b in args.ratios):
        raise SystemExit('--ratios must lie strictly between 0 and 1')
    if args.epsilon is not None:
        resolved = rappor.resolve(args.epsilon, hash_key=args.hash_key, d=args.domain, B=args.bloom_bits,
                                  h=args.hashes, C=args.cohorts, f=args.f)
        config = resolved.require()
        args.p, args.q = config.p, config.q
    else:
        config = RapporConfig(d=args.domain, B=args.bloom_bits, h=args.hashes, C=args.cohorts, f=args.f, p=args.p,
                              q=args.q, hash_key=args.hash_key)
    privacy = {'epsilon_requested': args.epsilon,
               'epsilon_actual': rappor_epsilon(config.f, config.p, config.q, config.h),
               'max_epsilon': rappor_max_epsilon(config.f, config.h)}
    enc = rappor.encoding(config)
    tables_dir, runs_dir = os.path.join(args.output, 'tables'), os.path.join(args.output, 'runs')
    os.makedirs(tables_dir, exist_ok=True)
    p1, p0, delta = config.effective
    print(f"Bloom-filter RAPPOR validation -> {args.output}")
    print(f"  d={config.d} B={config.B} h={config.h} C={config.C} f={config.f} p={config.p} q={config.q} | "
          f"p1={p1:.6g} p0={p0:.6g} delta={delta:.6g}")
    print(f"  epsilon requested {privacy['epsilon_requested']}, achieved {privacy['epsilon_actual']:.6f}")

    tasks = [dict(config=config.as_dict(), dataset=dataset, n=n, replicate=rep,
                  seed=population_seed(args.seed, dataset, n, rep), zipf_exponent=args.zipf_exponent,
                  target_set_size=args.target_size, splits=args.splits, ratios=list(args.ratios),
                  attacks=list(args.attacks), infeasible_policy=args.infeasible_policy,
                  apa_reference=args.apa_reference, save_runs=args.save_runs, save_dir=runs_dir)
             for dataset in args.datasets for n in args.n for rep in range(args.experiments)]
    if len({t['seed'] for t in tasks}) != len(tasks):
        raise SystemExit('population seeds collide; choose another --seed')
    per_population = 1 + len(args.ratios) * len(args.attacks)
    print(f"  {len(tasks)} populations x {per_population} runs = {len(tasks) * per_population} runs, "
          f"{args.processes} processes")

    start, results = time.time(), []
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ.setdefault(name, '1')           # one thread per worker process
    pool = Pool(args.processes) if args.processes > 1 else None
    try:
        iterator = pool.imap_unordered(run_population, tasks) if pool else map(run_population, tasks)
        for done, result in enumerate(iterator, 1):
            results.append(result)
            if done % 10 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] populations done, {time.time() - start:.0f} s", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    results.sort(key=lambda r: (args.datasets.index(r['key'][0]), r['key'][1], r['key'][2]))

    per_run = pd.DataFrame([row for r in results for row in r['rows']])
    mechanism_runs = pd.DataFrame([r['mechanism'] for r in results])
    cohort_reports = pd.DataFrame([row for r in results for row in r['cohort_rows']])
    cohort_encoding = pd.DataFrame([enc.cohort_statistics(c) for c in range(config.C)])

    classes = {}
    for r in results:
        classes[r['key'][0]] = classes.get(r['key'][0], 0) + r['support_classes']
    support = support_probability_table(classes, config)
    mechanism = mechanism_table(mechanism_runs)

    matching = _mean_se(per_run, ['dataset', 'n', 'beta', 'group', 'attack'],
                        ['reports', 'k_mean', 'k_sd', 'k_item_mean', 'k_item_sd', 'bit_tv_theory_public',
                         'bit_js_theory_public', 'bit_tv_theory_prior', 'bit_js_theory_prior',
                         'bit_tv_genuine', 'bit_js_genuine', 'item_tv_genuine', 'item_js_genuine'])
    fake = per_run[per_run.group == 'malicious']
    effect = _mean_se(fake, ['dataset', 'n', 'beta', 'attack'],
                      ['reports', 'requested_targets_mean', 'realized_targets_mean', 'union_size_mean',
                       'infeasible_fraction', 'target_support_rate', 'nontarget_support_rate',
                       'target_support_gain', 'target_support_gain_vs_replaced',
                       'population_target_support_gain'])
    genuine_rate = per_run[per_run.group == 'genuine'].groupby(['dataset', 'n'])[
        ['target_support_rate', 'nontarget_support_rate']].mean().add_prefix('genuine_').reset_index()
    effect = effect.merge(genuine_rate, on=['dataset', 'n'], how='left')
    effect['budget_exact'] = (fake.assign(budget_exact=fake.budget_exact.astype(bool))
                              .groupby(['dataset', 'n', 'beta', 'attack'], sort=False).budget_exact.all().values)

    histogram_rows = []
    pooled = {}
    for r in results:
        dataset, n, _ = r['key']
        for (group, beta), (bit_hist, item_hist) in r['histograms'].items():
            entry = pooled.setdefault((dataset, n, beta, group), [0, 0])
            entry[0] = entry[0] + bit_hist
            entry[1] = entry[1] + item_hist
    for (dataset, n, beta, group), (bit_hist, item_hist) in pooled.items():
        for kind, hist in (('bit', bit_hist), ('item', item_hist)):
            total = hist.sum()
            for k in np.flatnonzero(hist):
                histogram_rows.append(dict(dataset=dataset, n=n, beta=beta, group=group, kind=kind, k=int(k),
                                           count=int(hist[k]), frequency=hist[k] / total))
    histograms = pd.DataFrame(histogram_rows)

    pmf_public, _, _ = rappor.bit_count_reference(enc)
    theory_rows = []
    for dataset in args.datasets:
        prior = rappor_run.synthetic_prior(dataset, config.d, args.zipf_exponent)
        pmf_prior, mean_prior, var_prior = rappor.bit_count_reference(enc, prior=prior)
        theory_rows += [dict(dataset=dataset, k=k, pmf_public_dictionary=pmf_public[k],
                             pmf_true_prior=pmf_prior[k]) for k in range(config.B + 1)]
    theory = pd.DataFrame(theory_rows)

    cohort_summary = cohort_reports.groupby(['n', 'beta'], sort=True).agg(
        reports_mean=('reports', 'mean'), reports_min=('reports', 'min'), reports_max=('reports', 'max'),
        malicious_mean=('malicious', 'mean'), malicious_min=('malicious', 'min'),
        malicious_max=('malicious', 'max'), attacker_fraction_mean=('attacker_fraction', 'mean'),
        attacker_fraction_min=('attacker_fraction', 'min'),
        attacker_fraction_max=('attacker_fraction', 'max')).reset_index()

    files = {'per_run_metrics': per_run, 'mechanism_per_run': mechanism_runs,
             'mechanism_correctness': mechanism, 'item_support_probability': support,
             'distribution_matching': matching, 'attack_effectiveness': effect,
             'cohort_encoding': cohort_encoding, 'cohort_reports': cohort_reports,
             'cohort_summary': cohort_summary, 'histograms': histograms, 'theoretical_bit_support': theory}
    for name, frame in files.items():
        frame.to_csv(os.path.join(tables_dir, f'{name}.csv'), index=False)

    # compact views for the report
    report_matching = matching.assign(group=np.where(matching.group == 'malicious', matching.attack, matching.group))
    report_matching = report_matching[[
        'dataset', 'n', 'beta', 'group', 'reports', 'k_mean', 'k_sd', 'bit_tv_theory_public',
        'bit_js_theory_public', 'k_item_mean', 'k_item_sd', 'item_tv_genuine', 'item_js_genuine']].rename(columns={
            'bit_tv_theory_public': 'K: TV to theory', 'bit_js_theory_public': 'K: JS to theory',
            'item_tv_genuine': 'K_item: TV to genuine', 'item_js_genuine': 'K_item: JS to genuine',
            'k_mean': 'K mean', 'k_sd': 'K sd', 'k_item_mean': 'K_item mean', 'k_item_sd': 'K_item sd'})
    report_matching['group'] = report_matching.group.map(lambda g: GROUP_LABEL.get(g, g))
    report_effect = effect[[
        'dataset', 'n', 'beta', 'attack', 'requested_targets_mean', 'realized_targets_mean',
        'infeasible_fraction', 'target_support_rate', 'genuine_target_support_rate', 'nontarget_support_rate',
        'genuine_nontarget_support_rate', 'target_support_gain', 'target_support_gain_vs_replaced',
        'population_target_support_gain', 'budget_exact']].rename(columns={
            'requested_targets_mean': 'requested', 'realized_targets_mean': 'realized',
            'infeasible_fraction': 'infeasible', 'target_support_rate': 'target rate',
            'genuine_target_support_rate': 'genuine target rate', 'nontarget_support_rate': 'non-target rate',
            'genuine_nontarget_support_rate': 'genuine non-target rate', 'target_support_gain': 'gain',
            'target_support_gain_vs_replaced': 'gain_vs_replaced',
            'population_target_support_gain': 'population_gain', 'budget_exact': 'exact budgets'})
    report_effect['attack'] = report_effect.attack.map(lambda a: GROUP_LABEL.get(a, a))

    elapsed = time.time() - start
    with open(os.path.join(args.output, 'settings.json'), 'w') as f:
        json.dump(dict(vars(args), config=config.as_dict(), privacy=privacy, p1=p1, p0=p0, delta=delta,
                       mga_a_budget=rappor.mga_a_budget(enc)), f, indent=2)
    write_report(os.path.join(args.output, 'validation_report.md'), args, config,
                 dict(mechanism_correctness=mechanism, item_support_probability=support,
                      distribution_matching=report_matching, attack_effectiveness=report_effect,
                      cohort_encoding=cohort_encoding, cohort_summary=cohort_summary,
                      n_runs=len(tasks) * per_population, n_populations=len(tasks)), elapsed)
    print(f"  tables: {tables_dir}")
    print(f"  report: {os.path.join(args.output, 'validation_report.md')}")
    print(f"  largest |z| in mechanism correctness: {mechanism.z.abs().max():.2f}; "
          f"item-support probability: {support.z.abs().max():.2f}")
    print(f"Done in {elapsed:.0f} s")


if __name__ == '__main__':
    main()
