"""Resolved Bloom-filter RAPPOR parameters of every experimental epsilon, and the mechanism validation of each.

    python -m attacker_detector.frequency_oracles.studies.rappor.epsilon_validation \\
        --output results/rappor_epsilon_validation

1. The table: for every epsilon of config.RAPPOR_EPSILONS (and the pilot), the native parameters f, p, q, h, the
   effective rates p1, p0, the epsilon recomputed from them and whether the fixed f and h reach it.
2. For every feasible epsilon, the mechanism validation of validation.py at that setting (synthetic uniform and
   Zipf populations, genuine-only and attacked runs): PRR and IRR rates, effective rates, the one-bit count K
   against theory, exact APA budgets, MGA-A budget; and the frequency decoder on genuine reports.

A setting passes when every checked quantity is within Z_LIMIT standard errors of its theoretical value, every
APA histogram is exact and the decoder is unbiased. The exit status is 1 if a feasible setting fails.

Output directory:
  tables/resolved_parameters.csv     the table of step 1
  tables/mechanism_by_epsilon.csv    one row per epsilon, population and checked quantity
  tables/validation_by_epsilon.csv   one row per epsilon: largest |z|, attack checks, decoder, verdict
  eps_<epsilon>/                     the full output of validation.py at that setting (tables, report)
  validation_report.md, settings.json
Nothing is trained.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from attacker_detector.frequency_oracles.config import RAPPOR_EPSILONS, RAPPOR_FIXED
from attacker_detector.frequency_oracles.generation import rappor_run
from attacker_detector.frequency_oracles.protocols import rappor
from attacker_detector.frequency_oracles.studies.rappor import validation
from attacker_detector.frequency_oracles.studies.rappor.validation import markdown_table
from attacker_detector.paths import RESULTS_DIR

Z_LIMIT = 5.0
# quantities of validation.mechanism_table whose theoretical value is exact for the simulated population
CHECKED = ('p1', 'p0', 'PRR P(1 | Bloom 1) = 1 - f/2', 'PRR P(1 | Bloom 0) = f/2', 'IRR P(1 | PRR 1) = q',
           'IRR P(1 | PRR 0) = p', 'mean of K (true item prior)', 'mean of K_item (given items and cohorts)')
COLUMNS = ['label', 'epsilon_requested', 'epsilon_actual', 'feasible', 'f', 'h', 'p', 'q', 'p1', 'p0', 'delta',
           'B', 'C', 'd', 'max_epsilon', 'reason']


def parameter_frame(epsilons=None) -> pd.DataFrame:
    rows = [rappor.setting(e).record() for e in (epsilons or RAPPOR_EPSILONS)] + [rappor.pilot_setting().record()]
    return pd.DataFrame(rows)[COLUMNS]


def print_table(frame: pd.DataFrame) -> None:
    show = frame[['label', 'epsilon_requested', 'epsilon_actual', 'feasible', 'f', 'h', 'p', 'q', 'p1', 'p0']]
    print(show.to_string(index=False, float_format=lambda v: f'{v:.6f}', na_rep='-'))
    for row in frame[~frame.feasible].itertuples():
        print(f'  INFEASIBLE {row.label}: {row.reason}')


def decoder_check(config, seed: int, n: int, replicates: int) -> dict:
    """Least-squares decoder on genuine reports: z of (estimate - true probability) over every item, population
    and replicate; the estimate is unbiased when the z values look standard normal."""
    enc = rappor.encoding(config)
    z, rmse = [], []
    for dataset in ('uniform', 'zipf'):
        prior = rappor_run.synthetic_prior(dataset, config.d)
        for rep in range(replicates):
            pop = rappor_run.simulate_population(config, n, prior, validation.population_seed(seed, dataset, n, rep))
            contributions = rappor.report_contributions(pop.reports, pop.cohorts, enc)
            estimate = contributions.mean(axis=0)
            z.append((estimate - prior) / (contributions.std(axis=0, ddof=1) / np.sqrt(n)))
            rmse.append(float(np.sqrt(np.mean((estimate - prior) ** 2))))
    z = np.concatenate(z)
    return {'decoder_z_mean': float(z.mean()), 'decoder_z_sd': float(z.std(ddof=1)),
            'decoder_z_max_abs': float(np.abs(z).max()), 'decoder_rmse': float(np.mean(rmse)),
            'decoder_estimates': int(len(z))}


def validate_setting(setting, args) -> tuple:
    """(summary row, mechanism rows) of one feasible setting."""
    out = os.path.join(args.output, setting.label.replace('eps', 'eps_'))
    validation.main(['--output', out, '--epsilon', repr(setting.epsilon_requested), '--n', str(args.n),
                     '--experiments', str(args.experiments), '--ratios', '0.05', '--save-runs', 'none',
                     '--processes', str(args.processes), '--seed', str(args.seed)])
    tables = os.path.join(out, 'tables')
    mechanism = pd.read_csv(os.path.join(tables, 'mechanism_correctness.csv'))
    mechanism = mechanism[mechanism.quantity.isin(CHECKED)].assign(
        epsilon_requested=setting.epsilon_requested, epsilon_actual=setting.epsilon_actual)
    effect = pd.read_csv(os.path.join(tables, 'attack_effectiveness.csv'))
    matching = pd.read_csv(os.path.join(tables, 'distribution_matching.csv'))
    apa = matching[(matching.group == 'malicious') & (matching.attack == 'apa')]
    floor = matching[matching.group == 'genuine_replaced']
    recorded = json.load(open(os.path.join(out, 'settings.json')))['privacy']
    config = setting.config
    row = {'label': setting.label, 'epsilon_requested': setting.epsilon_requested,
           'epsilon_actual': setting.epsilon_actual, 'epsilon_recorded_by_validation': recorded['epsilon_actual'],
           'p': config.p, 'q': config.q, 'f': config.f, 'h': config.h,
           'largest_abs_z': float(mechanism.z.abs().max()),
           'quantity_of_largest_z': mechanism.loc[mechanism.z.abs().idxmax(), 'quantity'],
           'apa_budgets_exact': bool(effect[effect.attack == 'apa'].budget_exact.all()),
           'mga_a_budget': rappor.mga_a_budget(rappor.encoding(config)),
           'infeasible_fraction_max': float(effect.infeasible_fraction.max()),
           'apa_K_tv_to_theory': float(apa.bit_tv_theory_public.mean()),
           'genuine_K_tv_to_theory_same_size': float(floor.bit_tv_theory_public.mean()),
           **decoder_check(config, args.seed, args.decoder_n, args.decoder_replicates)}
    row['passed'] = bool(row['largest_abs_z'] < Z_LIMIT and row['apa_budgets_exact']
                         and abs(row['epsilon_actual'] - row['epsilon_requested']) < 1e-9
                         and abs(row['epsilon_recorded_by_validation'] - row['epsilon_requested']) < 1e-9
                         and abs(row['decoder_z_mean']) < 0.1 and 0.9 < row['decoder_z_sd'] < 1.1
                         and row['decoder_z_max_abs'] < Z_LIMIT)
    return row, mechanism


def write_report(path, parameters, summary, args, elapsed):
    fmt = {'epsilon_requested': '{:g}', 'epsilon_actual': '{:.12g}', 'p': '{:.6f}', 'q': '{:.6f}', 'p1': '{:.6f}',
           'p0': '{:.6f}', 'delta': '{:.6f}', 'max_epsilon': '{:.4f}'}
    shown = parameters.drop(columns=['reason', 'B', 'C', 'd'])
    text = ['# Bloom-filter RAPPOR: resolved parameters and mechanism validation per epsilon', '',
            'Written by `attacker_detector/frequency_oracles/studies/rappor/epsilon_validation.py`; every number '
            'comes from the CSV files in `tables/`.', '',
            '## Resolved parameters', '',
            f"Fixed: d = {RAPPOR_FIXED['d']}, B = {RAPPOR_FIXED['B']}, h = {RAPPOR_FIXED['h']}, "
            f"C = {RAPPOR_FIXED['C']}, f = {RAPPOR_FIXED['f']}. Symmetric IRR (q = 1 - p): "
            'p0 = 1 / (1 + exp(epsilon / (2 h))), p1 = 1 - p0, p = (p0 - f/2) / (1 - f), q = (p1 - f/2) / (1 - f). '
            'The achieved epsilon is recomputed from f, p, q, h: h log(p1 (1 - p0) / (p0 (1 - p1))). The pilot is '
            'defined by its p, q, f and has no requested epsilon.', '',
            markdown_table(shown, fmt, default='{}'), '']
    for row in parameters[~parameters.feasible].itertuples():
        text += [f'Infeasible: {row.label}. {row.reason}', '']
    if len(summary):
        cols = ['label', 'epsilon_requested', 'epsilon_actual', 'largest_abs_z', 'quantity_of_largest_z',
                'apa_budgets_exact', 'mga_a_budget', 'infeasible_fraction_max', 'apa_K_tv_to_theory',
                'genuine_K_tv_to_theory_same_size', 'decoder_z_mean', 'decoder_z_sd', 'decoder_z_max_abs',
                'decoder_rmse', 'passed']
        text += ['## Mechanism validation', '',
                 f'Per epsilon: {args.experiments} populations of N = {args.n:,} per synthetic population (uniform, '
                 f'Zipf), genuine-only and attacked at an attacker fraction of 0.05. `largest_abs_z`: the largest '
                 f'|z| over p1, p0, the two PRR rates, the two IRR rates, the mean of K and the mean of K_item '
                 f'(theory against the mean over populations; limit {Z_LIMIT:g}). Decoder: z of the frequency '
                 f'estimate against the true item probability over {args.decoder_replicates} genuine populations of '
                 f'N = {args.decoder_n:,} per synthetic population and every item (mean near 0 and sd near 1 = '
                 f'unbiased with the stated standard error).', '',
                 markdown_table(summary[cols], {'epsilon_requested': '{:g}', 'epsilon_actual': '{:.12g}',
                                                'largest_abs_z': '{:.2f}', 'infeasible_fraction_max': '{:.4f}',
                                                'decoder_z_mean': '{:+.3f}', 'decoder_z_sd': '{:.3f}',
                                                'decoder_z_max_abs': '{:.2f}', 'decoder_rmse': '{:.5f}'},
                                default='{}'), '',
                 f"Settings validated: {len(summary)}; passed: {int(summary.passed.sum())}. {elapsed:.0f} s.", '']
    with open(path, 'w') as f:
        f.write('\n'.join(text))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--output', '-o', default=os.path.join(RESULTS_DIR, 'rappor_epsilon_validation'))
    ap.add_argument('--epsilons', nargs='+', type=float, default=list(RAPPOR_EPSILONS))
    ap.add_argument('--table-only', action='store_true', help='print and store the resolved table; validate nothing')
    ap.add_argument('--n', type=int, default=8192, help='users per validation population')
    ap.add_argument('--experiments', type=int, default=30, help='populations per epsilon and synthetic population')
    ap.add_argument('--decoder-n', type=int, default=20000)
    ap.add_argument('--decoder-replicates', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--processes', type=int, default=4)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    start = time.time()
    tables = os.path.join(args.output, 'tables')
    os.makedirs(tables, exist_ok=True)
    parameters = parameter_frame(args.epsilons)
    parameters.to_csv(os.path.join(tables, 'resolved_parameters.csv'), index=False)
    print('Resolved Bloom-filter RAPPOR parameters '
          f"(d = {RAPPOR_FIXED['d']}, B = {RAPPOR_FIXED['B']}, C = {RAPPOR_FIXED['C']})")
    print_table(parameters)

    rows, mechanism = [], []
    if not args.table_only:
        for epsilon in args.epsilons:
            setting = rappor.setting(epsilon)
            if not setting.feasible:
                continue
            row, mech = validate_setting(setting, args)
            rows.append(row)
            mechanism.append(mech)
            print(f"  {setting.label}: largest |z| {row['largest_abs_z']:.2f} ({row['quantity_of_largest_z']}), "
                  f"APA budgets exact {row['apa_budgets_exact']}, decoder z mean {row['decoder_z_mean']:+.3f} "
                  f"sd {row['decoder_z_sd']:.3f} -> {'PASS' if row['passed'] else 'FAIL'}", flush=True)
    summary = pd.DataFrame(rows)
    if len(summary):
        summary.to_csv(os.path.join(tables, 'validation_by_epsilon.csv'), index=False)
        pd.concat(mechanism).to_csv(os.path.join(tables, 'mechanism_by_epsilon.csv'), index=False)
    elapsed = time.time() - start
    with open(os.path.join(args.output, 'settings.json'), 'w') as f:
        json.dump(dict(vars(args), fixed=RAPPOR_FIXED, z_limit=Z_LIMIT, checked_quantities=CHECKED,
                       settings=json.loads(parameters.to_json(orient='records')), seconds=round(elapsed, 1)), f,
                  indent=1)
    write_report(os.path.join(args.output, 'validation_report.md'), parameters, summary, args, elapsed)
    failed = [r['label'] for r in rows if not r['passed']]
    print(f"{'Table written' if args.table_only else 'Validated'} in {elapsed:.0f} s -> {args.output}"
          + (f"; FAILED: {failed}" if failed else ''))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
