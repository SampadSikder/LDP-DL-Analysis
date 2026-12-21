"""Figures, tables, checks and README of the Bloom-filter RAPPOR runs of the MSE threshold and scaling study.
Reads the unpacked run directories (never runs an experiment) and writes

    results/figures/frequency_oracle/rappor_mse_threshold_study/

    python scripts/plots/make_rappor_study_figures.py

Sources (results/, read only):
  rappor_mse_threshold_study             main design: epsilon 0.1 to 1.0, beta and r' sweeps at epsilon 1
  rappor_eps_1_2_4_mse_threshold_study   higher-epsilon design: epsilon 1, 2, 4 (6 is infeasible), same sweeps at 1
  rappor_epsilon_validation              resolved parameters and mechanism validation (optional)

Layout, the same as results/figures/frequency_oracle/mse_threshold_scaling_study/ for one protocol. There is no
baseline/ folder: FIAD and Diffstats are not defined on Bloom-filter RAPPOR reports.

  in_dist/versions/<attack>_RAPPOR.png, cross/versions/...      main design, the four model versions
  high_eps/{in_dist,cross}/versions/<attack>_RAPPOR.png        higher-epsilon design
  transfer/main/{paired,bars}/<version>_<attack>.png           in-distribution -> cross-dataset model
  tables/*.csv, tables/verification.md                         numbers behind the figures, checks, figure manifest

Plotting, data handling and style are those of the main study (make_mse_study_figures.py, mse_study_data.py,
study_style.py). README.md holds the settings, the figure index and the tables; findings are not written by code.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_mse_study_figures as M  # noqa: E402
import mse_study_data as D  # noqa: E402
import study_style as S  # noqa: E402

ROOT = D.ROOT
sys.path.insert(0, ROOT)
from attacker_detector.frequency_oracles.protocols import rappor  # noqa: E402

P = 'RAPPOR'
RUNS = {'main': os.path.join(D.RES, 'rappor_mse_threshold_study'),
        'high_eps': os.path.join(D.RES, 'rappor_eps_1_2_4_mse_threshold_study')}
SETTING = {'main': 'main', 'high_eps': 'higheps'}
VALIDATION = os.path.join(D.RES, 'rappor_epsilon_validation')
OUT = os.path.join(D.RES, 'figures', 'frequency_oracle', 'rappor_mse_threshold_study')
DESIGNS = os.path.join(ROOT, 'scripts', 'threshold_scaling_study', 'reference', 'designs')
ROOTS = {'main': {'mga-a': 'rappor_mga-a', 'apa': 'rappor_apa'},
         'high_eps': {'mga-a': 'rappor_eps_1_2_4_mga-a', 'apa': 'rappor_eps_1_2_4_apa'}}
COLS = ['f1', 'precision', 'recall', 'flagged_pct', 'gain', 'igr', 'mse']
DS_NOTE = 'Zipf, Emoji, Fire (each restricted to its first 256 items, the RAPPOR dictionary)'
DESIGN_NOTE = {
    'main': 'Each column varies one parameter, the other two at their default (ε = 1, β = 0.05, r′ = 4). ',
    'high_eps': ('Models trained on the higher-ε design: ε = 1, 2, 4 at β = 0.05, r′ = 4, and β 0.01 to 0.20 and r′ 2 '
                 'to 8 at ε = 1 (fixed β: its β = 0.05 settings only). ε = 6 of the other protocols is above the bound '
                 'f = 0.5 and h = 2 reach (4.39). Each column varies one parameter, the others at ε = 1, β = 0.05, '
                 'r′ = 4. '),
}
VERSION_NOTE = 'Solid line, filled marker = MSE threshold; dashed, open = fixed threshold. Target block F4. '


# ------------------------------------------------------------------ data
def load():
    frames, configs = [], {}
    for name, path in RUNS.items():
        d = D._scored(path)
        if d is None:
            raise SystemExit(f'{path} has no scored runs; unpack its tarball under results/ first')
        frames.append(d.assign(src=f'rappor_{name}', setting=SETTING[name]))
        with open(os.path.join(path, 'study_config.json')) as f:
            configs[name] = json.load(f)
    return D.label_rows(pd.concat(frames, ignore_index=True), log=lambda *a: None), configs


def views(raw):
    out = {}
    for name, category in (('main', 'main'), ('high_eps', 'high_eps')):
        parts = [D.pair_view(raw, category, a, P) for a in D.ATTACKS]
        out[name] = pd.concat([x for x in parts if len(x)], ignore_index=True)
    return out


# ------------------------------------------------------------------ figures
def figure_list(v):
    figs = []
    for name, sub in (('main', []), ('high_eps', ['high_eps'])):
        for kind in D.KINDS:
            for a in D.ATTACKS:
                path = os.path.join(OUT, *sub, kind, 'versions', f'{a}_{P}.png')
                head = f'{M.ALABEL[a]} · {M.PLABEL[P]}' + (' — trained and tested on the ε = 1, 2, 4 design:'
                                                          if name == 'high_eps' else ' —')
                note = (f'Mean over {DS_NOTE} at each evaluated point (one held-out run per dataset and setting). '
                        f'{DESIGN_NOTE[name]}{VERSION_NOTE}{M.KDESC[kind]}')
                figs.append((path, lambda p, vv=v[name], kind=kind, a=a, head=head, note=note: M.sweep_figure(
                    vv, kind, a, P, D.VERSIONS, p, f'{head} the four model versions ({M.KLABEL[kind]})', note)))
    ov_in, ov_cross = D.overall(v['main'], 'in_dist'), D.overall(v['main'], 'cross')
    for variant in D.VERSIONS:
        for a in D.ATTACKS:
            for style, fn in (('paired', M.paired_figure), ('bars', M.bars_figure)):
                path = os.path.join(OUT, 'transfer', 'main', style, f'{M.STEM[variant]}_{a}.png')
                figs.append((path, lambda p, a=a, variant=variant, fn=fn: fn(ov_in, ov_cross, a, [P], D.DATASETS,
                                                                              variant, p)))
    return figs


# ------------------------------------------------------------------ tables
def overall_table(v):
    """Mean over every held-out run per attack, kind and version (references in both kinds)."""
    rows = []
    for kind in D.KINDS:
        s = v[v.kind.isin([kind, 'both'])]
        g = s.groupby(['attack', 'variant'])
        t = g[COLS].mean()
        t['runs'] = g.size()
        rows.append(t.reset_index().assign(kind=kind))
    t = pd.concat(rows, ignore_index=True)
    order = {x: i for i, x in enumerate(D.VERSIONS + D.REFERENCES)}
    t['_o'] = t.variant.map(order)
    return t.sort_values(['attack', 'kind', '_o'], key=lambda c: c.map({'mga-a': 0, 'apa': 1, 'in_dist': 0, 'cross': 1})
                         if c.name in ('attack', 'kind') else c).drop(columns='_o')[['attack', 'kind', 'variant', 'runs'] + COLS]


def sweep_tables(v, name):
    out = {}
    for kind in D.KINDS:
        for par in M.PARS3:
            parts = [D.sweep(v, kind, a, P, par).assign(attack=a) for a in D.ATTACKS]
            t = pd.concat(parts, ignore_index=True)
            out[f'{name}_sweep_{par}_{kind}'] = t[['attack', par, 'variant', 'runs'] + COLS]
    return out


def parameter_tables(configs):
    """The resolved parameters of every epsilon the runs used, from their study_config.json, and the table of the
    epsilon validation (with the infeasible epsilon and the pilot) when it is there."""
    rows = []
    for name, cfg in configs.items():
        for s in cfg['rappor']['settings']:
            rows.append({'design': name, **{k: s[k] for k in ('label', 'epsilon_requested', 'epsilon_actual', 'f', 'h',
                                                               'p', 'q', 'p1', 'p0')}, 'feature_variant': cfg['rappor']['variant']})
    used = pd.DataFrame(rows)
    path = os.path.join(VALIDATION, 'tables', 'resolved_parameters.csv')
    grid = pd.read_csv(path) if os.path.exists(path) else None
    path = os.path.join(VALIDATION, 'tables', 'validation_by_epsilon.csv')
    valid = pd.read_csv(path) if os.path.exists(path) else None
    return used, grid, valid


# ------------------------------------------------------------------ checks
def design_runs(name, attack):
    with open(os.path.join(DESIGNS, ROOTS[name][attack], 'design_RAPPOR.json')) as f:
        design = json.load(f)
    return {(g['dataset_type'], round(float(g['epsilon']), 6), round(float(g['attacker_ratio']), 6), int(g['splits']))
            for g in design['runs'] for _ in range(int(g.get('holdout', 1)))}


def verify(raw, v, configs, manifest):
    checks = []

    def check(name, ok, detail):
        checks.append((name, bool(ok), detail))

    for name in RUNS:
        x = raw[raw.src == f'rappor_{name}']
        for a in D.ATTACKS:
            want = design_runs(name, a)
            for variant in D.VERSIONS + D.REFERENCES:
                for kind in (D.KINDS if variant in D.VERSIONS else ['both']):
                    r = x[(x.attack == a) & (x.variant == variant) & (x.kind == kind)]
                    have = set(zip(r.dataset_type, r.epsilon.round(6), r.attacker_ratio.round(6), r.splits.astype(int)))
                    if have != want or len(r) != len(want):
                        check(f'held-out runs: {name} {a} {variant} {kind}', False,
                              f'{len(r)} rows, {len(want - have)} design runs missing, {len(have - want)} unexpected')
        n = sum(len(design_runs(name, a)) for a in D.ATTACKS)
        if not any(c[0].startswith(f'held-out runs: {name}') for c in checks):
            check(f'held-out runs of the {name} design', True,
                  f'every version (in-distribution and cross-dataset) and both references on all {n} held-out runs '
                  f'of the design (both attacks)')
        req = x.epsilon.astype(float).to_numpy()
        act = x.epsilon_actual.astype(float).to_numpy()
        check(f'achieved epsilon ({name})', np.all(np.abs(act - req) < 1e-9),
              f'largest |achieved - requested| = {np.abs(act - req).max():.1e} over {len(x)} rows')
        p_want = np.array([rappor.setting(e).config.p for e in req])
        check(f'native parameters ({name})', np.all(np.abs(x.rappor_p.to_numpy(float) - p_want) < 1e-12)
              and np.allclose(x.rappor_q.to_numpy(float), 1 - p_want, atol=1e-12)
              and set(x.rappor_f) == {0.5} and set(x.rappor_h) == {2},
              'p, q, f, h of every row equal the parameters protocols/rappor.setting resolves for its epsilon')
        check(f'feature variant ({name})', set(x.rappor_variant) == {'F4'} and configs[name]['rappor']['variant'] == 'F4',
              f"rows {sorted(set(x.rappor_variant))}, run directory {configs[name]['rappor']['variant']}")
        m = x[x.variant.isin(D.VERSIONS)]
        check(f'finite metrics ({name})', np.isfinite(m[['f1', 'igr', 'mse', 'flagged_pct']].to_numpy(float)).all(),
              f'{len(m)} model rows')
    for name, vv in v.items():
        check(f'one population ({name})', (vv['pop'] == 'identical').all(),
              'every version and reference of a figure is scored on the same held-out users')
    figs = manifest.groupby('figure').method.apply(set) if len(manifest) else pd.Series(dtype=object)
    sweeps = [f for f in figs.index if '/versions/' in f]
    need = set(D.VERSIONS) | set(D.REFERENCES)
    check('curves of the sweep figures', all(need <= figs[f] for f in sweeps),
          f'{len(sweeps)} figures, each with the four versions, no removal and perfect removal')
    return checks


# ------------------------------------------------------------------ README
def md(frame, formats=None, default='{:.3f}'):
    formats = formats or {}
    head = '| ' + ' | '.join(frame.columns) + ' |'
    rule = '|' + '|'.join('---:' if pd.api.types.is_numeric_dtype(frame[c]) else '---' for c in frame.columns) + '|'
    body = []
    for row in frame.itertuples(index=False):
        cells = []
        for c, x in zip(frame.columns, row):
            if isinstance(x, (float, np.floating)):
                cells.append('–' if not np.isfinite(x) else formats.get(c, default).format(x))
            else:
                cells.append(str(x))
        body.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join([head, rule] + body)


def named(t):
    t = t.copy()
    t['variant'] = t.variant.map(lambda x: M.SHORT.get(x, x))
    t['attack'] = t.attack.map(M.ALABEL)
    if 'kind' in t:
        t['kind'] = t.kind.map(M.KLABEL)
    return t.rename(columns={'variant': 'version', 'flagged_pct': 'flagged %', 'mse': 'MSE (targets)',
                             'gain': 'gain G', 'igr': 'IGR'})


def write_readme(raw, v, configs, tables, checks, n_figures):
    used, grid, valid = tables['parameters']
    lines = ['# Bloom-filter RAPPOR under the MSE threshold and scaling study: experiment index', '',
             f'{n_figures} figures; regenerated by `python scripts/plots/make_rappor_study_figures.py`. Same methodology '
             'and layout as `results/figures/frequency_oracle/mse_threshold_scaling_study/` (four model versions, '
             'in-distribution and cross-dataset models), for one protocol. Findings: [analysis.md](analysis.md).', '',
             '## 1. Runs', '',
             '| Design | Run directory | Held-out runs per attack | Models |', '|---|---|---:|---|']
    for name, path in RUNS.items():
        n = len(design_runs(name, 'apa'))
        lines.append(f'| {name} | `results/{os.path.basename(path)}` (models: `results/'
                     f'{os.path.basename(configs[name]["source_run_dir"])}` on the server) | {n} | fixed β and pooled β, '
                     f'in-distribution and cross-dataset |')
    lines += ['', 'Both attacks: the Bloom-filter RAPPOR adaptations of MGA-A and APA. n = 500,000 users per run, '
              'r = 10 targets. Datasets: ' + DS_NOTE + '. Features: block_projection, block_overlap, one_deviation, '
              'excess_share (the order of the other oracles), target block F4 (background-centred second moment, '
              'cross-cohort item candidates). Removal metrics use the least-squares frequency decoder.', '',
              'Versions: fixed β = trained on the β = 0.05 settings only; pooled β = trained on every setting. Fixed '
              'threshold: validation-F1 cutoff (fixed β), p > 0.5 (pooled β). MSE threshold: lowest mean target-item MSE '
              'on validation runs at β = 0.05 (fixed β) or at every β (pooled β). No FIAD or Diffstats: they are not '
              'defined on Bloom-filter RAPPOR reports.', '',
              '## 2. Parameters', '',
              'Fixed d = 256, B = 128, h = 2, C = 8, f = 0.5; symmetric IRR resolved once per ε; the achieved ε is '
              'recomputed from f, p, q, h and stored with every run.', '']
    show = grid if grid is not None else used
    cols = [c for c in ('label', 'epsilon_requested', 'epsilon_actual', 'feasible', 'f', 'h', 'p', 'q', 'p1', 'p0')
            if c in show]
    lines += [md(show[cols], {'epsilon_requested': '{:g}', 'epsilon_actual': '{:.6f}', 'f': '{:g}', 'p': '{:.6f}',
                              'q': '{:.6f}', 'p1': '{:.6f}', 'p0': '{:.6f}'}), '']
    if grid is not None:
        lines += ['ε = 6 is infeasible with f = 0.5, h = 2 (bound 4.394) and was not run. The pilot (p = 0.25, q = 0.75) '
                  'belongs to the earlier validation studies only.', '']
    if valid is not None:
        lines += [f'Mechanism validation before training (`results/rappor_epsilon_validation/`): {int(valid.passed.sum())} '
                  f'of {len(valid)} settings passed; largest |z| of the rates against theory '
                  f'{valid.largest_abs_z.max():.2f}.', '']
    lines += ['## 3. Directory structure', '', '```', 'rappor_mse_threshold_study/', '├── README.md, analysis.md',
              '├── in_dist/versions/      main design (ε 0.1 to 1), in-distribution models',
              '├── cross/versions/        main design, cross-dataset models',
              '├── high_eps/{in_dist,cross}/versions/   models trained on the ε = 1, 2, 4 design',
              '├── transfer/main/{paired,bars}/          in-distribution → cross-dataset model, per version',
              '└── tables/                CSV behind the figures, checks, figure manifest', '```', '',
              'Every sweep figure: rows F1, precision, recall, % flagged, gain G, IGR, target-item MSE (log axis); '
              'columns ε, test β, r′. No removal and perfect removal in the recovery rows.', '',
              '## 4. Figures', '']
    for name, sub, label in (('main', '', 'Main design'), ('high_eps', 'high_eps/', 'Higher ε (1, 2, 4)')):
        links = ' · '.join(f'[{M.ALABEL[a]}, {M.KLABEL[k]}]({sub}{k}/versions/{a}_{P}.png)'
                           for k in D.KINDS for a in D.ATTACKS)
        lines.append(f'- {label}: {links}')
    for style, label in (('paired', 'Transfer, paired dots'), ('bars', 'Transfer, bars')):
        links = ' · '.join(f'[{M.SHORT[var]}, {M.ALABEL[a]}](transfer/main/{style}/{M.STEM[var]}_{a}.png)'
                           for var in D.VERSIONS for a in D.ATTACKS)
        lines.append(f'- {label}: {links}')
    lines += ['', '## 5. Overall means', '',
              'Mean over every held-out run of the design (each run weighs once; no removal and perfect removal are the '
              'same users for both kinds). IGR = gain of the targets / (β r); MSE in frequency units.', '']
    fmt = {'f1': '{:.3f}', 'precision': '{:.3f}', 'recall': '{:.3f}', 'flagged %': '{:.1f}', 'gain G': '{:+.3f}',
           'IGR': '{:+.3f}', 'MSE (targets)': '{:.2e}'}
    for name, label in (('main', 'Main design (ε 0.1 to 1)'), ('high_eps', 'Higher-ε design (ε 1, 2, 4)')):
        t = named(tables[f'{name}_overall']).rename(columns={'f1': 'F1'})
        lines += [f'### {label}', '', md(t, {**fmt, 'F1': '{:.3f}', 'runs': '{:.0f}'}), '']
    lines += ['## 6. Pooled β, MSE threshold along ε', '',
              'F1 and IGR of the pooled-β model with its MSE threshold at each test ε (β = 0.05, r′ = 4; mean over the '
              'three datasets).', '']
    rows = []
    for name in RUNS:
        for kind in D.KINDS:
            for a in D.ATTACKS:
                s = D.sweep(v[name], kind, a, P, 'epsilon')
                for eps, g in s.groupby('epsilon'):
                    o, n = g[g.variant == D.OURS], g[g.variant == 'No removal']
                    if len(o):
                        rows.append({'design': name, 'attack': M.ALABEL[a], 'kind': M.KLABEL[kind], 'ε': eps,
                                     'F1': float(o.f1.iloc[0]), 'IGR': float(o.igr.iloc[0]),
                                     'IGR, no removal': float(n.igr.iloc[0]) if len(n) else np.nan})
    t = pd.DataFrame(rows)
    t = t[~((t.design == 'high_eps') & np.isclose(t['ε'], 1.0))]          # ε = 1 is in both designs; main row kept
    lines += [md(t.drop(columns='design'), {'ε': '{:g}', 'F1': '{:.3f}', 'IGR': '{:+.3f}', 'IGR, no removal': '{:+.3f}'}),
              '', 'ε 2 and 4: models of the higher-ε design; ε ≤ 1: models of the main design.', '',
              '## 7. Per dataset along ε', '',
              'F1 of the four versions per test dataset at each ε (β = 0.05, r′ = 4; in-distribution models; ε ≤ 1 from '
              'the main design, ε 2 and 4 from the higher-ε design). The figures average the three datasets.', '']
    rows = []
    for name in RUNS:
        s = v[name]
        s = s[(s.splits == 4) & np.isclose(s.attacker_ratio, 0.05) & (s.kind == 'in_dist') & s.variant.isin(D.VERSIONS)]
        if name == 'high_eps':
            s = s[s.epsilon > 1.0]
        rows.append(s)
    s = pd.concat(rows)
    t = s.pivot_table(index=['attack', 'dataset_type', 'epsilon'], columns='variant', values='f1').reset_index()
    t = t[['attack', 'dataset_type', 'epsilon'] + D.VERSIONS]
    t['attack'] = t.attack.map(M.ALABEL)
    t['dataset_type'] = t.dataset_type.map(M.DLABEL)
    t = t.rename(columns={'dataset_type': 'dataset', 'epsilon': 'ε', **{x: M.SHORT[x] for x in D.VERSIONS}})
    t = t.sort_values(['attack', 'dataset', 'ε'], key=lambda c: c.map({'MGA-A': 0, 'APA': 1}) if c.name == 'attack' else c)
    t.to_csv(os.path.join(OUT, 'tables', 'f1_by_dataset_and_epsilon.csv'), index=False)
    lines += [md(t, {'ε': '{:g}'}), '',
              '## 8. Checks', '', '| Check | Result | Detail |', '|---|---|---|']
    lines += [f'| {n} | {"PASS" if ok else "FAIL"} | {d} |' for n, ok, d in checks]
    lines += ['', '## 9. Tables', '',
              '`tables/`: `parameters_used.csv` (from the run directories), `resolved_parameters.csv` and '
              '`validation_by_epsilon.csv` (copied from `results/rappor_epsilon_validation/`), `<design>_overall.csv`, '
              '`<design>_sweep_<parameter>_<kind>.csv`, `f1_by_dataset_and_epsilon.csv`, `figure_manifest.csv`, '
              '`verification.md`.', '']
    with open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--readme-only', action='store_true', help='tables, checks and README, no figure')
    args = ap.parse_args(argv)
    M.SEL = argparse.Namespace(sweep=None, metric=None, dataset=None, category=None, kind=None, compare=None,
                               attack=None, protocol=None)
    raw, configs = load()
    v = views(raw)
    os.makedirs(os.path.join(OUT, 'tables'), exist_ok=True)
    manifest_path = os.path.join(OUT, 'tables', 'figure_manifest.csv')
    if not args.readme_only:
        figs = figure_list(v)
        for i, (path, draw) in enumerate(figs, 1):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            draw(path)
            print(f'  {i}/{len(figs)}  {os.path.relpath(path, OUT)}', flush=True)
        manifest = pd.DataFrame(S.manifest())
        manifest['figure'] = [os.path.relpath(p, OUT) for p in manifest.figure]
        manifest.to_csv(manifest_path, index=False)
    manifest = pd.read_csv(manifest_path) if os.path.exists(manifest_path) else pd.DataFrame(columns=['figure', 'method'])
    tables = {'parameters': parameter_tables(configs)}
    for name in RUNS:
        tables[f'{name}_overall'] = overall_table(v[name])
        tables.update(sweep_tables(v[name], name))
    T = os.path.join(OUT, 'tables')
    for k, t in tables.items():
        if k != 'parameters':
            t.to_csv(os.path.join(T, f'{k}.csv'), index=False)
    used, grid, valid = tables['parameters']
    used.to_csv(os.path.join(T, 'parameters_used.csv'), index=False)
    for name in ('resolved_parameters.csv', 'validation_by_epsilon.csv'):
        src = os.path.join(VALIDATION, 'tables', name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(T, name))
    checks = verify(raw, v, configs, manifest)
    with open(os.path.join(T, 'verification.md'), 'w') as f:
        f.write('\n'.join(['# Checks', '', '| Check | Result | Detail |', '|---|---|---|']
                          + [f'| {n} | {"PASS" if ok else "FAIL"} | {d} |' for n, ok, d in checks]) + '\n')
    n_figures = len(glob.glob(os.path.join(OUT, '**', '*.png'), recursive=True))
    write_readme(raw, v, configs, tables, checks, n_figures)
    failed = [n for n, ok, _ in checks if not ok]
    print(f'{n_figures} figures, {len(checks)} checks ({len(failed)} failed) -> {OUT}')
    for n in failed:
        print(f'  FAIL: {n}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
