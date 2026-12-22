"""Figures, tables, checks and README of the Bloom-filter RAPPOR runs of the MSE threshold and scaling study.
Reads the unpacked run directories (never runs an experiment) and writes

    results/figures/frequency_oracle/rappor_mse_threshold_study/

    python scripts/plots/make_rappor_study_figures.py              # everything (figures drawn in parallel)
    python scripts/plots/make_rappor_study_figures.py --readme-only

Sources (results/, read only; a missing one is skipped and listed as pending):
  rappor_f5_mse_threshold_study            main design, target block F5 (the primary variant)
  rappor_f5_eps_1_2_4_mse_threshold_study  higher-epsilon design, F5
  rappor_mse_threshold_study               main design, F4 (same reports as the F5 run)
  rappor_eps_1_2_4_mse_threshold_study     higher-epsilon design, F4
  rappor_epsilon_validation                resolved parameters and mechanism validation
Main design: epsilon 0.1 to 1.0, beta and r' sweeps at epsilon 1. Higher-epsilon design: epsilon 1, 2, 4 (6 is
infeasible with f = 0.5, h = 2), the same sweeps at 1.

Layout, the same as results/figures/frequency_oracle/mse_threshold_scaling_study/ for one protocol (no baseline/
folder: the comparison with FIAD and Diffstats is in mse_threshold_scaling_study/). The primary variant
(config.RAPPOR_DEFAULT_VARIANT) fills the top-level folders; the other variant goes below its own name.

  in_dist/versions/<attack>_RAPPOR.png, cross/versions/...        main design, the four model versions
  high_eps/{in_dist,cross}/versions/<attack>_RAPPOR.png          higher-epsilon design
  transfer/main/{paired,bars}/<version>_<attack>.png             in-distribution -> cross-dataset model
  f4/...                                                         the same tree for target block F4
  f4_vs_f5/{main,high_eps}/{in_dist,cross}/<attack>_RAPPOR.png   the two blocks on the same runs, per dataset
  tables/*.csv, tables/verification.md                           numbers behind the figures, checks, manifest

Plotting, data handling and style are those of the main study (make_mse_study_figures.py, mse_study_data.py,
study_style.py). README.md holds the settings, the figure index and the tables; findings are not written by code.
"""
import argparse
import glob
import json
import multiprocessing as mp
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
from attacker_detector.frequency_oracles.config import RAPPOR_DEFAULT_VARIANT  # noqa: E402
from attacker_detector.frequency_oracles.protocols import rappor  # noqa: E402

P = 'RAPPOR'
PRIMARY = RAPPOR_DEFAULT_VARIANT
DESIGNS_ORDER = ['main', 'high_eps']
# run name -> (directory under results/, design, target block); the primary variant first
CANDIDATES = {
    'main_f5': ('rappor_f5_mse_threshold_study', 'main', 'F5'),
    'high_eps_f5': ('rappor_f5_eps_1_2_4_mse_threshold_study', 'high_eps', 'F5'),
    'main_f4': ('rappor_mse_threshold_study', 'main', 'F4'),
    'high_eps_f4': ('rappor_eps_1_2_4_mse_threshold_study', 'high_eps', 'F4'),
}
CANDIDATES = dict(sorted(CANDIDATES.items(), key=lambda kv: kv[1][2] != PRIMARY))
RUNS = {}                      # the candidates with scored runs, filled by load()
SETTING = {'main': 'main', 'high_eps': 'higheps'}
DLABEL = {'main': 'Main design (ε 0.1 to 1)', 'high_eps': 'Higher-ε design (ε 1, 2, 4)'}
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
VERSION_NOTE = 'Solid line, filled marker = MSE threshold; dashed, open = fixed threshold. Target block {}. '


def design(name):
    return CANDIDATES[name][1]


def block(name):
    return CANDIDATES[name][2]


def label(name):
    return f'{DLABEL[design(name)]}, target block {block(name)}' + (' (primary)' if block(name) == PRIMARY else '')


def folder(name):
    """Output folder of a run's figures: the primary block at the top level, another one below its name."""
    base = [] if block(name) == PRIMARY else [block(name).lower()]
    return base + (['high_eps'] if design(name) == 'high_eps' else [])


def run_of(design_, block_):
    name = f'{design_}_{block_.lower()}'
    return name if name in RUNS else None


# ------------------------------------------------------------------ data
def load():
    frames, configs = [], {}
    RUNS.clear()
    for name, (folder_, _, _) in CANDIDATES.items():
        path = os.path.join(D.RES, folder_)
        d = D._scored(path)
        if d is None:
            continue
        RUNS[name] = path
        frames.append(d.assign(src=f'rappor_{name}', setting=SETTING[design(name)]))
        with open(os.path.join(path, 'study_config.json')) as f:
            configs[name] = json.load(f)
    if not RUNS:
        raise SystemExit('no RAPPOR run directory with scored runs under results/; unpack a tarball first')
    return D.label_rows(pd.concat(frames, ignore_index=True), log=lambda *a: None), configs


def views(raw):
    """One view per run directory: its versions and references, all on its own held-out runs."""
    out = {}
    for name in RUNS:
        x = raw[raw.src == f'rappor_{name}']
        parts = [D.pair_view(x, design(name), a, P) for a in D.ATTACKS]
        out[name] = pd.concat([y for y in parts if len(y)], ignore_index=True)
    return out


# ------------------------------------------------------------------ figures
def figure_list(v):
    figs = []
    for name in RUNS:
        he = design(name) == 'high_eps'
        for kind in D.KINDS:
            for a in D.ATTACKS:
                path = os.path.join(OUT, *folder(name), kind, 'versions', f'{a}_{P}.png')
                head = (f'{M.ALABEL[a]} · {M.PLABEL[P]} — ' + ('trained and tested on the ε = 1, 2, 4 design, ' if he else '')
                        + f'target block {block(name)}: the four model versions ({M.KLABEL[kind]})')
                note = (f'Mean over {DS_NOTE} at each evaluated point (one held-out run per dataset and setting). '
                        f'{DESIGN_NOTE[design(name)]}{VERSION_NOTE.format(block(name))}{M.KDESC[kind]}')
                figs.append((path, lambda p, vv=v[name], kind=kind, a=a, head=head, note=note: M.sweep_figure(
                    vv, kind, a, P, D.VERSIONS, p, head, note)))
    other = 'F4' if PRIMARY == 'F5' else 'F5'
    for d in DESIGNS_ORDER:
        mine, theirs = run_of(d, PRIMARY), run_of(d, other)
        if mine and theirs:
            for kind in D.KINDS:
                for a in D.ATTACKS:
                    path = os.path.join(OUT, f'{min(PRIMARY, other).lower()}_vs_{max(PRIMARY, other).lower()}', d, kind,
                                        f'{a}_{P}.png')
                    figs.append((path, lambda p, d=d, kind=kind, a=a, mine=mine, theirs=theirs: variant_figure(
                        v[mine], v[theirs], block(mine), block(theirs), d, kind, a, p)))
    for name in RUNS:
        if design(name) != 'main':
            continue
        ov_in, ov_cross = D.overall(v[name], 'in_dist'), D.overall(v[name], 'cross')
        for variant in D.VERSIONS:
            for a in D.ATTACKS:
                for style, fn in (('paired', M.paired_figure), ('bars', M.bars_figure)):
                    path = os.path.join(OUT, *folder(name), 'transfer', 'main', style, f'{M.STEM[variant]}_{a}.png')
                    figs.append((path, lambda p, a=a, variant=variant, fn=fn, ov_in=ov_in, ov_cross=ov_cross: fn(
                        ov_in, ov_cross, a, [P], D.DATASETS, variant, p)))
    return figs


VARIANT_METRICS = [('f1', 'F1', 'unit'), ('igr', 'IGR', 'sym'), ('mse', 'MSE of the target items', 'log')]


def variant_figure(va, vb, block_a, block_b, design_, kind, attack, path):
    """Two target blocks on the same held-out runs of one design: rows F1, IGR, target MSE; columns the three
    datasets; x = epsilon at beta 0.05, r' 4. Block a in the usual style of each version, block b as a thin dotted
    line of the same colour."""
    names = D.VERSIONS
    fig, axes = S.panel_grid(len(VARIANT_METRICS), len(D.DATASETS),
                             f'{M.ALABEL[attack]} · {M.PLABEL[P]} — target block {block_a} against {block_b}, per '
                             f'dataset along ε, {DLABEL[design_].lower()} ({M.KLABEL[kind]})',
                             'The same held-out runs (one per dataset and ε, β = 0.05, r′ = 4); the models were trained '
                             f'once with each target block. Usual line and marker = {block_a}; thin dotted line of the '
                             f'same colour = {block_b}. Datasets restricted to their first 256 items. ' + M.KDESC[kind],
                             n_legend=len(names) + 3, sharey='row')
    for j, ds in enumerate(D.DATASETS):
        sa = D.sweep(va[va.dataset_type == ds], kind, attack, P, 'epsilon')
        sb = D.sweep(vb[vb.dataset_type == ds], kind, attack, P, 'epsilon')
        for i, (col, ylabel, scale) in enumerate(VARIANT_METRICS):
            ax = axes[i, j]
            if scale == 'sym':
                ax.axhline(0, color=S.INK_SECONDARY, lw=0.8, zorder=1)
            for name in S.REFERENCES if scale != 'unit' else []:
                x = sa[sa.variant == name]
                if len(x):
                    S.line(ax, x.epsilon, x[col], name, lim=M.LIM.get(col))
            for name in names:
                st = S.METHODS[name]
                xb = sb[sb.variant == name].sort_values('epsilon')
                ax.plot(xb.epsilon, np.clip(xb[col], -M.LIM['igr'], M.LIM['igr']) if scale == 'sym' else xb[col],
                        color=st['color'], ls=(0, (1, 1.6)), lw=1.3, marker=st['marker'], ms=S.MS * 0.75, mfc='white',
                        mec=st['color'], alpha=0.85, zorder=2)
                xa = sa[sa.variant == name]
                S.line(ax, xa.epsilon, xa[col], name, lim=M.LIM.get(col))
            S.data_ticks(ax, sorted(set(sa.epsilon)))
            if scale == 'unit':
                ax.set_ylim(-0.04, 1.04)
                ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            elif scale == 'sym':
                ax.set_ylim(-M.LIM['igr'] * 1.14, M.LIM['igr'] * 1.14)
            else:
                ax.set_yscale('log')
            if i == 0:          # dataset name inside the panel: a column title would touch the note above
                ax.text(0.02, 0.97, M.DLABEL[ds], transform=ax.transAxes, ha='left', va='top', fontweight='bold',
                        fontsize=S.FONT['label'], color=S.INK, zorder=8)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(VARIANT_METRICS) - 1:
                ax.set_xlabel(S.PARAM_LABEL['epsilon'])
    axes[0, 0].plot([], [], color=S.INK_SECONDARY, ls=(0, (1, 1.6)), lw=1.3, marker='o', mfc='white',
                    label=f'thin dotted line: the same version with target block {block_b}')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return S.finish(fig, axes, path)


FIGS = []                      # the figure list, read by the drawing workers (inherited at fork)


def _draw(i):
    path, draw = FIGS[i]
    S.DRAWN.clear()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    draw(path)
    return path, S.manifest()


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
            want = design_runs(design(name), a)
            for variant in D.VERSIONS + D.REFERENCES:
                for kind in (D.KINDS if variant in D.VERSIONS else ['both']):
                    r = x[(x.attack == a) & (x.variant == variant) & (x.kind == kind)]
                    have = set(zip(r.dataset_type, r.epsilon.round(6), r.attacker_ratio.round(6), r.splits.astype(int)))
                    if have != want or len(r) != len(want):
                        check(f'held-out runs: {name} {a} {variant} {kind}', False,
                              f'{len(r)} rows, {len(want - have)} design runs missing, {len(have - want)} unexpected')
        n = sum(len(design_runs(design(name), a)) for a in D.ATTACKS)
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
        check(f'feature variant ({name})', set(x.rappor_variant) == {block(name)}
              and configs[name]['rappor']['variant'] == block(name),
              f"rows {sorted(set(x.rappor_variant))}, run directory {configs[name]['rappor']['variant']}")
        m = x[x.variant.isin(D.VERSIONS)]
        check(f'finite metrics ({name})', np.isfinite(m[['f1', 'igr', 'mse', 'flagged_pct']].to_numpy(float)).all(),
              f'{len(m)} model rows')
    for name, vv in v.items():
        check(f'one population ({name})', (vv['pop'] == 'identical').all(),
              'every version and reference of a figure is scored on the same held-out users')
    for d in DESIGNS_ORDER:
        r4, r5 = run_of(d, 'F4'), run_of(d, 'F5')
        if r4 and r5:
            a = v[r4][v[r4].variant == 'No removal']
            b = v[r5][v[r5].variant == 'No removal']
            same = D.same_population(a, b)
            check(f'F4 and F5 on the same reports ({d})', same is True and len(a) == len(b),
                  f'{len(a)} held-out runs: same configuration, seed and no-removal IGR (to 1e-9) in both run directories')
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


def variant_section(v, number):
    """README: the two target blocks on the same held-out runs, for every design that has both."""
    lines, out = [], []
    for d in DESIGNS_ORDER:
        r4, r5 = run_of(d, 'F4'), run_of(d, 'F5')
        if not (r4 and r5):
            continue
        rows = []
        for blk, name in (('F4', r4), ('F5', r5)):
            s = v[name]
            s = s[(s.splits == 4) & np.isclose(s.attacker_ratio, 0.05) & s.variant.isin(D.VERSIONS)]
            rows.append(s.assign(block=blk))
        s = pd.concat(rows)
        t = s.pivot_table(index=['attack', 'kind', 'dataset_type', 'epsilon'], columns=['variant', 'block'], values='f1')
        t.columns = [f'{M.SHORT[x]}, {b}' for x, b in t.columns]
        t = t[[f'{M.SHORT[x]}, {b}' for x in D.VERSIONS for b in ('F4', 'F5')]].reset_index()
        t = t.sort_values(['attack', 'kind', 'dataset_type', 'epsilon'],
                          key=lambda c: c.map({'mga-a': 0, 'apa': 1, 'in_dist': 0, 'cross': 1}) if c.name in ('attack', 'kind') else c)
        out.append(t.assign(design=d))
        t['attack'] = t.attack.map(M.ALABEL)
        t['kind'] = t.kind.map(M.KLABEL)
        t['dataset_type'] = t.dataset_type.map(M.DLABEL)
        show = t[t.kind == M.KLABEL['in_dist']].drop(columns='kind').rename(columns={'dataset_type': 'dataset', 'epsilon': 'ε'})
        o = []
        for name, blk in ((r4, 'F4'), (r5, 'F5')):
            x = overall_table(v[name])
            o.append(x[x.variant.isin(D.VERSIONS)].assign(block=blk))
        o = pd.concat(o).pivot_table(index=['attack', 'kind', 'variant'], columns='block', values=['f1', 'igr', 'mse'])
        o = pd.DataFrame({'F1, F4': o[('f1', 'F4')], 'F1, F5': o[('f1', 'F5')], 'IGR, F4': o[('igr', 'F4')],
                          'IGR, F5': o[('igr', 'F5')], 'MSE, F4': o[('mse', 'F4')], 'MSE, F5': o[('mse', 'F5')]}).reset_index()
        o = o.sort_values(['attack', 'kind', 'variant'], key=lambda c: c.map(
            {'mga-a': 0, 'apa': 1, 'in_dist': 0, 'cross': 1, **{x: i for i, x in enumerate(D.VERSIONS)}}))
        n = len(design_runs(d, 'apa'))
        lines += [f'### {DLABEL[d]}', '',
                  f'Overall means over the {n} held-out runs of each attack:', '',
                  md(named(o), {'F1, F4': '{:.3f}', 'F1, F5': '{:.3f}', 'IGR, F4': '{:+.3f}', 'IGR, F5': '{:+.3f}',
                                'MSE, F4': '{:.2e}', 'MSE, F5': '{:.2e}'}), '',
                  'F1 per dataset at β = 0.05, r′ = 4 (in-distribution models; cross-dataset in '
                  '`tables/f4_vs_f5_by_dataset.csv`):', '', md(show, {'ε': '{:g}'}), '']
    if not out:
        return []
    pd.concat(out).to_csv(os.path.join(OUT, 'tables', 'f4_vs_f5_by_dataset.csv'), index=False)
    return [f'## {number}. Target block F4 against F5', '',
            'For each design run with both blocks: the same reports (checked: same configuration, seed and no-removal IGR '
            'on every held-out run); models and thresholds trained and selected once with each block.', ''] + lines


def primary_rows(v):
    """Rows of the primary block, main design for epsilon <= 1 and the higher-epsilon design above it (all of it when
    the main design of the primary block is not there yet)."""
    rows = []
    main, he = run_of('main', PRIMARY), run_of('high_eps', PRIMARY)
    if main:
        rows.append(v[main].assign(design='main'))
    if he:
        x = v[he]
        rows.append((x[x.epsilon > 1.0] if main else x).assign(design='high_eps'))
    return pd.concat(rows) if rows else None


def write_readme(raw, v, configs, tables, checks, n_figures):
    used, grid, valid = tables['parameters']
    other = 'F4' if PRIMARY == 'F5' else 'F5'
    pending = [n for n in CANDIDATES if n not in RUNS]
    lines = ['# Bloom-filter RAPPOR under the MSE threshold and scaling study: experiment index', '',
             f'{n_figures} figures; regenerated by `python scripts/plots/make_rappor_study_figures.py`. Same methodology '
             'and layout as `results/figures/frequency_oracle/mse_threshold_scaling_study/` (four model versions, '
             'in-distribution and cross-dataset models), for one protocol. Findings: [analysis.md](analysis.md).', '',
             f'Primary target block: **{PRIMARY}** (top-level folders). {other} is kept for comparison under '
             f'`{other.lower()}/`.', '',
             '## 1. Runs', '',
             '| Design | Target block | Run directory | Held-out runs per attack | Status |', '|---|---|---|---:|---|']
    for name in CANDIDATES:
        n = len(design_runs(design(name), 'apa'))
        status = (f'models: `results/{os.path.basename(configs[name]["source_run_dir"])}` on the server' if name in RUNS
                  else '**pending**: unpack its tarball under `results/` and run the script again')
        lines.append(f'| {DLABEL[design(name)]} | {block(name)} | `results/{CANDIDATES[name][0]}` | {n} | {status} |')
    lines += ['', 'Both attacks: the Bloom-filter RAPPOR adaptations of MGA-A and APA. n = 500,000 users per run, '
              'r = 10 targets. Datasets: ' + DS_NOTE + '. Features: block_projection, block_overlap, one_deviation, '
              'excess_share (the order of the other oracles), on cross-cohort item candidates; target block F5 '
              '(compatibility-corrected moment) or F4 (background-centred moment). Both blocks are run on the same '
              'reports. Removal metrics use the least-squares frequency decoder.', '',
              'Versions: fixed β = trained on the β = 0.05 settings only; pooled β = trained on every setting. Fixed '
              'threshold: validation-F1 cutoff (fixed β), p > 0.5 (pooled β). MSE threshold: lowest mean target-item MSE '
              'on validation runs at β = 0.05 (fixed β) or at every β (pooled β). The comparison with FIAD and Diffstats '
              'is in `../mse_threshold_scaling_study/` (`baseline/` folders).', '',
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
    o = other.lower()
    lines += ['## 3. Directory structure', '', '```', 'rappor_mse_threshold_study/', '├── README.md, analysis.md',
              f'├── in_dist/versions/, cross/versions/      main design (ε 0.1 to 1), target block {PRIMARY}',
              f'├── high_eps/{{in_dist,cross}}/versions/     higher-ε design (ε 1, 2, 4), {PRIMARY}',
              f'├── transfer/main/{{paired,bars}}/            in-distribution → cross-dataset model, {PRIMARY}',
              f'├── {o}/                                      the same tree with target block {other}',
              '├── f4_vs_f5/{main,high_eps}/{in_dist,cross}/   both blocks on the same runs, per dataset along ε',
              '└── tables/                                  CSV behind the figures, checks, figure manifest', '```', '',
              'Every sweep figure: rows F1, precision, recall, % flagged, gain G, IGR, target-item MSE (log axis); '
              'columns ε, test β, r′. No removal and perfect removal in the recovery rows.', '',
              '## 4. Figures', '']
    for name in RUNS:
        sub = ''.join(f + '/' for f in folder(name))
        links = ' · '.join(f'[{M.ALABEL[a]}, {M.KLABEL[k]}]({sub}{k}/versions/{a}_{P}.png)'
                           for k in D.KINDS for a in D.ATTACKS)
        lines.append(f'- {label(name)}: {links}')
    for d in DESIGNS_ORDER:
        if run_of(d, 'F4') and run_of(d, 'F5'):
            links = ' · '.join(f'[{M.ALABEL[a]}, {M.KLABEL[k]}](f4_vs_f5/{d}/{k}/{a}_{P}.png)'
                               for k in D.KINDS for a in D.ATTACKS)
            lines.append(f'- F4 against F5, {DLABEL[d].lower()}: {links}')
    for name in RUNS:
        if design(name) != 'main':
            continue
        sub = ''.join(f + '/' for f in folder(name))
        for style, lab in (('paired', 'paired dots'), ('bars', 'bars')):
            links = ' · '.join(f'[{M.SHORT[var]}, {M.ALABEL[a]}]({sub}transfer/main/{style}/{M.STEM[var]}_{a}.png)'
                               for var in D.VERSIONS for a in D.ATTACKS)
            lines.append(f'- Transfer, {lab}, target block {block(name)}: {links}')
    if pending:
        lines.append('- Not drawn yet (run directory pending): ' + ', '.join(label(n) for n in pending))
    lines += ['', '## 5. Overall means', '',
              'Mean over every held-out run of the design (each run weighs once; no removal and perfect removal are the '
              'same users for both kinds). IGR = gain of the targets / (β r); MSE in frequency units.', '']
    fmt = {'f1': '{:.3f}', 'precision': '{:.3f}', 'recall': '{:.3f}', 'flagged %': '{:.1f}', 'gain G': '{:+.3f}',
           'IGR': '{:+.3f}', 'MSE (targets)': '{:.2e}'}
    for name in RUNS:
        t = named(tables[f'{name}_overall']).rename(columns={'f1': 'F1'})
        lines += [f'### {label(name)}', '', md(t, {**fmt, 'F1': '{:.3f}', 'runs': '{:.0f}'}), '']
    rows_v = primary_rows(v)
    src_note = (f'Target block {PRIMARY}. ε ≤ 1: models of the main design; ε 2 and 4: models of the higher-ε design.'
                if run_of('main', PRIMARY) else
                f'Target block {PRIMARY}, higher-ε design only: the main design with {PRIMARY} is pending.')
    lines += ['## 6. Pooled β, MSE threshold along ε', '',
              'F1 and IGR of the pooled-β model with its MSE threshold at each test ε (β = 0.05, r′ = 4; mean over the '
              'three datasets).', '']
    if rows_v is not None:
        rows = []
        for kind in D.KINDS:
            for a in D.ATTACKS:
                s = D.sweep(rows_v, kind, a, P, 'epsilon')
                for eps, g in s.groupby('epsilon'):
                    o_, n_ = g[g.variant == D.OURS], g[g.variant == 'No removal']
                    if len(o_):
                        rows.append({'attack': M.ALABEL[a], 'kind': M.KLABEL[kind], 'ε': eps, 'F1': float(o_.f1.iloc[0]),
                                     'IGR': float(o_.igr.iloc[0]),
                                     'IGR, no removal': float(n_.igr.iloc[0]) if len(n_) else np.nan})
        lines += [md(pd.DataFrame(rows), {'ε': '{:g}', 'F1': '{:.3f}', 'IGR': '{:+.3f}', 'IGR, no removal': '{:+.3f}'}), '']
    lines += [src_note, '', '## 7. Per dataset along ε', '',
              'F1 of the four versions per test dataset at each ε (β = 0.05, r′ = 4; in-distribution models). The '
              'figures average the three datasets.', '']
    if rows_v is not None:
        s = rows_v[(rows_v.splits == 4) & np.isclose(rows_v.attacker_ratio, 0.05) & (rows_v.kind == 'in_dist')
                   & rows_v.variant.isin(D.VERSIONS)]
        t = s.pivot_table(index=['attack', 'dataset_type', 'epsilon'], columns='variant', values='f1').reset_index()
        t = t[['attack', 'dataset_type', 'epsilon'] + D.VERSIONS]
        t['attack'] = t.attack.map(M.ALABEL)
        t['dataset_type'] = t.dataset_type.map(M.DLABEL)
        t = t.rename(columns={'dataset_type': 'dataset', 'epsilon': 'ε', **{x: M.SHORT[x] for x in D.VERSIONS}})
        t = t.sort_values(['attack', 'dataset', 'ε'], key=lambda c: c.map({'MGA-A': 0, 'APA': 1}) if c.name == 'attack' else c)
        t.to_csv(os.path.join(OUT, 'tables', 'f1_by_dataset_and_epsilon.csv'), index=False)
        lines += [md(t, {'ε': '{:g}'}), '']
    lines += [src_note, '']
    lines += variant_section(v, 8) + ['## 9. Checks', '', '| Check | Result | Detail |', '|---|---|---|']
    lines += [f'| {n} | {"PASS" if ok else "FAIL"} | {d} |' for n, ok, d in checks]
    lines += ['', '## 10. Tables', '',
              '`tables/`: `parameters_used.csv` (from the run directories), `resolved_parameters.csv` and '
              '`validation_by_epsilon.csv` (copied from `results/rappor_epsilon_validation/`), `<run>_overall.csv`, '
              '`<run>_sweep_<parameter>_<kind>.csv` (`<run>` = design and block, e.g. `main_f5`), '
              f'`f1_by_dataset_and_epsilon.csv` ({PRIMARY}), `f4_vs_f5_by_dataset.csv`, `figure_manifest.csv`, '
              '`verification.md`.', '']
    with open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--readme-only', action='store_true', help='tables, checks and README, no figure')
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1), help='processes drawing figures')
    args = ap.parse_args(argv)
    M.SEL = argparse.Namespace(sweep=None, metric=None, dataset=None, category=None, kind=None, compare=None,
                               attack=None, protocol=None)
    raw, configs = load()
    v = views(raw)
    T = os.path.join(OUT, 'tables')
    os.makedirs(T, exist_ok=True)
    manifest_path = os.path.join(T, 'figure_manifest.csv')
    if not args.readme_only:
        FIGS[:] = figure_list(v)
        rows = []
        if args.jobs > 1:           # fork: the workers inherit the figure list and the loaded data
            with mp.get_context('fork').Pool(args.jobs) as pool:
                for i, (path, recs) in enumerate(pool.imap_unordered(_draw, range(len(FIGS))), 1):
                    rows += recs
                    print(f'  {i}/{len(FIGS)}  {os.path.relpath(path, OUT)}', flush=True)
        else:
            for i in range(len(FIGS)):
                path, recs = _draw(i)
                rows += recs
                print(f'  {i + 1}/{len(FIGS)}  {os.path.relpath(path, OUT)}', flush=True)
        manifest = pd.DataFrame(rows)
        manifest['figure'] = [os.path.relpath(p, OUT) for p in manifest.figure]
        manifest.sort_values(['figure', 'method']).to_csv(manifest_path, index=False)
        # figures of an earlier layout of this folder (every PNG here is written by this script)
        keep = {os.path.abspath(p) for p, _ in FIGS}
        stale = [p for p in glob.glob(os.path.join(OUT, '**', '*.png'), recursive=True) if os.path.abspath(p) not in keep]
        for p in stale:
            os.remove(p)
        for r, dirs, files in os.walk(OUT, topdown=False):
            if r != OUT and not os.listdir(r):
                os.rmdir(r)
        if stale:
            print(f'  {len(stale)} figures of the earlier layout removed')
        for p in glob.glob(os.path.join(T, '*.csv')):          # tables of runs or layouts no longer present
            if os.path.basename(p) != 'figure_manifest.csv':
                os.remove(p)
    manifest = pd.read_csv(manifest_path) if os.path.exists(manifest_path) else pd.DataFrame(columns=['figure', 'method'])
    tables = {'parameters': parameter_tables(configs)}
    for name in RUNS:
        tables[f'{name}_overall'] = overall_table(v[name])
        tables.update(sweep_tables(v[name], name))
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
