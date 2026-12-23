"""Coverage audit and build checks of the MSE threshold and scaling study figures.

audit(raw, views, out)   tables/experiment_coverage.csv   one row per category, evaluation setting, attack, dataset,
                                                           protocol, method, epsilon, beta, r, r'; one column per metric
                         tables/missing_experiments.csv   everything not plainly available, grouped, with the reason
                                                           and the launch command
                         tables/baseline_population_check.csv   how much a baseline moves between two simulations of
                                                           the same held-out runs
verify(...)              tables/verification.md           baseline coverage, OLH-User coverage, one colour per method,
                                                           in-distribution / cross-dataset parity, README links, DPI

experiment_coverage.csv columns: figure_folder, category (figure category, see FOLDER), evaluation (in_dist / cross),
attack, dataset, protocol, method, role (model / baseline / reference), epsilon, beta, target_set_size, splits, status,
plotted, population (identical / separate simulation), source (run directory group), reason (code), one column per
metric (f1, precision, recall, flagged_pct, gain, igr, mse: the stored per-run value), reason_text, launch_command.

Status of an expected result:
  Available                                  a scored run on the population of the category's model; drawn
  Available but excluded by plotting logic   scored, not drawn (the reason says why)
  Missing experiment                         no scored run on this machine
  Unsupported method/protocol combination    cannot exist (HST-Server has no APA)
  Incompatible evaluation population         scored only on a separate simulation of the same held-out runs (same users,
                                             targets and seed, other perturbation noise); drawn without a mark,
                                             never averaged with the other population
"""
import glob
import os
import re

import numpy as np
import pandas as pd

import mse_study_data as D
import study_style as S

BETAS, SPLITS = [0.01, 0.05, 0.06, 0.08, 0.1, 0.2], [2, 4, 6, 8]
HB_EPS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0]


def _oat(eps):
    """One-at-a-time design: (epsilon, beta, r') of the epsilon sweep, the beta sweep and the r' sweep."""
    return [(e, 0.05, 4) for e in eps] + [(1.0, b, 4) for b in BETAS if b != 0.05] + [(1.0, 0.05, s) for s in SPLITS if s != 4]


MAIN_GRID, HE_GRID = _oat([0.1, 0.2, 0.4, 0.6, 0.8, 1.0]), _oat([1.0, 2.0, 4.0, 6.0])
GRID = {'main': MAIN_GRID, 'fixed_eps': MAIN_GRID, 'fixed_beta': MAIN_GRID, 'high_eps': HE_GRID,
        'fixed_eps_high_eps': HE_GRID, 'fixed_beta_high_eps': HE_GRID,
        'high_beta_b0.05': [(e, 0.05, 4) for e in (1.5, 2.0, 2.5, 3.0)]}
for _b in D.HIGH_BETAS:
    GRID[f'high_beta_b{_b:.2f}'] = [(e, _b, 4) for e in HB_EPS] + [(1.0, _b, s) for s in (2, 6, 8)]
FOLDER = {'main': '{kind}/', 'fixed_eps': 'cross_sec_eps_beta/fixed_eps/{kind}/', 'fixed_beta': 'cross_sec_eps_beta/fixed_beta/{kind}/',
          'high_eps': 'high_eps/{kind}/', 'fixed_eps_high_eps': 'cross_sec_eps_beta/fixed_eps/high_eps/{kind}/',
          'fixed_beta_high_eps': 'cross_sec_eps_beta/fixed_beta/high_eps/{kind}/'}
TITLE = {'main': 'Main design (ε ≤ 1)', 'fixed_eps': 'Cross-section: trained at ε = 1 only',
         'fixed_beta': 'Cross-section: trained at β = 0.05 only', 'high_eps': 'Higher ε (trained on ε = 1, 2, 4, 6)',
         'fixed_eps_high_eps': 'Trained at ε = 1 only, tested at ε = 1, 2, 4, 6',
         'fixed_beta_high_eps': 'Trained at β = 0.05 only, tested at ε = 1, 2, 4, 6'}
for _b in [0.05] + D.HIGH_BETAS:
    FOLDER[f'high_beta_b{_b:.2f}'] = 'high_beta/{kind}/'
    TITLE[f'high_beta_b{_b:.2f}'] = f'Higher β: pooled model at β = {_b:g}'
STATUSES = ['Available', 'Available but excluded by plotting logic', 'Missing experiment',
            'Unsupported method/protocol combination', 'Incompatible evaluation population']
A, X, M, U, I = STATUSES
LAUNCH = {'olh_user': 'bash scripts/frequency_oracles/run_mse_study_missing.sh olh_user', 'fiad_r8': 'bash scripts/frequency_oracles/run_mse_study_missing.sh fiad_r8', 'high_beta': 'bash scripts/frequency_oracles/run_mse_study_missing.sh high_beta',
          'high_eps_fiad': 'bash scripts/frequency_oracles/run_mse_study_missing.sh high_eps_fiad   # optional',
          'exact_fiad': 'bash scripts/frequency_oracles/run_mse_study_missing.sh exact_fiad   # optional'}


def _plotted(cat, cfg):
    """Cross-section models at higher epsilon: only the epsilon sweep is drawn."""
    return not cat.endswith('_high_eps') or cat == 'high_eps' or (np.isclose(cfg[1], 0.05) and cfg[2] == 4)


REASON = {
    '': '',
    'unsupported': 'the generator has no APA for HST-Server (it always produces MGA-A reports)',
    'high_beta_not_here': 'results/high_beta_sweep is not on this machine',
    'high_beta_not_scored': ('results/high_beta_sweep holds no scored run of this pair: its held-out runs were simulated before '
                             'the models were there (the sweep scores a root once its MSE run is finished); running the '
                             'sweep again scores them without simulating again'),
    'repeats_main_sweeps': ('β and r′ sweeps at ε = 1 of the higher-ε held-out runs repeat the main sweeps (same settings and '
                            'seeds); only the ε sweep of this category is drawn'),
    'olh_user_models_gone': ('the OLH-User fixed-β and pooled-β checkpoints (results/olh_user_threshold_study) are no longer on the '
                             'server, so these models could not be scored on the higher-ε held-out runs'),
    'no_figure_olh_user': ('no figure for this pair: the OLH-User fixed-β and pooled-β checkpoints '
                           '(results/olh_user_threshold_study) are no longer on the server, so its model has no scored run here'),
    'no_figure_no_model': 'no figure for this pair: the model of this category has no scored run',
    'fiad_eps_sweep_only': ('FIAD was flagged on the ε-sweep held-out runs only (baselines_only_at in high_eps.json), not on the '
                            'β and r′ sweeps'),
    'fiad_separate_simulation': ('FIAD was flagged later on a new simulation of these held-out runs (the stored runs keep no report '
                                 'matrix): same users, targets and seed, other perturbation noise. Drawn without a mark'),
    'model_separate_simulation': ('scored on the earlier simulation of the same held-out runs (same users, targets and seed, other '
                                  'perturbation noise) than the model of this category. Drawn without a mark'),
    'no_scored_run': 'no scored run found in any run directory on this machine',
    'rappor_baselines_pending': 'FIAD and Diffstats on the RAPPOR held-out runs (baseline_runs/) are not on this machine',
    'infeasible_epsilon': 'ε = 6 is above the bound Bloom-filter RAPPOR reaches with f = 0.5 and h = 2 (4.39); not run',
    'rappor_f5_pending': ('the Bloom-filter RAPPOR run of the main design with target block F5 '
                          '(results/rappor_f5_mse_threshold_study, with the model trained at ε = 1 only) is not on this '
                          'machine'),
    'rappor_xsec_pending': ('the RAPPOR models of the main design on its higher-ε held-out runs '
                            '(results/rappor_f5_cross_section_high_eps) are not on this machine'),
    'rappor_high_beta_pending': 'the RAPPOR higher-β sweep (results/rappor_f5_high_beta_sweep) is not on this machine',
    'mlp_pending': 'the MLP baseline (results/mlp_baseline) is not on this machine or has no scored run of this pair',
    'mlp_separate_simulation': ('the stored held-out run was gone when the MLP was scored and was simulated again (same users, targets '
                                'and seed, other perturbation noise). Drawn without a mark'),
    'metric_not_stored': 'the metric is not stored for this run',
}
CMD = {'mlp_pending': 'bash scripts/frequency_oracles/run_mlp_baseline.sh', 'high_beta_not_here': LAUNCH['high_beta'], 'high_beta_not_scored': LAUNCH['high_beta'],'olh_user_models_gone': LAUNCH['olh_user'], 'no_figure_olh_user': LAUNCH['olh_user'],
       'fiad_eps_sweep_only': LAUNCH['high_eps_fiad'], 'fiad_separate_simulation': LAUNCH['exact_fiad'],
       'model_separate_simulation': LAUNCH['exact_fiad'],
       'rappor_baselines_pending': 'bash scripts/frequency_oracles/run_rappor_study.sh baselines',
       'rappor_f5_pending': 'bash scripts/frequency_oracles/run_rappor_study.sh main',
       'rappor_xsec_pending': 'bash scripts/frequency_oracles/run_rappor_study.sh cross_section_high_eps',
       'rappor_high_beta_pending': 'bash scripts/frequency_oracles/run_rappor_study.sh high_beta'}


def _explain(cat, attack, protocol, method, status, cfg, primary_missing):
    """Reason code (key of REASON) of a result that is not plainly available."""
    if status == A:
        return ''
    if status == U:
        if (protocol, round(float(cfg[0]), 6)) in D.INFEASIBLE:
            return 'infeasible_epsilon'
        return 'unsupported'
    if method == D.MLP:
        return ('mlp_pending' if status == M else 'mlp_separate_simulation' if status == I else
                'repeats_main_sweeps' if not _plotted(cat, cfg) else 'no_figure_no_model')
    if protocol == 'RAPPOR' and method in D.BASELINES and status == M and not primary_missing:
        return 'rappor_baselines_pending'
    if protocol == 'RAPPOR' and status in (M, X):
        if cat.startswith('high_beta'):
            if status == M:
                return 'rappor_high_beta_pending'
        elif cat.endswith('_high_eps'):
            if status == M or primary_missing:
                return 'rappor_xsec_pending'
        elif cat != 'high_eps' and (status == M or primary_missing):
            return 'rappor_f5_pending'
    if cat.startswith('high_beta'):
        return 'high_beta_not_scored' if os.path.isdir(D.HIGH_BETA_RUN) else 'high_beta_not_here'
    if status == X and not _plotted(cat, cfg):
        return 'repeats_main_sweeps'
    if protocol == 'OLH_User' and cat in ('fixed_beta_high_eps', 'fixed_eps_high_eps'):
        return 'no_figure_olh_user' if status == X else 'olh_user_models_gone'
    if status == X and primary_missing:
        return 'no_figure_no_model'
    if cat == 'high_eps' and method == 'FIAD' and status == M:
        return 'fiad_eps_sweep_only'
    if status == I:
        return 'fiad_separate_simulation' if method == 'FIAD' else 'model_separate_simulation'
    return 'no_scored_run' if status == M else ''


def coverage(raw, views):
    """The coverage matrix (long: one row per metric)."""
    rows = []
    for cat, cd in D.CATEGORIES.items():
        v = views.get(cat)
        v = v if v is not None else raw.iloc[0:0]
        rs = raw[raw.setting == cd['setting']]
        gcols = ['attack', 'protocol', 'dataset_type', 'kind', 'variant', 'epsilon', 'attacker_ratio', 'splits']
        have = {k: g.iloc[0] for k, g in v.groupby(gcols)} if len(v) else {}
        anywhere = set(zip(*[rs[c] for c in gcols])) if len(rs) else set()
        prim = set(zip(v.attack[v.variant == cd['primary']], v.protocol[v.variant == cd['primary']])) if len(v) else set()
        for a in D.ATTACKS:
            for P in D.ALL_PROTOCOLS:
                if not D.in_scope(cat, P):
                    continue
                for ds in D.DATASETS:
                    for kind in D.KINDS:
                        for method in cd['models'] + [D.MLP] + D.BASELINES + D.REFERENCES:
                            role = 'model' if method in cd['models'] else 'baseline' if method in D.BASELINES + [D.MLP] else 'reference'
                            k_kind = kind if role == 'model' or method == D.MLP else 'both'       # the MLP is trained per kind
                            for cfg in GRID[cat]:
                                e, b, s = cfg
                                key = (a, P, ds, k_kind, method, round(e, 6), round(b, 6), s)
                                row = have.get(key)
                                plotted = _plotted(cat, cfg)
                                if (a, P) in D.UNSUPPORTED or (P, round(e, 6)) in D.INFEASIBLE:
                                    status = U
                                elif row is not None:
                                    status = X if not plotted else A if row['pop'] == 'identical' else I
                                elif key in anywhere:
                                    status = X
                                elif not plotted:
                                    continue                      # not expected and not there
                                else:
                                    status = M
                                code = _explain(cat, a, P, method, status, cfg, (a, P) not in prim)
                                for metric in D.METRICS:
                                    val = float(row[metric]) if row is not None else np.nan
                                    st, why = (M, 'metric_not_stored') if row is not None and not np.isfinite(val) else (status, code)
                                    rows.append((cat, kind, a, ds, P, method, role, e, b, 10, s, metric, st,
                                                 'yes' if row is not None and plotted and st in (A, I) else 'no',
                                                 '' if row is None else row['pop'], '' if row is None else row['src'],
                                                 float(f'{val:.6g}') if np.isfinite(val) else np.nan, why))
    return pd.DataFrame(rows, columns=['category', 'evaluation', 'attack', 'dataset', 'protocol', 'method', 'role',
                                       'epsilon', 'beta', 'target_set_size', 'splits', 'metric', 'status', 'plotted', 'population',
                                       'source', 'value', 'reason'])


def wide_csv(cov):
    """The file form of the matrix: one row per expected result, one column per metric (per-run value)."""
    idx = ['category', 'evaluation', 'attack', 'dataset', 'protocol', 'method', 'role', 'epsilon', 'beta', 'target_set_size', 'splits']
    one = cov[cov.metric == 'f1'].drop(columns=['metric', 'value']).reset_index(drop=True)
    for m in D.METRICS:
        c = cov[cov.metric == m]
        assert len(c) == len(one) and (c[idx].values == one[idx].values).all()
        one[m] = c.value.values
        lost = (c.reason.values == 'metric_not_stored') & (one.reason.values != 'metric_not_stored')
        assert not lost.any(), f'{m}: stored for a run without it'
    one.insert(0, 'figure_folder', [FOLDER[c].format(kind=k) for c, k in zip(one.category, one.evaluation)])
    one['reason_text'] = one.reason.map(REASON)
    one['launch_command'] = one.reason.map(lambda r: CMD.get(r, ''))
    return one


def _vals(x):
    return ' '.join(f'{t:g}' for t in sorted(set(x)))


def missing(cov, used):
    """Everything that is not plainly available, one row per category, attack, protocol, method, status and reason."""
    c = cov[(cov.status != A) & (cov.metric == 'f1')]
    out = []
    for key, g in c.groupby(['category', 'attack', 'protocol', 'method', 'status', 'reason'], sort=False):
        cfg = g.drop_duplicates(['dataset', 'epsilon', 'beta', 'splits'])
        out.append(dict(zip(['category', 'attack', 'protocol', 'method', 'status'], key[:5]), reason=REASON[key[5]],
                        launch_command=CMD.get(key[5], ''),
                        evaluation=' '.join(sorted(set(g.evaluation))), runs=len(cfg), datasets=' '.join(sorted(set(g.dataset))),
                        epsilons=_vals(g.epsilon), betas=_vals(g.beta), splits=_vals(g.splits), drawn=' '.join(sorted(set(g.plotted)))))
    # stored measurements known to be wrong: FIAD at r' = 8 before its mining chunks were shuffled (in row order the
    # last chunk held only fake users and FIAD flagged every user supporting 4 targets; the corrected runs flag ~0 %)
    f = used[(used.variant == 'FIAD') & (used.splits == 8) & (used.flagged_pct > 20)].drop_duplicates(D.KEY + ['seed'])
    for (a, P, src), g in f.groupby(['attack', 'protocol', 'src'], sort=False):
        out.append(dict(category='main / fixed_eps / fixed_beta', attack=a, protocol=P, method='FIAD', status=M,
                        reason=(f'the stored FIAD rows at r′ = 8 carry the chunk-order artifact ({g.flagged_pct.mean():.1f}% of all users '
                                'flagged; runs made after the fix flag about 0%). The corrected re-run is not on this machine. '
                                'Drawn as stored'),
                        launch_command=LAUNCH['olh_user'] if P == 'OLH_User' else LAUNCH['fiad_r8'], evaluation='cross in_dist',
                        runs=len(g), datasets=' '.join(sorted(set(g.dataset_type))), epsilons=_vals(g.epsilon),
                        betas=_vals(g.attacker_ratio), splits='8', drawn='yes'))
    cols = ['category', 'attack', 'protocol', 'method', 'status', 'evaluation', 'runs', 'datasets', 'epsilons', 'betas', 'splits',
            'drawn', 'reason', 'launch_command']
    return pd.DataFrame(out, columns=cols)


def population_check(raw):
    """Per attack-protocol pair and pair of sources that simulate the same held-out runs with other noise: how far
    no removal and Diffstats differ (per run)."""
    K = D.KEY + ['seed']
    out = []
    main = raw[raw.setting == 'main']
    srcs = sorted(set(main.src))
    for i, sa in enumerate(srcs):
        for sb in srcs[i + 1:]:
            for variant in ('No removal', 'Diffstats'):
                a = main[(main.src == sa) & (main.variant == variant)].drop_duplicates(K).set_index(K)
                b = main[(main.src == sb) & (main.variant == variant)].drop_duplicates(K).set_index(K)
                j = a[['f1', 'igr', 'nd']].join(b[['f1', 'igr', 'nd']], lsuffix='_a', rsuffix='_b', how='inner').reset_index()
                if not len(j):
                    continue
                j['same'] = (j.nd_a - j.nd_b).abs() < 1e-9
                for (at, P), g in j.groupby(['attack', 'protocol']):
                    d = g[~g.same]
                    out.append(dict(attack=at, protocol=P, source_a=sa, source_b=sb, method=variant, shared_runs=len(g),
                                    identical_runs=int(g.same.sum()), separate_runs=len(d),
                                    f1_mean_abs_diff=float((d.f1_a - d.f1_b).abs().mean()) if len(d) else 0.0,
                                    f1_max_abs_diff=float((d.f1_a - d.f1_b).abs().max()) if len(d) else 0.0,
                                    igr_mean_abs_diff=float((d.igr_a - d.igr_b).abs().mean()) if len(d) else 0.0,
                                    igr_max_abs_diff=float((d.igr_a - d.igr_b).abs().max()) if len(d) else 0.0))
    return pd.DataFrame(out)


def _pairs_text(pairs):
    by = {}
    for a, P in pairs:
        by.setdefault(P, []).append(S.ATTACK_LABEL[a])
    return ', '.join(f'{S.PROTOCOL_LABEL[P]} ({" and ".join(x)})' for P, x in by.items()) or 'no pair'


def audit(raw, views, out):
    T = os.path.join(out, 'tables')
    os.makedirs(T, exist_ok=True)
    cov = coverage(raw, views)
    wide_csv(cov).to_csv(os.path.join(T, 'experiment_coverage.csv'), index=False)
    mis = missing(cov, pd.concat([views[c] for c in ('main', 'fixed_eps', 'fixed_beta') if views.get(c) is not None and len(views[c])]))
    mis.to_csv(os.path.join(T, 'missing_experiments.csv'), index=False)
    pc = population_check(raw)
    pc.to_csv(os.path.join(T, 'baseline_population_check.csv'), index=False)
    # the README's population paragraph
    sep = pc[(pc.separate_runs > 0)]
    sep_pairs = [(a, P) for a in D.ATTACKS for P in D.ALL_PROTOCOLS if ((sep.attack == a) & (sep.protocol == P)).any()]
    ds = sep[sep.method == 'Diffstats']
    nd = sep[sep.method == 'No removal']
    fe = views.get('fixed_eps')
    fe_sep = [(a, P) for a, P in D.pairs(fe) if 'Pooled beta + MSE threshold' in D.separate(fe, a, P)] if fe is not None and len(fe) else []
    population = dict(pairs_text=_pairs_text(sep_pairs), fixed_eps_text=_pairs_text(fe_sep),
                      nd_max=float(nd.igr_max_abs_diff.max()) if len(nd) else 0.0,
                      f1_mean=float(ds.f1_mean_abs_diff.mean()) if len(ds) else 0.0,
                      f1_max=float(ds.f1_max_abs_diff.max()) if len(ds) else 0.0,
                      igr_mean=float(ds.igr_mean_abs_diff.mean()) if len(ds) else 0.0)
    inc = cov[(cov.metric == 'f1') & (cov.status == I)]
    population['incompatible_text'] = (
        'Results still on another simulation than the model they are drawn with: '
        + '; '.join(f'{TITLE[c]}, {", ".join(sorted(g.method.unique()))} of {_pairs_text(sorted(set(zip(g.attack, g.protocol))))} '
                    f'({len(g):,} runs)' for c, g in inc.groupby('category', sort=False))
        + ' (see `tables/missing_experiments.csv`).' if len(inc) else
        'No result is drawn with a model of another simulation of its held-out runs.')
    # summary tables (one count per run and method: the F1 rows)
    one = cov[cov.metric == 'f1']
    cats = [c for c in D.CATEGORIES if (one.category == c).any()]
    head = ['Category'] + STATUSES
    rows = [[TITLE[c]] + [f'{int(((one.category == c) & (one.status == s)).sum()):,}' for s in STATUSES] for c in cats]
    summary = ('Results expected per category (one count per held-out run, evaluation setting and method):\n\n'
               + _md(head, rows) + '\nPairs with figures, per category (✓ both attacks, the attack name if only one, – none):\n\n')
    prows = []
    for c in cats:
        v = views.get(c)
        have = set(D.pairs(v, [D.CATEGORIES[c]['primary']])) if v is not None and len(v) else set()
        cells = []
        for P in D.ALL_PROTOCOLS:
            got = [a for a in D.ATTACKS if (a, P) in have]
            want = [a for a in D.ATTACKS if (a, P) not in D.UNSUPPORTED]
            cells.append('not run' if not D.in_scope(c, P) else '✓' if got == want else '–' if not got
                         else ' + '.join(S.ATTACK_LABEL[a] for a in got) + ' only')
        prows.append([TITLE[c]] + cells)
    summary += _md(['Category'] + [S.PROTOCOL_LABEL[P] for P in D.ALL_PROTOCOLS], prows)
    summary += ('\nHST-Server has MGA-A only (the generator has no APA for it), so "✓" there means MGA-A. Bloom-filter RAPPOR '
                '(target block F5) has no ε = 6.\n')
    # the README's list of gaps
    lines = []
    for (status, reason, cmd), g in mis.groupby(['status', 'reason', 'launch_command'], sort=False):
        where = sorted(set(g.category), key=lambda c: list(TITLE).index(c) if c in TITLE else 99)
        pairs = _pairs_text([(a, P) for a in D.ATTACKS for P in D.ALL_PROTOCOLS if ((g.attack == a) & (g.protocol == P)).any()])
        methods = ', '.join(sorted(set(S.METHODS[m]['label'] if m in S.METHODS else m for m in g.method)))
        lines.append(f'- **{status}** — {", ".join(TITLE.get(c, c) for c in where)}; {pairs}; {methods} '
                     f'({int(g.runs.sum()):,} run × method cells). {reason}.' + (f' Launch: `{cmd}`.' if cmd else ''))
    return dict(cov=cov, missing=mis, population=population, population_check=pc, summary_md=summary,
                missing_md='\n'.join(lines) if lines else 'Nothing is missing.')


def _md(head, rows):
    return '| ' + ' | '.join(head) + ' |\n|' + '|'.join(['---'] + ['---:'] * (len(head) - 1)) + '|\n' + \
        '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'


# ------------------------------------------------------------------ checks of a build
def _png_dpi(path):
    """DPI of a PNG from its pHYs chunk (None if absent)."""
    with open(path, 'rb') as fh:
        data = fh.read(4096)
    i = data.find(b'pHYs')
    if i < 0:
        return None
    return round(int.from_bytes(data[i + 4:i + 8], 'big') * 0.0254)


def before_after(out, manifest):
    """Baseline coverage of the archived layout against this build: per folder group, figures and how many of them
    carry FIAD and Diffstats curves. The archived figures are classified by the rules of the script that drew them
    (baseline/ folders and the cross-section high_eps figures drew both baselines; the cross-section sweep figures
    drew none)."""
    arch = os.path.join(os.path.dirname(out), 'archive', 'mse_threshold_scaling_study_before_seaborn_reorganization')
    groups = [('Main design', lambda p: p.startswith(('in_dist/', 'cross/'))),
              ('Cross-section, ε ≤ 1 sweeps', lambda p: p.startswith('cross_sec_eps_beta/') and '/high_eps/' not in p),
              ('Cross-section at ε = 1, 2, 4, 6', lambda p: p.startswith('cross_sec_eps_beta/') and '/high_eps/' in p),
              ('Higher ε', lambda p: p.startswith('high_eps/')), ('Higher β', lambda p: p.startswith('high_beta/'))]
    old = [os.path.relpath(p, arch) for p in glob.glob(os.path.join(arch, '**', '*.png'), recursive=True)] if os.path.isdir(arch) else []
    old_has = lambda p: '/baseline/' in p or (p.startswith('cross_sec_eps_beta/') and '/high_eps/' in p)
    rows = []
    for name, f in groups:
        o = [p for p in old if f(p)]
        new = manifest[[f(p) for p in manifest.figure]] if manifest is not None and len(manifest) else None
        if new is not None:
            figs = set(new.figure)
            withb = set(new.figure[new.method == 'FIAD']) & set(new.figure[new.method == 'Diffstats'])
            basef = {p for p in figs if '/baseline/' in p}
            rows.append([name, str(len(o)), str(sum(old_has(p) for p in o)), str(len(figs)), str(len(basef)), str(len(withb & basef))])
        else:
            rows.append([name, str(len(o)), str(sum(old_has(p) for p in o)), '–', '–', '–'])
    return _md(['Figures', 'Before: figures', 'Before: with FIAD + Diffstats', 'After: figures', 'After: baseline figures',
                'After: baseline figures with FIAD + Diffstats'], rows)


def verify(raw, views, aud, manifest, out):
    """Checks of the build; writes tables/verification.md and returns True when every check passes."""
    checks = []

    def check(name, ok, detail=''):
        checks.append((name, bool(ok), detail))
    cov, mis = aud['cov'], aud['missing']
    pngs = sorted(os.path.relpath(p, out) for p in glob.glob(os.path.join(out, '**', '*.png'), recursive=True)
                  if os.sep + 'by_dataset' + os.sep not in p and os.sep + 'by_beta' + os.sep not in p and '__' not in os.path.basename(p))
    if manifest is None or not len(manifest):
        check('figure manifest present', False, 'tables/figure_manifest.csv is missing: run the full command once')
        manifest = pd.DataFrame(columns=['figure', 'method', 'label', 'color', 'marker', 'linestyle', 'points'])
    by = manifest.groupby('figure').method.agg(set).to_dict()
    models = set(S.MODEL_METHODS)
    base = {f: m for f, m in by.items() if '/baseline/' in f}
    vers = {f: m for f, m in by.items() if '/versions/' in f and '/by_beta/' not in f}
    # 1 baseline figures: one model of ours with the MSE threshold, both baselines, both references
    bad = [f for f, m in base.items() if len(m & models) != 1 or not all('MSE' in x for x in m & models)]
    check('every baseline/ figure holds exactly one model of ours, with the MSE threshold', not bad, '; '.join(bad[:5]))
    no_d = [f for f, m in base.items() if 'Diffstats' not in m]
    no_f = [f for f, m in base.items() if 'FIAD' not in m]
    check(f'Diffstats curve in every baseline/ figure ({len(base) - len(no_d)}/{len(base)})', not no_d, '; '.join(no_d[:5]))
    check(f'FIAD curve in every baseline/ figure ({len(base) - len(no_f)}/{len(base)})', not no_f, '; '.join(no_f[:5]))
    no_m = [f for f, m in base.items() if D.MLP not in m]
    check(f'MLP curve in every baseline/ figure ({len(base) - len(no_m)}/{len(base)})', not no_m, '; '.join(no_m[:5]))
    no_r = [f for f, m in base.items() if not {'No removal', 'Perfect removal'} <= m]
    check('no removal and perfect removal in every baseline/ figure', not no_r, '; '.join(no_r[:5]))
    # 2 versions figures: our models only
    bad = [f for f, m in vers.items() if m & set(S.BASELINES) or len(m & models) < 2]
    check('every versions/ figure holds two or more of our model versions and no baseline', not bad, '; '.join(bad[:5]))
    # 3 same methods in the in-distribution and the cross-dataset figure of a pair
    twin = lambda f: (f.replace('/in_dist/', '/cross/') if '/in_dist/' in f
                      else 'cross/' + f[len('in_dist/'):] if f.startswith('in_dist/') else None)
    diff = [f for f, m in by.items() if twin(f) and by.get(twin(f)) != m]
    check('identical method coverage in corresponding in-distribution and cross-dataset figures', not diff, '; '.join(diff[:5]))
    # 4 pairs: every supported attack-protocol pair has its four figures in every category that has data
    gaps, olh = [], []
    for cat, cd in D.CATEGORIES.items():
        v = views.get(cat)
        if v is None or not len(v) or cat.startswith('high_beta'):
            continue
        have = set(D.pairs(v, [cd['primary']]))
        for a in D.ATTACKS:
            for P in D.ALL_PROTOCOLS:
                if (a, P) in D.UNSUPPORTED or not D.in_scope(cat, P):
                    continue
                files = [FOLDER[cat].format(kind=k) + f'{c}/{a}_{P}.png' for k in D.KINDS for c in ('baseline', 'versions')]
                present = all(f in by for f in files)
                if (a, P) in have and not present:
                    gaps.append(f'{cat} {a} {P}: scored but not drawn')
                if (a, P) not in have:
                    known = ((mis.category == cat) & (mis.attack == a) & (mis.protocol == P) & (mis.status != A)).any()
                    (olh if P == 'OLH_User' else gaps).append(f'{cat} {a} {P}: ' + ('missing experiment (in missing_experiments.csv)'
                                                                                      if known else 'NOT EXPLAINED'))
    check('every scored attack-protocol pair is drawn in every category', not [g for g in gaps if 'scored but not drawn' in g or 'NOT' in g],
          '; '.join(gaps[:8]))
    n_olh = sum(1 for f in by if 'OLH_User' in f)
    check(f'OLH-User is drawn wherever it has scored runs ({n_olh} figures); remaining gaps are missing experiments',
          not [g for g in olh if 'NOT' in g], '; '.join(olh) or 'no gap')
    # 5 colours
    col = manifest.groupby('method').color.agg(lambda x: sorted(set(x))).to_dict()
    multi = {m: c for m, c in col.items() if len(c) != 1}
    wrong = {m: c for m, c in col.items() if m in S.METHODS and len(c) == 1 and c[0].lower() != S.METHODS[m]['color'].lower()}
    shared = pd.Series({m: c[0] for m, c in col.items() if len(c) == 1})
    dup = shared[shared.duplicated(keep=False)].to_dict()
    check(f'one colour per method in all {manifest.figure.nunique()} figures, and no colour shared by two methods',
          not multi and not wrong and not dup, f'{multi or ""} {wrong or ""} {dup or ""}'.strip())
    ours = [c.lower() for c in col.get(S.OURS, [''])]
    check('our detector (pooled β, MSE threshold) is the same blue in baseline and version figures', ours == [S.BLUE.lower()], str(ours))
    # 6 files and resolution
    miss = [f for f in by if not os.path.exists(os.path.join(out, f))]
    check(f'every figure of the manifest exists on disk ({len(by)}), and no other PNG is in the tree', not miss and set(pngs) == set(by),
          '; '.join(miss[:5] + sorted(set(pngs) - set(by))[:5]))
    dpis = {_png_dpi(os.path.join(out, f)) for f in pngs}
    check('every PNG is saved at 300 DPI', dpis <= {300}, str(dpis))
    # 7 README links
    readme = os.path.join(out, 'README.md')
    broken = []
    if os.path.exists(readme):
        text = open(readme, encoding='utf-8').read()
        links = re.findall(r'\]\(([^)#][^)]*)\)', text)
        broken = sorted({l for l in links if not l.startswith('http') and not os.path.exists(os.path.normpath(os.path.join(out, l)))})
        linked = {os.path.normpath(l) for l in links}
        unlinked = [f for f in pngs if os.path.normpath(f) not in linked]
        check(f'every README link resolves ({len(links)} links)', not broken, '; '.join(broken[:8]))
        check('every figure is linked from the README', not unlinked, '; '.join(unlinked[:8]))
    else:
        check('README present', False)
    # 8 nothing scored is left undrawn without a stated reason
    x = cov[(cov.status != A) & (cov.reason == '')]
    check('every result that is not plainly available carries a reason', not len(x), f'{len(x)} rows')
    lines = ['# Build checks', '', '| Check | Result | Detail |', '|---|---|---|']
    lines += [f'| {n} | {"PASS" if ok else "FAIL"} | {d} |' for n, ok, d in checks]
    one = cov[cov.metric == 'f1']
    lines += ['', '## Baseline coverage before and after', '', before_after(out, manifest), '',
              '## Status of every expected result (one count per run, evaluation setting and method)', '',
              _md(['Status', 'Count'], [[s, f'{int((one.status == s).sum()):,}'] for s in STATUSES])]
    with open(os.path.join(out, 'tables', 'verification.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    for n, ok, d in checks:
        print(f'  [{"PASS" if ok else "FAIL"}] {n}' + (f'  -- {d}' if d and not ok else ''))
    return all(ok for _, ok, _ in checks)
