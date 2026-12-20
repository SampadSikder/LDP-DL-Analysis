"""Cross-section models at higher epsilon: the models of finished MSE threshold studies, at the thresholds those
froze, scored on the held-out runs of the higher-epsilon study (epsilon 1, 2, 4, 6 at beta 0.05, r' 4, and its beta
and r' sweeps at epsilon 1). Nothing is simulated, trained or selected.

Models (--variants; every rule each has is scored, the figures pick):
  fixed_eps__four_features_unscaled    trained at epsilon 1 only            -> epsilon 2, 4, 6 are unseen
  fixed_beta__four_features_unscaled   trained at beta 0.05, epsilon <= 1   -> epsilon 2, 4, 6 are unseen
  pooled_beta__four_features_unscaled  trained on every setting at epsilon <= 1 (reference)

--sources: MSE threshold study run directories holding the models and thresholds (the main run, the OLH-User run,
the re-simulation run, the fixed-epsilon run). A model is scored on a (root, protocol, dataset) cell of every source
that has it; the figures take the later source for a pair the re-simulation redid. --heldout: the run directory of
the higher-epsilon MSE threshold study; its held-out runs carry Diffstats' and FIAD's flags. The held-out runs at
epsilon 1 have the same seeds as the main design's held-out runs; no held-out run here may be a training,
validation or calibration run of a source (checked).

Output: <run dir>/scores/<source name>/<root>/cells/<cell>.csv and scored_runs.csv (table stage), one row per
held-out run, model and rule, with the baselines' rows. Driver: scripts/frequency_oracles/run_cross_section_high_eps.sh.
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from attacker_detector.frequency_oracles.studies.mse_threshold import study as ms
from attacker_detector import reference_beta as refbeta
from attacker_detector.frequency_oracles.studies.threshold_scaling import study as st

MARKER = 'study_config.json'
STUDY = 'cross_section_high_eps'
VARIANTS = ('fixed_eps__four_features_unscaled', 'fixed_beta__four_features_unscaled',
            'pooled_beta__four_features_unscaled')
say = st.say


def load_cfg(run_dir):
    path = os.path.join(run_dir, MARKER)
    if not os.path.exists(path) or st._read(path).get('study') != STUDY:
        raise SystemExit(f'{run_dir} is not a run directory of this study; run init first')
    cfg = st._read(path)
    cfg['run_dir'] = run_dir
    return cfg


def heldout_root(hcfg, attack):
    """The held-out study's root of an attack."""
    roots = [r for r, rc in hcfg['roots'].items() if rc['attack'] == attack]
    if len(roots) != 1:
        raise SystemExit(f'the held-out study has {len(roots)} roots for attack {attack}')
    return roots[0]


def cells(cfg):
    """(source name, source root, attack, protocol, dataset) of every cell a source can be scored on."""
    out = []
    for name, sdir in cfg['sources'].items():
        m = ms.load_cfg(sdir)
        for root, rc in m['roots'].items():
            for P in rc['protocols']:
                for D in st.DATASETS:
                    out.append((name, root, rc['attack'], P, D))
    return out


def cmd_init(args):
    run_dir = args.run_dir
    if os.path.exists(run_dir):
        raise SystemExit(f'{run_dir} already exists; continue it with its own stages, not init')
    results = os.path.abspath(args.results)
    if os.path.commonpath([os.path.abspath(run_dir), results]) != results:
        raise SystemExit(f'the run directory must be below {results}')
    hcfg = ms.load_cfg(os.path.abspath(args.heldout))
    sources, problems = {}, []
    for s in args.sources:
        s = os.path.abspath(s.rstrip('/'))
        if not os.path.exists(os.path.join(s, MARKER)):
            problems.append(f'{s}: not a finished MSE threshold study run directory')
            continue
        m = ms.load_cfg(s)
        if not os.path.exists(os.path.join(m['source_run_dir'], st.MARKER)):
            say(f"{s}: its models' run directory {m['source_run_dir']} is gone; source skipped")
            continue
        for root, rc in m['roots'].items():
            try:
                heldout_root(hcfg, rc['attack'])
            except SystemExit as e:
                problems.append(str(e))
            for P in rc['protocols']:
                if P not in hcfg['roots'][heldout_root(hcfg, rc['attack'])]['protocols']:
                    problems.append(f'{s} {root} {P}: the held-out study has no runs of this protocol')
        sources[os.path.basename(s)] = s
    if problems:
        raise SystemExit('init: nothing was created.\n  ' + '\n  '.join(problems))
    if not sources:
        raise SystemExit('init: no usable source')
    cfg = {'study': STUDY, 'created': time.strftime('%F %T'), 'git': st._git(), 'command': ' '.join(sys.argv),
           'results': results, 'heldout_run_dir': os.path.abspath(args.heldout), 'sources': sources,
           'variants': list(args.variants or VARIANTS)}
    for k in ('scores', 'logs'):
        os.makedirs(os.path.join(run_dir, k))
    refbeta._write_json(os.path.join(run_dir, MARKER), cfg)
    say(f"init: {run_dir} created; {len(cells(cfg))} cells of {len(sources)} sources on the held-out runs of "
        f"{cfg['heldout_run_dir']}")
    return 0


def _check_no_overlap(held, used):
    """No held-out run of the higher-epsilon study (`held`, plan rows) may be a run the source models were trained,
    validated or calibrated on (`used`, plan rows; same seeds at epsilon 1)."""
    seen = {(r['protocol'], r['dataset_type'], int(r['seed'])) for r in used}
    clash = [r for r in held if (r['protocol'], r['dataset_type'], int(r['seed'])) in seen]
    if clash:
        from attacker_detector.frequency_oracles.analysis import igr
        raise RuntimeError(f'{len(clash)} held-out runs were used by the source study (first: {igr.run_tag(clash[0])})')


def cmd_score(args):
    cfg = load_cfg(args.run_dir)
    hcfg = ms.load_cfg(cfg['heldout_run_dir'])
    scorer, failed = st.Scorer(st._device(args)), 0
    mine = cells(cfg)[args.shard::args.num_shards]
    say(f'score shard {args.shard}/{args.num_shards}: {len(mine)} cells')
    checked = set()
    for name, root, attack, P, D in mine:
        out = os.path.join(cfg['run_dir'], 'scores', name, root, 'cells', st.cell(D, P) + '.csv')
        if os.path.exists(out):
            continue
        try:
            mcfg = ms.load_cfg(cfg['sources'][name])
            if not os.path.exists(os.path.join(mcfg['source_run_dir'], st.MARKER)):
                raise RuntimeError(f"the models' run directory {mcfg['source_run_dir']} is gone")
            src = ms.source_cfg(mcfg)
            hroot = heldout_root(hcfg, attack)
            if (name, root, P) not in checked:
                _check_no_overlap([r for r in st.plan(hcfg) if r['root'] == hroot and r['role'] == 'heldout_test'
                                   and r['protocol'] == P],
                                  [r for r in st.plan(src) if r['root'] == root and r['role'] != 'heldout_test'])
                checked.add((name, root, P))
            dets = {kind: [d for d in ms.detectors(mcfg, src, root, P, kind, D) if d.get('variant') in cfg['variants']]
                    for kind in ('in_dist', 'cross')}
            if not any(dets.values()):
                say(f'{name} {root} {st.cell(D, P)}: none of {cfg["variants"]} in this source, skipped')
                continue
            rows = []
            for u in st.load_runs(hcfg, hroot, 'heldout_test', P, [D]):
                key = {**{k: u.run.get(k) for k in st.KEYS}, 'root': root, 'source': name}

                def row(flagged):
                    return {**u.metrics(flagged), 'mse_target': ms.mse_target(u, flagged)}

                none = np.zeros(u.n, dtype=bool)
                for mname, mask in [('no_defense', none), ('oracle', u.labels == 1)] + sorted(u.flags.items()):
                    rows.append({**key, 'kind': 'both', 'model': mname, 'threshold_rule': '', 'threshold': '',
                                 'model_sha': '', **row(mask)})
                for kind, lst in dets.items():
                    for det in lst:
                        logit = scorer.logits(det, u)
                        ms._check_sha(mcfg, det, root, kind, D, P, scorer)
                        for rule, thr in det['thresholds'].items():
                            rows.append({**key, 'kind': kind, 'model': det['model'], 'threshold_rule': rule,
                                         'threshold': thr, 'model_sha': scorer.sha(det)[:16],
                                         **row(refbeta.decide(logit, thr))})
            os.makedirs(os.path.dirname(out), exist_ok=True)
            pd.DataFrame(rows).to_csv(f'{out}.{os.getpid()}.tmp', index=False)
            os.replace(f'{out}.{os.getpid()}.tmp', out)
            say(f'{name} {root} {st.cell(D, P)}: {len(rows)} rows')
        except (Exception, SystemExit) as e:     # SystemExit: a run directory a loader refuses; the shard goes on
            import traceback
            failed += 1
            say(f'{name} {root} {st.cell(D, P)}  FAILED: {e}\n{traceback.format_exc()}')
    say(f'score shard {args.shard} finished; {failed} failed')
    return 1 if failed else 0


def cmd_table(args):
    """scores/<source>/<root>/scored_runs.csv from the finished cells; reports what is missing."""
    cfg = load_cfg(args.run_dir)
    by = {}
    for name, root, attack, P, D in cells(cfg):
        by.setdefault((name, root), []).append(os.path.join(cfg['run_dir'], 'scores', name, root, 'cells',
                                                            st.cell(D, P) + '.csv'))
    missing = 0
    for (name, root), paths in by.items():
        have = [p for p in paths if os.path.exists(p)]
        if have:
            df = pd.concat([pd.read_csv(p, keep_default_na=False, na_values=['nan']) for p in have], ignore_index=True)
            df.to_csv(os.path.join(cfg['run_dir'], 'scores', name, root, 'scored_runs.csv'), index=False)
        missing += len(paths) - len(have)
        say(f'{name} {root}: {len(have)} of {len(paths)} cells scored')
    return 1 if missing else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('cmd', choices=['init', 'score', 'table'])
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--results', default=os.path.join(st.ROOT, 'results'), help='init: the run directory must be below it')
    ap.add_argument('--heldout', help='init: run directory of the higher-epsilon MSE threshold study')
    ap.add_argument('--sources', nargs='+', help='init: MSE threshold study run directories with the models')
    ap.add_argument('--variants', nargs='+', choices=VARIANTS, help=f'init: models to score (default: all)')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    args = ap.parse_args(argv)
    if args.cmd == 'init' and not (args.heldout and args.sources):
        ap.error('init needs --heldout and --sources')
    return {'init': cmd_init, 'score': cmd_score, 'table': cmd_table}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
