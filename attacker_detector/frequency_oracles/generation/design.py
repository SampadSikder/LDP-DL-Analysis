"""Run plan of a generated dataset: tasks of the full grid or one-at-a-time design, seeds, design.json."""

import json
import math
import os
import zlib

from ..config import DATASET_CONFIGS, DATASET_CONFIGS_FULL
from ..protocols.names import _resolve_protocol
from .features import feature_names_for


# OLH-Server uses histogram-constrained S-APA for APA and unconstrained coverage for MGA-A.
DEFAULT_ATTACK = 'apa'
ATTACK_H_AO = {'mga-a': 0, 'apa': 2}


def _make_task(args, *, epsilon, dataset_type, domain, n, protocol, ratio,
               target_size, splits, exp_i, seed, holdout):
    base_protocol, olh_setting = _resolve_protocol(protocol)
    return {
        'epsilon': epsilon,
        'domain': domain,
        'n': n,
        'protocol': base_protocol,
        'protocol_label': protocol,
        'ratio': ratio,
        'target_set_size': target_size,
        'splits': splits,
        'dataset_type': dataset_type,
        'h_ao': ATTACK_H_AO[args.attack],
        'seed': seed,
        'inner_processors': args.inner_processors,  # not nested so use multi core
        'olh_setting': olh_setting,
        'exp_i': exp_i,
        'holdout': holdout,
        'feature_set': args.feature_set,
        'block_candidates': args.block_candidates,
        'desc': (
            f"ε={epsilon}, {dataset_type}, {protocol}, "
            f"ratio={ratio}, target={target_size}, "
            f"splits={splits}, exp={exp_i + 1}"
            + (", holdout" if holdout else "")
        ),
    }


def oat_configs(args) -> list:
    """(epsilon, ratio, target_size, splits) points of a one-at-a-time design.
    """
    d = (args.default_epsilon, args.default_ratio,
         args.default_target_size, args.default_splits)
    points, seen = [], set()

    def add(point):
        key = (round(float(point[0]), 9), round(float(point[1]), 9),
               int(point[2]), int(point[3]))
        if key in seen:
            return
        if key[3] > key[2]:
            print(f"  [WARN] skipping OAT point {key}: splits > target_set_size")
            return
        seen.add(key)
        points.append(key)

    for eps in args.epsilons:
        add((eps, d[1], d[2], d[3]))
    for ratio in args.ratios:
        add((d[0], ratio, d[2], d[3]))
    for target in args.target_sizes:
        add((d[0], d[1], target, d[3]))
    for splits in args.splits:
        add((d[0], d[1], d[2], splits))

    center = (round(float(d[0]), 9), round(float(d[1]), 9), int(d[2]), int(d[3]))
    if center not in seen:
        print(f"  [WARN] the default point {center} is not in any sweep list, so the "
              f"sweeps share no common point. Add each default to its own list.")
    return points


def oat_replicates(args, ratio: float, n: int) -> int:
    """Training replicates for one OAT config.
    attackers: ceil(A / (ratio * n)).
    """
    if args.balance_attackers:
        return max(1, math.ceil(args.balance_attackers / (ratio * n)))
    return args.experiments


def _oat_seed(base: int, dataset_type, protocol, epsilon, ratio, target, splits, rep) -> int:
    key = f"{dataset_type}|{protocol}|{epsilon!r}|{ratio!r}|{target}|{splits}|{rep}"
    return (base + zlib.crc32(key.encode())) % (2 ** 32 - 1)


def build_tasks(args) -> list:
    """Build list of task dicts for all experiment configurations."""
    configs = DATASET_CONFIGS_FULL if args.full_scale else DATASET_CONFIGS
    tasks = []

    if args.design == 'oat':
        points = oat_configs(args)
        for dataset_type in args.datasets:
            dataset_config = configs[dataset_type]
            domain = args.domain if args.domain else dataset_config['domain']
            n = args.n if args.n else dataset_config['n']

            for protocol in args.protocols:
                for epsilon, ratio, target_size, splits in points:
                    n_train = oat_replicates(args, ratio, n)
                    for exp_i in range(n_train + args.holdout_replicates):
                        # replicate index = offset + exp_i: a supplementary dataset
                        # (--replicate-offset) never repeats a seed of the base one
                        rep = args.replicate_offset + exp_i
                        tasks.append(_make_task(
                            args,
                            epsilon=epsilon, dataset_type=dataset_type,
                            domain=domain, n=n, protocol=protocol, ratio=ratio,
                            target_size=target_size, splits=splits, exp_i=rep,
                            seed=_oat_seed(args.seed, dataset_type, protocol,
                                           epsilon, ratio, target_size, splits, rep),
                            holdout=int(exp_i >= n_train),
                        ))
        return tasks

    for epsilon in args.epsilons:
        for dataset_type in args.datasets:
            dataset_config = configs[dataset_type]
            domain = args.domain if args.domain else dataset_config['domain']
            n = args.n if args.n else dataset_config['n']

            for protocol in args.protocols:
                for ratio in args.ratios:
                    for target_size in args.target_sizes:
                        for splits in args.splits:
                            if splits > target_size:
                                continue
                            for exp_i in range(args.experiments):
                                config_idx = len(tasks) + 1
                                tasks.append(_make_task(
                                    args,
                                    epsilon=epsilon, dataset_type=dataset_type,
                                    domain=domain, n=n, protocol=protocol,
                                    ratio=ratio, target_size=target_size,
                                    splits=splits, exp_i=exp_i,
                                    seed=args.seed + config_idx * 1000 + exp_i,
                                    holdout=0,
                                ))

    return tasks


def write_design(args, tasks: list, output_dir: str) -> None:
    runs = {}
    for t in tasks:
        key = (t['dataset_type'], t['protocol_label'], t['epsilon'], t['ratio'],
               t['target_set_size'], t['splits'])
        entry = runs.setdefault(key, {'train': 0, 'holdout': 0})
        entry['holdout' if t['holdout'] else 'train'] += 1

    design = {
        'design': args.design,
        'attack': args.attack,
        'feature_set': args.feature_set,
        'feature_names': feature_names_for(args.feature_set),
        'block_candidates': (args.block_candidates
                             if args.feature_set == 'v2' else None),
        'protocols': list(args.protocols),
        'datasets': list(args.datasets),
        'n': args.n,
        'sweeps': {
            'epsilon': [float(v) for v in args.epsilons],
            'attacker_ratio': [float(v) for v in args.ratios],
            'target_set_size': [int(v) for v in args.target_sizes],
            'splits': [int(v) for v in args.splits],
        },
        'runs': [
            {'dataset_type': k[0], 'protocol': k[1], 'epsilon': k[2],
             'attacker_ratio': k[3], 'target_set_size': k[4], 'splits': k[5], **v}
            for k, v in runs.items()
        ],
    }
    if args.design == 'oat':
        design['defaults'] = {
            'epsilon': float(args.default_epsilon),
            'attacker_ratio': float(args.default_ratio),
            'target_set_size': int(args.default_target_size),
            'splits': int(args.default_splits),
        }
        design['balance_attackers'] = args.balance_attackers
        design['holdout_replicates'] = args.holdout_replicates
        design['replicate_offset'] = args.replicate_offset
    design['role'] = args.role
    design['seed'] = args.seed

    with open(os.path.join(output_dir, 'design.json'), 'w') as f:
        json.dump(design, f, indent=2)
