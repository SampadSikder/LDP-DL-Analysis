"""One Bloom-filter RAPPOR run of the training pipeline: the counterpart of simulate.py for the protocol label
RAPPOR, driven by the same run description the other frequency oracles use (dataset, epsilon, attacker share,
target-set size, r', n, seed).

simulate(run): the users' items and the target set are drawn like every other protocol's (dataset generator,
    then the targets, from the run's seed), with the dataset restricted to the first d items of the RAPPOR
    dictionary. The genuine users get a cohort, a PRR and an IRR; the last n - int(n (1 - beta)) users are fake
    and submit the Bloom-filter RAPPOR adaptation of MGA-A or APA. The native parameters p, q, f, h come from
    protocols.rappor.setting(epsilon), resolved once; an infeasible epsilon raises.
features(simulation, variant): the four features in the pipeline's order (block_projection, block_overlap,
    one_deviation, excess_share) under one of the target-block estimators F4 to F7.
target_contributions(simulation): every report's contribution to the frequency estimate of each target item
    and the genuine users' true frequencies there: what the removal metrics (IGR, target-item MSE) need.

Cohort, PRR, IRR and attack draws have their own generator, derived from the run's seed and the stage's name
(rappor_run.stream), so a change in one stage never moves the draws of another.
"""

from dataclasses import dataclass

import numpy as np

from ..config import RAPPOR_DEFAULT_VARIANT, RAPPOR_VARIANTS
from ..protocols import rappor
from ..protocols.rappor import BloomEncoding, RapporConfig, RapporSetting
from . import rappor_features as RF
from .rappor_run import stream

ATTACKS = ('mga-a', 'apa')
FEATURES = list(RF.FEATURES)
_CHUNK = 65536          # reports randomized at a time


@dataclass
class RapporSimulation:
    setting: RapporSetting       # requested and achieved epsilon with the native parameters
    enc: BloomEncoding
    reports: np.ndarray          # (n, B) uint8, the reports the server receives
    cohorts: np.ndarray          # (n,) cohort of every user
    labels: np.ndarray           # (n,) 1 = fake user (the last rows)
    items: np.ndarray            # (n,) true item of every user; unused for the fake users
    targets: np.ndarray          # (r,) target items, sorted
    f_true: np.ndarray           # (d,) item frequencies among the genuine users
    seed: int
    infeasible_reports: int      # fake reports whose budget could not hold every selected target

    @property
    def config(self) -> RapporConfig:
        return self.setting.config

    @property
    def n(self) -> int:
        return len(self.labels)


def resolved_setting(run: dict) -> RapporSetting:
    """The setting of a run's epsilon. A run that carries a record of its parameters (run['rappor']) must agree
    with the resolved ones: reports are never generated under another privacy budget than the one recorded."""
    resolved = rappor.setting(float(run['epsilon']))
    config = resolved.require()
    record = run.get('rappor')
    if record:
        for key in ('d', 'B', 'h', 'C', 'f', 'p', 'q'):
            if not np.isclose(float(record[key]), float(getattr(config, key)), rtol=0, atol=1e-12):
                raise ValueError(f"run records RAPPOR {key} = {record[key]}, epsilon {run['epsilon']} resolves to "
                                 f"{getattr(config, key)}")
    if int(run.get('domain', config.d)) != config.d:
        raise ValueError(f"RAPPOR runs use the dictionary of {config.d} items, the run asks for {run['domain']}")
    return resolved


def genuine_reports(enc: BloomEncoding, items, cohorts, seed: int) -> np.ndarray:
    """(n, B) reports of genuine users: Bloom encoding in the user's cohort, PRR with f, IRR with p and q."""
    config = enc.config
    items, cohorts = np.asarray(items, dtype=np.int64), np.asarray(cohorts, dtype=np.int64)
    prr, irr = stream(seed, 'prr'), stream(seed, 'irr')
    out = np.empty((len(items), config.B), dtype=np.uint8)
    for a in range(0, len(items), _CHUNK):
        rows = slice(a, a + _CHUNK)
        permanent = rappor.permanent_response(rappor.bloom_encode(enc, items[rows], cohorts[rows]), config.f, prr)
        u = irr.random(permanent.shape, dtype=np.float32)
        out[rows] = u < np.where(permanent == 1, np.float32(config.q), np.float32(config.p))
    return out


def simulate(run: dict, infeasible_policy: str = 'reduce_targets', apa_reference: str = 'pooled') -> RapporSimulation:
    """One run from its description: dataset_type, epsilon, attacker_ratio, target_set_size, splits (r'), n,
    seed and attack ('mga-a' or 'apa')."""
    from .simulate import get_distribution_generator
    attack = run['attack']
    if attack not in ATTACKS:
        raise ValueError(f"RAPPOR attack must be one of {ATTACKS}, got {attack!r}")
    resolved = resolved_setting(run)
    config = resolved.config
    enc = rappor.encoding(config)
    seed, n, beta = int(run['seed']), int(run['n']), float(run['attacker_ratio'])

    np.random.seed(seed)                      # the draws every protocol starts with: items, then targets
    items, _ = get_distribution_generator(run['dataset_type'])(n, config.d, seed=seed)
    items = np.asarray(items, dtype=np.int64)
    targets = np.sort(np.random.choice(config.d, size=min(int(run['target_set_size']), config.d), replace=False))

    n_genuine = int(n * (1 - beta))           # as generation.simulate.generate_perturbed_data labels the rows
    if not 0 < n_genuine < n:
        raise ValueError(f'a run needs genuine and fake users (n = {n}, attacker share {beta})')
    labels = np.zeros(n, dtype=np.int8)
    labels[n_genuine:] = 1
    cohorts = rappor.assign_cohorts(n, config.C, stream(seed, 'cohort'))

    reports = np.empty((n, config.B), dtype=np.uint8)
    reports[:n_genuine] = genuine_reports(enc, items[:n_genuine], cohorts[:n_genuine], seed)
    rng = stream(seed, 'attack', attack, repr(beta))
    if attack == 'mga-a':
        fake = rappor.mga_a_reports(enc, cohorts[n_genuine:], targets, int(run['splits']), rng,
                                    policy=infeasible_policy)
    else:
        fake = rappor.apa_reports(enc, cohorts[n_genuine:], targets, int(run['splits']), rng,
                                  policy=infeasible_policy, reference=apa_reference)
    reports[n_genuine:] = fake.reports

    f_true = np.bincount(items[:n_genuine], minlength=config.d)[:config.d] / n_genuine
    return RapporSimulation(setting=resolved, enc=enc, reports=reports, cohorts=cohorts, labels=labels,
                            items=items, targets=targets, f_true=f_true, seed=seed,
                            infeasible_reports=int(fake.infeasible.sum()))


def features(simulation: RapporSimulation, variant: str = RAPPOR_DEFAULT_VARIANT, block_candidates: int = 16,
             folds: int = 0) -> np.ndarray:
    """(n, 4) block_projection, block_overlap, one_deviation, excess_share of every report, from the reports,
    their cohorts and the public configuration only. variant: F4 (background-centred second moment), F5
    (compatibility-corrected moment), F6 (marginal weights alone) or F7 (ordinary covariance), each on the
    cross-cohort item candidates. folds >= 2 scores every report with a block fitted on the other folds."""
    if variant not in RAPPOR_VARIANTS:
        raise ValueError(f"RAPPOR feature variant must be one of {RAPPOR_VARIANTS}, got {variant!r}")
    pmf, mean, variance = rappor.bit_count_reference(simulation.enc)
    in_sample, cross_fitted = RF.extract_features(
        simulation.reports, simulation.cohorts, simulation.config, pmf, mean, variance, methods=(variant,),
        folds=folds, seed=simulation.seed, item_candidates=block_candidates)
    return (cross_fitted if folds >= 2 else in_sample).matrix(variant)


def target_contributions(simulation: RapporSimulation):
    """((n, r) contribution of every report to the frequency estimate of each target item, (r,) genuine
    frequencies of the targets). The estimate after removing reports is the column mean over those left; the
    decoder is built once, for the cohort shares of all n reports."""
    values = rappor.report_contributions(simulation.reports, simulation.cohorts, simulation.enc,
                                         items=simulation.targets)
    return values, simulation.f_true[simulation.targets].astype(np.float64)
