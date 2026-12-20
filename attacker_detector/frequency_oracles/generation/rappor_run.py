"""One simulated Bloom-filter RAPPOR run: population, cohorts, genuine reports, fake users and the server's view.

synthetic_prior: item probabilities of the synthetic populations ('uniform', 'zipf' with an exponent).
simulate_population: N genuine users (items, cohorts, Bloom, PRR, IRR) and the common target set, from one seed.
simulate_run: the run at an attacker fraction beta under 'none' / 'mga-a' / 'apa'. Fixed total size: the last
    m = round(beta * N) users are fake, the first n = N - m keep the reports of the population. Runs built on
    the same population therefore share genuine reports, cohorts and targets (matched comparison), and the
    genuine-only run is simulated once.
RapporRun: .visible (what the detector may read) and .truth (simulation ground truth), kept apart.
save_run / load_run: the two parts as <name>.visible.npz and <name>.truth.npz.

Random streams: population, cohort, PRR, IRR, targets and attack each have their own generator, derived from
the seed and the stream's name, so changing one stage never shifts the draws of another.
"""

import json
import os
import zlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..protocols import rappor
from ..protocols.rappor import BloomEncoding, RapporConfig

ATTACKS = ('none', 'mga-a', 'apa')
ATTACK_LABELS = {'none': 'Genuine reports only',
                 'mga-a': 'Bloom-filter RAPPOR adaptation of MGA-A',
                 'apa': 'Bloom-filter RAPPOR adaptation of APA'}
VISIBLE_FIELDS = ('reports', 'cohorts', 'A', 'parameters', 'p0', 'p1', 'bit_count_pmf', 'bit_count_mean',
                  'bit_count_var')


def synthetic_prior(name: str, domain: int, exponent: float = 1.1) -> np.ndarray:
    """Item probabilities of a synthetic population: 'uniform', or 'zipf' with P(x) ~ (x + 1)^-exponent."""
    if name == 'uniform':
        return np.full(domain, 1.0 / domain)
    if name == 'zipf':
        weights = np.arange(1, domain + 1, dtype=np.float64) ** -float(exponent)
        return weights / weights.sum()
    raise ValueError(f"Unknown synthetic population: {name}")


def stream_entropy(seed: int, *name) -> list:
    """Entropy of the random stream `name` of a run seed."""
    return [int(seed)] + [zlib.crc32(str(part).encode()) for part in name]


def stream(seed: int, *name) -> np.random.Generator:
    """Independent generator for one stage of a run, e.g. stream(seed, 'irr')."""
    return np.random.default_rng(stream_entropy(seed, *name))


@dataclass
class Population:
    """N genuine users of one seed. Fake users later replace the last rows."""
    config: RapporConfig
    enc: BloomEncoding
    prior: np.ndarray
    seed: int
    items: np.ndarray          # (N,) genuine items
    cohorts: np.ndarray        # (N,) assigned cohorts
    bloom: np.ndarray          # (N, B) Bloom vectors before randomization
    permanent: np.ndarray      # (N, B) PRR vectors
    reports: np.ndarray        # (N, B) reports after IRR
    targets: np.ndarray        # (r,) common target set, sorted
    prr: rappor.PermanentResponses = field(repr=False, default=None)

    @property
    def n_total(self) -> int:
        return len(self.items)

    def fresh_reports(self, rng: np.random.Generator) -> np.ndarray:
        """A further report of every user: the memoised PRR vector with a new IRR draw."""
        permanent = self.prr(np.arange(self.n_total), self.items, self.bloom)
        return rappor.instantaneous_response(permanent, self.config.p, self.config.q, rng)


def simulate_population(config: RapporConfig, n_total: int, prior, seed: int,
                        target_set_size: int = 10) -> Population:
    """Items from the prior, uniform cohorts, one report per user and a uniform random target set."""
    enc = rappor.encoding(config)
    prior = np.asarray(prior, dtype=np.float64)
    prior = prior / prior.sum()
    items = stream(seed, 'population').choice(config.d, size=n_total, p=prior)
    cohorts = rappor.assign_cohorts(n_total, config.C, stream(seed, 'cohort'))
    bloom = rappor.bloom_encode(enc, items, cohorts)
    prr = rappor.PermanentResponses(config, stream_entropy(seed, 'prr'))
    permanent = prr(np.arange(n_total), items, bloom)
    reports = rappor.instantaneous_response(permanent, config.p, config.q, stream(seed, 'irr'))
    r = min(int(target_set_size), config.d)
    targets = np.sort(stream(seed, 'targets').choice(config.d, size=r, replace=False))
    return Population(config=config, enc=enc, prior=prior, seed=int(seed), items=items, cohorts=cohorts,
                      bloom=bloom, permanent=permanent, reports=reports, targets=targets, prr=prr)


@dataclass
class VisibleData:
    """Everything a detector may read: the reports, the cohort identifiers and public protocol knowledge."""
    reports: np.ndarray          # (N, B) final binary reports Y
    cohorts: np.ndarray          # (N,) cohort identifiers
    A: np.ndarray                # (C, d, B) public encoding matrices
    parameters: dict             # d, B, h, C, f, p, q, hash_key
    p0: float
    p1: float
    bit_count_pmf: np.ndarray    # theoretical PMF of K, public dictionary
    bit_count_mean: float
    bit_count_var: float

    @property
    def bit_support(self) -> np.ndarray:
        """Observed bit-support count K of every report."""
        return self.reports.sum(axis=1, dtype=np.int64)

    def item_support(self) -> np.ndarray:
        """Experimental item-support matrix S (N x d), from reports, cohorts and A only."""
        return rappor.item_support(self.reports, self.cohorts, rappor.encoding(RapporConfig(**self.parameters)))

    @property
    def item_support_count(self) -> np.ndarray:
        """Observed item-support count K_item of every report."""
        return self.item_support().sum(axis=1, dtype=np.int64)


@dataclass
class GroundTruth:
    """Simulation ground truth. Never a detector input."""
    labels: np.ndarray                 # (N,) 1 = fake user
    items: np.ndarray                  # (N,) genuine item, -1 for a fake user
    permanent: np.ndarray              # (N, B) PRR vectors, zero rows for fake users
    prior: np.ndarray                  # (d,) item probabilities of the genuine population
    targets: np.ndarray                # (r,) target item identifiers
    attack: str
    beta: float                        # requested attacker fraction
    seed: int
    n_genuine: int
    n_malicious: int
    r_prime: int
    infeasible_policy: str
    apa_reference: str
    selected_targets: np.ndarray       # (m, r') targets of each fake user
    requested_targets: np.ndarray      # (m,)
    realized_targets: np.ndarray       # (m,)
    union_size: np.ndarray             # (m,) Bloom positions the selected targets need
    budgets: np.ndarray                # (m,) one-bit budget of each fake report
    infeasible: np.ndarray             # (m,) budget below union_size
    replaced_reports: np.ndarray       # (m, B) reports the replaced users sent as genuine users
    bit_count_pmf_prior: np.ndarray    # theoretical PMF of K under the true item prior
    bit_count_mean_prior: float
    bit_count_var_prior: float

    def bloom(self, enc: BloomEncoding, cohorts) -> np.ndarray:
        """Bloom vectors before randomization (zero rows for fake users)."""
        out = np.zeros((len(self.items), enc.config.B), dtype=np.uint8)
        genuine = self.labels == 0
        out[genuine] = rappor.bloom_encode(enc, self.items[genuine], np.asarray(cohorts)[genuine])
        return out


@dataclass
class RapporRun:
    visible: VisibleData
    truth: GroundTruth


def simulate_run(population: Population, beta: float = 0.0, attack: str = 'none', r_prime: int = 4,
                 infeasible_policy: str = 'reduce_targets', apa_reference: str = 'pooled',
                 attacker_prior=None) -> RapporRun:
    """The run of a population at attacker fraction beta.

    attack 'none' needs beta = 0. attacker_prior: item prior the fake users know (None = public dictionary
    only; they never see the genuine population unless it is passed here).
    """
    if attack not in ATTACKS:
        raise ValueError(f"attack must be one of {ATTACKS}, got {attack!r}")
    config, enc, total = population.config, population.enc, population.n_total
    m = int(round(total * beta))
    if (attack == 'none') != (m == 0):
        raise ValueError("a genuine-only run has beta = 0, an attacked run at least one fake user")
    n = total - m

    reports = population.reports.copy()
    items = population.items.copy()
    permanent = population.permanent.copy()
    labels = np.zeros(total, dtype=np.int64)
    labels[n:] = 1
    items[n:] = -1
    permanent[n:] = 0
    replaced = population.reports[n:].copy()

    if m:
        rng = stream(population.seed, 'attack', attack, repr(float(beta)))
        fake_cohorts = population.cohorts[n:]
        if attack == 'mga-a':
            fake = rappor.mga_a_reports(enc, fake_cohorts, population.targets, r_prime, rng,
                                        policy=infeasible_policy, prior=attacker_prior)
        else:
            fake = rappor.apa_reports(enc, fake_cohorts, population.targets, r_prime, rng,
                                      policy=infeasible_policy, reference=apa_reference, prior=attacker_prior)
        reports[n:] = fake.reports
    else:
        fake = rappor.craft_reports(enc, np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.int64),
                                    np.zeros(0, dtype=np.int64), None)

    p1, p0, _ = config.effective
    pmf, mean, var = rappor.bit_count_reference(enc)
    pmf_prior, mean_prior, var_prior = rappor.bit_count_reference(enc, prior=population.prior)
    visible = VisibleData(reports=reports, cohorts=population.cohorts.copy(), A=enc.A, parameters=config.as_dict(),
                          p0=p0, p1=p1, bit_count_pmf=pmf, bit_count_mean=mean, bit_count_var=var)
    truth = GroundTruth(
        labels=labels, items=items, permanent=permanent, prior=population.prior.copy(),
        targets=population.targets.copy(), attack=attack, beta=float(beta), seed=population.seed,
        n_genuine=n, n_malicious=m, r_prime=int(r_prime), infeasible_policy=infeasible_policy,
        apa_reference=apa_reference, selected_targets=fake.selected_targets,
        requested_targets=fake.requested, realized_targets=fake.realized, union_size=fake.union_size,
        budgets=fake.budgets, infeasible=fake.infeasible, replaced_reports=replaced,
        bit_count_pmf_prior=pmf_prior, bit_count_mean_prior=mean_prior, bit_count_var_prior=var_prior)
    return RapporRun(visible=visible, truth=truth)


def run_name(dataset: str, n_total: int, replicate: int, attack: str, beta: float) -> str:
    return f"{dataset}_n{n_total}_rep{replicate}_{attack}_b{beta:g}"


def save_run(run: RapporRun, directory: str, name: str) -> tuple:
    """Write <name>.visible.npz (detector-visible) and <name>.truth.npz (ground truth) and return both paths.

    Bit matrices are stored packed. The public encoding matrices A are the same for every run of a
    configuration, so they are written once per directory (encoding_<key>.npz) and named in the visible file.
    """
    os.makedirs(directory, exist_ok=True)
    v, t = run.visible, run.truth
    item_counts = v.item_support_count
    encoding_file = _encoding_file(v.parameters)
    if not os.path.exists(os.path.join(directory, encoding_file)):
        np.savez_compressed(os.path.join(directory, encoding_file), A=np.packbits(v.A, axis=2),
                            parameters=json.dumps(v.parameters))
    visible_path = os.path.join(directory, f"{name}.visible.npz")
    truth_path = os.path.join(directory, f"{name}.truth.npz")
    np.savez_compressed(
        visible_path,
        reports=np.packbits(v.reports, axis=1), cohorts=v.cohorts.astype(np.int32),
        parameters=json.dumps(v.parameters), encoding_file=encoding_file, p0=v.p0, p1=v.p1,
        bit_count_pmf=v.bit_count_pmf, bit_count_mean=v.bit_count_mean, bit_count_var=v.bit_count_var,
        bit_support=v.bit_support.astype(np.int32), item_support_count=item_counts.astype(np.int32))
    np.savez_compressed(
        truth_path,
        labels=t.labels.astype(np.uint8), items=t.items.astype(np.int32),
        permanent=np.packbits(t.permanent, axis=1), prior=t.prior, targets=t.targets,
        meta=json.dumps({'attack': t.attack, 'attack_label': ATTACK_LABELS[t.attack], 'beta': t.beta,
                         'seed': t.seed, 'n_genuine': t.n_genuine, 'n_malicious': t.n_malicious,
                         'attacker_fraction': t.n_malicious / max(len(t.labels), 1), 'r_prime': t.r_prime,
                         'infeasible_policy': t.infeasible_policy, 'apa_reference': t.apa_reference}),
        selected_targets=t.selected_targets, requested_targets=t.requested_targets,
        realized_targets=t.realized_targets, union_size=t.union_size, budgets=t.budgets,
        infeasible=t.infeasible, replaced_reports=np.packbits(t.replaced_reports, axis=1),
        bit_count_pmf_prior=t.bit_count_pmf_prior, bit_count_mean_prior=t.bit_count_mean_prior,
        bit_count_var_prior=t.bit_count_var_prior)
    return visible_path, truth_path


def _encoding_file(parameters: dict) -> str:
    return f"encoding_{zlib.crc32(json.dumps(parameters, sort_keys=True).encode()):08x}.npz"


def load_visible(directory: str, name: str) -> VisibleData:
    """The detector-visible part of a stored run; does not open the ground-truth file."""
    with np.load(os.path.join(directory, f"{name}.visible.npz")) as z:
        parameters = json.loads(str(z['parameters']))
        B = parameters['B']
        with np.load(os.path.join(directory, str(z['encoding_file']))) as e:
            A = np.unpackbits(e['A'], axis=2, count=B)
        return VisibleData(
            reports=np.unpackbits(z['reports'], axis=1, count=B), cohorts=z['cohorts'].astype(np.int64),
            A=A, parameters=parameters,
            p0=float(z['p0']), p1=float(z['p1']), bit_count_pmf=z['bit_count_pmf'],
            bit_count_mean=float(z['bit_count_mean']), bit_count_var=float(z['bit_count_var']))


def load_truth(directory: str, name: str, bloom_bits: Optional[int] = None) -> GroundTruth:
    with np.load(os.path.join(directory, f"{name}.truth.npz")) as z:
        meta = json.loads(str(z['meta']))
        if bloom_bits is None:
            bloom_bits = load_visible(directory, name).parameters['B']
        return GroundTruth(
            labels=z['labels'].astype(np.int64), items=z['items'].astype(np.int64),
            permanent=np.unpackbits(z['permanent'], axis=1, count=bloom_bits), prior=z['prior'],
            targets=z['targets'], attack=meta['attack'], beta=meta['beta'], seed=meta['seed'],
            n_genuine=meta['n_genuine'], n_malicious=meta['n_malicious'], r_prime=meta['r_prime'],
            infeasible_policy=meta['infeasible_policy'], apa_reference=meta['apa_reference'],
            selected_targets=z['selected_targets'], requested_targets=z['requested_targets'],
            realized_targets=z['realized_targets'], union_size=z['union_size'], budgets=z['budgets'],
            infeasible=z['infeasible'],
            replaced_reports=np.unpackbits(z['replaced_reports'], axis=1, count=bloom_bits),
            bit_count_pmf_prior=z['bit_count_pmf_prior'],
            bit_count_mean_prior=float(z['bit_count_mean_prior']),
            bit_count_var_prior=float(z['bit_count_var_prior']))


def load_run(directory: str, name: str) -> RapporRun:
    visible = load_visible(directory, name)
    return RapporRun(visible=visible, truth=load_truth(directory, name, visible.parameters['B']))
