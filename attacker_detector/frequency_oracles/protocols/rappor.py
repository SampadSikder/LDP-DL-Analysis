"""Bloom-filter RAPPOR: cohort hashing, PRR, IRR, item support and the Bloom-filter RAPPOR adaptations of
MGA-A and APA.

RapporConfig: d, B, h, C, f, p, q and the public hash key: the native parameters every function here works on.
    PILOT is the standalone validation setting (p = 0.25, q = 0.75, f = 0.5; privacy bound about 2.0433).
RapporSetting, resolve, settings, setting, pilot_setting, parameter_table: an experimental epsilon mapped once to
    native parameters under the fixed d, B, h, C, f of config.RAPPOR_FIXED (symmetric IRR, q = 1 - p), with the
    achieved epsilon recomputed from them; an epsilon above the reachable bound is reported as infeasible.
BloomEncoding / encoding(config): the public matrices A_c (C x d x B), distinct positions per item, overlaps
    t_xy, collision and bit-pair statistics.
assign_cohorts, bloom_encode, PermanentResponses, permanent_response, instantaneous_response: a genuine report,
    stage by stage (permanent_response: the PRR of users who report once, drawn in one pass).
decoder, report_contributions, decode: least-squares frequency estimate over the public dictionary, written as
    one additive contribution per report (what removal defences are scored with).
bit_count_reference: theoretical PMF, mean and variance of the number of reported one bits K (mixture over the
    distinct-position counts; public dictionary by default, a supplied item prior on request).
item_support, item_support_reference: the experimental item-support vector S_u and its theoretical rate.
select_targets, craft_reports, mga_a_budget, mga_a_reports, apa_budgets, apa_reports: fake users.

Threat model of the two attacks: a fake user controls its final report, knows the public hash functions, its
assigned cohort and (f, p, q), and knows nothing about genuine users' items, PRR or IRR outcomes. A crafted
report is submitted as is; no randomized response is applied to it. Every effective rate comes from
theory.rappor_params; every random draw comes from a numpy Generator passed in by the caller.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
import xxhash

from ..config import RAPPOR_EPSILON_TOLERANCE, RAPPOR_EPSILONS, RAPPOR_FIXED, RAPPOR_PILOT
from .common import apa_quota
from .theory import (InfeasibleEpsilon, RapporParams, rappor_bit_count_mixture, rappor_epsilon,
                     rappor_irr_for_epsilon, rappor_item_support_probability, rappor_max_epsilon, rappor_params)

PROTOCOL = 'RAPPOR'            # protocol label in designs, run directories and result files

INFEASIBLE_POLICIES = ('reduce_targets', 'partial', 'raise')
APA_REFERENCES = ('pooled', 'cohort')


@dataclass(frozen=True)
class RapporConfig:
    d: int = 256          # domain size
    B: int = 128          # Bloom-filter length
    h: int = 2            # hash functions
    C: int = 8            # cohorts
    f: float = 0.5        # permanent randomized response
    p: float = 0.25       # IRR: P(report 1 | permanent bit 0)
    q: float = 0.75       # IRR: P(report 1 | permanent bit 1)
    hash_key: int = 0     # public key of the cohort hash functions

    def __post_init__(self):
        for name in ('d', 'B', 'h', 'C'):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"RAPPOR {name} must be a positive integer, got {value!r}")
        rappor_params(self.f, self.p, self.q)          # range check of f, p, q

    @property
    def effective(self) -> RapporParams:
        """(p1, p0, delta) of one reported bit; not the IRR parameters p and q."""
        return rappor_params(self.f, self.p, self.q)

    def as_dict(self) -> dict:
        return asdict(self)


PILOT = RapporConfig()


# ---------------------------------------------------------------------------------------------------------
# Privacy budget: an experimental epsilon -> native parameters, resolved once
# ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RapporSetting:
    """One resolved configuration. The mechanism, the attacks, the theoretical distributions and the features
    read `config` (d, B, h, C, f, p, q) only; the two epsilon values are records."""
    label: str                           # 'eps1', 'eps0.1', ... or 'pilot'
    epsilon_requested: Optional[float]   # None for the pilot, which is defined by p, q, f
    epsilon_actual: Optional[float]      # recomputed from the native parameters; None when infeasible
    max_epsilon: float                   # largest epsilon the fixed f and h reach
    feasible: bool
    reason: str                          # why the setting is infeasible ('' otherwise)
    config: Optional[RapporConfig]

    def require(self) -> RapporConfig:
        """The native parameters; InfeasibleEpsilon when the requested epsilon cannot be reached."""
        if not self.feasible:
            raise InfeasibleEpsilon(self.reason)
        return self.config

    def record(self) -> dict:
        """Requested and achieved privacy parameters with the native ones, for configurations and results."""
        out = {'label': self.label, 'epsilon_requested': self.epsilon_requested,
               'epsilon_actual': self.epsilon_actual, 'max_epsilon': self.max_epsilon,
               'feasible': self.feasible, 'reason': self.reason}
        if self.config is not None:
            p1, p0, delta = self.config.effective
            out.update(self.config.as_dict(), p1=p1, p0=p0, delta=delta)
        else:
            out.update({k: RAPPOR_FIXED[k] for k in ('d', 'B', 'h', 'C', 'f')}, p=None, q=None, hash_key=0,
                       p1=None, p0=None, delta=None)
        return out


def resolve(epsilon: float, hash_key: int = 0, **fixed) -> RapporSetting:
    """Native parameters of one requested epsilon under the fixed d, B, h, C, f (config.RAPPOR_FIXED, or the
    keywords given). The achieved epsilon is recomputed from the resolved f, p, q, h alone and must equal the
    requested one within config.RAPPOR_EPSILON_TOLERANCE. An epsilon above the reachable bound gives a setting
    with feasible = False and the reason; no probability is clipped and f is not changed."""
    unknown = set(fixed) - set(RAPPOR_FIXED)
    if unknown:
        raise ValueError(f"unknown fixed RAPPOR parameter(s) {sorted(unknown)}")
    params = {**RAPPOR_FIXED, **fixed}
    epsilon = float(epsilon)
    label = f'eps{epsilon:g}'
    ceiling = rappor_max_epsilon(params['f'], params['h'])
    try:
        p, q = rappor_irr_for_epsilon(epsilon, params['f'], params['h'])
    except InfeasibleEpsilon as error:
        return RapporSetting(label, epsilon, None, ceiling, False, str(error), None)
    config = RapporConfig(d=params['d'], B=params['B'], h=params['h'], C=params['C'], f=params['f'], p=p, q=q,
                          hash_key=hash_key)
    actual = rappor_epsilon(config.f, config.p, config.q, config.h)
    if abs(actual - epsilon) > RAPPOR_EPSILON_TOLERANCE:
        raise RuntimeError(f"RAPPOR setting for epsilon {epsilon:g}: the resolved parameters give {actual!r}")
    return RapporSetting(label, epsilon, actual, ceiling, True, '', config)


@lru_cache(maxsize=1)
def settings() -> dict:
    """epsilon -> RapporSetting for every epsilon of config.RAPPOR_EPSILONS, resolved once."""
    return {float(e): resolve(e) for e in RAPPOR_EPSILONS}


def setting(epsilon: float) -> RapporSetting:
    """The resolved setting of an experimental epsilon (the table of settings(); resolved on demand off it)."""
    for value, resolved in settings().items():
        if abs(value - float(epsilon)) <= 1e-12:
            return resolved
    return resolve(epsilon)


def pilot_setting() -> RapporSetting:
    """The pilot of the earlier experiments: fixed by p, q, f, with the epsilon its parameters give."""
    if (PILOT.f, PILOT.p, PILOT.q) != tuple(RAPPOR_PILOT[k] for k in ('f', 'p', 'q')) or \
            any(getattr(PILOT, k) != RAPPOR_FIXED[k] for k in ('d', 'B', 'h', 'C')):
        raise RuntimeError('PILOT and config.RAPPOR_PILOT / RAPPOR_FIXED disagree')
    return RapporSetting('pilot', None, rappor_epsilon(PILOT.f, PILOT.p, PILOT.q, PILOT.h),
                         rappor_max_epsilon(PILOT.f, PILOT.h), True, '', PILOT)


def parameter_table(include_pilot: bool = True) -> list:
    """Records of every experimental epsilon (and the pilot), in grid order."""
    rows = [resolved.record() for resolved in settings().values()]
    return rows + [pilot_setting().record()] if include_pilot else rows


class InfeasibleTargets(ValueError):
    """A fake report cannot hold the Bloom positions of its selected targets (policy 'raise')."""


# ---------------------------------------------------------------------------------------------------------
# Public encoding
# ---------------------------------------------------------------------------------------------------------

def bloom_position(hash_key: int, cohort: int, function: int, item: int, bloom_bits: int) -> int:
    """Bloom position of `item` under hash function `function` of `cohort`. xxh3_64 over the text
    'rappor|key|cohort|function|item': the same on every machine and in every process (unlike hash())."""
    text = f"rappor|{int(hash_key)}|{int(cohort)}|{int(function)}|{int(item)}".encode()
    return xxhash.xxh3_64(text).intdigest() % bloom_bits


class BloomEncoding:
    """Public encoding of a RapporConfig.

    positions[c, x, j]: Bloom position of item x under hash function j of cohort c (collisions allowed).
    A[c, x, b] = 1 if item x activates position b in cohort c.
    distinct[c, x]: number of distinct activated positions of item x in cohort c (< h after a collision).
    """

    def __init__(self, config: RapporConfig):
        self.config = config
        C, d, h, B = config.C, config.d, config.h, config.B
        positions = np.empty((C, d, h), dtype=np.int64)
        for c in range(C):
            for x in range(d):
                for j in range(h):
                    positions[c, x, j] = bloom_position(config.hash_key, c, j, x, B)
        A = np.zeros((C, d, B), dtype=np.uint8)
        A[np.arange(C)[:, None, None], np.arange(d)[None, :, None], positions] = 1
        self.positions = positions
        self.A = A
        self.distinct = A.sum(axis=2).astype(np.int64)
        for array in (self.positions, self.A, self.distinct):
            array.setflags(write=False)

    def overlap(self, cohort: int) -> np.ndarray:
        """t[x, y]: Bloom positions shared by items x and y in the cohort (t[x, x] = distinct[x])."""
        a = self.A[cohort].astype(np.int64)
        return a @ a.T

    def within_item_collision_rate(self, cohort: Optional[int] = None) -> float:
        """Share of (cohort, item) encodings with fewer than h distinct positions."""
        distinct = self.distinct if cohort is None else self.distinct[cohort]
        return float((distinct < self.config.h).mean())

    def cohort_statistics(self, cohort: int) -> dict:
        """Signature and bit-pair counts of one cohort over the public dictionary."""
        d, B = self.config.d, self.config.B
        a = self.A[cohort]
        _, counts = np.unique(a, axis=0, return_counts=True)
        item_pairs = d * (d - 1) // 2
        identical = int((counts * (counts - 1) // 2).sum())
        t = self.overlap(cohort)
        sharing = int((np.triu(t, 1) > 0).sum())
        co = a.astype(np.int64).T @ a.astype(np.int64)
        joint = int((np.triu(co, 1) > 0).sum())
        bit_pairs = B * (B - 1) // 2
        return {
            'cohort': cohort,
            'items': d,
            'distinct_signatures': int(len(counts)),
            'items_with_within_item_collision': int((self.distinct[cohort] < self.config.h).sum()),
            'within_item_collision_rate': self.within_item_collision_rate(cohort),
            'item_pairs': item_pairs,
            'item_pairs_identical_signature': identical,
            'between_item_signature_collision_rate': identical / item_pairs if item_pairs else 0.0,
            'item_pairs_sharing_a_position': sharing,
            'item_pairs_sharing_a_position_rate': sharing / item_pairs if item_pairs else 0.0,
            'bit_positions_used': int((a.sum(axis=0) > 0).sum()),
            'bit_pairs': bit_pairs,
            'bit_pairs_jointly_activated_by_an_item': joint,
            'bit_pairs_never_jointly_activated': bit_pairs - joint,
        }


@lru_cache(maxsize=16)
def encoding(config: RapporConfig) -> BloomEncoding:
    """The (cached) public encoding of a configuration."""
    return BloomEncoding(config)


# ---------------------------------------------------------------------------------------------------------
# Genuine reports
# ---------------------------------------------------------------------------------------------------------

def assign_cohorts(n: int, cohorts: int, rng: np.random.Generator) -> np.ndarray:
    """One cohort per user, uniform and independent of the user's item. Fixed for the user."""
    return rng.integers(0, cohorts, size=n, dtype=np.int64)


def bloom_encode(enc: BloomEncoding, items, cohorts) -> np.ndarray:
    """Bloom vectors (n x B) of the users' items in their cohorts, before any randomization."""
    return enc.A[np.asarray(cohorts, dtype=np.int64), np.asarray(items, dtype=np.int64)].copy()


class PermanentResponses:
    """PRR, memoised per (user, genuine value).

    Each Bloom bit is replaced by 1 with probability f / 2, by 0 with probability f / 2 and kept with
    probability 1 - f. The draw of a (user, value) pair comes from its own generator seeded with
    (seed, user, value), so the pair gets the same permanent vector in every call and in any call order, and
    it is kept in a memo for repeated reports.
    """

    def __init__(self, config: RapporConfig, seed):
        self.config = config
        self._entropy = [int(v) for v in np.atleast_1d(seed)]
        self._memo = {}

    def __call__(self, user_ids, items, bloom) -> np.ndarray:
        f, B = self.config.f, self.config.B
        bloom = np.asarray(bloom, dtype=np.uint8)
        out = np.empty_like(bloom)
        for row, (user, item) in enumerate(zip(np.asarray(user_ids).tolist(), np.asarray(items).tolist())):
            key = (int(user), int(item))
            packed = self._memo.get(key)
            if packed is None:
                u = np.random.default_rng(self._entropy + [key[0], key[1]]).random(B)
                permanent = np.where(u < f / 2, 1, np.where(u < f, 0, bloom[row])).astype(np.uint8)
                self._memo[key] = np.packbits(permanent)
            else:
                permanent = np.unpackbits(packed, count=B)
            out[row] = permanent
        return out


def permanent_response(bloom, f: float, rng: np.random.Generator) -> np.ndarray:
    """PRR of users who each send one report, drawn in one pass: every Bloom bit becomes 1 with probability
    f / 2, 0 with probability f / 2 and is kept with probability 1 - f. The same rule as PermanentResponses,
    without its per-(user, value) generator and memo, which only matter when a user reports again."""
    bloom = np.asarray(bloom, dtype=np.uint8)
    u = rng.random(bloom.shape, dtype=np.float32)
    return np.where(u < f / 2, 1, np.where(u < f, 0, bloom)).astype(np.uint8)


def instantaneous_response(permanent, p: float, q: float, rng: np.random.Generator) -> np.ndarray:
    """IRR: every position independently reports 1 with probability q (permanent bit 1) or p (permanent 0)."""
    permanent = np.asarray(permanent)
    return (rng.random(permanent.shape) < np.where(permanent == 1, q, p)).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------
# Theoretical references
# ---------------------------------------------------------------------------------------------------------

def _item_cohort_weights(enc: BloomEncoding, prior=None, cohort=None, cohort_weights=None):
    """(distinct counts, weights) over the (cohort, item) pairs a reference mixes over."""
    C, d = enc.config.C, enc.config.d
    item_w = np.full(d, 1.0 / d) if prior is None else np.asarray(prior, dtype=np.float64)
    if item_w.shape != (d,) or (item_w < 0).any() or item_w.sum() <= 0:
        raise ValueError(f"item prior needs {d} non-negative entries with a positive sum")
    item_w = item_w / item_w.sum()
    if cohort is not None:
        return enc.distinct[cohort], item_w
    cohort_w = np.full(C, 1.0 / C) if cohort_weights is None else np.asarray(cohort_weights, dtype=np.float64)
    if cohort_w.shape != (C,) or (cohort_w < 0).any() or cohort_w.sum() <= 0:
        raise ValueError(f"cohort weights need {C} non-negative entries with a positive sum")
    cohort_w = cohort_w / cohort_w.sum()
    return enc.distinct, cohort_w[:, None] * item_w[None, :]


def bit_count_reference(enc: BloomEncoding, prior=None, cohort=None, cohort_weights=None):
    """(pmf over k = 0 .. B, mean, variance) of a genuine report's number of one bits K.

    K given a distinct positions is Binomial(a, p1) + Binomial(B - a, p0); the reference mixes over a.
    prior None: public dictionary, every item equally likely (what a fake user or the server can compute).
    prior given: item-frequency prior (a separate knowledge assumption; simulation checks pass the true one).
    cohort None: cohorts weighted by cohort_weights (uniform by default); an integer: that cohort only.
    """
    distinct, weights = _item_cohort_weights(enc, prior, cohort, cohort_weights)
    p1, p0, _ = enc.config.effective
    return rappor_bit_count_mixture(enc.config.B, distinct, weights, p1, p0)


def item_support(reports, cohorts, enc: BloomEncoding) -> np.ndarray:
    """S[u, x] = 1 if every Bloom position of item x in user u's cohort is 1 in the report (n x d).

    An experimental support representation built from detector-visible data (reports, cohorts, public A);
    it is not the RAPPOR frequency decoder.
    """
    reports = np.asarray(reports)
    cohorts = np.asarray(cohorts, dtype=np.int64)
    support = np.zeros((len(reports), enc.config.d), dtype=np.uint8)
    for c in np.unique(cohorts):
        rows = np.flatnonzero(cohorts == c)
        missing = (1 - reports[rows]).astype(np.float32) @ enc.A[c].T.astype(np.float32)
        support[rows] = missing == 0
    return support


def item_support_reference(enc: BloomEncoding, cohort: int) -> np.ndarray:
    """P[x, y] = P(S_u[y] = 1 | genuine item x, cohort) = p1^t_xy * p0^(a_y - t_xy)."""
    p1, p0, _ = enc.config.effective
    return rappor_item_support_probability(enc.distinct[cohort][None, :], enc.overlap(cohort), p1, p0)


# ---------------------------------------------------------------------------------------------------------
# Frequency estimate
# ---------------------------------------------------------------------------------------------------------

def cohort_shares(cohorts, cohort_count: int) -> np.ndarray:
    """Share of the reports in every cohort."""
    counts = np.bincount(np.asarray(cohorts, dtype=np.int64), minlength=cohort_count).astype(np.float64)
    return counts / max(counts.sum(), 1.0)


def decoder(enc: BloomEncoding, cohort_share=None) -> np.ndarray:
    """D (C x d x B) of the least-squares frequency estimate over the public dictionary.

    A genuine report of item x in cohort c has E[(Y - p0) / delta] = A_c[x] (its Bloom vector). With w_c the
    share of the reports in cohort c,

        E[ mean over reports u of A_c(u) (Y_u - p0) / delta ] = H f,      H = sum_c w_c A_c A_c^T   (d x d)

    so f_hat = mean over reports u of D[c(u)] (Y_u - p0) with D[c] = H^-1 A_c / delta. This is the weighted
    least-squares fit of the cohorts' debiased bit rates on the dictionary (the regression step of RAPPOR
    decoding with every dictionary item as a candidate), written as one additive contribution per report, so
    the estimate after removing reports is the mean of the contributions that are left.
    cohort_share None: 1 / C for every cohort (the design value).
    """
    C = enc.config.C
    w = np.full(C, 1.0 / C) if cohort_share is None else np.asarray(cohort_share, dtype=np.float64)
    if w.shape != (C,) or (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"cohort shares need {C} non-negative entries with a positive sum")
    w = w / w.sum()
    a = enc.A.astype(np.float64)
    H = np.einsum('c,cxb,cyb->xy', w, a, a)
    if np.linalg.cond(H) > 1e10:
        raise np.linalg.LinAlgError('the dictionary is not identifiable from the cohorts\' Bloom encodings')
    delta = enc.config.effective.delta
    if delta <= 0:
        raise ValueError('the frequency estimate needs p1 > p0')
    return np.stack([np.linalg.solve(H, a[c]) for c in range(C)]) / delta


def report_contributions(reports, cohorts, enc: BloomEncoding, items=None, cohort_share=None) -> np.ndarray:
    """(n x len(items)) contribution of every report to the frequency estimate of `items` (all items if None):
    row u is D[c(u)][items] (Y_u - p0). The estimate from any set of reports is the mean of its rows.
    cohort_share: the shares the decoder is built for (None: those of the reports given)."""
    reports = np.asarray(reports)
    cohorts = np.asarray(cohorts, dtype=np.int64)
    if cohort_share is None:
        cohort_share = cohort_shares(cohorts, enc.config.C)
    D = decoder(enc, cohort_share)
    items = np.arange(enc.config.d) if items is None else np.asarray(items, dtype=np.int64)
    p0 = enc.config.effective.p0
    out = np.zeros((len(reports), len(items)))
    for c in np.unique(cohorts):
        rows = np.flatnonzero(cohorts == c)
        out[rows] = (reports[rows].astype(np.float64) - p0) @ D[c][items].T
    return out


def decode(reports, cohorts, enc: BloomEncoding, cohort_share=None) -> np.ndarray:
    """(d,) frequency estimate of every dictionary item from the reports' per-cohort bit counts."""
    reports = np.asarray(reports)
    cohorts = np.asarray(cohorts, dtype=np.int64)
    if cohort_share is None:
        cohort_share = cohort_shares(cohorts, enc.config.C)
    D = decoder(enc, cohort_share)
    p0 = enc.config.effective.p0
    total = np.zeros(enc.config.d)
    for c in np.unique(cohorts):
        rows = cohorts == c
        total += D[c] @ (reports[rows].sum(axis=0, dtype=np.float64) - p0 * int(rows.sum()))
    return total / max(len(reports), 1)


# ---------------------------------------------------------------------------------------------------------
# Fake users: Bloom-filter RAPPOR adaptations of MGA-A and APA
# ---------------------------------------------------------------------------------------------------------

@dataclass
class MaliciousReports:
    reports: np.ndarray            # (m, B) final reports, submitted without further randomization
    budgets: np.ndarray            # (m,) number of one bits each report was built to have
    selected_targets: np.ndarray   # (m, r') target items each fake user chose
    requested: np.ndarray          # (m,) number of selected targets
    realized: np.ndarray           # (m,) selected targets whose whole signature was placed by construction
    union_size: np.ndarray         # (m,) distinct Bloom positions the selected targets need
    infeasible: np.ndarray         # (m,) union_size > budget


def select_targets(target_set, r_prime: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """Each fake user's own r'-subset of the common target set, uniform without replacement (the rule of the
    existing MGA-A / APA generators). r' is capped at the size of the target set."""
    targets = np.sort(np.asarray(sorted(int(t) for t in target_set), dtype=np.int64))
    r_prime = min(int(r_prime), len(targets))
    if m == 0 or r_prime == 0:
        return np.zeros((m, r_prime), dtype=np.int64)
    return rng.permuted(np.tile(targets, (m, 1)), axis=1)[:, :r_prime]


def craft_reports(enc: BloomEncoding, cohorts, selected, budgets, rng: np.random.Generator,
                  policy: str = 'reduce_targets') -> MaliciousReports:
    """Fake reports with exactly budgets[i] one bits that hold the signatures of the selected targets.

    Per fake user: the union of its targets' Bloom positions in its own cohort is set to 1, and the rest of the
    budget goes to positions drawn uniformly without replacement from those still 0. The budget is never raised.
    When the union is larger than the budget the report is infeasible and `policy` decides:
      'reduce_targets'  keep the selected targets, in their (random) selection order, whose signature still fits
                        in the budget; the others are dropped. Leftover budget is filled at random.
      'partial'         as 'reduce_targets', then spend leftover budget on positions of the dropped targets
                        before the random fill (incomplete signatures).
      'raise'           raise InfeasibleTargets.
    The report is kept in every case, so the count histogram handed in through `budgets` is preserved.
    """
    if policy not in INFEASIBLE_POLICIES:
        raise ValueError(f"infeasible-report policy must be one of {INFEASIBLE_POLICIES}, got {policy!r}")
    B = enc.config.B
    cohorts = np.asarray(cohorts, dtype=np.int64)
    selected = np.asarray(selected, dtype=np.int64)
    budgets = np.asarray(budgets, dtype=np.int64)
    m = len(cohorts)
    if selected.shape[0] != m or budgets.shape != (m,):
        raise ValueError("cohorts, selected targets and budgets need one entry per fake user")
    if m and (budgets.min() < 0 or budgets.max() > B):
        raise ValueError(f"support budgets must lie in [0, {B}]")

    reports = np.zeros((m, B), dtype=np.uint8)
    realized = np.zeros(m, dtype=np.int64)
    union_size = np.zeros(m, dtype=np.int64)
    for i in range(m):
        k = int(budgets[i])
        signatures = enc.A[cohorts[i], selected[i]].astype(bool)          # (r', B)
        union = signatures.any(axis=0) if len(signatures) else np.zeros(B, dtype=bool)
        union_size[i] = union.sum()
        if union_size[i] <= k:
            placed = union
        else:
            if policy == 'raise':
                raise InfeasibleTargets(
                    f"fake user {i}: {union_size[i]} Bloom positions needed for {len(signatures)} targets, "
                    f"budget {k}")
            placed = np.zeros(B, dtype=bool)
            for signature in signatures:
                candidate = placed | signature
                if candidate.sum() <= k:
                    placed = candidate
            if policy == 'partial':
                rest = np.flatnonzero(union & ~placed)
                take = min(k - int(placed.sum()), len(rest))
                if take > 0:
                    placed[rng.choice(rest, size=take, replace=False)] = True
        realized[i] = int(((signatures & ~placed).sum(axis=1) == 0).sum())
        reports[i, placed] = 1
        need = k - int(reports[i].sum())
        if need > 0:
            free = np.flatnonzero(reports[i] == 0)
            reports[i, rng.choice(free, size=need, replace=False)] = 1
    return MaliciousReports(
        reports=reports, budgets=budgets.copy(), selected_targets=selected.copy(),
        requested=np.full(m, selected.shape[1], dtype=np.int64), realized=realized,
        union_size=union_size, infeasible=union_size > budgets)


def mga_a_budget(enc: BloomEncoding, prior=None, cohort=None) -> int:
    """MGA-A's fixed support budget: the theoretical mean of a genuine report's one-bit count, rounded half up
    (public dictionary unless a prior is supplied)."""
    _, mean, _ = bit_count_reference(enc, prior=prior, cohort=cohort)
    return int(np.floor(mean + 0.5))


def mga_a_reports(enc: BloomEncoding, cohorts, target_set, r_prime: int, rng: np.random.Generator,
                  budget: Optional[int] = None, policy: str = 'reduce_targets', prior=None) -> MaliciousReports:
    """Bloom-filter RAPPOR adaptation of MGA-A: every fake report has the same number of one bits
    (mga_a_budget), holds the signatures of its r' targets and is filled at random up to the budget."""
    cohorts = np.asarray(cohorts, dtype=np.int64)
    m = len(cohorts)
    if budget is None:
        budget = mga_a_budget(enc, prior=prior)
    selected = select_targets(target_set, r_prime, m, rng)
    return craft_reports(enc, cohorts, selected, np.full(m, int(budget), dtype=np.int64), rng, policy)


def apa_budgets(enc: BloomEncoding, cohorts, rng: np.random.Generator, reference: str = 'pooled',
                prior=None) -> np.ndarray:
    """One-bit budgets of the m fake users under APA: omega[k] = m * P_genuine(K = k), made integer with
    common.apa_quota (floor, leftover to the largest fractional parts), so the budgets' histogram is as close
    to the theoretical genuine one as integers allow and sums to m. Budgets are handed out in random order.

    reference 'pooled': one histogram for all m fake users; P_genuine mixes the cohort PMFs with the fake
        users' own cohort shares. 'cohort': one histogram per cohort, m_c * P_genuine(K = k | cohort c).
    prior None: public-dictionary PMF. A prior makes the attacker use item frequencies (extra knowledge).
    """
    if reference not in APA_REFERENCES:
        raise ValueError(f"APA reference must be one of {APA_REFERENCES}, got {reference!r}")
    cohorts = np.asarray(cohorts, dtype=np.int64)
    m, C, B = len(cohorts), enc.config.C, enc.config.B
    budgets = np.zeros(m, dtype=np.int64)
    if m == 0:
        return budgets
    per_cohort = np.bincount(cohorts, minlength=C)
    if reference == 'pooled':
        pmf, _, _ = bit_count_reference(enc, prior=prior, cohort_weights=per_cohort)
        quota = apa_quota(m, pmf)
        assert quota.sum() == m
        budgets[:] = rng.permutation(np.repeat(np.arange(B + 1), quota))
        return budgets
    for c in np.flatnonzero(per_cohort):
        pmf, _, _ = bit_count_reference(enc, prior=prior, cohort=int(c))
        quota = apa_quota(int(per_cohort[c]), pmf)
        assert quota.sum() == per_cohort[c]
        budgets[cohorts == c] = rng.permutation(np.repeat(np.arange(B + 1), quota))
    return budgets


def apa_reports(enc: BloomEncoding, cohorts, target_set, r_prime: int, rng: np.random.Generator,
                policy: str = 'reduce_targets', reference: str = 'pooled', prior=None) -> MaliciousReports:
    """Bloom-filter RAPPOR adaptation of APA: the fake reports' one-bit counts follow the theoretical genuine
    histogram exactly (apa_budgets); each report holds as many of its r' target signatures as its budget
    allows and is filled at random to exactly its budget. No report is dropped or redrawn."""
    cohorts = np.asarray(cohorts, dtype=np.int64)
    budgets = apa_budgets(enc, cohorts, rng, reference=reference, prior=prior)
    selected = select_targets(target_set, r_prime, len(cohorts), rng)
    return craft_reports(enc, cohorts, selected, budgets, rng, policy)
