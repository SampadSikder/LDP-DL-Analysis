"""Candidate selection and the four per-report features under Bloom-filter RAPPOR (stage 3, experimental).

Seven ways to build the target block that block_projection and block_overlap score a report against, from
detector-visible data only (reports, cohort identifiers, public configuration):

    method  candidate selection          relationship estimation               combined over cohorts
    F1      cohort-specific bit excess   E1 ordinary covariance                no: one eigenvector per cohort
    F2      cohort-specific bit excess   E2 background-centred second moment   no
    F3      cohort-specific bit excess   E3 compatibility-corrected moment     no
    F4      cross-cohort item excess     E2                                    yes, in item coordinates
    F5      cross-cohort item excess     E3                                    yes
    F6      cross-cohort item excess     marginal frequencies alone            yes (no second moment)
    F7      cross-cohort item excess     E1                                    yes
    F4c, F5c, F7c: the item candidates of F4, F5, F7 with one eigenvector per cohort (sensitivity check).

Candidate selection (uniform-prior null of the public dictionary, as the existing detectors use):
    bit excess    per cohort, z of every Bloom position's one-count; the 16 * h positions with the largest z > 0
    item excess   per item, z of its support count (every Bloom position of the item is 1 in the report) summed
                  over cohorts; the 16 items with the largest z > 0
Relationship estimation: E1, E2, E3 of rappor_correction.py, per cohort, zero diagonal, from the cohort's sums.
    cohort eigenvector   leading eigenvector of the matrix restricted to the cohort's candidate positions
    item coordinates     R = sum_c (n_c / N) A_c[cand] E_c A_c[cand]^T (candidate items x candidate items) and
                         its leading eigenvector u; a cohort's position weights are A_c[cand]^T u. Bloom
                         positions of different cohorts never share a matrix: each cohort's matrix is moved to
                         item coordinates through its own encoding before the sum.
    marginal (F6)        u = the candidates' item-excess z: weights from first moments only
Features of a report (cohort c, weights w_c, w_c+ their positive part):
    block_projection   (y - cohort mean) . w_c / sd of that projection in the cohort   (as features.py)
    block_overlap      y . w_c+ / sum(w_c+)
    one_deviation      |K - E[K]| / sd(K), K the report's one-count, public-dictionary reference
    excess_share       share of the run's reports with the same K minus the reference PMF at K
    The last two do not depend on the method.
Cross-fitting (extract_features(folds=...)): the reports of every cohort are split into folds; a fold's reports
are scored with candidates, weights, centre, scale and K histogram estimated from the other folds only.

No function here takes labels, target items or the genuine item distribution.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np

from . import rappor_correction as RC
from .rappor_run import stream
from ..protocols import rappor
from ..protocols.rappor import RapporConfig

ITEM_CANDIDATES = 16
FEATURES = ('block_projection', 'block_overlap', 'one_deviation', 'excess_share')
# method -> (candidate selection, relationship estimation, 'cohort' eigenvectors | 'item' coordinates)
METHODS = {
    'F1': ('bit_excess', 'E1', 'cohort'),
    'F2': ('bit_excess', 'E2', 'cohort'),
    'F3': ('bit_excess', 'E3', 'cohort'),
    'F4': ('item_excess', 'E2', 'item'),
    'F5': ('item_excess', 'E3', 'item'),
    'F6': ('item_excess', 'marginal', 'item'),
    'F7': ('item_excess', 'E1', 'item'),
}
SENSITIVITY = {
    'F4c': ('item_excess', 'E2', 'cohort'),
    'F5c': ('item_excess', 'E3', 'cohort'),
    'F7c': ('item_excess', 'E1', 'cohort'),
}
ALL_METHODS = {**METHODS, **SENSITIVITY}
SELECTION_LABEL = {'bit_excess': 'Cohort-specific bit excess', 'item_excess': 'Cross-cohort item excess',
                   'item_bit_excess': 'Cross-cohort item excess, summed bit counts'}
RELATION_LABEL = {'E1': 'Ordinary covariance (E1)', 'E2': 'Background-centred moment (E2)',
                  'E3': 'Compatibility-corrected moment (E3)', 'marginal': 'Marginal frequencies alone'}


# ---------------------------------------------------------------------------------------------------------
# Sums of a set of reports: everything a fit needs
# ---------------------------------------------------------------------------------------------------------

@dataclass
class CohortSums:
    """Per-cohort sums of a set of reports. Sums of disjoint sets add, so the sums of "every fold but one"
    are the difference of two of these."""
    n: np.ndarray            # (C,) reports
    ones: np.ndarray         # (C, B) one-count of every Bloom position
    pairs: np.ndarray        # (C, B, B) Y^T Y
    support: np.ndarray      # (C, d) reports that support every item
    bit_counts: np.ndarray   # (B + 1,) histogram of the reports' one-count K, all cohorts

    def __sub__(self, other: 'CohortSums') -> 'CohortSums':
        return CohortSums(self.n - other.n, self.ones - other.ones, self.pairs - other.pairs,
                          self.support - other.support, self.bit_counts - other.bit_counts)

    @property
    def total(self) -> int:
        return int(self.n.sum())


def cohort_sums(reports, cohorts, support, config: RapporConfig) -> CohortSums:
    """Sums of reports (n x B, 0/1), their cohorts (n,) and their item-support rows (n x d)."""
    reports, cohorts = np.asarray(reports), np.asarray(cohorts, dtype=np.int64)
    out = CohortSums(np.zeros(config.C, dtype=np.int64), np.zeros((config.C, config.B), dtype=np.int64),
                     np.zeros((config.C, config.B, config.B), dtype=np.int64),
                     np.zeros((config.C, config.d), dtype=np.int64),
                     np.bincount(reports.sum(axis=1, dtype=np.int64), minlength=config.B + 1))
    for c in range(config.C):
        rows = cohorts == c
        y = reports[rows].astype(np.float32)          # exact: every entry of Y^T Y is an integer below 2^24
        out.n[c] = y.shape[0]
        out.ones[c] = y.sum(axis=0)
        out.pairs[c] = np.rint(y.T @ y)
        out.support[c] = np.asarray(support)[rows].sum(axis=0, dtype=np.int64)
    return out


# ---------------------------------------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class NullReference:
    """What a genuine report shows under the uniform prior of the public dictionary."""
    bit_mean: np.ndarray        # (C, B) P(reported bit = 1)
    support_mean: np.ndarray    # (C, d) P(report supports the item)


@lru_cache(maxsize=16)
def null_reference(config: RapporConfig) -> NullReference:
    enc = rappor.encoding(config)
    _, p0, delta = config.effective
    bit_mean = p0 + delta * enc.A.sum(axis=1) / config.d
    support_mean = np.stack([rappor.item_support_reference(enc, c).mean(axis=0) for c in range(config.C)])
    for array in (bit_mean, support_mean):
        array.setflags(write=False)
    return NullReference(bit_mean, support_mean)


def _z(observed, expected, variance):
    return (observed - expected) / np.sqrt(np.maximum(variance, 1e-12))


def bit_excess(sums: CohortSums, config: RapporConfig) -> np.ndarray:
    """(C, B) z of every Bloom position's one-count in its own cohort."""
    mean = null_reference(config).bit_mean
    n = sums.n[:, None]
    return _z(sums.ones, n * mean, n * mean * (1 - mean))


def item_excess(sums: CohortSums, config: RapporConfig) -> np.ndarray:
    """(d,) z of every item's support count, summed over cohorts."""
    mean = null_reference(config).support_mean
    n = sums.n[:, None]
    return _z(sums.support.sum(axis=0), (n * mean).sum(axis=0), (n * mean * (1 - mean)).sum(axis=0))


def item_bit_excess(sums: CohortSums, config: RapporConfig) -> np.ndarray:
    """(d,) z of the one-counts of every item's Bloom positions, summed over positions and cohorts. A second
    cross-cohort statistic, for comparison with item_excess; no method uses it."""
    a = rappor.encoding(config).A.astype(np.float64)
    mean = null_reference(config).bit_mean
    n = sums.n[:, None]
    excess = np.einsum('cxi,ci->x', a, sums.ones - n * mean)
    variance = np.einsum('cxi,ci->x', a, n * mean * (1 - mean))
    return _z(excess, 0.0, variance)


def top_candidates(z, count: int) -> np.ndarray:
    """Indices of the `count` largest z, kept only where z > 0 (as features.py), largest first."""
    z = np.asarray(z, dtype=np.float64)
    order = np.argsort(-z, kind='stable')[:count]
    return order[z[order] > 0]


# ---------------------------------------------------------------------------------------------------------
# Relationship estimation
# ---------------------------------------------------------------------------------------------------------

def relation_matrix(sums: CohortSums, cohort: int, relation: str, config: RapporConfig) -> np.ndarray:
    """E1, E2 or E3 of one cohort with a zero diagonal, from the cohort's sums (zero with fewer than two
    reports). Equal to the rappor_correction matrices of the same reports off the diagonal."""
    n = int(sums.n[cohort])
    if n < 2:
        return np.zeros((config.B, config.B))
    ones, pairs = sums.ones[cohort].astype(np.float64), sums.pairs[cohort].astype(np.float64)
    if relation == 'E1':
        matrix = (pairs - np.outer(ones, ones) / n) / (n - 1)
    elif relation in ('E2', 'E3'):
        p0 = config.effective.p0
        matrix = (pairs - p0 * (ones[:, None] + ones[None, :]) + n * p0 ** 2) / n
        if relation == 'E3':
            matrix = matrix * RC.compatibility(config).M[cohort]
    else:
        raise ValueError(f"Unknown relationship estimate: {relation}")
    np.fill_diagonal(matrix, 0.0)
    return matrix


def leading_vector(matrix, tolerance: float = 1e-9):
    """(v, largest eigenvalue, eigengap, status) of a symmetric matrix; v has a non-negative sum (features.py).
    status: 'ok'; 'empty' (fewer than two rows: v = 0); 'zero_matrix' (v = 0); 'degenerate' (the largest
    eigenvalue is not separated from the second: v is an arbitrary direction of an eigenspace)."""
    matrix = np.asarray(matrix, dtype=np.float64)
    size = matrix.shape[0]
    if size < 2:
        return np.zeros(size), np.nan, np.nan, 'empty'
    values, vectors = np.linalg.eigh(matrix)
    scale = float(np.abs(values).max())
    if scale <= tolerance:
        return np.zeros(size), 0.0, 0.0, 'zero_matrix'
    v = vectors[:, -1]
    if v.sum() < 0:
        v = -v
    gap = float(values[-1] - values[-2])
    return v, float(values[-1]), gap, 'degenerate' if gap <= tolerance * scale else 'ok'


# ---------------------------------------------------------------------------------------------------------
# The target block of one method
# ---------------------------------------------------------------------------------------------------------

@dataclass
class Block:
    """The pattern a method scores reports against."""
    weights: np.ndarray                       # (C, B) position weights, zero outside the candidates
    positions: np.ndarray                     # (C, B) bool, candidate positions
    items: Optional[np.ndarray] = None        # candidate items (item selection), largest excess first
    item_weights: Optional[np.ndarray] = None  # their weights u (item coordinates and F6)
    eig_max: np.ndarray = field(default_factory=lambda: np.zeros(0))    # per matrix: C values, or one
    eigengap: np.ndarray = field(default_factory=lambda: np.zeros(0))
    status: tuple = ()


class Fit:
    """Candidates and matrices of one set of reports (its CohortSums), shared by the methods."""

    def __init__(self, sums: CohortSums, config: RapporConfig, item_candidates: int = ITEM_CANDIDATES,
                 bit_candidates: Optional[int] = None):
        self.sums, self.config = sums, config
        self.item_candidates = item_candidates
        self.bit_candidates = bit_candidates if bit_candidates is not None else item_candidates * config.h
        self._matrices, self._selected = {}, {}

    def matrix(self, relation: str, cohort: int) -> np.ndarray:
        key = (relation, cohort)
        if key not in self._matrices:
            self._matrices[key] = relation_matrix(self.sums, cohort, relation, self.config)
        return self._matrices[key]

    def selected(self, selection: str):
        """bit_excess: (z (C, B), list of candidate positions per cohort); item selections: (z (d,), items)."""
        if selection not in self._selected:
            if selection == 'bit_excess':
                z = bit_excess(self.sums, self.config)
                picked = [top_candidates(z[c], self.bit_candidates) for c in range(self.config.C)]
            elif selection == 'item_excess':
                z = item_excess(self.sums, self.config)
                picked = top_candidates(z, self.item_candidates)
            elif selection == 'item_bit_excess':
                z = item_bit_excess(self.sums, self.config)
                picked = top_candidates(z, self.item_candidates)
            else:
                raise ValueError(f"Unknown candidate selection: {selection}")
            self._selected[selection] = (z, picked)
        return self._selected[selection]

    def block(self, method: str) -> Block:
        selection, relation, pooling = ALL_METHODS[method]
        config, sums = self.config, self.sums
        weights = np.zeros((config.C, config.B))
        positions = np.zeros((config.C, config.B), dtype=bool)
        z, picked = self.selected(selection)
        if selection == 'bit_excess':
            items, encoded = None, None
            for c in range(config.C):
                positions[c, picked[c]] = True
        else:
            items = picked
            encoded = rappor.encoding(config).A[:, items, :].astype(np.float64)        # (C, k, B)
            positions = encoded.any(axis=1)

        if pooling == 'item':
            if selection == 'bit_excess':
                raise ValueError('item coordinates need an item selection')
            if relation == 'marginal':
                u = z[items] / max(np.linalg.norm(z[items]), 1e-12) if len(items) else np.zeros(0)
                eig_max, gap, status = np.nan, np.nan, 'ok' if len(items) else 'empty'
            else:
                share = sums.n / max(sums.total, 1)
                pooled = sum(share[c] * encoded[c] @ self.matrix(relation, c) @ encoded[c].T
                             for c in range(config.C))
                u, eig_max, gap, status = leading_vector(pooled)
            weights = np.einsum('ckb,k->cb', encoded, u)
            return Block(weights, positions, items, u, np.array([eig_max]), np.array([gap]), (status,))

        eig_max, gap, status = np.full(config.C, np.nan), np.full(config.C, np.nan), []
        for c in range(config.C):
            where = np.flatnonzero(positions[c])
            v, eig_max[c], gap[c], state = leading_vector(self.matrix(relation, c)[np.ix_(where, where)])
            weights[c, where] = v
            status.append(state)
        return Block(weights, positions, items, None, eig_max, gap, tuple(status))


# ---------------------------------------------------------------------------------------------------------
# Scoring reports
# ---------------------------------------------------------------------------------------------------------

@dataclass
class Scorer:
    weights: np.ndarray      # (C, B)
    centre: np.ndarray       # (C, B) mean report of the cohort in the fitting reports
    scale: np.ndarray        # (C,) sd of the projection in the fitting reports; 0 = no block in the cohort
    positive: np.ndarray     # (C, B) positive part of the weights
    mass: np.ndarray         # (C,) its sum


def fit_scorer(sums: CohortSums, block: Block) -> Scorer:
    n = np.maximum(sums.n, 1)[:, None].astype(np.float64)
    centre = sums.ones / n
    covariance = sums.pairs / n[:, :, None] - centre[:, :, None] * centre[:, None, :]
    variance = np.einsum('ci,cij,cj->c', block.weights, covariance, block.weights)
    scale = np.sqrt(np.maximum(variance, 0.0))
    scale[sums.n < 2] = 0.0
    positive = np.clip(block.weights, 0.0, None)
    return Scorer(block.weights, centre, scale, positive, positive.sum(axis=1))


def score_reports(reports, cohorts, scorer: Scorer) -> np.ndarray:
    """(n, 2): block_projection, block_overlap of every report. Zero where the cohort has no block."""
    reports, cohorts = np.asarray(reports, dtype=np.float64), np.asarray(cohorts, dtype=np.int64)
    out = np.zeros((reports.shape[0], 2))
    w, centre = scorer.weights[cohorts], scorer.centre[cohorts]
    scale, mass = scorer.scale[cohorts], scorer.mass[cohorts]
    projection = np.einsum('nb,nb->n', reports - centre, w)
    overlap = np.einsum('nb,nb->n', reports, scorer.positive[cohorts])
    np.divide(projection, scale, out=out[:, 0], where=scale > 1e-12)
    np.divide(overlap, mass, out=out[:, 1], where=mass > 1e-12)
    return out


def one_deviation(bit_count, mean: float, variance: float) -> np.ndarray:
    return np.abs(np.asarray(bit_count, dtype=np.float64) - mean) / np.sqrt(max(variance, 1e-12))


def excess_share(bit_count, bit_counts, reference_pmf) -> np.ndarray:
    """Share of the reports counted in bit_counts (B + 1 histogram) that have the report's one-count K, minus
    the reference PMF at K."""
    k = np.asarray(bit_count, dtype=np.int64)
    total = max(int(np.sum(bit_counts)), 1)
    return np.asarray(bit_counts, dtype=np.float64)[k] / total - np.asarray(reference_pmf, dtype=np.float64)[k]


# ---------------------------------------------------------------------------------------------------------
# All features of a run
# ---------------------------------------------------------------------------------------------------------

@dataclass
class RunFeatures:
    block: dict                    # method -> (n, 2) block_projection, block_overlap
    one_deviation: np.ndarray      # (n,)
    excess_share: np.ndarray       # (n,)
    fits: list                     # the Fit objects: one (in sample) or one per fold
    fold: Optional[np.ndarray] = None       # (n,) fold of every report (cross-fitted only)

    def blocks(self, method: str) -> list:
        return [fit.block(method) for fit in self.fits]

    def matrix(self, method: str) -> np.ndarray:
        """(n, 4) in the order of FEATURES."""
        return np.column_stack([self.block[method], self.one_deviation, self.excess_share])


def assign_folds(cohorts, folds: int, rng: np.random.Generator) -> np.ndarray:
    """A fold in 0 .. folds - 1 for every report; every cohort is spread evenly over the folds."""
    cohorts = np.asarray(cohorts, dtype=np.int64)
    out = np.empty(len(cohorts), dtype=np.int64)
    for c in np.unique(cohorts):
        rows = np.flatnonzero(cohorts == c)
        out[rng.permutation(rows)] = (np.arange(len(rows)) + rng.integers(folds)) % folds
    return out


def extract_features(reports, cohorts, config: RapporConfig, bit_count_pmf, bit_count_mean: float,
                     bit_count_var: float, methods=tuple(METHODS), folds: int = 0, seed=0,
                     item_candidates: int = ITEM_CANDIDATES, bit_candidates: Optional[int] = None):
    """(in-sample RunFeatures, cross-fitted RunFeatures or None) of one run, from detector-visible data.

    reports (n x B, 0/1), cohorts (n,), the public configuration and the public-dictionary reference of the
    one-count K (VisibleData.bit_count_pmf / _mean / _var). folds >= 2 adds the cross-fitted features; the
    folds come from the stream (seed, 'cross_fit_folds').
    """
    reports, cohorts = np.asarray(reports), np.asarray(cohorts, dtype=np.int64)
    support = rappor.item_support(reports, cohorts, rappor.encoding(config))
    k = reports.sum(axis=1, dtype=np.int64)
    deviation = one_deviation(k, bit_count_mean, bit_count_var)
    total = cohort_sums(reports, cohorts, support, config)

    fit = Fit(total, config, item_candidates, bit_candidates)
    in_sample = RunFeatures(
        block={m: score_reports(reports, cohorts, fit_scorer(total, fit.block(m))) for m in methods},
        one_deviation=deviation, excess_share=excess_share(k, total.bit_counts, bit_count_pmf), fits=[fit])
    if folds < 2:
        return in_sample, None

    fold = assign_folds(cohorts, folds, stream(seed, 'cross_fit_folds'))
    block = {m: np.zeros((len(reports), 2)) for m in methods}
    share, fits = np.zeros(len(reports)), []
    for f in range(folds):
        rows = fold == f
        fitted = total - cohort_sums(reports[rows], cohorts[rows], support[rows], config)
        fit = Fit(fitted, config, item_candidates, bit_candidates)
        fits.append(fit)
        for m in methods:
            block[m][rows] = score_reports(reports[rows], cohorts[rows], fit_scorer(fitted, fit.block(m)))
        share[rows] = excess_share(k[rows], fitted.bit_counts, bit_count_pmf)
    return in_sample, RunFeatures(block=block, one_deviation=deviation, excess_share=share, fits=fits, fold=fold)
