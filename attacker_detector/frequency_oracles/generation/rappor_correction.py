"""Correction of protocol-induced co-occurrence in Bloom-filter RAPPOR (stage 2, experimental).

Question: is there a second-moment matrix of the reported bits whose expectation is zero for genuine reports
and that still carries what coordinated fake users do? Everything is computed per cohort; Bloom positions of
different cohorts are never put in one matrix, because their encodings differ.

compatibility(config): G_c = A_c^T A_c and M_c, the pairs of positions no single dictionary item activates
    together ("eligible" pairs). Cached per complete configuration.
Five matrices of one cohort's reports Y (n_c x B):
    E1  ordinary empirical covariance, centred at the cohort's own mean, / (n_c - 1)
    E2  background-centred second moment, Z = Y - p0, Z^T Z / n_c
    E3  deterministic compatibility correction, M_c * E2 (elementwise)
    E4  randomized compatibility correction, each user's product of an eligible pair kept with probability
        0.75 and reweighted by 1 / 0.75
    E5  the same with probability 0.50
    E2 to E5 are background-centred second moments, not covariance matrices. For a genuine report
    E[(Y_i - p0)(Y_j - p0) | item] = delta^2 b_i b_j, which is zero on every eligible pair, so E3, E4 and E5
    have expectation zero entry by entry.
second_moment_matrices: the five matrices of every cohort from detector-visible data only (reports, cohort
    identifiers, public configuration).
spectral_summary, pair_set_metrics, residual_summary: what the validation measures on a matrix.
permuted_run, budget_matched_controls, target_positions, target_pair_groups: validation helpers. The last two
    use the true target set and exist for diagnosis only; no matrix above takes them.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .rappor_run import RapporRun, VisibleData, stream
from ..protocols import rappor
from ..protocols.rappor import RapporConfig

METHODS = ('E1', 'E2', 'E3', 'E4', 'E5')
RETENTION = {'E4': 0.75, 'E5': 0.50}
METHOD_LABEL = {
    'E1': 'E1 empirical covariance',
    'E2': 'E2 background-centred second moment',
    'E3': 'E3 compatibility correction',
    'E4': 'E4 randomized correction, π = 0.75',
    'E5': 'E5 randomized correction, π = 0.50',
}


# ---------------------------------------------------------------------------------------------------------
# Compatibility matrix
# ---------------------------------------------------------------------------------------------------------

class Compatibility:
    """G[c] = A_c^T A_c (int64): how many dictionary items activate both positions.
    M[c, i, j] = 1 if i != j and G[c, i, j] == 0: no single item activates i and j together."""

    def __init__(self, config: RapporConfig):
        enc = rappor.encoding(config)
        a = enc.A.astype(np.int64)
        self.config = config
        self.G = np.einsum('cxi,cxj->cij', a, a)
        off_diagonal = ~np.eye(config.B, dtype=bool)
        self.M = ((self.G == 0) & off_diagonal[None]).astype(np.uint8)
        self.all_pairs = np.triu_indices(config.B, 1)
        self._pairs = [tuple(np.nonzero(np.triu(self.M[c], 1))) for c in range(config.C)]
        for array in (self.G, self.M):
            array.setflags(write=False)

    def pairs(self, cohort: int):
        """(i, j) with i < j of the eligible unordered pairs of a cohort."""
        return self._pairs[cohort]

    def eligible_pair_count(self, cohort: int) -> int:
        return len(self._pairs[cohort][0])

    def compatible_mask(self, cohort: int) -> np.ndarray:
        """Off-diagonal pairs some item activates together (the complement of M off the diagonal)."""
        return (self.G[cohort] > 0) & ~np.eye(self.config.B, dtype=bool)


@lru_cache(maxsize=16)
def compatibility(config: RapporConfig) -> Compatibility:
    """Compatibility matrices of a configuration; the key is the complete configuration (hash key included)."""
    return Compatibility(config)


def check_compatibility(comp: Compatibility) -> dict:
    """Structural checks of M against the public dictionary, per cohort. Every flag must be True."""
    config = comp.config
    enc = rappor.encoding(config)
    out = []
    for c in range(config.C):
        m, a = comp.M[c].astype(np.int64), enc.A[c].astype(np.int64)
        # sum over items of M * outer(b, b): zero iff no retained pair is activated by any item
        jointly_active = int(np.einsum('ij,xi,xj->', m, a, a))
        per_item_zero = all(not (m * np.outer(b, b)).any() for b in a)
        stage1 = enc.cohort_statistics(c)
        out.append({
            'cohort': c,
            'symmetric': bool((m == m.T).all()),
            'zero_diagonal': bool((np.diag(m) == 0).all()),
            'binary': bool(np.isin(m, (0, 1)).all()),
            'retained_pairs_incompatible_with_every_item': jointly_active == 0 and per_item_zero,
            'eligible_pairs': comp.eligible_pair_count(c),
            'compatible_pairs': int(comp.compatible_mask(c).sum() // 2),
            'stage1_never_jointly_activated': stage1['bit_pairs_never_jointly_activated'],
            'stage1_jointly_activated': stage1['bit_pairs_jointly_activated_by_an_item'],
            'matches_stage1': (comp.eligible_pair_count(c) == stage1['bit_pairs_never_jointly_activated']
                               and int(comp.compatible_mask(c).sum() // 2)
                               == stage1['bit_pairs_jointly_activated_by_an_item']),
        })
    return out


# ---------------------------------------------------------------------------------------------------------
# The five matrices of one cohort
# ---------------------------------------------------------------------------------------------------------

def empirical_covariance(reports) -> np.ndarray:
    """E1: covariance of the reported bits around the cohort's own mean, / (n - 1). NaN with fewer than two
    reports."""
    y = np.asarray(reports, dtype=np.float64)
    if y.shape[0] < 2:
        return np.full((y.shape[1], y.shape[1]), np.nan)
    centred = y - y.mean(axis=0)
    return centred.T @ centred / (y.shape[0] - 1)


def background_second_moment(reports, p0: float) -> np.ndarray:
    """E2: Z^T Z / n with Z = Y - p0. NaN with no report."""
    y = np.asarray(reports, dtype=np.float64)
    if y.shape[0] == 0:
        return np.full((y.shape[1], y.shape[1]), np.nan)
    z = y - p0
    return z.T @ z / y.shape[0]


def compatibility_corrected(second_moment, mask) -> np.ndarray:
    """E3: the eligible entries of E2, M * E2 (elementwise)."""
    return np.asarray(mask, dtype=np.float64) * np.asarray(second_moment, dtype=np.float64)


def zero_diagonal(matrix) -> np.ndarray:
    out = np.array(matrix, dtype=np.float64, copy=True)
    np.fill_diagonal(out, 0.0)
    return out


def matrix_from_pairs(values, pairs, bloom_bits: int) -> np.ndarray:
    """Symmetric B x B matrix with `values` on the unordered pairs and zero elsewhere."""
    out = np.zeros((bloom_bits, bloom_bits))
    out[pairs[0], pairs[1]] = values
    out[pairs[1], pairs[0]] = values
    return out


def randomized_pair_sums(variants, pairs, pi: float, rng: np.random.Generator, chunk_rows: int = 256,
                         squares: bool = False):
    """Sums over users of (D_u,ij / pi) * Z_u,i * Z_u,j for the unordered pairs (i, j) of `pairs`.

    D_u,ij ~ Bernoulli(pi), one draw per user and unordered pair (so D_u,ij = D_u,ji), independent of the
    reports. Retention is applied to the centred product; no reported bit is zeroed before centring.

    variants: list of (Z, groups). Z (n x B) are centred reports of the same n users in the same row order;
        groups (G x n, bool) are sub-populations to sum over. Every variant uses the same retention draws, so
        a variant that differs from another only in some rows (budget-matched controls) is a paired comparison.
    Rows are processed in chunks of chunk_rows; a chunk holds chunk_rows x len(pairs) values.
    Returns a list of (G x P) arrays, and with squares=True also the sums of ((D / pi) Z_i Z_j)^2.
    """
    if not 0.0 < pi <= 1.0:
        raise ValueError(f"retention probability must lie in (0, 1], got {pi}")
    iu, ju = pairs
    n, n_pairs = variants[0][0].shape[0], len(iu)
    sums = [np.zeros((np.atleast_2d(g).shape[0], n_pairs)) for _, g in variants]
    square_sums = [np.zeros_like(s) for s in sums]
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        keep = rng.random((stop - start, n_pairs), dtype=np.float32) < pi
        for v, (z, groups) in enumerate(variants):
            g = np.atleast_2d(groups)[:, start:stop]
            rows = np.flatnonzero(g.any(axis=0))
            if not len(rows):
                continue
            zc = np.asarray(z[start:stop], dtype=np.float32)[rows]
            product = zc[:, iu] * zc[:, ju]
            kept = np.where(keep[rows], product, np.float32(0))
            weights = g[:, rows].astype(np.float32)
            sums[v] += weights @ kept
            if squares:
                square_sums[v] += weights @ (kept * product)
    sums = [s / pi for s in sums]
    if squares:
        return sums, [q / pi ** 2 for q in square_sums]
    return sums


def randomized_corrected(reports, p0: float, pairs, pi: float, rng: np.random.Generator,
                         chunk_rows: int = 256) -> np.ndarray:
    """E4 / E5 of one cohort: M * (sum over users of (D / pi) Z_i Z_j) / n, n the whole cohort."""
    y = np.asarray(reports)
    n, bloom_bits = y.shape
    if n == 0:
        return np.full((bloom_bits, bloom_bits), np.nan)
    z = y.astype(np.float32) - np.float32(p0)
    sums, = randomized_pair_sums([(z, np.ones((1, n), dtype=bool))], pairs, pi, rng, chunk_rows)
    return matrix_from_pairs(sums[0] / n, pairs, bloom_bits)


def retention_stream(seed, method: str, cohort: int) -> np.random.Generator:
    """The retention draws of one method in one cohort: an own named stream."""
    return stream(seed, 'retention', method, cohort)


def cohort_matrices(reports, p0: float, comp: Compatibility, cohort: int, seed, methods=METHODS,
                    chunk_rows: int = 256) -> dict:
    """The requested matrices of one cohort's reports. E1 and E2 keep their diagonal."""
    out = {}
    second = background_second_moment(reports, p0) if {'E2', 'E3'} & set(methods) else None
    for method in methods:
        if method == 'E1':
            out[method] = empirical_covariance(reports)
        elif method == 'E2':
            out[method] = second
        elif method == 'E3':
            out[method] = compatibility_corrected(second, comp.M[cohort])
        elif method in RETENTION:
            out[method] = randomized_corrected(reports, p0, comp.pairs(cohort), RETENTION[method],
                                               retention_stream(seed, method, cohort), chunk_rows)
        else:
            raise ValueError(f"Unknown method: {method}")
    return out


def second_moment_matrices(reports, cohorts, config: RapporConfig, seed=0, methods=METHODS,
                           chunk_rows: int = 256) -> dict:
    """method -> (C x B x B) matrices from detector-visible data: the reports, the cohort identifiers and the
    public configuration. Each cohort is processed on its own rows only; an empty cohort gives NaN."""
    reports, cohorts = np.asarray(reports), np.asarray(cohorts, dtype=np.int64)
    comp = compatibility(config)
    p0 = config.effective.p0
    out = {m: np.full((config.C, config.B, config.B), np.nan) for m in methods}
    for c in range(config.C):
        matrices = cohort_matrices(reports[cohorts == c], p0, comp, c, seed, methods, chunk_rows)
        for method, matrix in matrices.items():
            out[method][c] = matrix
    return out


# ---------------------------------------------------------------------------------------------------------
# Measurements on a matrix
# ---------------------------------------------------------------------------------------------------------

def _largest_and_radius(matrix):
    values = np.linalg.eigvalsh(matrix)
    return float(values[-1]), float(np.abs(values).max())


def pair_set_metrics(matrix, mask) -> dict:
    """The seven measurements of section 4 on the off-diagonal pairs selected by a symmetric boolean mask.
    Entry statistics use the selected entries only; the eigenvalues are those of the matrix with every other
    entry (and the diagonal) set to zero. An empty selection or a NaN matrix gives NaN."""
    matrix, mask = np.asarray(matrix, dtype=np.float64), np.asarray(mask, dtype=bool)
    names = ('mean', 'mean_abs', 'rms', 'max_abs', 'frobenius', 'eig_max', 'spectral_radius')
    if not mask.any() or not np.isfinite(matrix).all():
        return dict.fromkeys(names, np.nan)
    values = matrix[mask]
    eig_max, radius = _largest_and_radius(np.where(mask, matrix, 0.0))
    return {'mean': float(values.mean()), 'mean_abs': float(np.abs(values).mean()),
            'rms': float(np.sqrt((values ** 2).mean())), 'max_abs': float(np.abs(values).max()),
            'frobenius': float(np.sqrt((values ** 2).sum())), 'eig_max': eig_max, 'spectral_radius': radius}


def spectral_summary(matrix, target_positions=None, tolerance: float = 1e-9) -> dict:
    """Eigenvalues of a symmetric (possibly indefinite) matrix and, for diagnosis, how its leading eigenvector
    (largest algebraic eigenvalue) sits on the target positions.

    status: 'ok'; 'undefined' (NaN matrix); 'zero_matrix'; 'degenerate' (the largest eigenvalue is not
    separated from the second: the eigenvector is an arbitrary direction of an eigenspace); 'empty_target'.
    alignment and target_energy are NaN unless status is 'ok'.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    bloom_bits = matrix.shape[0]
    out = dict(eig_max=np.nan, eig_second=np.nan, eigengap=np.nan, spectral_radius=np.nan, frobenius=np.nan,
               alignment=np.nan, target_energy=np.nan, target_reference=np.nan, target_size=np.nan,
               status='undefined')
    if target_positions is not None:
        positions = np.unique(np.asarray(target_positions, dtype=np.int64))
        out['target_size'] = len(positions)
        out['target_reference'] = len(positions) / bloom_bits
    if not np.isfinite(matrix).all():
        return out
    values, vectors = np.linalg.eigh(matrix)
    out.update(eig_max=float(values[-1]), eig_second=float(values[-2]) if bloom_bits > 1 else np.nan,
               eigengap=float(values[-1] - values[-2]) if bloom_bits > 1 else np.nan,
               spectral_radius=float(np.abs(values).max()), frobenius=float(np.sqrt((matrix ** 2).sum())))
    scale = float(np.abs(values).max())
    if scale <= tolerance:
        out['status'] = 'zero_matrix'
    elif bloom_bits > 1 and out['eigengap'] <= tolerance * scale:
        out['status'] = 'degenerate'
    elif target_positions is None:
        out['status'] = 'ok'
    elif len(positions) == 0:
        out['status'] = 'empty_target'
    else:
        v = vectors[:, -1]
        indicator = np.zeros(bloom_bits)
        indicator[positions] = 1.0
        out['alignment'] = float(abs(v @ indicator) / (np.linalg.norm(v) * np.linalg.norm(indicator)))
        out['target_energy'] = float((v[positions] ** 2).sum() / (v ** 2).sum())
        out['status'] = 'ok'
    return out


def residual_summary(values) -> dict:
    """Mean, mean absolute value, RMS and variance of the entries of one group of unordered pairs."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        return dict(mean=np.nan, mean_abs=np.nan, rms=np.nan, variance=np.nan, pairs=int(values.size))
    return dict(mean=float(values.mean()), mean_abs=float(np.abs(values).mean()),
                rms=float(np.sqrt((values ** 2).mean())), variance=float(values.var()), pairs=int(values.size))


# ---------------------------------------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------------------------------------

@dataclass
class RowTruth:
    """Ground truth per row, in the same (permuted) row order as the visible data. Diagnostics only."""
    labels: np.ndarray            # 1 = fake user
    items: np.ndarray             # genuine item, -1 for a fake user
    budgets: np.ndarray           # one-bit budget of a fake report, -1 for a genuine user
    fake_index: np.ndarray        # row of the fake user in the run's per-fake arrays, -1 for a genuine user
    original_row: np.ndarray      # row in the stored run


def permuted_run(run: RapporRun, rng: np.random.Generator):
    """(VisibleData, RowTruth) of a stored run with its complete rows in a random order.

    The generator stores the fake users in the last m rows. One permutation is applied to the reports, the
    cohort identifiers and every per-row ground-truth array before anything is computed from them, so no
    result can depend on that layout.
    """
    v, t = run.visible, run.truth
    total = len(t.labels)
    order = rng.permutation(total)
    fake_index = np.full(total, -1, dtype=np.int64)
    budgets = np.full(total, -1, dtype=np.int64)
    fake_rows = np.flatnonzero(t.labels == 1)
    fake_index[fake_rows] = np.arange(len(fake_rows))
    budgets[fake_rows] = t.budgets
    visible = VisibleData(reports=v.reports[order], cohorts=v.cohorts[order], A=v.A, parameters=v.parameters,
                          p0=v.p0, p1=v.p1, bit_count_pmf=v.bit_count_pmf, bit_count_mean=v.bit_count_mean,
                          bit_count_var=v.bit_count_var)
    truth = RowTruth(labels=t.labels[order], items=t.items[order], budgets=budgets[order],
                     fake_index=fake_index[order], original_row=order)
    return visible, truth


def budget_matched_controls(reports, rng: np.random.Generator) -> np.ndarray:
    """For every report a control with the same number of one bits K, placed uniformly at random without
    replacement among the B positions. No target is involved; the input is not modified."""
    reports = np.asarray(reports)
    ones = reports.sum(axis=1, dtype=np.int64)
    base = (np.arange(reports.shape[1])[None, :] < ones[:, None]).astype(np.uint8)
    return rng.permuted(base, axis=1)


def target_positions(config: RapporConfig, targets, cohort: int) -> np.ndarray:
    """T_c: Bloom positions of the target items in a cohort. Needs the true target set: diagnosis only."""
    targets = np.asarray(targets, dtype=np.int64)
    if targets.size == 0:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(rappor.encoding(config).A[cohort, targets].any(axis=0))


def target_pair_groups(comp: Compatibility, cohort: int, positions) -> dict:
    """Indices into comp.pairs(cohort) of the eligible pairs with both (A), exactly one (B) or no (C) position
    in the target positions. Diagnosis only."""
    iu, ju = comp.pairs(cohort)
    in_target = np.zeros(comp.config.B, dtype=bool)
    in_target[np.asarray(positions, dtype=np.int64)] = True
    count = in_target[iu].astype(np.int64) + in_target[ju]
    return {'A': np.flatnonzero(count == 2), 'B': np.flatnonzero(count == 1), 'C': np.flatnonzero(count == 0)}
