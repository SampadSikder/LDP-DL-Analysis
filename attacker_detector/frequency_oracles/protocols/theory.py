"""Protocol constants and the theoretical genuine report of the frequency oracles.

Every p / q / g / c value of OUE, OLH and HST used in the project comes from this file.

oue_params, olh_params, hst_params: constants of one protocol at a privacy budget epsilon.
support_probabilities: (p, q), the chance a genuine report supports the user's own item / any other item.
expected_ones, p_binomial: mean and per-item rate of a genuine user's supported-item count.
estimator: (A, B) of the unbiased frequency estimate f_v = A * C_v / n - B.
construct_omega: distribution of a genuine user's supported-item count, Binomial(domain, p_binomial).

Bloom-filter RAPPOR (parameters f, p, q instead of epsilon; see protocols/rappor.py):
rappor_params: effective rates (p1, p0, delta) of one reported bit after PRR and IRR.
rappor_bit_count_pmf, rappor_bit_count_moments: number of one bits K of a genuine report whose item activates
    a distinct Bloom positions, K = Binomial(a, p1) + Binomial(B - a, p0).
rappor_bit_count_mixture: the same over a prior on a (within-item hash collisions), with total variance.
rappor_item_support_probability: chance that a genuine report contains every Bloom position of another item.
rappor_pair_moment: E[(Y_i - p0)(Y_j - p0)] of a genuine report for two distinct positions, delta^2 b_i b_j.
rappor_budget_pair_moment: the same moment for a report with K one bits placed uniformly at random.
rappor_retention_variance: variance of a product kept with probability pi and reweighted by 1 / pi.
rappor_epsilon: privacy bound of one report from the native parameters, h * log(p1 (1 - p0) / (p0 (1 - p1))).
rappor_max_epsilon: largest bound a fixed (f, h) can reach, 2 h log((2 - f) / f) (IRR with p = 0, q = 1).
rappor_irr_for_epsilon: the symmetric IRR (p, q = 1 - p) that reaches a requested epsilon under fixed (f, h);
    raises InfeasibleEpsilon above rappor_max_epsilon (probabilities are never clipped, f is never changed).
"""

import math
from typing import NamedTuple

import numpy as np
from scipy.stats import binom

OLH_LABELS = ('OLH', 'OLH_User', 'OLH_Server')
HST_LABELS = ('HST', 'HST_User', 'HST_Server')


class OUEParams(NamedTuple):
    p: float          
    q: float          


class OLHParams(NamedTuple):
    g: int          
    p: float         
    q_report: float   
    q_support: float  


class HSTParams(NamedTuple):
    c: float          # magnitude of a report, y = +-c
    p_keep: float     # the sign of s_i(v) is kept
    p_support: float 


class RapporParams(NamedTuple):
    p1: float         # a bit that is set in the Bloom filter is reported as 1
    p0: float         # a bit that is not set in the Bloom filter is reported as 1
    delta: float      # p1 - p0


class InfeasibleEpsilon(ValueError):
    """A requested epsilon lies above what Bloom-filter RAPPOR reaches with the fixed f and h."""


def protocol_family(protocol: str) -> str:
    """'OUE', 'OLH' or 'HST' for a protocol label (OLH_User, HST_Server, ...)."""
    if protocol == 'OUE':
        return 'OUE'
    if protocol in OLH_LABELS:
        return 'OLH'
    if protocol in HST_LABELS:
        return 'HST'
    raise ValueError(f"Unknown protocol: {protocol}")


def oue_params(epsilon: float) -> OUEParams:
    return OUEParams(p=0.5, q=1 / (math.exp(epsilon) + 1))


def olh_params(epsilon: float, g: int | None = None) -> OLHParams:
    e = math.exp(epsilon)
    if g is None:
        g = round(e) + 1
    elif not isinstance(g, (int, np.integer)) or g < 2:
        raise ValueError("OLH requires an integer bucket count g >= 2")
    g = int(g)
    denominator = e + g - 1
    return OLHParams(g=g, p=e / denominator, q_report=1.0 / denominator, q_support=1.0 / g)


def hst_params(epsilon: float) -> HSTParams:
    return HSTParams(c=(math.exp(epsilon) + 1) / (math.exp(epsilon) - 1),
                     p_keep=math.exp(epsilon) / (math.exp(epsilon) + 1),
                     p_support=0.5)


def support_probabilities(protocol: str, epsilon: float, *, g: int | None = None):
    """True and unrelated item support rates for OUE/OLH, symmetric sign reference for HST."""
    family = protocol_family(protocol)
    if family == 'OUE':
        return tuple(oue_params(epsilon))
    if family == 'OLH':
        olh = olh_params(epsilon, g)
        return olh.p, olh.q_support
    hst = hst_params(epsilon)
    return hst.p_support, hst.p_support


def expected_ones(protocol: str, epsilon: float, domain: int, *, g: int | None = None) -> float:
    """Expected number of items a genuine report supports: p + (domain - 1) q."""
    p, q = support_probabilities(protocol, epsilon, g=g)
    return p + (domain - 1) * q


def p_binomial(protocol: str, epsilon: float, domain: int, *, g: int | None = None) -> float:
    """Per-item support rate of a genuine report, (p + (domain - 1) q) / domain."""
    return expected_ones(protocol, epsilon, domain, g=g) / domain


def estimator(protocol: str, epsilon: float, *, g: int | None = None):
    """(A, B) with f_v(S) = A * C_v(S) / |S| - B, where C_v(S) = sum over users in S of the
    support matrix column v."""
    family = protocol_family(protocol)
    if family == 'OUE':
        p, q = oue_params(epsilon)
        return 1.0 / (p - q), q / (p - q)
    if family == 'OLH':
        g, p, _, _ = olh_params(epsilon, g)
        return g / (p * g - 1), 1.0 / (p * g - 1)
    return 1.0, 0.0          # support = y * s, already unbiased per user


def construct_omega(epsilon: float, domain: int, perturb_method: str, *, g: int | None = None) -> np.ndarray:
    """Theoretical distribution of a genuine user's supported-item count k = 0 .. domain - 1:
    Binomial(domain, p_binomial), normalised over that range.

    perturb_method: 'OUE', 'OLH' / 'OLH_User' / 'OLH_Server', 'HST_User' / 'HST_Server'.
    """
    p_bin = np.clip(p_binomial(perturb_method, epsilon, domain, g=g), 0.0, 1.0)
    k = np.arange(domain)
    pdf = binom.pmf(k, domain, p_bin)
    pdf /= pdf.sum()
    return pdf


def rappor_params(f: float, p: float, q: float) -> RapporParams:
    """Effective rates of one reported bit of Bloom-filter RAPPOR.

    PRR keeps a Bloom bit with probability 1 - f and replaces it with 1 or 0 with probability f / 2 each; IRR
    then reports 1 with probability q for a permanent 1 and p for a permanent 0:
        p1 = (1 - f/2) q + (f/2) p        p0 = (f/2) q + (1 - f/2) p
    p and q here are the IRR parameters, not the (p, q) of support_probabilities.
    """
    for name, value in (('f', f), ('p', p), ('q', q)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"RAPPOR parameter {name} must lie in [0, 1], got {value}")
    p1 = (1 - f / 2) * q + (f / 2) * p
    p0 = (f / 2) * q + (1 - f / 2) * p
    return RapporParams(p1=p1, p0=p0, delta=p1 - p0)


def rappor_bit_count_pmf(bloom_bits: int, activated: int, p1: float, p0: float) -> np.ndarray:
    """PMF of K = Binomial(activated, p1) + Binomial(bloom_bits - activated, p0) for k = 0 .. bloom_bits
    (convolution of the two independent binomials)."""
    if not 0 <= activated <= bloom_bits:
        raise ValueError(f"activated positions must lie in [0, {bloom_bits}], got {activated}")
    on = binom.pmf(np.arange(activated + 1), activated, p1)
    off = binom.pmf(np.arange(bloom_bits - activated + 1), bloom_bits - activated, p0)
    pmf = np.convolve(on, off)
    return pmf / pmf.sum()


def rappor_bit_count_moments(bloom_bits: int, activated, p1: float, p0: float):
    """(mean, variance) of K given the number of distinct activated positions (scalar or array)."""
    a = np.asarray(activated, dtype=np.float64)
    mean = a * p1 + (bloom_bits - a) * p0
    var = a * p1 * (1 - p1) + (bloom_bits - a) * p0 * (1 - p0)
    return mean, var


def rappor_bit_count_mixture(bloom_bits: int, activated, weights, p1: float, p0: float):
    """(pmf, mean, variance) of K when the number of distinct activated positions follows a prior.

    activated: values of a; weights: their probabilities (normalised here). The variance is the within-component
    part sum_a w_a var_a plus the between-component part sum_a w_a (mean_a - mean)^2.
    """
    a = np.asarray(activated, dtype=np.int64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if a.shape != w.shape or w.sum() <= 0 or (w < 0).any():
        raise ValueError("activated and weights need the same shape and non-negative weights with a positive sum")
    values = np.unique(a)
    w_values = np.array([w[a == v].sum() for v in values]) / w.sum()
    pmf = np.zeros(bloom_bits + 1)
    for v, wv in zip(values, w_values):
        pmf += wv * rappor_bit_count_pmf(bloom_bits, int(v), p1, p0)
    means, variances = rappor_bit_count_moments(bloom_bits, values, p1, p0)
    mean = float((w_values * means).sum())
    var = float((w_values * variances).sum() + (w_values * (means - mean) ** 2).sum())
    return pmf, mean, var


def rappor_item_support_probability(candidate_activated, shared, p1: float, p0: float):
    """P(every Bloom position of candidate item y is reported | genuine item x, same cohort)
    = p1^t * p0^(a_y - t), with a_y distinct positions of y of which t are shared with x."""
    a = np.asarray(candidate_activated, dtype=np.float64)
    t = np.asarray(shared, dtype=np.float64)
    return p1 ** t * p0 ** (a - t)


def rappor_pair_moment(bit_i, bit_j, delta: float):
    """E[(Y_i - p0)(Y_j - p0) | Bloom bits b_i, b_j] for two distinct positions of a genuine report.

    E[Y_i | b_i] = p0 + delta b_i and positions are randomized independently, so the moment is
    delta^2 b_i b_j: zero unless the item activates both positions.
    """
    return delta ** 2 * np.asarray(bit_i, dtype=np.float64) * np.asarray(bit_j, dtype=np.float64)


def rappor_budget_pair_moment(ones, bloom_bits: int, p0: float):
    """E[(Y_i - p0)(Y_j - p0) | K] for distinct positions when the K one bits are placed uniformly at random
    without replacement among bloom_bits positions:

        K (K - 1) / (B (B - 1)) - 2 p0 K / B + p0^2

    It is also the exact average of (Y_i - p0)(Y_j - p0) over the ordered pairs i != j of ANY report with K
    one bits, because that average depends on the report through K only.
    """
    k = np.asarray(ones, dtype=np.float64)
    return k * (k - 1) / (bloom_bits * (bloom_bits - 1)) - 2 * p0 * k / bloom_bits + p0 ** 2


def rappor_retention_variance(second_moment, mean, pi: float):
    """Var(D W / pi) for D ~ Bernoulli(pi) independent of W: E[W^2] / pi - E[W]^2.
    With E[W] = 0 the variance is 1 / pi times that of W (1.333 at pi = 0.75, 2 at pi = 0.5)."""
    if not 0.0 < pi <= 1.0:
        raise ValueError(f"retention probability must lie in (0, 1], got {pi}")
    return np.asarray(second_moment, dtype=np.float64) / pi - np.asarray(mean, dtype=np.float64) ** 2


def rappor_epsilon(f: float, p: float, q: float, hashes: int) -> float:
    """Privacy bound of one Bloom-filter RAPPOR report, from the native parameters only:

        epsilon = h * log( p1 (1 - p0) / (p0 (1 - p1)) )

    Two items differ in at most 2 h Bloom positions (h set for one, h for the other); the likelihood ratio of a
    reported bit is p1 / p0 where the first item sets the position and (1 - p0) / (1 - p1) where the second does.
    """
    p1, p0, _ = rappor_params(f, p, q)
    if not (0.0 < p0 < 1.0 and 0.0 < p1 < 1.0):
        return math.inf if p1 != p0 else 0.0
    return hashes * math.log(p1 * (1 - p0) / (p0 * (1 - p1)))


def rappor_max_epsilon(f: float, hashes: int) -> float:
    """Largest epsilon the fixed (f, h) reaches: the IRR is the identity (p = 0, q = 1), so p0 = f / 2 and
    p1 = 1 - f / 2, epsilon = 2 h log((2 - f) / f). Infinite without a PRR (f = 0)."""
    if not 0.0 <= f <= 1.0:
        raise ValueError(f"RAPPOR parameter f must lie in [0, 1], got {f}")
    return math.inf if f == 0 else 2 * hashes * math.log((2 - f) / f)


def rappor_irr_for_epsilon(epsilon: float, f: float, hashes: int):
    """(p, q) of the symmetric IRR (q = 1 - p) whose report has privacy bound epsilon under the fixed (f, h):

        p0 = 1 / (1 + exp(epsilon / (2 h)))      p1 = 1 - p0
        p  = (p0 - f / 2) / (1 - f)              q  = (p1 - f / 2) / (1 - f)

    InfeasibleEpsilon when epsilon is above rappor_max_epsilon(f, h) (p would be negative); nothing is clipped.
    """
    if not epsilon > 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    if not 0.0 <= f < 1.0:
        raise ValueError(f"the symmetric IRR needs f in [0, 1), got {f}")
    p0 = 1.0 / (1.0 + math.exp(epsilon / (2 * hashes)))
    p1 = 1.0 - p0
    if p0 < f / 2:
        raise InfeasibleEpsilon(
            f"epsilon {epsilon:g} needs p0 = {p0:.6f} below f / 2 = {f / 2:g}; with f = {f:g} and h = {hashes} "
            f"Bloom-filter RAPPOR reaches at most epsilon = {rappor_max_epsilon(f, hashes):.4f}")
    return (p0 - f / 2) / (1 - f), (p1 - f / 2) / (1 - f)
