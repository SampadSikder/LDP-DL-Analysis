"""Protocol constants and the theoretical genuine report of the frequency oracles.

Every p / q / g / c value of OUE, OLH and HST used in the project comes from this file.

oue_params, olh_params, hst_params: constants of one protocol at a privacy budget epsilon.
support_probabilities: (p, q), the chance a genuine report supports the user's own item / any other item.
expected_ones, p_binomial: mean and per-item rate of a genuine user's supported-item count.
estimator: (A, B) of the unbiased frequency estimate f_v = A * C_v / n - B.
construct_omega: distribution of a genuine user's supported-item count, Binomial(domain, p_binomial).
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
