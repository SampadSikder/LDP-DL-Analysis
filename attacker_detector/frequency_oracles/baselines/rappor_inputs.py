"""FIAD and Diffstats on Bloom-filter RAPPOR reports: the inputs and reference rates the two detectors need.

Li et al. (CCS 2025) define both detectors on OUE, OLH and HST only. The detectors are used unchanged; what they
read is carried over to RAPPOR as closely as possible to what they read on those protocols:

  support[u, x] = 1 when every Bloom position of item x in user u's cohort is 1 in the report
                  (protocols.rappor.item_support). OLH's rule, "the report is the hash of x", for a Bloom filter.
                  Both detectors: the items a report supports.
  one_list[u]   = K, the report's number of one bits. Diffstats: the count whose histogram it compares with a
                  binomial. Under OUE the number of supported items is the number of one bits; on RAPPOR K is the
                  count the attacks set (MGA-A: the genuine mean, APA: the genuine histogram).

Rates, from the public parameters only (every item equally likely, every cohort equally large):

  FIAD       q = P(a genuine report supports an item it does not hold) = p1^t p0^(a - t), a = distinct positions of
             the item, t = those shared with the item held, averaged over cohorts and pairs of different items.
             min_support = q; tau_z as for OLH and HST, P(Binomial(n, q^(z-1)) >= tau_z) <= eta.
  Diffstats  K against Binomial(B, E[K] / B), E[K] the genuine mean over cohorts and items, B in place of the domain
             size d (OUE: Binomial(d, (p + (d - 1) q) / d)); amend's p, q are p1, p0.

Bloom positions of different cohorts are never combined: support is per item, K is a count.
"""

from functools import lru_cache

import numpy as np

from attacker_detector.frequency_oracles.protocols import rappor

PROTOCOL = rappor.PROTOCOL


def _config(epsilon):
    return rappor.setting(float(epsilon)).require()


def inputs(reports, cohorts, enc):
    """(support (n, d) bool, one_list (n,) int) of Bloom-filter RAPPOR reports."""
    return rappor.item_support(reports, cohorts, enc).astype(bool), np.asarray(reports).sum(axis=1, dtype=np.int64)


@lru_cache(maxsize=64)
def fiad_support_rate(epsilon) -> float:
    """q: mean support rate of an item a genuine report does not hold."""
    enc = rappor.encoding(_config(epsilon))
    other = ~np.eye(enc.config.d, dtype=bool)
    return float(np.mean([rappor.item_support_reference(enc, c)[other].mean() for c in range(enc.config.C)]))


@lru_cache(maxsize=64)
def diffstats_rates(epsilon):
    """(trials B, p1, p0, E[K] / B)."""
    enc = rappor.encoding(_config(epsilon))
    p1, p0, _ = enc.config.effective
    _, mean, _ = rappor.bit_count_reference(enc)
    return enc.config.B, float(p1), float(p0), float(mean) / enc.config.B
