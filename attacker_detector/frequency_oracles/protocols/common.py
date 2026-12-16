"""APA count quota shared by the frequency-oracle protocols."""

import numpy as np


def apa_quota(m: int, omega_probs: np.ndarray) -> np.ndarray:
    """How many of m fake users report each count k under optimal APA.

    omega[k] = floor(m * P(X = k)); the few users left over by flooring go to
    the k values with the largest fractional parts, so the quota sums to m.
    """
    expected = m * np.asarray(omega_probs, dtype=np.float64)
    counts = np.floor(expected).astype(np.int64)
    leftover = int(m - counts.sum())
    if leftover > 0:
        counts[np.argsort(-(expected - counts))[:leftover]] += 1
    return counts


def apa_counts(m: int, omega_probs: np.ndarray) -> np.ndarray:
    """Per-fake-user support counts for the optimal APA attack (paper Sec. 4.1.4).

    Exactly apa_quota(m, omega_probs)[k] fake users get count k, so the fake
    users' count histogram matches the genuine one as closely as integers
    allow. Returned in random order (seeded by the caller's np.random state).
    """
    counts = apa_quota(m, omega_probs)
    ks = np.repeat(np.arange(len(counts)), counts)
    np.random.shuffle(ks)
    return ks
