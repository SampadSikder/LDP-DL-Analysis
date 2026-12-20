"""FIAD's mining chunks (attacker_detector/frequency_oracles/baselines/fiad.py): users are cut into chunks in a shuffled order, so fake users
stacked after the genuine ones (as the generators store them) do not form a fake-only chunk.

    python -m unittest tests.threshold_scaling.test_fiad_chunks
"""
import unittest

import numpy as np

from attacker_detector.frequency_oracles.baselines.fiad import fiad_detect
from attacker_detector.frequency_oracles.protocols.theory import oue_params

EPS = 1.0
Q = oue_params(EPS).q                # OUE: a genuine report supports an item it does not hold w.p. q
D, R, R_PRIME, CHUNK = 30, 10, 8, 200


def oue_like(n_genuine, n_fake, seed=0):
    """Genuine rows: every item w.p. q. Fake rows (stacked last): r' of the r = 10 targets, other items w.p. q."""
    rng = np.random.default_rng(seed)
    support = rng.random((n_genuine + n_fake, D)) < Q
    for i in range(n_genuine, n_genuine + n_fake):
        support[i, :R] = False
        support[i, rng.choice(R, R_PRIME, replace=False)] = True
    labels = np.r_[np.zeros(n_genuine, bool), np.ones(n_fake, bool)]
    return support, labels


class FiadChunks(unittest.TestCase):
    def test_row_order_makes_a_fake_only_chunk_flag_genuine_users(self):
        # 5 % fakes: one whole chunk of fakes in row order, where each 4-subset of targets reaches 1/3 > q
        support, labels = oue_like(3800, 200)
        flagged = fiad_detect(support, EPS, 'OUE', chunk_size=CHUNK, shuffle_seed=None)
        self.assertEqual(labels[flagged].sum(), labels.sum())            # every fake
        self.assertGreater((~labels[flagged]).sum(), 0.1 * (~labels).sum())

    def test_shuffled_chunks_flag_nobody_when_no_itemset_is_frequent(self):
        support, labels = oue_like(3800, 200)
        self.assertEqual(len(fiad_detect(support, EPS, 'OUE', chunk_size=CHUNK)), 0)

    def test_shuffled_chunks_still_find_a_frequent_itemset_and_map_rows_back(self):
        # every fake supports all r targets and fakes are 40 %: frequent in every chunk, whatever the order
        rng = np.random.default_rng(1)
        n, m = 2000, 800
        support = rng.random((n, D)) < Q
        support[n - m:, :R] = True
        labels = np.r_[np.zeros(n - m, bool), np.ones(m, bool)]
        flagged = fiad_detect(support, EPS, 'OUE', chunk_size=CHUNK)
        self.assertEqual(labels[flagged].sum(), m)                        # every fake flagged
        self.assertTrue((support[flagged][:, :R].sum(axis=1) >= 4).all())  # flagged rows hold >= 4 targets
        self.assertEqual(list(flagged), sorted(set(flagged)))


if __name__ == '__main__':
    unittest.main()
