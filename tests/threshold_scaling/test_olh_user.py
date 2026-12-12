"""OLH-User fake reports (attacker_detector/data/generators/attacks.py): the simulated hash search against the
literal one, and the attack switch (MGA-A aims every fake user at d/g, APA at the genuine count histogram).

    python -m unittest tests.threshold_scaling.test_olh_user
"""
import random
import unittest

import numpy as np

from attacker_detector.data.generators import attacks as A
from attacker_detector.data.generators.protocols import construct_omega


class SimulatedHashSearch(unittest.TestCase):
    def test_outcome_distribution_is_a_distribution(self):
        for num_map, splits, d, g, seeds in ((64, 4, 256, 4, 10 ** 6), (37, 8, 148, 2, 1000), (90, 2, 296, 3, 10)):
            t, s, p = A.best_hash_outcomes(num_map, splits, d, g, seeds)
            self.assertAlmostEqual(p.sum(), 1.0, places=12)
            self.assertTrue(((t >= 0) & (t <= splits) & (s >= t) & (s - t <= d - splits)).all())

    def test_a_million_seeds_almost_always_reach_the_best_score(self):
        # every target in the bucket and the bucket exactly at the aimed size
        t, s, p = A.best_hash_outcomes(256, 4, 1024, 4, 10 ** 6)
        self.assertGreater(p[(t == 4) & (s == 256)].sum(), 0.99)

    def test_matches_the_literal_search(self):
        d, g, splits, num_map, seeds, m = 64, 4, 4, 16, 40, 400
        targets = set(range(0, 30, 3))
        lit_t, lit_gap = [], []
        for i in range(m):
            _, v = A.process_attacker_User((i, 500 + i, num_map), n=m, ratio=1.0, target_set=targets, g=g,
                                           domain=d, splits=splits, num_seeds=seeds)
            own = random.Random(500 + i).sample(sorted(targets), splits)
            lit_t.append(v[own].sum())
            lit_gap.append(abs(v.sum() - num_map))
        t, s, p = A.best_hash_outcomes(num_map, splits, d, g, seeds)
        self.assertLess(abs(np.mean(lit_t) - (t * p).sum()), 0.12)
        self.assertLess(abs(np.mean(lit_gap) - (np.abs(s - num_map) * p).sum()), 0.12)

    def test_vectors_hold_the_drawn_targets_and_size(self):
        np.random.seed(3)
        targets, d = set(range(10)), 300
        vec = A.simulated_hash_search_vectors(np.full(50, 75), targets, 4, d, 4)
        self.assertEqual(vec.shape, (50, d))
        sizes = vec.sum(1)
        self.assertTrue((np.abs(sizes - 75) <= 4).all())
        # the other 6 targets count as ordinary items, as in the literal search: about 6 / 4 of them land in the
        # bucket by chance, on top of the user's own ones
        self.assertGreater(vec[:, :10].sum(1).mean(), 3.0)


class AttackSwitch(unittest.TestCase):
    def _fake_counts(self, h_ao, d=256, eps=1.0, n=1200, ratio=0.25):
        import math
        g = int(round(math.exp(eps))) + 1
        p = math.exp(eps) / (math.exp(eps) + g - 1)
        np.random.seed(11)
        X = np.random.randint(0, d, size=n)
        seeds = np.arange(n)
        Y = A.perturb_OLH(X, seeds, g, eps)
        support, ones, _, _ = A.build_support_list_1_OLH(d, Y, n, seeds, ratio, g, set(range(10)), p, 4, h_ao, eps,
                                                         processor=1)
        m = int(round(n * ratio))
        return ones[-m:], ones[:-m], g

    def test_mga_a_aims_every_fake_user_at_d_over_g(self):
        fake, _, g = self._fake_counts(0)
        self.assertLessEqual(np.abs(fake - 256 // g).max(), 4)

    def test_more_buckets_than_the_domain_fills_still_gives_an_attack(self):
        # epsilon 6: g = 404 buckets. d/g < r' (and < 1 on a small domain): the fake users aim for a support of at
        # least one item and hold fewer targets than r', never an empty bucket
        for d, most in ((296, 1), (1496, 3)):
            np.random.seed(5)
            g, n, m = 404, 600, 150
            X, seeds = np.random.randint(0, d, size=n), np.arange(n)
            Y = A.perturb_OLH(X, seeds, g, 6.0)
            p = np.exp(6.0) / (np.exp(6.0) + g - 1)
            support, ones, _, _ = A.build_support_list_1_OLH(d, Y, n, seeds, m / n, g, set(range(10)), p, 4, 0, 6.0,
                                                             processor=1)
            fake = support[-m:]
            self.assertGreaterEqual(fake.sum(axis=1).min(), 1)
            self.assertGreaterEqual(fake[:, :10].sum(axis=1).min(), 1)          # every fake user holds a target
            self.assertLessEqual(np.median(fake.sum(axis=1)), most)             # with a support near d/g

    def test_apa_follows_the_genuine_count_histogram(self):
        fake, genuine, g = self._fake_counts(2)
        omega = construct_omega(1.0, 256, 'OLH_User')
        sd = np.sqrt((omega * (np.arange(256) - (omega * np.arange(256)).sum()) ** 2).sum())
        self.assertGreater(fake.std(), 0.7 * sd)                 # spread like the genuine counts, not d/g +- 20
        self.assertLess(abs(fake.mean() - genuine.mean()), 2.0)


class ServerBucketsAtLargeG(unittest.TestCase):
    def test_bucket_index_above_255_is_kept(self):
        # epsilon 6: g = 404 buckets; the bucket index of S-APA must not wrap at 256
        import xxhash
        _, buckets = A._olh_server_buckets((0, 7), 404, 300)
        want = [xxhash.xxh3_64(str(v).encode(), seed=7).intdigest() % 404 for v in range(300)]
        self.assertEqual(buckets.tolist(), want)
        self.assertGreater(max(want), 255)


if __name__ == '__main__':
    unittest.main()
