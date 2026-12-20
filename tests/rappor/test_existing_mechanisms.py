"""Regression: adding Bloom-filter RAPPOR leaves OUE, OLH and HST and their attacks unchanged.

The digests were taken from the code before the RAPPOR extension, with the generators' random state seeded
(np.random and random). OUE's worker function is called in-process: its pool workers would draw from an
unseeded state under the spawn start method.
"""
import hashlib
import random
import unittest

import numpy as np

from attacker_detector.frequency_oracles.protocols import common, hst, olh, oue, theory

GOLDEN = {
    'oue_mga_a': '474627ef331af435',
    'oue_apa': '7f4cd3c3c77ee750',
    'hst_user_mga_a': 'fbc7f641d2f5084c',
    'hst_user_apa': '5b4c78aa73371fb5',
    'hst_server_mga_a': 'd42ecd50784565c4',
    'olh_perturb': '18f1bf73c38901c1',
    'olh_server_mga_a': '0a579d973afcbd07',
    'omega': '58329e36aa1674ad',
    'quota': '0f2f81af8434c609',
}
N, DOMAIN, EPSILON, RATIO, TARGETS, SPLITS = 400, 64, 1.0, 0.1, 10, 4


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def seed(value):
    np.random.seed(value)
    random.seed(value)


class ExistingMechanisms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed(7)
        cls.X = np.random.randint(0, DOMAIN, size=N)
        cls.targets = set(int(v) for v in np.random.choice(DOMAIN, size=TARGETS, replace=False))

    def test_oue_mga_a_and_apa(self):
        for h_ao, name in ((0, 'oue_mga_a'), (2, 'oue_apa')):
            seed(11)
            q = theory.oue_params(EPSILON).q
            omega = theory.construct_omega(EPSILON, DOMAIN, 'OUE')
            if h_ao == 2:
                fake = np.arange(N) >= N * (1 - RATIO)
                counts = np.zeros(N, dtype=int)
                counts[fake] = common.apa_counts(int(fake.sum()), omega)
            else:
                counts = np.full(N, int(0.5 + (DOMAIN - 1) * q), dtype=int)
            oue._init_worker(self.X, DOMAIN, q)
            reports = oue._perturb_oue_process((0, N, RATIO, self.targets, h_ao, SPLITS, counts))
            support, ones, estimate, _ = oue.build_support_list_1_OUE(reports, N, EPSILON)
            self.assertEqual(digest(support, ones, np.round(estimate, 9)), GOLDEN[name], name)

    def test_hst_user_and_server(self):
        for h_ao, name in ((0, 'hst_user_mga_a'), (2, 'hst_user_apa')):
            seed(13)
            support, ones, estimate, _ = hst.HST_Users(self.X, RATIO, DOMAIN, EPSILON, N, self.targets, h_ao, SPLITS)
            self.assertEqual(digest(support, ones, np.round(estimate, 9)), GOLDEN[name], name)
        seed(17)
        support, ones, estimate, _ = hst.HST_Server(self.X, RATIO, DOMAIN, EPSILON, N, self.targets, SPLITS)
        self.assertEqual(digest(support, ones, np.round(estimate, 9)), GOLDEN['hst_server_mga_a'])

    def test_olh_reports_and_server_attack(self):
        seed(19)
        g = theory.olh_params(EPSILON).g
        self.assertEqual(digest(olh.perturb_OLH(self.X, np.arange(N), g, EPSILON)), GOLDEN['olh_perturb'])
        vectors = [olh.process_attacker_server(i, N, RATIO, self.targets, g, DOMAIN, np.arange(N), SPLITS)[1]
                   for i in range(5)]
        self.assertEqual(digest(np.array(vectors)), GOLDEN['olh_server_mga_a'])

    def test_theory_and_quota(self):
        omegas = [np.round(theory.construct_omega(e, 64, p), 12)
                  for e in (0.5, 1.0, 4.0) for p in ('OUE', 'OLH_Server', 'HST_User')]
        self.assertEqual(digest(*omegas), GOLDEN['omega'])
        self.assertEqual(digest(common.apa_quota(1234, theory.construct_omega(1.0, 64, 'OUE'))), GOLDEN['quota'])
        # constants of the existing protocols
        self.assertEqual(theory.oue_params(1.0).p, 0.5)
        self.assertAlmostEqual(theory.oue_params(1.0).q, 1 / (np.e + 1))
        self.assertEqual(theory.olh_params(1.0).g, 4)
        self.assertEqual(theory.protocol_family('HST_Server'), 'HST')
        with self.assertRaises(ValueError):
            theory.protocol_family('RAPPOR')          # RAPPOR is not an epsilon-indexed protocol label


if __name__ == '__main__':
    unittest.main()
