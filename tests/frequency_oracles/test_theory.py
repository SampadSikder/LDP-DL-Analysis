"""Protocol constants and theoretical genuine report (attacker_detector/frequency_oracles/protocols/theory.py)."""
import math
import os
import re
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import binom

from attacker_detector.frequency_oracles.protocols import olh, theory

EPSILONS = (0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 6.0)
DOMAINS = (256, 296, 1024, 1496)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Constants(unittest.TestCase):
    def test_closed_forms(self):
        for eps in EPSILONS:
            e = math.exp(eps)
            self.assertEqual(theory.oue_params(eps), (0.5, 1 / (e + 1)))
            g = round(e) + 1
            self.assertEqual(theory.olh_params(eps), (g, e / (e + g - 1), 1 / (e + g - 1), 1 / g))
            self.assertEqual(theory.hst_params(eps), ((e + 1) / (e - 1), e / (e + 1), 0.5))

    def test_olh_report_probabilities_sum_to_one(self):
        for eps in EPSILONS:
            g, p, q_report, _ = theory.olh_params(eps)
            self.assertAlmostEqual(p + (g - 1) * q_report, 1.0, places=12)

    def test_explicit_hash_range_controls_reports_and_support(self):
        eps, g, d = 1.0, 2, 16
        p = math.e / (math.e + 1)
        np.testing.assert_allclose(theory.olh_params(eps, g), (g, p, 1 / (math.e + 1), 0.5),
                                   rtol=1e-14)
        pi = (p + (d - 1) / g) / d
        self.assertAlmostEqual(theory.p_binomial('OLH', eps, d, g=g), pi)
        pmf = binom.pmf(np.arange(d), d, pi)
        for proto in ('OLH_User', 'OLH_Server'):
            np.testing.assert_allclose(theory.construct_omega(eps, d, proto, g=g), pmf / pmf.sum())
            a, b = theory.estimator(proto, eps, g=g)
            self.assertAlmostEqual(a * p - b, 1.0)
            self.assertAlmostEqual(a / g - b, 0.0)

        # 0.4 is below p - q_report for g=2 and above it for the default g=4.
        with patch.object(np.random, 'random_sample', return_value=np.array([0.4, 0.5])), \
                patch.object(np.random, 'randint', return_value=np.array([0])) as draw:
            olh.perturb_OLH([0, 1], [10, 11], g, eps)
            draw.assert_called_once_with(0, g, size=1)

    def test_invalid_hash_range(self):
        for g in (0, 1, 2.5):
            with self.assertRaises(ValueError):
                theory.olh_params(1.0, g)

    def test_expected_ones_and_p_binomial(self):
        for eps in EPSILONS:
            for d in DOMAINS:
                for proto in ('OUE', 'OLH_User', 'OLH_Server', 'HST_User', 'HST_Server'):
                    p, q = theory.support_probabilities(proto, eps)
                    self.assertEqual(theory.expected_ones(proto, eps, d), p + (d - 1) * q)
                    self.assertEqual(theory.p_binomial(proto, eps, d), (p + (d - 1) * q) / d)
                self.assertEqual(theory.expected_ones('HST_User', eps, d), d / 2)

    def test_unknown_protocol(self):
        with self.assertRaises(ValueError):
            theory.support_probabilities('kRR', 1.0)


class Omega(unittest.TestCase):
    def test_binomial_normalised(self):
        for proto in ('OUE', 'OLH', 'HST_Server'):
            for eps in (0.5, 4.0):
                d = 296
                pdf = theory.construct_omega(eps, d, proto)
                self.assertEqual(pdf.shape, (d,))
                self.assertAlmostEqual(pdf.sum(), 1.0, places=12)
                ref = binom.pmf(np.arange(d), d, theory.p_binomial(proto, eps, d))
                np.testing.assert_allclose(pdf, ref / ref.sum(), rtol=1e-12)


class Estimator(unittest.TestCase):
    def test_unbiased_on_expected_counts(self):
        # E[C_v] / n = p f + q (1 - f) for OUE and OLH; the estimate must return f
        for eps in EPSILONS:
            for proto in ('OUE', 'OLH_Server'):
                p, q = (theory.oue_params(eps) if proto == 'OUE'
                        else (theory.olh_params(eps).p, theory.olh_params(eps).q_support))
                A, B = theory.estimator(proto, eps)
                for f in (0.0, 0.01, 0.3):
                    self.assertAlmostEqual(A * (p * f + q * (1 - f)) - B, f, places=9)
        self.assertEqual(theory.estimator('HST_User', 1.0), (1.0, 0.0))


class SingleSource(unittest.TestCase):
    """No p / q formula of a frequency oracle outside theory.py."""
    PATTERN = re.compile(r'exp\(\s*(eps|epsilon|e|EPS)\s*\)')

    def test_no_inline_formula(self):
        found = []
        for top in ('attacker_detector', 'scripts', 'tests'):
            for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, top)):
                dirnames[:] = [d for d in dirnames if d not in ('wsp', 'mean_variance', '__pycache__')]
                for name in filenames:
                    path = os.path.join(dirpath, name)
                    if not name.endswith('.py') or path.endswith(os.path.join('protocols', 'theory.py')) \
                            or path == os.path.abspath(__file__):
                        continue
                    with open(path) as f:
                        for i, line in enumerate(f, 1):
                            if self.PATTERN.search(line):
                                found.append(f'{os.path.relpath(path, ROOT)}:{i}')
        self.assertEqual(found, [])


if __name__ == '__main__':
    unittest.main()
