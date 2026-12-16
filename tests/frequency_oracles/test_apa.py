"""Check attack selection and the report counts used by APA experiments."""
import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import numpy as np
from scipy.stats import binom

from attacker_detector.frequency_oracles.generation.cli import parse_args
from attacker_detector.frequency_oracles.generation.design import build_tasks
from attacker_detector.frequency_oracles.generation.features import (
    FEATURE_NAMES_V2, _k_lookup_table, extract_user_level_features_diffstats_style,
)
from attacker_detector.frequency_oracles.protocols import hst, olh, theory


class AttackSelection(unittest.TestCase):
    def parse(self, *args):
        with patch('sys.argv', ['generate_dataset.py', '-o', 'unused', *args]):
            return parse_args()

    def test_default_is_apa_on_both_olh_variants(self):
        args = self.parse('--protocols', 'OLH_Server', 'OLH_User')
        self.assertEqual(args.attack, 'apa')
        self.assertEqual({(t['olh_setting'], t['h_ao']) for t in build_tasks(args)},
                         {('server', 2), ('user', 2)})

    def test_no_silent_fallback_to_mga_a(self):
        for args in [('--attack', 'apa-approx'), ('--attack', 'apa', '--protocols', 'HST_Server')]:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.parse(*args)
        self.assertEqual(self.parse('--protocols', 'HST_Server', '--attack', 'mga-a').attack, 'mga-a')

    def test_server_apa_assigns_scarce_bucket_to_highest_coverage(self):
        # Both users prefer bucket 0. Only one report may have support count 3.
        sizes = np.array([[3, 1], [3, 1]])
        coverage = np.array([[2, 1], [3, 0]])
        omega = np.array([0., 0.5, 0., 0.5])
        chosen = olh.choose_server_apa_buckets(sizes, coverage, omega, 'hist')
        np.testing.assert_array_equal(chosen, [1, 0])


class SupportReference(unittest.TestCase):
    def test_hst_negative_sign_and_item_counts(self):
        # Keeping the true item's negative sign reverses the support of the first row.
        signs = np.array([1., -1., -1., -1.])
        with patch.object(hst.np.random, 'choice', return_value=signs), \
                patch.object(hst.random, 'random', return_value=0.0):
            support, counts, _, _ = hst.HST_Users([1, 0], 0.5, 4, 1., 2, {1}, 2, 1)
        self.assertEqual(counts[0], 3)
        np.testing.assert_array_equal(counts, (support > 0).sum(axis=1))
        features = extract_user_level_features_diffstats_style(
            support, counts, 1., 'HST_User', 4, 2, feature_set='v2')
        # Both reports support item 1. Its expected count is n/2 = 1.
        np.testing.assert_allclose(features[:, FEATURE_NAMES_V2.index('max_item_freq_ratio')], 2.)

    def test_reference_at_k_is_independent_of_run_histogram(self):
        pi = theory.p_binomial('OLH_Server', 1., 16)
        for counts in ([4, 4, 4, 5], [4, 5, 5, 5]):
            table, idx, sigma = _k_lookup_table(np.array(counts), 16, pi)
            self.assertAlmostEqual(table['k_theoretical_frequency_scaled'][idx[0]] / sigma,
                                   binom.pmf(4, 16, pi))
