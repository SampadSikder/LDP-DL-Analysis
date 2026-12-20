"""Bloom-filter RAPPOR: encoding, PRR, IRR, theoretical distributions, fake users, runs and stored data."""
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from attacker_detector.frequency_oracles.studies.rappor import validation as rappor_validation
from attacker_detector.frequency_oracles.generation import rappor_run
from attacker_detector.frequency_oracles.protocols import rappor, theory
from attacker_detector.frequency_oracles.protocols.common import apa_quota
from attacker_detector.frequency_oracles.protocols.rappor import PILOT, RapporConfig

SMALL = RapporConfig(d=64, B=16, h=3, C=4)          # many within-item collisions, tight budgets
TRUTH_NAMES = {'labels', 'items', 'permanent', 'prior', 'targets', 'selected_targets', 'requested_targets',
               'realized_targets', 'union_size', 'budgets', 'infeasible', 'replaced_reports', 'bloom', 'attack',
               'beta', 'seed', 'n_malicious', 'n_genuine'}


def population(config=PILOT, n=2048, dataset='zipf', seed=3):
    return rappor_run.simulate_population(config, n, rappor_run.synthetic_prior(dataset, config.d), seed)


class Encoding(unittest.TestCase):
    def test_deterministic_within_a_cohort(self):
        first, second = rappor.BloomEncoding(PILOT), rappor.BloomEncoding(PILOT)
        np.testing.assert_array_equal(first.A, second.A)
        np.testing.assert_array_equal(first.positions, second.positions)
        # fixed values: the hash must not change between machines, processes or library versions
        got = [rappor.bloom_position(0, c, j, x, 128) for c, j, x in
               [(0, 0, 0), (0, 1, 0), (1, 0, 0), (7, 1, 255), (3, 0, 100)]]
        self.assertEqual(got, [92, 80, 108, 13, 32])
        self.assertEqual(hashlib.sha256(np.packbits(first.A).tobytes()).hexdigest()[:16], '1040159ec5c3adc0')

    def test_same_in_a_process_with_another_python_hash_seed(self):
        code = ("from attacker_detector.frequency_oracles.protocols import rappor; "
                "print(rappor.encoding(rappor.PILOT).positions[:, :5].ravel().tolist())")
        outputs = set()
        for hash_seed in ('1', '2'):
            env = dict(os.environ, PYTHONHASHSEED=hash_seed)
            outputs.add(subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True,
                                       check=True).stdout)
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs.pop().strip(), str(rappor.encoding(PILOT).positions[:, :5].ravel().tolist()))

    def test_bloom_vector_of_an_item_is_fixed_and_matches_A(self):
        enc = rappor.encoding(PILOT)
        items, cohorts = np.array([5, 5, 9, 5]), np.array([2, 2, 2, 3])
        bloom = rappor.bloom_encode(enc, items, cohorts)
        np.testing.assert_array_equal(bloom[0], bloom[1])
        np.testing.assert_array_equal(bloom[0], enc.A[2, 5])
        for c, x in ((2, 5), (3, 5)):
            expected = np.zeros(PILOT.B, dtype=np.uint8)
            expected[enc.positions[c, x]] = 1
            np.testing.assert_array_equal(enc.A[c, x], expected)

    def test_hashing_is_cohort_specific(self):
        enc = rappor.encoding(PILOT)
        for c in range(1, PILOT.C):
            same = (enc.A[0] == enc.A[c]).all(axis=1).mean()
            self.assertLess(same, 0.02)
        self.assertFalse(np.array_equal(rappor.encoding(RapporConfig(hash_key=1)).A, enc.A))

    def test_within_item_collisions_are_kept(self):
        enc = rappor.encoding(SMALL)
        np.testing.assert_array_equal(enc.distinct, enc.A.sum(axis=2))
        np.testing.assert_array_equal(
            enc.distinct, [[len(set(row)) for row in cohort] for cohort in enc.positions.tolist()])
        self.assertTrue((enc.distinct < SMALL.h).any() and (enc.distinct == SMALL.h).any())
        self.assertAlmostEqual(enc.within_item_collision_rate(), (enc.distinct < SMALL.h).mean())

    def test_cohort_statistics_count_signatures_and_bit_pairs(self):
        enc = rappor.encoding(SMALL)
        stats = enc.cohort_statistics(1)
        signatures = {tuple(row) for row in enc.A[1].tolist()}
        self.assertEqual(stats['distinct_signatures'], len(signatures))
        joint = {(i, j) for row in enc.A[1] for i in np.flatnonzero(row) for j in np.flatnonzero(row) if i < j}
        self.assertEqual(stats['bit_pairs_jointly_activated_by_an_item'], len(joint))
        self.assertEqual(stats['bit_pairs_never_jointly_activated'], SMALL.B * (SMALL.B - 1) // 2 - len(joint))
        identical = sum(1 for x in range(SMALL.d) for y in range(x + 1, SMALL.d)
                        if np.array_equal(enc.A[1, x], enc.A[1, y]))
        self.assertEqual(stats['item_pairs_identical_signature'], identical)


class Randomization(unittest.TestCase):
    def test_effective_probabilities_of_the_pilot_setting(self):
        p1, p0, delta = theory.rappor_params(0.5, 0.25, 0.75)
        self.assertAlmostEqual(p1, 0.625)
        self.assertAlmostEqual(p0, 0.375)
        self.assertAlmostEqual(delta, 0.25)
        self.assertEqual(PILOT.effective, theory.rappor_params(PILOT.f, PILOT.p, PILOT.q))
        self.assertEqual(tuple(theory.rappor_params(0.0, 0.2, 0.9)), (0.9, 0.2, 0.9 - 0.2))   # no PRR: IRR only
        for bad in ((1.5, 0.25, 0.75), (0.5, -0.1, 0.75), (0.5, 0.25, 1.01)):
            with self.assertRaises(ValueError):
                theory.rappor_params(*bad)

    def test_reports_follow_the_effective_probabilities(self):
        pop = population(n=8192)
        on = pop.bloom == 1
        for rate, expected, count in ((pop.reports[on].mean(), 0.625, on.sum()),
                                      (pop.reports[~on].mean(), 0.375, (~on).sum()),
                                      (pop.permanent[on].mean(), 0.75, on.sum()),
                                      (pop.permanent[~on].mean(), 0.25, (~on).sum())):
            self.assertLess(abs(rate - expected), 4.5 * np.sqrt(expected * (1 - expected) / count))

    def test_prr_is_memoised_per_user_and_value(self):
        enc = rappor.encoding(PILOT)
        users, items, cohorts = np.arange(50), np.arange(50) % 7, np.arange(50) % PILOT.C
        bloom = rappor.bloom_encode(enc, items, cohorts)
        prr = rappor.PermanentResponses(PILOT, [11, 22])
        first = prr(users, items, bloom)
        np.testing.assert_array_equal(prr(users, items, bloom), first)
        order = np.random.default_rng(0).permutation(50)                      # any call order, any subset
        np.testing.assert_array_equal(prr(users[order], items[order], bloom[order]), first[order])
        np.testing.assert_array_equal(rappor.PermanentResponses(PILOT, [11, 22])(users[40:], items[40:], bloom[40:]),
                                      first[40:])
        other_value = (items + 1) % 7
        changed = prr(users, other_value, rappor.bloom_encode(enc, other_value, cohorts))
        self.assertTrue((changed != first).any(axis=1).all())                 # a new value gets a new PRR
        np.testing.assert_array_equal(prr(users, items, bloom), first)        # and the old value keeps its own
        self.assertTrue((rappor.PermanentResponses(PILOT, [11, 23])(users, items, bloom) != first).any())

    def test_irr_is_fresh_and_independent_for_every_report(self):
        pop = population(n=4096)
        first = pop.fresh_reports(np.random.default_rng(1))
        second = pop.fresh_reports(np.random.default_rng(2))
        np.testing.assert_array_equal(pop.prr(np.arange(pop.n_total), pop.items, pop.bloom), pop.permanent)
        self.assertTrue((first != second).any())
        for value, rate in ((1, PILOT.q), (0, PILOT.p)):
            cells = pop.permanent == value
            both = (first[cells] & second[cells]).mean()
            self.assertLess(abs(both - rate ** 2), 5 * np.sqrt(rate ** 2 * (1 - rate ** 2) / cells.sum()))
        # neighbouring positions of one report are independent given the permanent vector
        zero_pairs = (pop.permanent[:, :-1] == 0) & (pop.permanent[:, 1:] == 0)
        joint = (first[:, :-1] & first[:, 1:])[zero_pairs].mean()
        self.assertLess(abs(joint - PILOT.p ** 2), 5 * np.sqrt(PILOT.p ** 2 / zero_pairs.sum()))

    def test_cohorts_are_uniform_and_independent_of_the_item(self):
        pop = population(n=8192, dataset='zipf')
        counts = np.bincount(pop.cohorts, minlength=PILOT.C)
        self.assertLess(np.abs(counts - 1024).max(), 5 * np.sqrt(1024 * 7 / 8))
        top = pop.items == 0                                                  # most frequent Zipf item
        share = np.bincount(pop.cohorts[top], minlength=PILOT.C) / top.sum()
        self.assertLess(np.abs(share - 1 / 8).max(), 5 * np.sqrt(1 / 8 * 7 / 8 / top.sum()))


class TheoreticalDistributions(unittest.TestCase):
    def test_bit_count_pmf_is_normalised_with_the_stated_moments(self):
        k = np.arange(129)
        for a in (0, 1, 2, 5, 128):
            pmf = theory.rappor_bit_count_pmf(128, a, 0.625, 0.375)
            self.assertEqual(len(pmf), 129)
            self.assertAlmostEqual(pmf.sum(), 1.0, places=12)
            self.assertTrue((pmf >= 0).all())
            mean, var = theory.rappor_bit_count_moments(128, a, 0.625, 0.375)
            self.assertAlmostEqual((k * pmf).sum(), mean, places=9)
            self.assertAlmostEqual((k ** 2 * pmf).sum() - mean ** 2, var, places=8)
        mean, var = theory.rappor_bit_count_moments(128, 2, 0.625, 0.375)
        self.assertAlmostEqual(mean, 2 * 0.625 + 126 * 0.375)
        self.assertAlmostEqual(var, 128 * 0.625 * 0.375)
        with self.assertRaises(ValueError):
            theory.rappor_bit_count_pmf(8, 9, 0.6, 0.4)

    def test_convolution_matches_simulation(self):
        rng = np.random.default_rng(5)
        draws = rng.binomial(3, 0.8, 200000) + rng.binomial(13, 0.3, 200000)
        observed = np.bincount(draws, minlength=17) / len(draws)
        self.assertLess(np.abs(observed - theory.rappor_bit_count_pmf(16, 3, 0.8, 0.3)).max(), 0.005)

    def test_mixture_has_within_and_between_component_variance(self):
        a, w = np.array([1, 2, 3]), np.array([0.2, 0.3, 0.5])
        p1, p0, B = 0.9, 0.2, 16
        pmf, mean, var = theory.rappor_bit_count_mixture(B, a, w, p1, p0)
        k = np.arange(B + 1)
        self.assertAlmostEqual(pmf.sum(), 1.0, places=12)
        self.assertAlmostEqual(mean, (k * pmf).sum(), places=10)
        self.assertAlmostEqual(var, (k ** 2 * pmf).sum() - mean ** 2, places=9)
        means, variances = theory.rappor_bit_count_moments(B, a, p1, p0)
        within, between = (w * variances).sum(), (w * (means - mean) ** 2).sum()
        self.assertGreater(between, 0.1)
        self.assertAlmostEqual(var, within + between, places=12)

    def test_reference_uses_the_public_dictionary_or_a_supplied_prior(self):
        enc = rappor.encoding(SMALL)
        p1, p0, _ = SMALL.effective
        pmf, mean, var = rappor.bit_count_reference(enc)
        self.assertAlmostEqual(pmf.sum(), 1.0, places=12)
        self.assertAlmostEqual(mean, (enc.distinct * p1 + (SMALL.B - enc.distinct) * p0).mean(), places=12)
        # a prior on one item makes the reference the cohort mixture of that item's PMFs
        prior = np.zeros(SMALL.d)
        prior[7] = 1.0
        pmf_item, mean_item, _ = rappor.bit_count_reference(enc, prior=prior)
        expected = np.mean([theory.rappor_bit_count_pmf(SMALL.B, int(enc.distinct[c, 7]), p1, p0)
                            for c in range(SMALL.C)], axis=0)
        np.testing.assert_allclose(pmf_item, expected, atol=1e-12)
        pmf_cohort, _, _ = rappor.bit_count_reference(enc, prior=prior, cohort=2)
        np.testing.assert_allclose(pmf_cohort, theory.rappor_bit_count_pmf(SMALL.B, int(enc.distinct[2, 7]), p1, p0),
                                   atol=1e-12)
        self.assertFalse(np.allclose(pmf, pmf_item))

    def test_population_bit_counts_match_the_reference(self):
        pop = population(SMALL, n=20000, dataset='zipf')
        bits = pop.reports.sum(axis=1)
        pmf, mean, var = rappor.bit_count_reference(pop.enc, prior=pop.prior)
        self.assertLess(abs(bits.mean() - mean), 5 * np.sqrt(var / len(bits)))
        self.assertLess(abs(bits.var(ddof=1) - var), 0.06 * var)
        observed = np.bincount(bits, minlength=SMALL.B + 1) / len(bits)
        self.assertLess(0.5 * np.abs(observed - pmf).sum(), 0.02)


class ItemSupport(unittest.TestCase):
    def test_item_support_is_the_all_positions_rule(self):
        pop = population(SMALL, n=300)
        support = rappor.item_support(pop.reports, pop.cohorts, pop.enc)
        for u in range(0, 300, 7):
            for x in range(SMALL.d):
                needed = np.unique(pop.enc.positions[pop.cohorts[u], x])
                self.assertEqual(support[u, x], int(pop.reports[u, needed].all()))

    def test_theoretical_item_support_probabilities(self):
        self.assertAlmostEqual(float(theory.rappor_item_support_probability(2, 0, 0.625, 0.375)), 0.375 ** 2)
        self.assertAlmostEqual(float(theory.rappor_item_support_probability(2, 1, 0.625, 0.375)), 0.625 * 0.375)
        self.assertAlmostEqual(float(theory.rappor_item_support_probability(2, 2, 0.625, 0.375)), 0.625 ** 2)
        enc, cohort, n = rappor.encoding(SMALL), 1, 40000
        overlap = enc.overlap(cohort)
        np.testing.assert_array_equal(np.diag(overlap), enc.distinct[cohort])
        reference = rappor.item_support_reference(enc, cohort)
        rng = np.random.default_rng(9)
        classes = set()
        for x in (0, 11, 23):
            items, cohorts = np.full(n, x), np.full(n, cohort)
            bloom = rappor.bloom_encode(enc, items, cohorts)
            permanent = rappor.PermanentResponses(SMALL, [x])(np.arange(n), items, bloom)
            reports = rappor.instantaneous_response(permanent, SMALL.p, SMALL.q, rng)
            rate = rappor.item_support(reports, cohorts, enc).mean(axis=0)
            expected = reference[x]
            self.assertLess(np.abs(rate - expected).max(), 5 * 0.5 / np.sqrt(n))
            classes |= set(zip(enc.distinct[cohort].tolist(), overlap[x].tolist()))
        self.assertGreaterEqual(len(classes), 5)              # several (a_y, t_xy) combinations were exercised


class FakeUsers(unittest.TestCase):
    def setUp(self):
        self.enc = rappor.encoding(PILOT)
        self.rng = np.random.default_rng(21)
        self.cohorts = rappor.assign_cohorts(700, PILOT.C, self.rng)
        self.targets = [3, 17, 40, 41, 99, 120, 150, 200, 201, 255]

    def test_targets_follow_the_common_set_rule(self):
        selected = rappor.select_targets(self.targets, 4, 5000, self.rng)
        self.assertEqual(selected.shape, (5000, 4))
        self.assertTrue(np.isin(selected, self.targets).all())
        self.assertTrue(all(len(set(row)) == 4 for row in selected[:500].tolist()))
        share = np.bincount(selected.ravel(), minlength=256)[self.targets] / 5000
        self.assertLess(np.abs(share - 0.4).max(), 0.04)                     # each target chosen r'/r of the time
        self.assertEqual(rappor.select_targets([1, 2], 4, 3, self.rng).shape, (3, 2))   # r' capped at r

    def test_mga_a_reports_have_the_fixed_budget_and_hold_their_targets(self):
        budget = rappor.mga_a_budget(self.enc)
        self.assertEqual(budget, 48)
        fake = rappor.mga_a_reports(self.enc, self.cohorts, self.targets, 4, self.rng)
        np.testing.assert_array_equal(fake.reports.sum(axis=1), budget)
        np.testing.assert_array_equal(fake.budgets, budget)
        np.testing.assert_array_equal(fake.requested, 4)
        np.testing.assert_array_equal(fake.realized, 4)
        self.assertFalse(fake.infeasible.any())
        support = rappor.item_support(fake.reports, self.cohorts, self.enc)
        self.assertTrue(np.take_along_axis(support, fake.selected_targets, axis=1).all())
        self.assertTrue(set(np.unique(fake.reports)) <= {0, 1})

    def test_apa_histogram_is_the_exact_allocation(self):
        for m in (1, 13, 102, 700):
            cohorts = self.cohorts[:m]
            budgets = rappor.apa_budgets(self.enc, cohorts, np.random.default_rng(m))
            pmf, _, _ = rappor.bit_count_reference(self.enc, cohort_weights=np.bincount(cohorts, minlength=PILOT.C))
            quota = apa_quota(m, pmf)
            self.assertEqual(quota.sum(), m)
            np.testing.assert_array_equal(np.bincount(budgets, minlength=PILOT.B + 1), quota)
            self.assertTrue((np.abs(quota - m * pmf) < 1).all())             # omega[k] within one of m * P(K = k)
        budgets = rappor.apa_budgets(self.enc, self.cohorts, np.random.default_rng(1), reference='cohort')
        for c in range(PILOT.C):
            pmf, _, _ = rappor.bit_count_reference(self.enc, cohort=c)
            np.testing.assert_array_equal(np.bincount(budgets[self.cohorts == c], minlength=PILOT.B + 1),
                                          apa_quota(int((self.cohorts == c).sum()), pmf))
        self.assertEqual(len(rappor.apa_budgets(self.enc, self.cohorts[:0], self.rng)), 0)

    def test_apa_reports_have_exactly_their_budget(self):
        for reference in rappor.APA_REFERENCES:
            fake = rappor.apa_reports(self.enc, self.cohorts, self.targets, 4, self.rng, reference=reference)
            np.testing.assert_array_equal(fake.reports.sum(axis=1), fake.budgets)
            self.assertEqual(len(fake.reports), len(self.cohorts))            # nothing dropped or redrawn
            self.assertGreater(len(np.unique(fake.budgets)), 10)
            np.testing.assert_array_equal(fake.realized[~fake.infeasible], 4)

    def test_infeasible_reports_are_recorded_and_keep_their_budget(self):
        enc = rappor.encoding(SMALL)
        cohorts = np.arange(400) % SMALL.C
        selected = rappor.select_targets(range(20), 4, 400, self.rng)
        budgets = self.rng.integers(0, 8, size=400)
        for policy in ('reduce_targets', 'partial'):
            fake = rappor.craft_reports(enc, cohorts, selected, budgets, np.random.default_rng(4), policy)
            np.testing.assert_array_equal(fake.reports.sum(axis=1), budgets)  # the budget is never raised
            np.testing.assert_array_equal(fake.infeasible, fake.union_size > budgets)
            self.assertTrue(fake.infeasible.any() and (~fake.infeasible).any())
            np.testing.assert_array_equal(fake.requested, 4)
            self.assertTrue((fake.realized[fake.infeasible] < 4).all())
            np.testing.assert_array_equal(fake.realized[~fake.infeasible], 4)
            np.testing.assert_array_equal(fake.realized[budgets == 0], 0)
            support = rappor.item_support(fake.reports, cohorts, enc)
            covered = np.take_along_axis(support, selected, axis=1).sum(axis=1)
            self.assertTrue((covered >= fake.realized).all())                 # realized targets are in the report
        with self.assertRaises(rappor.InfeasibleTargets):
            rappor.craft_reports(enc, cohorts, selected, budgets, np.random.default_rng(4), 'raise')
        with self.assertRaises(ValueError):
            rappor.craft_reports(enc, cohorts, selected, budgets, np.random.default_rng(4), 'grow_budget')
        with self.assertRaises(ValueError):
            rappor.craft_reports(enc, cohorts, selected, np.full(400, SMALL.B + 1), np.random.default_rng(4))

    def test_reduce_targets_drops_whole_targets_and_partial_spends_on_the_rest(self):
        enc = rappor.encoding(PILOT)
        cohorts = np.zeros(200, dtype=np.int64)
        selected = rappor.select_targets(self.targets, 4, 200, self.rng)
        union = np.array([len(np.unique(enc.positions[0, row])) for row in selected])
        budgets = np.full(200, 5)
        self.assertTrue((union > 5).all())
        reduced = rappor.craft_reports(enc, cohorts, selected, budgets, np.random.default_rng(1), 'reduce_targets')
        partial = rappor.craft_reports(enc, cohorts, selected, budgets, np.random.default_rng(1), 'partial')
        self.assertTrue(reduced.infeasible.all() and partial.infeasible.all())
        # two 2-bit signatures always fit in 5 bits; a third only when signatures share or repeat a position
        self.assertTrue(((reduced.realized >= 2) & (reduced.realized <= 3)).all())
        self.assertTrue((reduced.realized == 2).any())
        for i in range(200):
            needed = np.unique(enc.positions[0, selected[i]])
            self.assertEqual(partial.reports[i, needed].sum(), 5)             # all five bits on target positions
            self.assertGreaterEqual(reduced.reports[i, needed].sum(), 4)


class Runs(unittest.TestCase):
    def test_reproducible_from_the_seed(self):
        first, second, other = population(seed=8), population(seed=8), population(seed=9)
        for name in ('items', 'cohorts', 'bloom', 'permanent', 'reports', 'targets'):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        self.assertTrue((first.reports != other.reports).any())
        for attack in ('mga-a', 'apa'):
            a = rappor_run.simulate_run(first, 0.1, attack)
            b = rappor_run.simulate_run(second, 0.1, attack)
            np.testing.assert_array_equal(a.visible.reports, b.visible.reports)
            np.testing.assert_array_equal(a.truth.selected_targets, b.truth.selected_targets)

    def test_streams_are_independent(self):
        # another population prior changes the items only: cohorts, targets and the IRR uniforms keep their draws
        zipf, uniform = population(dataset='zipf', seed=8), population(dataset='uniform', seed=8)
        self.assertTrue((zipf.items != uniform.items).any())
        np.testing.assert_array_equal(zipf.cohorts, uniform.cohorts)
        np.testing.assert_array_equal(zipf.targets, uniform.targets)
        streams = [rappor_run.stream(8, name).random(4).tolist() for name in ('population', 'cohort', 'prr', 'irr',
                                                                               'targets', 'attack')]
        self.assertEqual(len({tuple(s) for s in streams}), 6)

    def test_attacked_runs_are_matched_to_the_genuine_only_run(self):
        pop = population(n=2048)
        base = rappor_run.simulate_run(pop, 0.0, 'none')
        self.assertEqual(base.truth.n_malicious, 0)
        np.testing.assert_array_equal(base.visible.reports, pop.reports)
        for beta in (0.05, 0.2):
            m = int(round(2048 * beta))
            runs = {attack: rappor_run.simulate_run(pop, beta, attack) for attack in ('mga-a', 'apa')}
            for run in runs.values():
                t = run.truth
                self.assertEqual((t.n_genuine, t.n_malicious), (2048 - m, m))
                np.testing.assert_array_equal(t.labels, np.r_[np.zeros(2048 - m), np.ones(m)])
                np.testing.assert_array_equal(run.visible.reports[:2048 - m], pop.reports[:2048 - m])
                np.testing.assert_array_equal(run.visible.cohorts, pop.cohorts)         # cohorts are not chosen
                np.testing.assert_array_equal(t.targets, pop.targets)
                np.testing.assert_array_equal(t.replaced_reports, pop.reports[2048 - m:])
                np.testing.assert_array_equal(t.items[2048 - m:], -1)
                # the crafted reports are submitted as they are: exactly the budgeted number of one bits
                np.testing.assert_array_equal(run.visible.reports[2048 - m:].sum(axis=1), t.budgets)
            self.assertTrue((runs['mga-a'].visible.reports != runs['apa'].visible.reports).any())
        with self.assertRaises(ValueError):
            rappor_run.simulate_run(pop, 0.1, 'none')
        with self.assertRaises(ValueError):
            rappor_run.simulate_run(pop, 0.0, 'apa')

    def test_visible_data_holds_no_ground_truth(self):
        pop = population(n=1024)
        run = rappor_run.simulate_run(pop, 0.1, 'apa')
        self.assertEqual(set(vars(run.visible)), set(rappor_run.VISIBLE_FIELDS))
        self.assertFalse(set(vars(run.visible)) & TRUTH_NAMES)
        np.testing.assert_array_equal(run.visible.A, pop.enc.A)
        self.assertEqual(run.visible.parameters, PILOT.as_dict())
        # the theoretical reference handed to the detector is the public-dictionary one, not the population's
        np.testing.assert_allclose(run.visible.bit_count_pmf, rappor.bit_count_reference(pop.enc)[0])
        np.testing.assert_array_equal(run.visible.item_support(),
                                      rappor.item_support(run.visible.reports, pop.cohorts, pop.enc))
        np.testing.assert_array_equal(run.truth.bloom(pop.enc, pop.cohorts)[:run.truth.n_genuine],
                                      pop.bloom[:run.truth.n_genuine])

    def test_stored_run_keeps_the_two_parts_apart(self):
        pop = population(n=1024)
        run = rappor_run.simulate_run(pop, 0.2, 'mga-a')
        with tempfile.TemporaryDirectory() as directory:
            visible_path, truth_path = rappor_run.save_run(run, directory, 'run')
            with np.load(visible_path) as z:
                self.assertFalse(set(z.files) & TRUTH_NAMES)
            back = rappor_run.load_run(directory, 'run')
            for part in ('visible', 'truth'):
                for name, value in vars(getattr(run, part)).items():
                    loaded = getattr(getattr(back, part), name)
                    if isinstance(value, np.ndarray):
                        np.testing.assert_array_equal(loaded, value, err_msg=name)
                    elif isinstance(value, float):
                        self.assertAlmostEqual(loaded, value, msg=name)
                    else:
                        self.assertEqual(loaded, value, msg=name)
            os.remove(truth_path)                              # the detector-visible part loads on its own
            alone = rappor_run.load_visible(directory, 'run')
            np.testing.assert_array_equal(alone.reports, run.visible.reports)
            np.testing.assert_array_equal(alone.item_support_count, run.visible.item_support_count)


class Validation(unittest.TestCase):
    def test_distances(self):
        a, b = np.array([4, 0, 0]), np.array([0, 2, 2])
        self.assertAlmostEqual(rappor_validation.total_variation(a, a), 0.0)
        self.assertAlmostEqual(rappor_validation.total_variation(a, b), 1.0)
        self.assertAlmostEqual(rappor_validation.jensen_shannon(a, b), 1.0)
        self.assertAlmostEqual(rappor_validation.jensen_shannon(b, b), 0.0)
        self.assertAlmostEqual(rappor_validation.total_variation([1, 1], [3, 1]), 0.25)

    def test_small_experiment_writes_every_table(self):
        with tempfile.TemporaryDirectory() as directory:
            rappor_validation.main(['-o', directory, '--n', '512', '--experiments', '2', '--ratios', '0.1',
                                    '--processes', '1', '--save-runs', 'first'])
            tables = os.path.join(directory, 'tables')
            for name in ('per_run_metrics', 'mechanism_per_run', 'mechanism_correctness',
                         'item_support_probability', 'distribution_matching', 'attack_effectiveness',
                         'cohort_encoding', 'cohort_reports', 'histograms', 'theoretical_bit_support'):
                self.assertTrue(os.path.getsize(os.path.join(tables, f'{name}.csv')) > 0, name)
            self.assertTrue(os.path.exists(os.path.join(directory, 'validation_report.md')))
            import pandas as pd
            runs = pd.read_csv(os.path.join(tables, 'per_run_metrics.csv'))
            # one genuine-only run per population and replicate, never one per attack
            self.assertEqual(len(runs[runs.group == 'genuine']), 2 * 2)
            self.assertEqual(len(runs[runs.group == 'malicious']), 2 * 2 * 2)
            self.assertTrue((runs[runs.group == 'malicious'].reports == 51).all())
            stored = [f for f in os.listdir(os.path.join(directory, 'runs')) if f.endswith('.visible.npz')]
            self.assertEqual(len(stored), 2 * 3)


if __name__ == '__main__':
    unittest.main()
