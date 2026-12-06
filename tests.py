import unittest
import numpy as np
from problemes import get_problem
from operateurs import operators_for
from jeu import make_policy, ReplicatorDynamics
from stats import mann_whitney, a12, rankdata
from ag import run_ga


class TestProblems(unittest.TestCase):
    def test_continuous_optimum(self):
        for name in ("sphere-10", "rastrigin-10", "ackley-10"):
            pb = get_problem(name)
            self.assertAlmostEqual(pb.evaluate(np.zeros((1, 10)))[0], 0.0, places=10)
        pb = get_problem("rosenbrock-10")
        self.assertAlmostEqual(pb.evaluate(np.ones((1, 10)))[0], 0.0)

    def test_tsp_distances(self):
        pb = get_problem("tsp-berlin52")
        self.assertEqual(pb.n, 52)
        self.assertTrue((pb.dist == pb.dist.T).all() and (np.diag(pb.dist) == 0).all())
        self.assertEqual(pb.evaluate(np.arange(52)[None])[0], 22205)


class TestOperators(unittest.TestCase):
    def test_permutations_valid(self):
        pb, rng = get_problem("tsp-eil51"), np.random.default_rng(0)
        pop = pb.init(20, rng)
        fit = pb.evaluate(pop)
        for op in operators_for(pb)[0]:
            ch, ref = op(pb, pop, fit, 15, rng)
            self.assertEqual(ch.shape, (15, 51))
            for c in ch:
                self.assertEqual(sorted(c), list(range(51)))

    def test_continuous_bounds(self):
        pb, rng = get_problem("rastrigin-30"), np.random.default_rng(0)
        pop = pb.init(20, rng)
        fit = pb.evaluate(pop)
        for op in operators_for(pb)[0]:
            ch, _ = op(pb, pop, fit, 15, rng)
            self.assertTrue(((ch >= pb.lo) & (ch <= pb.hi)).all())

    def test_two_opt_never_worse(self):
        pb, rng = get_problem("tsp-st70"), np.random.default_rng(1)
        pop = pb.init(30, rng)
        fit = pb.evaluate(pop)
        ops, names = operators_for(pb)
        ch, ref = ops[names.index("2-opt glouton")](pb, pop, fit, 30, rng)
        self.assertTrue((pb.evaluate(ch) <= ref).all())


class TestGame(unittest.TestCase):
    def test_probabilities_simplex_and_floor(self):
        rng = np.random.default_rng(0)
        for name in ("pm", "ap", "rd"):
            pol = make_policy(name, 5, p_min=0.02)
            for _ in range(200):
                ops = rng.integers(0, 5, 50)
                pol.update(ops, rng.random(50) * (ops == 3))
                self.assertAlmostEqual(pol.probs.sum(), 1.0)
                self.assertTrue((pol.probs >= 0.02 - 1e-12).all())
            self.assertEqual(int(np.argmax(pol.probs)), 3)

    def test_replicator_rest_point(self):
        pol = ReplicatorDynamics(4, p_min=0.0, beta=1.0)
        pol.probs = np.array([0.1, 0.2, 0.3, 0.4])
        pol.update(np.arange(4).repeat(10), np.full(40, 0.5))
        np.testing.assert_allclose(pol.probs, [0.1, 0.2, 0.3, 0.4])

    def test_replicator_direction(self):
        pol = ReplicatorDynamics(3, p_min=0.0, beta=1.0, eps=0.0, alpha=1.0)
        pol.update(np.array([0, 1, 2]), np.array([0.9, 0.5, 0.1]))
        self.assertTrue(pol.probs[0] > 1 / 3 > pol.probs[2])


class TestStats(unittest.TestCase):
    def test_against_scipy(self):
        try:
            from scipy.stats import mannwhitneyu
        except ImportError:
            self.skipTest("scipy absent")
        rng = np.random.default_rng(3)
        for _ in range(30):
            x, y = rng.integers(0, 8, 30).astype(float), rng.integers(1, 9, 30).astype(float)
            _, p = mann_whitney(x, y)
            ref = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic", use_continuity=True).pvalue
            self.assertAlmostEqual(p, ref, places=8)

    def test_a12_and_ranks(self):
        self.assertEqual(a12([1, 2], [3, 4]), 1.0)
        self.assertEqual(a12([1, 1], [1, 1]), 0.5)
        np.testing.assert_allclose(rankdata([3, 1, 3, 2]), [3.5, 1, 3.5, 2])


class TestGA(unittest.TestCase):
    def test_monotone_and_shapes(self):
        pb = get_problem("sphere-10")
        out = run_ga(pb, make_policy("rd", 5), 20, 30, np.random.default_rng(0))
        self.assertTrue((np.diff(out["curve"]) <= 0).all())
        self.assertEqual(out["probs"].shape, (31, 5))


if __name__ == "__main__":
    unittest.main()
