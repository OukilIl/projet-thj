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

class TestOperators(unittest.TestCase):
    def test_permutations_valid(self):
        pb, rng = get_problem("tsp-eil51"), np.random.default_rng(0)
        pop = pb.init(20, rng)
        fit = pb.evaluate(pop)
        for op in operators_for(pb)[0]:
            ch, ref = op(pb, pop, fit, 15, rng)
            for c in ch:
                self.assertEqual(sorted(c), list(range(51)))

class TestGame(unittest.TestCase):
    def test_probabilities_simplex_and_floor(self):
        rng = np.random.default_rng(0)
        for name in ("pm", "ap", "rd"):
            pol = make_policy(name, 5, p_min=0.02)
            for _ in range(200):
                ops = rng.integers(0, 5, 50)
                pol.update(ops, rng.random(50)*(ops == 3))
                self.assertAlmostEqual(pol.probs.sum(), 1.0)
                self.assertTrue((pol.probs >= 0.02 - 1e-12).all())

if __name__ == "__main__":
    unittest.main()
