import numpy as np


def sphere(X):
    return np.sum(X ** 2, axis=1)


def rastrigin(X):
    return 10 * X.shape[1] + np.sum(X ** 2 - 10 * np.cos(2 * np.pi * X), axis=1)


def rosenbrock(X):
    return np.sum(100 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2, axis=1)


def ackley(X):
    d = X.shape[1]
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, axis=1) / d))
            - np.exp(np.sum(np.cos(2 * np.pi * X), axis=1) / d) + 20 + np.e)


CONTINUOUS = {
    "sphere": (sphere, -5.12, 5.12, 1e-8),
    "rastrigin": (rastrigin, -5.12, 5.12, 1e-6),
    "rosenbrock": (rosenbrock, -2.048, 2.048, 1e-4),
    "ackley": (ackley, -32.768, 32.768, 1e-6),
}


class ContinuousProblem:
    family = "continu"
    def __init__(self, name, dim):
        self.fn, self.lo, self.hi, self.target = CONTINUOUS[name]
        self.name = f"{name}-{dim}"
        self.dim = dim
        self.optimum = 0.0
    def init(self, n, rng):
        return rng.uniform(self.lo, self.hi, size=(n, self.dim))
    def evaluate(self, X):
        return self.fn(X)
    def gap(self, f):
        return f


def get_problem(name):
    fname, dim = name.rsplit("-", 1)
    return ContinuousProblem(fname, int(dim))
