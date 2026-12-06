import os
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


# seuil de succès = médiane de 5 essais pilotes de l'AG uniforme (graines 100-104)
CONTINUOUS = {
    "sphere": (sphere, -5.12, 5.12, 1e-4),
    "rastrigin": (rastrigin, -5.12, 5.12, 1.0),
    "rosenbrock": (rosenbrock, -2.048, 2.048, 26.0),
    "ackley": (ackley, -32.768, 32.768, 5e-2),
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


def make_continuous(name, dim):
    return ContinuousProblem(name, dim)


DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tsplib")

TSP_INSTANCES = {"eil51": 426, "berlin52": 7542, "st70": 675, "eil76": 538, "kroA100": 21282}


def read_tsplib(path):
    coords, reading = [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("NODE_COORD_SECTION"):
                reading = True
                continue
            if line.startswith("EOF") or not line:
                if reading and coords:
                    break
                continue
            if reading:
                _, x, y = line.split()[:3]
                coords.append((float(x), float(y)))
    return np.array(coords)


def euc2d_matrix(coords):
    diff = coords[:, None, :] - coords[None, :, :]
    # arrondi nint() de TSPLIB
    return np.floor(np.sqrt((diff ** 2).sum(-1)) + 0.5).astype(np.int64)


class TSPProblem:
    family = "tsp"

    def __init__(self, name, coords, optimum):
        self.name = f"tsp-{name}"
        self.coords = coords
        self.n = len(coords)
        self.dist = euc2d_matrix(coords)
        self.optimum = float(optimum)
        self.target = 1.03 * optimum

    def init(self, n, rng):
        return np.array([rng.permutation(self.n) for _ in range(n)])

    def evaluate(self, P):
        return self.dist[P, np.roll(P, -1, axis=1)].sum(axis=1).astype(float)

    def gap(self, f):
        return 100.0 * (f - self.optimum) / self.optimum


def load_tsp(name):
    return TSPProblem(name, read_tsplib(os.path.join(DATA, name + ".tsp")), TSP_INSTANCES[name])


def get_problem(name):
    if name.startswith("tsp-"):
        return load_tsp(name[4:])
    fname, dim = name.rsplit("-", 1)
    return make_continuous(fname, int(dim))
