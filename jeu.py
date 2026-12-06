from __future__ import annotations
import numpy as np


class Policy:
    name = "policy"

    def __init__(self, K):
        self.K = K
        self.probs = np.full(K, 1.0 / K)

    def update(self, ops, rewards):
        pass


class Uniform(Policy):
    name = "Uniforme"


class Fixed(Policy):
    def __init__(self, K, op=0):
        super().__init__(K)
        self.probs = np.eye(K)[op]
        self.name = f"Seul-{op}"


class _Credit(Policy):
    def __init__(self, K, alpha=0.3, p_min=0.02):
        super().__init__(K)
        self.alpha, self.p_min = alpha, p_min
        self.q = np.zeros(K)

    def update(self, ops, rewards):
        for k in range(self.K):
            r = rewards[ops == k]
            # gain estimé = moyenne lissée des récompenses ; un opérateur non utilisé garde son estimation
            if len(r):
                self.q[k] = (1 - self.alpha) * self.q[k] + self.alpha * r.mean()
        self._update_probs()

    def _update_probs(self):
        raise NotImplementedError


class ProbabilityMatching(_Credit):
    name = "PM"

    def _update_probs(self):
        s = self.q.sum()
        if s > 0:
            self.probs = self.p_min + (1 - self.K * self.p_min) * self.q / s


class AdaptivePursuit(_Credit):
    name = "AP"

    def __init__(self, K, alpha=0.3, p_min=0.02, beta=0.3):
        super().__init__(K, alpha, p_min)
        self.beta = beta

    def _update_probs(self):
        if self.q.max() <= 0:
            return
        target = np.full(self.K, self.p_min)
        target[np.argmax(self.q)] = 1 - (self.K - 1) * self.p_min
        self.probs = self.probs + self.beta * (target - self.probs)


class ReplicatorDynamics(_Credit):
    name = "RD (jeu)"

    def __init__(self, K, alpha=0.3, p_min=0.02, beta=0.3, eps=0.01):
        super().__init__(K, alpha, p_min)
        self.beta, self.eps = beta, eps

    def _update_probs(self):
        m = self.q.max()
        if m <= 0:
            return
        # réplicateur : x_k grandit si son gain dépasse le gain moyen x.pi
        fitness = self.q / m + self.eps
        x = self.probs
        x_new = x * fitness / np.dot(x, fitness)
        x = (1 - self.beta) * x + self.beta * x_new
        # plancher p_min pour qu'aucun opérateur ne disparaisse
        self.probs = self.p_min + (1 - self.K * self.p_min) * x / x.sum()


POLICIES = {"fixed": Fixed, "uniform": Uniform, "pm": ProbabilityMatching, "ap": AdaptivePursuit,
            "rd": ReplicatorDynamics}


def make_policy(name, K, **params):
    return POLICIES[name](K, **params)
