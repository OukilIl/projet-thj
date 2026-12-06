import numpy as np

class Policy:
    name = "policy"
    def __init__(self, K):
        self.K = K
        self.probs = np.full(K, 1.0/K)
    def update(self, ops, rewards):
        pass

class Uniform(Policy):
    name = "Uniforme"

class Fixed(Policy):
    def __init__(self, K, op=0):
        super().__init__(K)
        self.probs = np.eye(K)[op]
        self.name = f"Seul-{op}"

POLICIES = {"fixed": Fixed, "uniform": Uniform}

def make_policy(name, K, **params):
    return POLICIES[name](K, **params)
