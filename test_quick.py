import numpy as np
from problemes import get_problem
from ag import run_ga
pb = get_problem("sphere-10")
out = run_ga(pb, 20, 100, np.random.default_rng(42))
print(f"sphere best = {out['best']}")
assert out["best"] < 1.0
print("ok")
