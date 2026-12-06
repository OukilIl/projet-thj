import numpy as np
from problemes import get_problem
from operateurs import operators_for
pb = get_problem("tsp-eil51")
rng = np.random.default_rng(0)
pop = pb.init(10, rng)
fit = pb.evaluate(pop)
for op in operators_for(pb)[0]:
    ch, ref = op(pb, pop, fit, 5, rng)
    for c in ch:
        assert sorted(c) == list(range(51))
print("ok")
