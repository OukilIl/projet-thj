import numpy as np
from operateurs import operators_for

def run_ga(problem, pop_size, generations, rng):
    ops, _ = operators_for(problem)
    K = len(ops)
    pop = problem.init(pop_size, rng)
    fit = problem.evaluate(pop)
    best = [fit.min()]
    for g in range(generations):
        choice = rng.integers(0, K, size=pop_size)
        children = np.empty_like(pop)
        ref = np.empty(pop_size)
        for k in range(K):
            idx = np.flatnonzero(choice == k)
            if len(idx):
                children[idx], ref[idx] = ops[k](problem, pop, fit, len(idx), rng)
        cfit = problem.evaluate(children)
        allpop = np.concatenate([pop, children])
        allfit = np.concatenate([fit, cfit])
        keep = np.argsort(allfit)[:pop_size]
        pop, fit = allpop[keep], allfit[keep]
        best.append(fit[0])
    return {"best": float(fit[0]), "curve": np.array(best)}
