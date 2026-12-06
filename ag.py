import numpy as np
from operateurs import operators_for

def run_ga(problem, policy, pop_size, generations, rng):
    ops, _ = operators_for(problem)
    K = len(ops)
    pop = problem.init(pop_size, rng)
    fit = problem.evaluate(pop)
    best = [fit.min()]
    probs = [policy.probs.copy()]
    for g in range(generations):
        choice = rng.choice(K, size=pop_size, p=policy.probs)
        children = np.empty_like(pop)
        ref = np.empty(pop_size)
        for k in range(K):
            idx = np.flatnonzero(choice == k)
            if len(idx):
                children[idx], ref[idx] = ops[k](problem, pop, fit, len(idx), rng)
        cfit = problem.evaluate(children)
        rewards = np.maximum(0.0, ref - cfit) / (np.abs(ref) + 1e-12)
        policy.update(choice, rewards)
        allpop = np.concatenate([pop, children])
        allfit = np.concatenate([fit, cfit])
        keep = np.argsort(allfit)[:pop_size]
        pop, fit = allpop[keep], allfit[keep]
        best.append(fit[0])
        probs.append(policy.probs.copy())
    return {"best": float(fit[0]), "curve": np.array(best), "probs": np.array(probs)}
