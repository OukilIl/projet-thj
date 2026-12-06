from __future__ import annotations
import time
import numpy as np
from operateurs import operators_for


def run_ga(problem, policy, pop_size, generations, rng):
    ops, _ = operators_for(problem)
    K = len(ops)
    t0 = time.perf_counter()
    t_game = 0.0
    pop = problem.init(pop_size, rng)
    fit = problem.evaluate(pop)
    evals = pop_size
    best = [fit.min()]
    probs = [policy.probs.copy()]
    usage = np.zeros(K)
    hit = evals if fit.min() <= problem.target else None
    for g in range(generations):
        tg = time.perf_counter()
        choice = rng.choice(K, size=pop_size, p=policy.probs)
        t_game += time.perf_counter() - tg
        children = np.empty_like(pop)
        ref = np.empty(pop_size)
        for k in range(K):
            idx = np.flatnonzero(choice == k)
            if len(idx):
                children[idx], ref[idx] = ops[k](problem, pop, fit, len(idx), rng)
        cfit = problem.evaluate(children)
        evals += pop_size
        # récompense = amélioration relative par rapport au parent, dans [0, 1]
        rewards = np.maximum(0.0, ref - cfit) / (np.abs(ref) + 1e-12)
        tg = time.perf_counter()
        policy.update(choice, rewards)
        t_game += time.perf_counter() - tg
        usage += np.bincount(choice, minlength=K)
        allpop = np.concatenate([pop, children])
        allfit = np.concatenate([fit, cfit])
        keep = np.argsort(allfit, kind="stable")[:pop_size]
        pop, fit = allpop[keep], allfit[keep]
        best.append(fit[0])
        probs.append(policy.probs.copy())
        if hit is None and fit[0] <= problem.target:
            hit = evals
    return {
        "best": float(fit[0]),
        "curve": np.array(best),
        "probs": np.array(probs),
        "usage": usage / usage.sum(),
        "evals_to_target": hit,
        "time": time.perf_counter() - t0,
        "time_game": t_game,
    }
