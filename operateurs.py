import numpy as np


# chaque opérateur renvoie (enfants, fitness du parent de référence)
def tournament(fit, m, rng, k=2):
    cand = rng.integers(0, len(fit), size=(m, k))
    return cand[np.arange(m), np.argmin(fit[cand], axis=1)]


def sbx_pm(pb, pop, fit, m, rng, eta_c=15.0, eta_m=20.0):
    i, j = tournament(fit, m, rng), tournament(fit, m, rng)
    p1, p2 = pop[i], pop[j]
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
    child = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    swap = rng.random(p1.shape) < 0.5
    child = np.where(swap, 0.5 * ((1 - beta) * p1 + (1 + beta) * p2), child)
    mut = rng.random(child.shape) < 1.0 / pb.dim
    u = rng.random(child.shape)
    delta = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
    child = np.where(mut, child + delta * (pb.hi - pb.lo), child)
    return np.clip(child, pb.lo, pb.hi), np.minimum(fit[i], fit[j])


def blx(pb, pop, fit, m, rng, alpha=0.5):
    i, j = tournament(fit, m, rng), tournament(fit, m, rng)
    lo, hi = np.minimum(pop[i], pop[j]), np.maximum(pop[i], pop[j])
    span = hi - lo
    child = rng.uniform(lo - alpha * span, hi + alpha * span)
    return np.clip(child, pb.lo, pb.hi), np.minimum(fit[i], fit[j])


def de_rand1(pb, pop, fit, m, rng, F=0.5, CR=0.9):
    t = tournament(fit, m, rng)
    a, b, c = (rng.integers(0, len(pop), m) for _ in range(3))
    mutant = pop[a] + F * (pop[b] - pop[c])
    cross = rng.random(mutant.shape) < CR
    cross[np.arange(m), rng.integers(0, pb.dim, m)] = True
    child = np.where(cross, mutant, pop[t])
    return np.clip(child, pb.lo, pb.hi), fit[t]


def gauss_local(pb, pop, fit, m, rng, scale=0.1):
    t = tournament(fit, m, rng)
    sigma = np.maximum(scale * pop.std(axis=0), 1e-12)
    child = pop[t] + rng.normal(size=(m, pb.dim)) * sigma
    return np.clip(child, pb.lo, pb.hi), fit[t]


def cauchy_jump(pb, pop, fit, m, rng, scale=0.1):
    t = tournament(fit, m, rng)
    mask = rng.random((m, pb.dim)) < 2.0 / pb.dim
    mask[np.arange(m), rng.integers(0, pb.dim, m)] = True
    child = pop[t] + mask * rng.standard_cauchy((m, pb.dim)) * scale * (pb.hi - pb.lo)
    return np.clip(child, pb.lo, pb.hi), fit[t]


OPS_CONTINU = {"SBX+PM": sbx_pm, "BLX-a": blx, "DE/rand/1": de_rand1,
             "Gauss local": gauss_local, "Cauchy": cauchy_jump}


def _ox(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.choice(n, 2, replace=False))
    child = -np.ones(n, dtype=p1.dtype)
    child[a:b + 1] = p1[a:b + 1]
    used = np.zeros(n, dtype=bool)
    used[p1[a:b + 1]] = True
    pos = np.r_[np.arange(b + 1, n), np.arange(0, a)]
    order = np.r_[p2[b + 1:], p2[:b + 1]]
    order = order[~used[order]]
    child[pos] = order
    return child


def ox(pb, pop, fit, m, rng):
    i, j = tournament(fit, m, rng), tournament(fit, m, rng)
    return np.array([_ox(pop[a], pop[b], rng) for a, b in zip(i, j)]), np.minimum(fit[i], fit[j])


def swap(pb, pop, fit, m, rng):
    t = tournament(fit, m, rng)
    ch = pop[t].copy()
    a = rng.integers(0, pb.n, m)
    b = rng.integers(0, pb.n, m)
    r = np.arange(m)
    ch[r, a], ch[r, b] = ch[r, b], ch[r, a].copy()
    return ch, fit[t]


def inversion(pb, pop, fit, m, rng):
    t = tournament(fit, m, rng)
    ch = pop[t].copy()
    for k in range(m):
        a, b = sorted(rng.choice(pb.n, 2, replace=False))
        ch[k, a:b + 1] = ch[k, a:b + 1][::-1]
    return ch, fit[t]


def insertion(pb, pop, fit, m, rng):
    t = tournament(fit, m, rng)
    ch = pop[t].copy()
    for k in range(m):
        a, b = rng.choice(pb.n, 2, replace=False)
        city = ch[k, a]
        row = np.delete(ch[k], a)
        ch[k] = np.insert(row, b, city)
    return ch, fit[t]


def two_opt_greedy(pb, pop, fit, m, rng):
    t = tournament(fit, m, rng)
    ch = pop[t].copy()
    D, n = pb.dist, pb.n
    for k in range(m):
        tour = ch[k]
        # teste toutes les inversions qui commencent en i (coût O(n)) et garde la meilleure si elle améliore
        i = rng.integers(0, n - 2)
        js = np.arange(i + 2, n)
        a, b = tour[i], tour[i + 1]
        c, d = tour[js], tour[(js + 1) % n]
        delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
        if len(delta) and delta.min() < 0:
            j = js[np.argmin(delta)]
            tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
    return ch, fit[t]


OPS_TSP = {"OX": ox, "Échange": swap, "Inversion": inversion,
             "Insertion": insertion, "2-opt glouton": two_opt_greedy}


def operators_for(pb):
    ops = OPS_CONTINU if pb.family == "continu" else OPS_TSP
    return list(ops.values()), list(ops.keys())
