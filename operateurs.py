import numpy as np

def tournament(fit, m, rng, k=2):
    cand = rng.integers(0, len(fit), size=(m, k))
    return cand[np.arange(m), np.argmin(fit[cand], axis=1)]

def sbx_pm(pb, pop, fit, m, rng, eta_c=15.0, eta_m=20.0):
    i, j = tournament(fit, m, rng), tournament(fit, m, rng)
    p1, p2 = pop[i], pop[j]
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2*u)**(1/(eta_c+1)), (1/(2*(1-u)))**(1/(eta_c+1)))
    child = 0.5 * ((1+beta)*p1 + (1-beta)*p2)
    swap = rng.random(p1.shape) < 0.5
    child = np.where(swap, 0.5*((1-beta)*p1 + (1+beta)*p2), child)
    mut = rng.random(child.shape) < 1.0/pb.dim
    u = rng.random(child.shape)
    delta = np.where(u < 0.5, (2*u)**(1/(eta_m+1))-1, 1-(2*(1-u))**(1/(eta_m+1)))
    child = np.where(mut, child + delta*(pb.hi - pb.lo), child)
    return np.clip(child, pb.lo, pb.hi), np.minimum(fit[i], fit[j])

def blx(pb, pop, fit, m, rng, alpha=0.5):
    i, j = tournament(fit, m, rng), tournament(fit, m, rng)
    lo, hi = np.minimum(pop[i], pop[j]), np.maximum(pop[i], pop[j])
    span = hi - lo
    child = rng.uniform(lo - alpha*span, hi + alpha*span)
    return np.clip(child, pb.lo, pb.hi), np.minimum(fit[i], fit[j])

def de_rand1(pb, pop, fit, m, rng, F=0.5, CR=0.9):
    t = tournament(fit, m, rng)
    a, b, c = (rng.integers(0, len(pop), m) for _ in range(3))
    mutant = pop[a] + F*(pop[b] - pop[c])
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
    mask = rng.random((m, pb.dim)) < 2.0/pb.dim
    mask[np.arange(m), rng.integers(0, pb.dim, m)] = True
    child = pop[t] + mask * rng.standard_cauchy((m, pb.dim)) * scale*(pb.hi - pb.lo)
    return np.clip(child, pb.lo, pb.hi), fit[t]

OPS_CONTINU = {"SBX+PM": sbx_pm, "BLX-a": blx, "DE/rand/1": de_rand1,
             "Gauss local": gauss_local, "Cauchy": cauchy_jump}

def operators_for(pb):
    return list(OPS_CONTINU.values()), list(OPS_CONTINU.keys())
