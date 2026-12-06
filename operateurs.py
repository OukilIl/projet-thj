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

OPS_CONTINU = {"SBX+PM": sbx_pm}

def operators_for(pb):
    return list(OPS_CONTINU.values()), list(OPS_CONTINU.keys())
