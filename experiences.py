"""python experiences.py main"""
from __future__ import annotations
import argparse, os, pickle, time
from multiprocessing import Pool
import numpy as np
from problemes import get_problem
from jeu import make_policy
from operateurs import operators_for
from ag import run_ga

CONTINUOUS = ["sphere-30", "rastrigin-30", "rosenbrock-30", "ackley-30"]
TSP = ["tsp-eil51", "tsp-berlin52", "tsp-st70", "tsp-eil76", "tsp-kroA100"]
PROBLEMS = CONTINUOUS + TSP
RUNS = 30
SETTINGS = {"continu": dict(pop_size=50, generations=1000), "tsp": dict(pop_size=100, generations=1000)}
DEFAULT = dict(alpha=0.3, p_min=0.02)
MAIN = {"uniform": ("uniform", {}), "pm": ("pm", dict(DEFAULT)),
        "ap": ("ap", dict(DEFAULT, beta=0.3)), "rd": ("rd", dict(DEFAULT, beta=0.3, eps=0.01))}
MAIN.update({f"seul{k}": ("fixed", dict(op=k)) for k in range(5)})
SAMPLE_EVERY = 10
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")

def seed_of(problem, run):
    return 1000 * PROBLEMS.index(problem) + run

def task(args):
    problem, label, policy, params, run = args
    pb = get_problem(problem)
    K = len(operators_for(pb)[0])
    out = run_ga(pb, make_policy(policy, K, **params), rng=np.random.default_rng(seed_of(problem, run)),
                 **SETTINGS[pb.family])
    s = SAMPLE_EVERY
    return dict(problem=problem, config=label, run=run, best=out["best"], gap=float(pb.gap(out["best"])),
                curve=out["curve"][::s], probs=out["probs"][::s].astype(np.float32), usage=out["usage"],
                evals_to_target=out["evals_to_target"], time=out["time"], time_game=out["time_game"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign", choices=["main"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    T = []
    for pb in PROBLEMS:
        for label, (pol, params) in MAIN.items():
            T += [(pb, label, pol, params, r) for r in range(RUNS)]
    t0 = time.time()
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        res = list(pool.imap_unordered(task, T, chunksize=4))
    with open(os.path.join(OUT, f"{a.campaign}.pkl"), "wb") as f:
        pickle.dump(res, f)
    print(f"done in {time.time() - t0:.0f} s")

if __name__ == "__main__":
    main()
