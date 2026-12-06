"""
python experiences.py main          # 9 problèmes x 9 configurations x 30 exécutions
python experiences.py sensitivity   # grille beta x p_min, puis alpha (méthode RD)
python experiences.py all
"""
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
SETTINGS = {"continu": dict(pop_size=50, generations=1000),
            "tsp": dict(pop_size=100, generations=1000)}

DEFAULT = dict(alpha=0.3, p_min=0.02)
MAIN = {
    "uniform": ("uniform", {}),
    "pm": ("pm", dict(DEFAULT)),
    "ap": ("ap", dict(DEFAULT, beta=0.3)),
    "rd": ("rd", dict(DEFAULT, beta=0.3, eps=0.01)),
}
MAIN.update({f"seul{k}": ("fixed", dict(op=k)) for k in range(5)})

SENS_PROBLEMS = ["rastrigin-30", "ackley-30", "tsp-st70", "tsp-kroA100"]
SENS_BETA = [0.05, 0.1, 0.3, 0.6, 1.0]
SENS_PMIN = [0.0, 0.01, 0.02, 0.05, 0.1]
SENS_ALPHA = [0.05, 0.1, 0.3, 0.6, 1.0]

SAMPLE_EVERY = 10

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultats")


# même graine pour toutes les configurations d'une exécution (nombres aléatoires communs)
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


def campaign_tasks(name, runs):
    T = []
    if name == "main":
        for pb in PROBLEMS:
            for label, (pol, params) in MAIN.items():
                T += [(pb, label, pol, params, r) for r in range(runs)]
    elif name == "sensitivity":
        for pb in SENS_PROBLEMS:
            for b in SENS_BETA:
                for p in SENS_PMIN:
                    T += [(pb, f"beta={b},pmin={p}", "rd", dict(alpha=0.3, p_min=p, beta=b, eps=0.01), r)
                          for r in range(runs)]
            for a in SENS_ALPHA:
                T += [(pb, f"alpha={a}", "rd", dict(alpha=a, p_min=0.02, beta=0.3, eps=0.01), r)
                      for r in range(runs)]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign", choices=["main", "sensitivity", "all"])
    ap.add_argument("--runs", type=int, default=RUNS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in (["main", "sensitivity"] if a.campaign == "all" else [a.campaign]):
        T = campaign_tasks(name, a.runs)
        t0 = time.time()
        with Pool(a.workers) as pool:
            res = []
            for i, r in enumerate(pool.imap_unordered(task, T, chunksize=4), 1):
                res.append(r)
                if i % 200 == 0 or i == len(T):
                    print(f"[{name}] {i}/{len(T)} exécutions ({time.time() - t0:.0f} s)", flush=True)
        with open(os.path.join(OUT, f"{name}.pkl"), "wb") as f:
            pickle.dump(res, f)
        print(f"[{name}] terminé en {time.time() - t0:.0f} s -> resultats/{name}.pkl")


if __name__ == "__main__":
    main()
