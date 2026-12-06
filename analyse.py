"""python analyse.py"""
from __future__ import annotations
import collections, math, os, pickle
import numpy as np
from problemes import get_problem
from stats import mann_whitney, a12, ert
import experiences as C

ROOT = os.path.dirname(os.path.abspath(__file__))
RES, TAB = os.path.join(ROOT, "resultats"), os.path.join(ROOT, "resultats/tableaux")
ADAPT = ["uniform", "pm", "ap", "rd"]
LABEL = {"uniform": "Uniforme", "pm": "PM", "ap": "AP", "rd": "RD (jeu)"}

def load(name):
    with open(os.path.join(RES, f"{name}.pkl"), "rb") as f:
        rows = pickle.load(f)
    D = collections.defaultdict(list)
    for r in rows:
        D[(r["problem"], r["config"])].append(r)
    for k in D:
        D[k].sort(key=lambda r: r["run"])
    return D

def short(pb):
    return pb.replace("tsp-", "").replace("-30", " (d=30)").capitalize() if not pb.startswith("tsp") else pb[4:]

def fmt(v):
    if v == 0:
        return "0"
    return f"{v:.2e}" if abs(v) < 1e-2 or abs(v) >= 1e4 else f"{v:.3g}"

def main():
    D = load("main")
    print(f"loaded {len(D)} entries")

if __name__ == "__main__":
    main()
