"""python analyse.py"""
from __future__ import annotations
import collections, math, os, pickle
import numpy as np
from problemes import get_problem
from stats import mann_whitney, a12, ert
import experiences as C

ROOT = os.path.dirname(os.path.abspath(__file__))
RES, TAB = os.path.join(ROOT, "resultats"), os.path.join(ROOT, "resultats/tableaux")
FIG = os.path.join(ROOT, "figures")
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

def table_main(D):
    os.makedirs(TAB, exist_ok=True)
    lines_tex = ["\\begin{tabular}{l" + "r"*4*len(ADAPT) + "}", "\\toprule"]
    lines_csv = []
    header = "Probleme"
    for a in ADAPT:
        header += f" & \\multicolumn{{4}}{{c}}{{{LABEL[a]}}}"
    lines_tex.append(header + " \\\\")
    sub = " & ".join(["best & moy & succ & ERT"]*len(ADAPT))
    lines_tex.append(f" & {sub} \\\\")
    lines_tex.append("\\midrule")
    csv_header = "problem," + ",".join(f"{a}_best,{a}_mean,{a}_succ,{a}_ert" for a in ADAPT)
    lines_csv.append(csv_header)
    for pb in C.PROBLEMS:
        row_tex = short(pb)
        row_csv = pb
        for a in ADAPT:
            rows = D.get((pb, a), [])
            gaps = [r["gap"] for r in rows]
            if not gaps:
                row_tex += " & - & - & - & -"
                row_csv += ",,,,"
                continue
            best = min(gaps)
            mean = np.mean(gaps)
            hits = [r["evals_to_target"] for r in rows if r["evals_to_target"] is not None]
            succ = len(hits) / len(rows)
            e = ert(hits, len(rows), C.SETTINGS[get_problem(pb).family]["generations"] * C.SETTINGS[get_problem(pb).family]["pop_size"])
            row_tex += f" & {fmt(best)} & {fmt(mean)} & {succ:.2f} & {fmt(e)}"
            row_csv += f",{best},{mean},{succ},{e}"
        lines_tex.append(row_tex + " \\\\")
        lines_csv.append(row_csv)
    lines_tex += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(TAB, "main.tex"), "w") as f:
        f.write("\n".join(lines_tex))
    with open(os.path.join(TAB, "main.csv"), "w") as f:
        f.write("\n".join(lines_csv))
    print("table main ok")

def main():
    D = load("main")
    table_main(D)

if __name__ == "__main__":
    main()
