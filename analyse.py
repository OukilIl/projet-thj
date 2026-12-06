"""
python analyse.py
"""
from __future__ import annotations
import collections, math, os, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from problemes import get_problem
from operateurs import operators_for
from stats import mann_whitney, a12, ert
import experiences as C

ROOT = os.path.dirname(os.path.abspath(__file__))
RES, FIG, TAB = (os.path.join(ROOT, d) for d in ("resultats", "figures", "resultats/tableaux"))
ADAPT = ["uniform", "pm", "ap", "rd"]
LABEL = {"uniform": "Uniforme", "pm": "PM", "ap": "AP", "rd": "RD (jeu)"}
COLOR = {"uniform": "#868e96", "pm": "#1c7ed6", "ap": "#f08c00", "rd": "#c2255c"}
OPCOL = ["#4263eb", "#12b886", "#fab005", "#e8590c", "#7048e8"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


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
    return pb.replace("tsp-", "").replace("-30", " (D=30)").capitalize() if not pb.startswith("tsp") else pb[4:]


def budget(pb):
    s = C.SETTINGS[get_problem(pb).family]
    return s["pop_size"] * (s["generations"] + 1)


def fmt(v):
    if v == 0:
        return "0"
    return f"{v:.2e}" if abs(v) < 1e-2 or abs(v) >= 1e4 else f"{v:.3g}"


def main_tables(D):
    os.makedirs(TAB, exist_ok=True)
    csv = ["probleme,config,meilleur,moyenne,ecart_type,mediane,succes,ERT,temps_s,temps_jeu_s"]
    tex_rows, test_rows, summary = [], [], collections.Counter()
    for pb in C.PROBLEMS:
        unit = "écart %" if pb.startswith("tsp") else "f"
        for cf in ADAPT:
            R = D[(pb, cf)]
            g = np.array([r["gap"] for r in R])
            succ = np.mean([r["evals_to_target"] is not None for r in R])
            e = ert([r["evals_to_target"] for r in R], budget(pb))
            t = np.mean([r["time"] for r in R]); tg = np.mean([r["time_game"] for r in R])
            csv.append(f"{pb},{cf},{g.min()},{g.mean()},{g.std(ddof=1)},{np.median(g)},{succ},{e},{t},{tg}")
            tex_rows.append((pb, cf, g.min(), g.mean(), g.std(ddof=1), succ, e, t))
        rd = [r["gap"] for r in D[(pb, "rd")]]
        for cf in ["uniform", "pm", "ap"] + [f"seul{k}" for k in range(5)]:
            other = [r["gap"] for r in D[(pb, cf)]]
            _, p = mann_whitney(rd, other)
            A = a12(rd, other)
            sym = "=" if p >= 0.05 else ("+" if A > 0.5 else "-")
            if cf in ("uniform", "pm", "ap"):
                summary[(cf, sym)] += 1
            test_rows.append((pb, cf, p, A, sym))
    with open(os.path.join(TAB, "main.csv"), "w") as f:
        f.write("\n".join(csv))
    L = [r"\begin{tabular}{llrrrrr}\toprule",
         r"Problème & Méthode & Meilleur & Moyenne & Écart-type & Succès & ERT \\\midrule"]
    last = None
    for pb, cf, b, m, s, su, e, t in tex_rows:
        best_mean = min(x[3] for x in tex_rows if x[0] == pb)
        mm = fmt(m)
        if m == best_mean:
            mm = r"\textbf{" + mm + "}"
        if last and last != pb:
            L.append(r"\midrule")
        L.append(f"{short(pb) if last != pb else ''} & {LABEL[cf]} & {fmt(b)} & {mm} & {fmt(s)} & "
                 f"{int(round(su * 100))}\\,\\% & {'--' if math.isinf(e) else f'{e/1000:.1f}k'} \\\\")
        last = pb
    L.append(r"\bottomrule\end{tabular}")
    open(os.path.join(TAB, "main.tex"), "w").write("\n".join(L))
    L = [r"\begin{tabular}{lccc|c}\toprule",
         r"Problème & RD vs Uniforme & RD vs PM & RD vs AP & Meilleur opérateur seul \\\midrule"]
    for pb in C.PROBLEMS:
        cells = []
        for cf in ("uniform", "pm", "ap"):
            _, _, p, A, sym = next(x for x in test_rows if x[0] == pb and x[1] == cf)
            col = {"+": "green!50!black", "-": "red!70!black", "=": "black"}[sym]
            cells.append(f"\\textcolor{{{col}}}{{{sym}}} ({p:.1e}, {A:.2f})")
        means = {k: np.mean([r['gap'] for r in D[(pb, f'seul{k}')]]) for k in range(5)}
        kb = min(means, key=means.get)
        names = operators_for(get_problem(pb))[1]
        _, _, p, A, sym = next(x for x in test_rows if x[0] == pb and x[1] == f"seul{kb}")
        cells.append(f"{names[kb]} : {sym} ({p:.1e})")
        L.append(f"{short(pb)} & " + " & ".join(cells) + r" \\")
    L.append(r"\bottomrule\end{tabular}")
    open(os.path.join(TAB, "wilcoxon.tex"), "w").write("\n".join(L))
    with open(os.path.join(TAB, "wilcoxon.csv"), "w") as f:
        f.write("probleme,reference,p,A12,verdict\n" + "\n".join(f"{a},{b},{c},{d},{e}" for a, b, c, d, e in test_rows))
    return tex_rows, test_rows, summary


def budget_table(D, frac=0.2):
    L = [r"\begin{tabular}{lrrrr|ccc}\toprule",
         r"Problème & Unif. & PM & AP & RD & RD vs Unif. & RD vs PM & RD vs AP \\\midrule"]
    for pb in C.PROBLEMS:
        P = get_problem(pb)
        idx = int(frac * C.SETTINGS[P.family]["generations"] / C.SAMPLE_EVERY)
        v = {cf: np.array([P.gap(r["curve"][idx]) for r in D[(pb, cf)]]) for cf in ADAPT}
        cells = []
        for cf in ("uniform", "pm", "ap"):
            _, p = mann_whitney(v["rd"], v[cf])
            A = a12(v["rd"], v[cf])
            sym = "=" if p >= 0.05 else ("+" if A > 0.5 else "-")
            cells.append(f"{sym} ({p:.1e})")
        L.append(f"{short(pb)} & " + " & ".join(fmt(np.median(v[cf])) for cf in ADAPT) + " & " + " & ".join(cells) + r" \\")
    L.append(r"\bottomrule\end{tabular}")
    open(os.path.join(TAB, "budget20.tex"), "w").write("\n".join(L))


def fig_convergence(D):
    fig, axes = plt.subplots(3, 3, figsize=(10, 8.2))
    for ax, pb in zip(axes.flat, C.PROBLEMS):
        P = get_problem(pb)
        x = np.arange(len(D[(pb, "rd")][0]["curve"])) * C.SAMPLE_EVERY * C.SETTINGS[P.family]["pop_size"]
        for cf in ADAPT:
            curves = np.array([P.gap(r["curve"]) for r in D[(pb, cf)]], float)
            if P.family == "continu":
                y = np.exp(np.mean(np.log(np.maximum(curves, 1e-300)), axis=0))
                lo, hi = np.percentile(curves, [25, 75], axis=0)
                ax.set_yscale("log")
            else:
                y = curves.mean(0); lo, hi = np.percentile(curves, [25, 75], axis=0)
            ax.plot(x / 1000, y, color=COLOR[cf], lw=1.4, label=LABEL[cf])
            ax.fill_between(x / 1000, lo, hi, color=COLOR[cf], alpha=0.10, lw=0)
        ax.axhline(P.gap(P.target), color="k", ls=":", lw=0.8)
        ax.set_title(short(pb))
        ax.set_xlabel("évaluations (milliers)")
        ax.set_ylabel("f (moy. géom.)" if P.family == "continu" else "écart à l'optimum (%)")
        if P.family == "tsp":
            ax.set_ylim(0, 25)
    axes.flat[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "convergence.pdf")); fig.savefig(os.path.join(FIG, "convergence.png"))
    plt.close(fig)


def fig_shares(D, pbs, cf="rd", name="shares_rd"):
    fig, axes = plt.subplots(2, (len(pbs) + 1) // 2, figsize=(10, 5.4))
    for ax, pb in zip(axes.flat, pbs):
        P = get_problem(pb)
        names = operators_for(P)[1]
        probs = np.mean([r["probs"] for r in D[(pb, cf)]], axis=0)
        x = np.arange(len(probs)) * C.SAMPLE_EVERY
        ax.stackplot(x, probs.T, colors=OPCOL, labels=names, alpha=0.9)
        ax.set_xlim(0, x[-1]); ax.set_ylim(0, 1)
        ax.set_title(short(pb)); ax.set_xlabel("génération"); ax.set_ylabel("part de la population")
        ax.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.85)
    for ax in list(axes.flat)[len(pbs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{name}.pdf")); fig.savefig(os.path.join(FIG, f"{name}.png"))
    plt.close(fig)


def fig_policies_compare(D, pb="rastrigin-30"):
    P = get_problem(pb)
    names = operators_for(P)[1]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, cf in zip(axes, ["pm", "ap", "rd"]):
        probs = np.mean([r["probs"] for r in D[(pb, cf)]], axis=0)
        x = np.arange(len(probs)) * C.SAMPLE_EVERY
        for k in range(len(names)):
            ax.plot(x, probs[:, k], color=OPCOL[k], lw=1.4, label=names[k])
        ax.set_title(f"{LABEL[cf]} - {short(pb)}"); ax.set_xlabel("génération")
    axes[0].set_ylabel("probabilité moyenne"); axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "policies_compare.pdf")); fig.savefig(os.path.join(FIG, "policies_compare.png"))
    plt.close(fig)


def fig_boxplots(D):
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6))
    for ax, pb in zip(axes, ["rastrigin-30", "ackley-30", "tsp-st70", "tsp-kroA100"]):
        data = [[r["gap"] for r in D[(pb, cf)]] for cf in ADAPT]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops=dict(color="k"))
        for patch, cf in zip(bp["boxes"], ADAPT):
            patch.set_facecolor(COLOR[cf]); patch.set_alpha(0.55)
        ax.set_xticks(range(1, 5)); ax.set_xticklabels([LABEL[c].replace(" (jeu)", "") for c in ADAPT])
        ax.set_title(short(pb))
        if not pb.startswith("tsp"):
            ax.set_yscale("log")
    axes[0].set_ylabel("valeur finale / écart %")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "boxplots.pdf")); fig.savefig(os.path.join(FIG, "boxplots.png"))
    plt.close(fig)


def fig_sensitivity(S, D):
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.7))
    out = {}
    for ax, pb in zip(axes, C.SENS_PROBLEMS):
        M = np.array([[np.median([r["gap"] for r in S[(pb, f"beta={b},pmin={p}")]]) for p in C.SENS_PMIN]
                      for b in C.SENS_BETA])
        out[pb] = M
        im = ax.imshow(M, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(C.SENS_PMIN))); ax.set_xticklabels(C.SENS_PMIN)
        ax.set_yticks(range(len(C.SENS_BETA))); ax.set_yticklabels(C.SENS_BETA)
        ax.set_xlabel(r"$p_{min}$"); ax.set_title(short(pb))
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2g}", ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] > np.median(M) else "black")
        ax.add_patch(plt.Rectangle((C.SENS_PMIN.index(0.02) - .5, C.SENS_BETA.index(0.3) - .5), 1, 1,
                                   fill=False, ec="red", lw=1.5))
    axes[0].set_ylabel(r"$\beta$ (pas du réplicateur)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sensitivity.pdf")); fig.savefig(os.path.join(FIG, "sensitivity.png"))
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.3))
    for ax, pb in zip(axes, C.SENS_PROBLEMS):
        med = [np.median([r["gap"] for r in S[(pb, f"alpha={a}")]]) for a in C.SENS_ALPHA]
        q1 = [np.percentile([r["gap"] for r in S[(pb, f"alpha={a}")]], 25) for a in C.SENS_ALPHA]
        q3 = [np.percentile([r["gap"] for r in S[(pb, f"alpha={a}")]], 75) for a in C.SENS_ALPHA]
        ax.plot(C.SENS_ALPHA, med, "o-", color=COLOR["rd"]); ax.fill_between(C.SENS_ALPHA, q1, q3, color=COLOR["rd"], alpha=.15)
        ax.axhline(np.median([r["gap"] for r in D[(pb, "uniform")]]), color=COLOR["uniform"], ls="--", lw=1, label="Uniforme")
        ax.set_xscale("log"); ax.set_xlabel(r"$\alpha$ (lissage du gain)"); ax.set_title(short(pb))
        if not pb.startswith("tsp"):
            ax.set_yscale("log")
    axes[0].set_ylabel("médiane finale"); axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sensitivity_alpha.pdf")); fig.savefig(os.path.join(FIG, "sensitivity_alpha.png"))
    plt.close(fig)
    return out


def fig_cost(D):
    fig, ax = plt.subplots(figsize=(5, 2.6))
    pbs = C.PROBLEMS
    x = np.arange(len(pbs))
    for i, cf in enumerate(ADAPT):
        share = [100 * np.mean([r["time_game"] / r["time"] for r in D[(pb, cf)]]) for pb in pbs]
        ax.bar(x + (i - 1.5) * 0.2, share, 0.2, color=COLOR[cf], label=LABEL[cf])
    ax.set_xticks(x); ax.set_xticklabels([short(p).split(" ")[0] for p in pbs], rotation=40, fontsize=7, ha="right")
    ax.set_ylabel("temps du composant\nde sélection (%)"); ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cost.pdf")); fig.savefig(os.path.join(FIG, "cost.png"))
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    D = load("main")
    rows, tests, summary = main_tables(D)
    budget_table(D)
    fig_convergence(D)
    fig_shares(D, C.PROBLEMS[:4], name="shares_rd_continu")
    fig_shares(D, C.TSP, name="shares_rd_tsp")
    fig_policies_compare(D)
    fig_boxplots(D)
    fig_cost(D)
    lines = ["# Synthèse (RD contre références, Wilcoxon-Mann-Whitney bilatéral, alpha = 0.05)"]
    for cf in ("uniform", "pm", "ap"):
        lines.append(f"RD vs {LABEL[cf]} : {summary[(cf, '+')]} victoires, {summary[(cf, '=')]} égalités, "
                     f"{summary[(cf, '-')]} défaites sur {len(C.PROBLEMS)} problèmes")
    for pb, cf, p, A, sym in tests:
        lines.append(f"  {pb:14s} RD vs {cf:8s} p={p:.2e} A12={A:.2f} {sym}")
    for pb, cf, b, m, s, su, e, t in rows:
        lines.append(f"  {pb:14s} {cf:8s} best={b:.4g} mean={m:.4g} sd={s:.3g} succ={su:.2f} ERT={e:.4g} t={t:.2f}s")
    if os.path.exists(os.path.join(RES, "sensitivity.pkl")):
        S = load("sensitivity")
        M = fig_sensitivity(S, D)
        for pb, mat in M.items():
            i, j = np.unravel_index(np.argmin(mat), mat.shape)
            lines.append(f"  sensibilité {pb}: meilleur (beta={C.SENS_BETA[i]}, pmin={C.SENS_PMIN[j]}) "
                         f"médiane={mat[i, j]:.4g} ; défaut={mat[C.SENS_BETA.index(0.3), C.SENS_PMIN.index(0.02)]:.4g} ; "
                         f"pire={mat.max():.4g}")
        for pb in C.SENS_PROBLEMS:
            lines.append(f"  alpha {pb}: " + ", ".join(
                f"{a}:{np.median([r['gap'] for r in S[(pb, f'alpha={a}')]]):.4g}" for a in C.SENS_ALPHA))
    open(os.path.join(RES, "summary.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
