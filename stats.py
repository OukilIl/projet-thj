from __future__ import annotations
import math
import numpy as np


def rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


# Wilcoxon-Mann-Whitney bilatéral, approximation normale avec correction des ex aequo
def mann_whitney(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y)
    r = rankdata(np.concatenate([x, y]))
    U1 = r[:n1].sum() - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    _, counts = np.unique(np.concatenate([x, y]), return_counts=True)
    N = n1 + n2
    tie = (counts ** 3 - counts).sum() / (N * (N - 1))
    sigma = math.sqrt(n1 * n2 / 12 * ((N + 1) - tie))
    if sigma == 0:
        return U1, 1.0
    z = (abs(U1 - mu) - 0.5) / sigma
    p = math.erfc(max(z, 0) / math.sqrt(2))
    return U1, min(1.0, p)


# probabilité que x batte y (minimisation), 0.5 = pas d'effet
def a12(x, y):
    x, y = np.asarray(x, float)[:, None], np.asarray(y, float)[None, :]
    return float(((x < y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))


# Expected Running Time : évaluations totales / nombre de succès
def ert(evals_to_target, budget):
    succ = [e for e in evals_to_target if e is not None]
    if not succ:
        return math.inf
    fails = len(evals_to_target) - len(succ)
    return (sum(succ) + fails * budget) / len(succ)
