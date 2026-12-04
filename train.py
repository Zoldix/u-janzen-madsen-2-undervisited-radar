#!/usr/bin/env python3
"""Training script for the Undervisited Radar entry (local only, numpy allowed).

Trains an ensemble of 3 histogram logistic GBMs (seeds 7, 1, 42) on all
eligible games from the 12 practice snapshots of the training kit, and exports
weights.json for the stdlib-only main.py.

Usage:
    python3 train.py [--kit KIT_DIR] [--out weights.json]
    python3 train.py --loo [--kit KIT_DIR]     # leave-one-week-out validation
"""
import argparse
import json
import math
import os
import sys
from bisect import bisect_left

import numpy as np

ROUNDS = 300
LR = 0.08
MAX_DEPTH = 3
MIN_CHILD = 15
LAMBDA = 1.0
ROW_SUB = 0.8
COL_SUB = 0.9
SEEDS = (7, 1, 42)
NFEATURES = 22


# ---------------------------------------------------------------- features
def _slope(ys):
    """Least-squares slope of ys vs 0..n-1 (closed form)."""
    n = len(ys)
    if n < 2:
        return 0.0
    sx = n * (n - 1) / 2.0
    sxx = (n - 1) * n * (2 * n - 1) / 6.0
    sy = sum(ys)
    sxy = sum(i * y for i, y in enumerate(ys))
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0
    return (n * sxy - sx * sy) / den


def game_features(game):
    """Extract the 22 features, in the exact specified order."""
    dv = [float(v) for v in game.get("daily_visits", [])]
    n = len(dv)
    if n == 0:
        dv = [0.0]
        n = 1
    visits = float(game.get("visits", 0))
    favorites = float(game.get("favorites", 0))
    avg_session = float(game.get("avg_session_min", 0))
    days = float(game.get("days_since_release", 0))

    last = dv[-1]
    last3 = sum(dv[-3:]) / len(dv[-3:])
    if n >= 14:
        tail = dv[7:]
    else:
        tail = dv[n // 2:]
    last7 = sum(tail) / len(tail)
    first7 = sum(dv[:7]) / len(dv[:7])
    if n >= 7:
        mid_slice = dv[-7:-3]
        mid4 = sum(mid_slice) / len(mid_slice)
    else:
        mid4 = last3
    logdv = [math.log1p(v) for v in dv]
    slope = _slope(logdv)
    if n >= 7:
        slope7 = _slope(logdv[-7:])
    else:
        slope7 = slope
    mx = max(dv)
    mean = sum(dv) / n
    if n >= 2:
        second_max = sorted(dv)[-2]
    else:
        second_max = 0.0
    var = sum((v - mean) ** 2 for v in dv) / n
    std = math.sqrt(var)
    nz = sum(1 for v in dv if v > 0)
    if n >= 7:
        pairs = 0
        up = 0
        for i in range(n - 7, n - 1):
            pairs += 1
            if dv[i + 1] > dv[i]:
                up += 1
        frac_up = up / pairs if pairs else 0.5
    else:
        frac_up = 0.5
    r = math.exp(max(-0.3, min(0.6, slope7)))
    # sum_{t=1..30} r^t
    if abs(r - 1.0) < 1e-12:
        geom = 30.0
    else:
        geom = r * (r ** 30 - 1.0) / (r - 1.0)
    proj = last3 * geom
    proj_capped = min(proj, 5e6)

    f = []
    f.append(math.log1p(last))                                    # 1
    f.append(math.log1p(last3))                                   # 2
    f.append(math.log1p(last7))                                   # 3
    f.append(math.log1p(sum(dv)))                                 # 4
    f.append(slope)                                               # 5
    f.append(slope7)                                              # 6
    f.append(math.log(max(last3 / mid4, 0.05)) if mid4 > 0 else 0.0)   # 7
    f.append(math.log(max(last7 / first7, 0.05)) if first7 > 0 else 0.0)  # 8
    f.append(last / mx if mx > 0 else 0.0)                        # 9
    f.append(mx / second_max if second_max > 0 else 10.0)         # 10
    f.append(mx / mean if mean > 0 else 0.0)                      # 11
    f.append(favorites / visits if visits > 0 else 0.0)           # 12
    f.append(avg_session)                                         # 13
    f.append(math.log1p(days))                                    # 14
    f.append(float(nz))                                           # 15
    f.append(math.log1p(visits))                                  # 16
    f.append(std / mean if mean > 0 else 0.0)                     # 17
    f.append(frac_up)                                             # 18
    f.append(math.log1p(proj_capped))                             # 19
    f.append(math.log(max(proj_capped / max(100000.0 - visits, 1.0), 1e-3)))  # 20
    f.append(1.0 if nz <= 4 else 0.0)                             # 21
    f.append(1.0 if days <= 14 else 0.0)                          # 22
    return f


# ---------------------------------------------------------------- data
def load_snapshots(kit_dir):
    """Return list of (case_id, snapshot_dict, breakouts_set)."""
    inp_dir = os.path.join(kit_dir, "examples", "input")
    ref_dir = os.path.join(kit_dir, "examples", "reference")
    out = []
    for fn in sorted(os.listdir(inp_dir)):
        if not fn.startswith("p") or not fn.endswith(".in"):
            continue
        cid = fn[:-3]
        with open(os.path.join(inp_dir, fn)) as fh:
            snap = json.load(fh)
        with open(os.path.join(ref_dir, cid + ".out")) as fh:
            ref = json.load(fh)
        out.append((cid, snap, set(ref.get("breakouts", []))))
    return out


def build_dataset(snaps):
    """X, y, and per-snapshot eligible game lists."""
    X, y = [], []
    per_snap = []
    for cid, snap, breakouts in snaps:
        rows = []
        for g in snap["games"]:
            if g.get("visits", 0) < 25000:
                feats = game_features(g)
                label = 1 if g["id"] in breakouts else 0
                X.append(feats)
                y.append(label)
                rows.append((g, len(X) - 1))
        per_snap.append((cid, snap, breakouts, rows))
    return np.array(X, dtype=np.float64), np.array(y, dtype=np.float64), per_snap


# ---------------------------------------------------------------- GBM
def compute_edges(X):
    edges = []
    qs = np.linspace(0, 1, 65)
    for j in range(X.shape[1]):
        col = X[:, j]
        vals = np.unique(np.quantile(col, qs))
        inner = vals[1:-1]  # inner edges only
        edges.append([float(v) for v in inner])
    return edges


def bin_matrix(X, edges):
    B = np.zeros(X.shape, dtype=np.int64)
    for j, ed in enumerate(edges):
        if ed:
            B[:, j] = np.searchsorted(np.array(ed), X[:, j], side="left")
    return B


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class TreeBuilder:
    def __init__(self, B, g, h, cols):
        self.B = B
        self.g = g
        self.h = h
        self.cols = cols

    def build(self, idx, depth):
        G = float(self.g[idx].sum())
        H = float(self.h[idx].sum())
        leaf_val = G / (H + LAMBDA)
        if depth >= MAX_DEPTH or len(idx) < 2 * MIN_CHILD:
            return leaf_val
        best = None  # (gain, feat, thr, left_idx, right_idx)
        parent_term = G * G / (H + LAMBDA)
        for j in self.cols:
            bins = self.B[idx, j]
            nb = int(bins.max()) + 1
            if nb < 2:
                continue
            gs = np.bincount(bins, weights=self.g[idx], minlength=nb)
            hs = np.bincount(bins, weights=self.h[idx], minlength=nb)
            cs = np.bincount(bins, minlength=nb)
            GL = np.cumsum(gs)
            HL = np.cumsum(hs)
            CL = np.cumsum(cs)
            for t in range(nb - 1):
                cl = CL[t]
                cr = len(idx) - cl
                if cl < MIN_CHILD or cr < MIN_CHILD:
                    continue
                gl, hl = GL[t], HL[t]
                gr, hr = G - gl, H - hl
                gain = gl * gl / (hl + LAMBDA) + gr * gr / (hr + LAMBDA) - parent_term
                if best is None or gain > best[0]:
                    mask = bins <= t
                    best = (gain, int(j), int(t), idx[mask], idx[~mask])
        if best is None or best[0] <= 0:
            return leaf_val
        _, feat, thr, li, ri = best
        return [feat, thr, self.build(li, depth + 1), self.build(ri, depth + 1)]


def tree_predict(tree, brow):
    node = tree
    while isinstance(node, list):
        feat, thr, left, right = node
        node = left if brow[feat] <= thr else right
    return node


def train_model(X, y, B, seed):
    rng = np.random.default_rng(seed)
    p = float(y.mean())
    p = min(max(p, 1e-6), 1 - 1e-6)
    base = math.log(p / (1 - p))
    F = np.full(len(y), base)
    trees = []
    nfeat = X.shape[1]
    ncol = max(3, int(round(COL_SUB * nfeat)))
    for _ in range(ROUNDS):
        prob = sigmoid(F)
        g = y - prob
        h = np.maximum(prob * (1 - prob), 1e-4)
        nsub = max(1, int(round(ROW_SUB * len(y))))
        idx = rng.choice(len(y), size=nsub, replace=False)
        cols = rng.choice(nfeat, size=min(ncol, nfeat), replace=False)
        builder = TreeBuilder(B, g, h, [int(c) for c in cols])
        tree = builder.build(idx, 0)
        # apply update to all rows
        upd = np.array([tree_predict(tree, B[i]) for i in range(len(y))])
        F = F + LR * upd
        trees.append(tree)
    return {"base": base, "trees": trees}


def round_tree(tree):
    if isinstance(tree, list):
        return [tree[0], tree[1], round_tree(tree[2]), round_tree(tree[3])]
    return round(float(tree), 6)


# ---------------------------------------------------------------- policy
def median(vals):
    s = sorted(vals)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])


DEN = [0.0]
for _i in range(12):
    DEN.append(DEN[-1] + 1.0 / math.log2(_i + 2))


def apply_policy(games_probs):
    """games_probs: list of (game, prob). Returns ranked id list (main.py policy)."""
    growths = []
    for g, _p in games_probs:
        dv = [float(v) for v in g.get("daily_visits", [])]
        if len(dv) >= 14:
            s0 = sum(dv[:7])
            if s0 >= 20:
                growths.append(sum(dv[7:]) / s0)
    if len(growths) >= 10 and median(growths) < 0.95:
        return []
    ordered = sorted(games_probs, key=lambda gp: (-gp[1], gp[0]["id"]))
    ps = [p for _g, p in ordered]
    if not ps:
        return []
    bhat = min(10, max(1, round(sum(ps))))
    best_k, best_val = 1, None
    for k in range(1, min(10, len(ps)) + 1):
        num = sum(ps[i] / math.log2(i + 2) for i in range(k))
        val = num / DEN[max(k, bhat)]
        if best_val is None or val > best_val:
            best_val, best_k = val, k
    return [g["id"] for g, _p in ordered[:best_k]]


def score(picks, breakouts):
    if not breakouts:
        return 1.0 if not picks else 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, pid in enumerate(picks) if pid in breakouts)
    m = max(len(picks), min(len(breakouts), 10))
    den = sum(1.0 / math.log2(i + 2) for i in range(m))
    return dcg / den if den > 0 else 0.0


def predict_probs(model, B):
    F = np.full(B.shape[0], model["base"])
    for tree in model["trees"]:
        F = F + LR * np.array([tree_predict(tree, B[i]) for i in range(B.shape[0])])
    return sigmoid(F)


# ---------------------------------------------------------------- LOO
def run_loo(snaps):
    results = []
    for held in range(len(snaps)):
        train_snaps = [s for i, s in enumerate(snaps) if i != held]
        cid, snap, breakouts, _rows = build_dataset(snaps)[2][held]
        Xtr, ytr, _ = build_dataset(train_snaps)
        edges = compute_edges(Xtr)
        Btr = bin_matrix(Xtr, edges)
        model = train_model(Xtr, ytr, Btr, 7)
        # held-out games
        elig = [g for g in snap["games"] if g.get("visits", 0) < 25000]
        Xh = np.array([game_features(g) for g in elig], dtype=np.float64)
        Bh = bin_matrix(Xh, edges)
        probs = predict_probs(model, Bh)
        picks = apply_policy(list(zip(elig, [float(p) for p in probs])))
        sc = score(picks, breakouts)
        results.append((cid, sc, len(breakouts), picks))
        print(f"LOO {cid}: nDCG={sc:.4f} breakouts={len(breakouts)} picks={len(picks)}")
    bo = [s for _c, s, nb, _p in results if nb > 0]
    empty = [s for _c, s, nb, _p in results if nb == 0]
    if bo:
        mean_bo = sum(bo) / len(bo)
        print(f"LOO breakout weeks: n={len(bo)} mean nDCG={mean_bo:.4f} "
              f"pass@0.2={sum(1 for s in bo if s >= 0.2)}/{len(bo)} "
              f"pass@0.4={sum(1 for s in bo if s >= 0.4)}/{len(bo)} "
              f"pass@0.6={sum(1 for s in bo if s >= 0.6)}/{len(bo)}")
    if empty:
        print(f"LOO empty weeks: {sum(1 for s in empty if s == 1.0)}/{len(empty)} correct")
    return results


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=os.path.join(
        os.path.expanduser("~"),
        "workspace/bug-bounty/makefun/u-janzen-madsen-2-undervisited-radar/"
        "work/kit/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json"))
    ap.add_argument("--loo", action="store_true")
    args = ap.parse_args()

    snaps = load_snapshots(args.kit)
    if not snaps:
        print("no snapshots found in kit", file=sys.stderr)
        return 1
    if args.loo:
        run_loo(snaps)
        return 0

    X, y, _ = build_dataset(snaps)
    edges = compute_edges(X)
    B = bin_matrix(X, edges)
    print(f"training rows={len(y)} positives={int(y.sum())} rate={y.mean():.4f}")
    models = []
    for seed in SEEDS:
        m = train_model(X, y, B, seed)
        models.append({"base": m["base"], "trees": [round_tree(t) for t in m["trees"]]})
        print(f"seed {seed} done: base={m['base']:.4f} trees={len(m['trees'])}")
    weights = {"lr": LR, "edges": edges, "models": models}
    with open(args.out, "w") as fh:
        json.dump(weights, fh, separators=(",", ":"))
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
