#!/usr/bin/env python3
"""Undervisited Radar — stdlib-only inference.

Reads a snapshot JSON, ranks eligible games (visits < 25000) by the estimated
probability of breaking out (>= 100000 visits within 30 days), and writes
{"ranked": [...]}.

Model: histogram gradient-boosting ensemble (3 seeds) over 22 traffic and
engagement features, with an empty-week gate and an nDCG-shaped list-length
policy. Inference is stdlib-only; weights ship in weights.json (see train.py).

Usage:
    python3 main.py <input_file> [output_file]
    python3 main.py            # batch: MAKEFUN_INPUT_DIR/*.in -> MAKEFUN_OUTPUT_DIR/*.out
"""
import json
import math
import os
import sys
from bisect import bisect_left

_WEIGHTS = None


def load_weights():
    global _WEIGHTS
    if _WEIGHTS is not None:
        return _WEIGHTS
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "weights.json"),
                 os.path.join(os.getcwd(), "weights.json"),
                 "/bot/weights.json"):
        try:
            with open(path) as fh:
                _WEIGHTS = json.load(fh)
            return _WEIGHTS
        except OSError:
            continue
    raise FileNotFoundError("weights.json not found")


def _slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    sx = n * (n - 1) / 2.0
    sxx = (n - 1) * n * (2 * n - 1) / 6.0
    sy = sum(ys)
    sxy = 0.0
    for i, y in enumerate(ys):
        sxy += i * y
    denominator = n * sxx - sx * sx
    if denominator == 0:
        return 0.0
    return (n * sxy - sx * sy) / denominator


def game_features(game):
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
    slope7 = _slope(logdv[-7:]) if n >= 7 else slope
    mx = max(dv)
    mean = sum(dv) / n
    second_max = sorted(dv)[-2] if n >= 2 else 0.0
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
    if abs(r - 1.0) < 1e-12:
        geom = 30.0
    else:
        geom = r * (r ** 30 - 1.0) / (r - 1.0)
    proj = last3 * geom
    proj_capped = min(proj, 5e6)

    return [
        math.log1p(last),
        math.log1p(last3),
        math.log1p(last7),
        math.log1p(sum(dv)),
        slope,
        slope7,
        math.log(max(last3 / mid4, 0.05)) if mid4 > 0 else 0.0,
        math.log(max(last7 / first7, 0.05)) if first7 > 0 else 0.0,
        last / mx if mx > 0 else 0.0,
        mx / second_max if second_max > 0 else 10.0,
        mx / mean if mean > 0 else 0.0,
        favorites / visits if visits > 0 else 0.0,
        avg_session,
        math.log1p(days),
        float(nz),
        math.log1p(visits),
        std / mean if mean > 0 else 0.0,
        frac_up,
        math.log1p(proj_capped),
        math.log(max(proj_capped / max(100000.0 - visits, 1.0), 1e-3)),
        1.0 if nz <= 4 else 0.0,
        1.0 if days <= 14 else 0.0,
    ]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 500 else 1.0
    e = math.exp(z) if z > -500 else 0.0
    return e / (1.0 + e)


def _tree_out(tree, bins):
    node = tree
    while isinstance(node, list):
        feat, thr, left, right = node
        node = left if bins[feat] <= thr else right
    return node


def predict_probs(weights, feats_list):
    edges = weights["edges"]
    lr = weights["lr"]
    models = weights["models"]
    probs = []
    for feats in feats_list:
        bins = [bisect_left(edges[j], feats[j]) for j in range(len(feats))]
        total = 0.0
        for model in models:
            f = model["base"]
            for tree in model["trees"]:
                f += lr * _tree_out(tree, bins)
            total += _sigmoid(f)
        probs.append(total / len(models))
    return probs


def _median(vals):
    s = sorted(vals)
    m = len(s)
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])


_DEN = [0.0]
for _i in range(12):
    _DEN.append(_DEN[-1] + 1.0 / math.log2(_i + 2))


def rank_snapshot(weights, snap):
    games = snap.get("games", [])
    elig = [g for g in games if float(g.get("visits", 0)) < 25000]
    # empty-week gate
    growths = []
    for g in elig:
        dv = [float(v) for v in g.get("daily_visits", [])]
        if len(dv) >= 14:
            s0 = sum(dv[:7])
            if s0 >= 20:
                growths.append(sum(dv[7:]) / s0)
    if len(growths) >= 10 and _median(growths) < 0.95:
        return []
    if not elig:
        return []
    feats = [game_features(g) for g in elig]
    probs = predict_probs(weights, feats)
    ordered = sorted(zip(elig, probs), key=lambda gp: (-gp[1], gp[0]["id"]))
    ps = [p for _g, p in ordered]
    bhat = min(10, max(1, round(sum(ps))))
    best_k, best_val = 1, None
    for k in range(1, min(10, len(ps)) + 1):
        num = 0.0
        for i in range(k):
            num += ps[i] / math.log2(i + 2)
        val = num / _DEN[max(k, bhat)]
        if best_val is None or val > best_val:
            best_val, best_k = val, k
    return [g["id"] for g, _p in ordered[:best_k]]


def process_file(weights, in_path, out_path):
    try:
        with open(in_path) as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(weights, snap)
    except Exception:
        ranked = []
    with open(out_path, "w") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    weights = load_weights()
    if len(argv) >= 2 and os.path.isfile(argv[1]):
        in_path = argv[1]
        if len(argv) >= 3:
            out_path = argv[2]
        else:
            out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
            os.makedirs(out_dir, exist_ok=True)
            stem = os.path.splitext(os.path.basename(in_path))[0]
            out_path = os.path.join(out_dir, stem + ".out")
        process_file(weights, in_path, out_path)
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for fn in names:
        if fn.endswith(".in"):
            stem = fn[:-3]
            process_file(weights, os.path.join(in_dir, fn),
                         os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
