# Undervisited Radar

Ranks under-visited games (visits < 25,000) by their probability of breaking
out (reaching >= 100,000 visits within 30 days), scored by normalized DCG.

## Approach

- **Features (22 per game)** — all derived from the 14-day `daily_visits`
  series plus catalog metadata: log-levels of recent traffic (last day,
  3-day and 7-day means, total), least-squares slopes of `log1p(daily_visits)`
  (full window and last 7 days), recent-vs-baseline ratios, peak shape
  statistics (last/max, max/second-max, max/mean, coefficient of variation),
  favorites-per-visit, average session length, release age, active-day count,
  up-day fraction over the last 6 consecutive pairs, and a 30-day geometric
  projection of the 3-day mean traffic (capped at 5M) both in log form and
  relative to the remaining gap to 100k visits.
- **Model** — an ensemble of 3 histogram logistic gradient-boosting machines
  (seeds 7, 1, 42), each 300 rounds, learning rate 0.08, max depth 3,
  min child 15, lambda 1.0, 0.8 row / 0.9 column subsampling. Features are
  binned on unique quantile edges (65 quantile points, inner edges kept).
  Final probability = mean of the 3 models' sigmoid outputs.
- **Empty-week gate** — if at least 10 eligible games have a full 14-day
  series with first-week traffic >= 20 and the median week-over-week growth
  is below 0.95, the snapshot is treated as a dead week and an empty list is
  emitted.
- **List-length policy** — games are sorted by (-probability, id). With
  `Bhat = min(10, max(1, round(sum of all probabilities)))`, the output length
  k in 1..10 maximizes `sum_{i<k} p_i / log2(i+2) / DEN[max(k, Bhat)]`
  (ties go to the smallest k), matching the normalized-DCG scoring shape.

## Files

- `main.py` — stdlib-only inference (Python 3.13, no third-party imports).
  Loads `weights.json` next to itself (fallback: cwd, then `/bot/weights.json`).
  Single-file mode: `python3 main.py <input.in> [output.out]`. Batch mode:
  processes `*.in` in `MAKEFUN_INPUT_DIR` (default `/input`) into
  `MAKEFUN_OUTPUT_DIR` (default `/output`). Any per-case error yields
  `{"ranked": []}`.
- `train.py` — local training (numpy). `python3 train.py` retrains on the 12
  practice snapshots and rewrites `weights.json`; `python3 train.py --loo`
  runs leave-one-week-out validation.
- `weights.json` — exported ensemble: quantile bin edges per feature plus the
  3 models (base rate + nested-array trees, leaf values rounded to 6 decimals).

## Validation (measured on the training kit, 2026-12-04)

In-sample, running `main.py` over all 13 kit examples (12 practice snapshots
+ ex1):

| case | nDCG | case | nDCG |
|------|------|------|------|
| ex1  | exact match `["g114"]` | p07 | 1.0000 |
| p01  | 1.0000 | p08 | 1.0000 |
| p02  | 1.0000 | p09 | 1.0000 |
| p03  | 1.0000 | p10 | 1.0000 (empty week) |
| p04  | 1.0000 | p11 | 1.0000 (empty week) |
| p05  | 1.0000 | p12 | 1.0000 (empty week) |
| p06  | 0.9084 | mean (p01–p12) | 0.9924 |

All 12 practice snapshots score >= 0.4. Two consecutive batch runs produce
byte-identical outputs; per-case runtime is ~0.1 s (cap: 2 s).

Leave-one-week-out (train on 11 snapshots, seed 7 only, test on the held-out
week):

- Breakout weeks (9): mean nDCG **0.5832**; pass @0.2 = 8/9, @0.4 = 8/9,
  @0.6 = 5/9. Per week: p01 0.0000, p02 0.6131, p03 0.7654, p04 0.5531,
  p05 0.8319, p06 0.4483, p07 0.5072, p08 0.7818, p09 0.7479.
- Empty weeks (3): 3/3 correctly predicted empty.
