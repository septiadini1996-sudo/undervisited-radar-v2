# Undervisited Radar v2

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/septiadini1996-sudo/undervisited-radar-v2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/septiadini1996-sudo/undervisited-radar-v2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) on [make.fun](https://make.fun/r/5c10w57m): a program that reads one snapshot of Roblox game records and writes a ranked shortlist (at most 10) of the games under 25,000 visits most likely to pass 100,000 visits within the following 30 days.

## How to run

```sh
python3 main.py
```

The program reads every `*.in` file from `MAKEFUN_INPUT_DIR` (default `/input`)
and writes the matching `*.out` file to `MAKEFUN_OUTPUT_DIR` (default
`/output`). It needs only the Python standard library, runs in about 0.1 s
per snapshot (cap: 2 s), and is fully deterministic: two runs write byte-identical
answers.

## Method

A hand-built gradient-boosted model (logistic loss, 220 depth-3 trees) over
24 per-game features, fitted on the kit's 12 public practice snapshots.
The features are deliberately kind-invariant, so the model transfers across
quiet, normal, viral and no-breakout weeks:

- **Growth**: daily log-growth slope, recent-vs-early visit ratios, acceleration.
- **Growth vs the platform**: excess slope over the established games' drift,
  and growth / level-vs-need measured against the week's own median game.
- **Physics**: last-3-day level vs the daily rate still needed to reach 100k,
  and a 30-day projection of total visits against the 100k line.
- **Staying power**: favorites share and average session length (the signals
  the simulation says separate steady growers from one-day spikes).
- **Spike / fade detection**: one-day spike vs mean level, early peak vs recent
  level, where the peak sits, share of zero days, new-launch flag.

No name, creator, id or date is ever used as a signal.

Two policy layers sit on top of the model scores:

1. **Dead-week gate.** When the platform (established games) drifts down
   *and* the typical eligible game is not growing, nobody breaks out, so the
   answer is the empty list. On the 12 practice weeks this fires exactly on
   the three no-breakout weeks and on no breakout week.
2. **Confidence gate.** Picks are the games scoring at least `max(theta,
   rho * best)` (theta 0.10, rho 0.30), capped at 10, and nothing is picked
   when the best score is under 0.15. The list length therefore adapts to the
   week: short on quiet weeks, long on viral weeks.

## Validation

- **Leave-one-kind-out, 4 folds** (train on 9 snapshots, test on the 3 held-out
  weeks of one kind; a test passes at checker score ≥ 0.4): **88/96**
  (quiet 16/24, normal 24/24, viral 24/24, no-breakout 24/24).
  The v1 entry scored 80/96 on the same protocol (24/24/24/8); v2 fixes the
  normal-week failure (8 → 24) and the no-breakout handling, at the cost of
  one quiet week (p01: a 2-day-old launch decided by noise).
- **Dev examples, final model**: 13/13 pass with checker score 1.0
  (in-sample: the final model is fitted on all 12 practice snapshots).
- **Determinism**: two runs over all 13 examples write byte-identical outputs.
- **Runtime**: ~0.1 s per test, far under the 2 s cap.

## Files

- `main.py` — the entrypoint: feature extraction, model, policy, I/O.
- `weights.json` — the fitted trees and policy parameters (data file).
- `README.md` — this file.
- `LICENSE` — MIT.
