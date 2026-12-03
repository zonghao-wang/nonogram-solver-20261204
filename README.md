# nonogram-solver-20261204

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/zonghao-wang/nonogram-solver-20261204/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/zonghao-wang/nonogram-solver-20261204/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver in a single TypeScript file: exact line solving by dynamic
programming over block placements, constraint propagation to a fixed point,
and a row-by-row depth-first search over the lines' automata (each column
carries the set of automaton states its assigned prefix can be in, pruned by
backward viability), with an exact coordinate-descent local search (optimal
re-placement of whole lines against per-line flip distances) for the large,
loosely constrained puzzles. Fully deterministic: no clock, no randomness
outside a fixed-seed PRNG, all budgets counted in work, so two runs on the
same set write the same bytes.

## Run it

```sh
node main.ts    (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt;
                 MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the mounts)
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=wvxqp48y&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
