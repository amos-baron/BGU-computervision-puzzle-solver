# Experiments (synthetic puzzles, free rotation)

Position accuracy = share of pieces in the right slot (best of the 4 global rotations).

| size | noise | greedy | relaxation labeling | auto (lower total cost) | dims inferred | s/puzzle |
|---|---|---|---|---|---|---|
| 3x4 | 4 | 100% | 100% | 100% | 3/3 | 0.4 |
| 3x4 | 10 | 100% | 100% | 100% | 3/3 | 0.4 |
| 4x5 | 4 | 100% | 100% | 100% | 3/3 | 0.9 |
| 4x5 | 10 | 100% | 100% | 100% | 3/3 | 0.8 |
| 5x6 | 4 | 69% | 100% | 100% | 3/3 | 1.3 |
| 5x6 | 10 | 70% | 100% | 100% | 3/3 | 1.3 |
| 6x8 | 4 | 100% | 89% | 100% | 3/3 | 2.8 |
| 6x8 | 10 | 100% | 89% | 100% | 3/3 | 2.9 |

## Ablation: shape vs colour (5x6, noise 4)

| weights (shape, colour) | greedy | relaxation labeling | auto |
|---|---|---|---|
| 1, 0 | 47% | 41% | 47% |
| 0, 1 | 58% | 40% | 71% |
| 1, 1 | 80% | 100% | 100% |
