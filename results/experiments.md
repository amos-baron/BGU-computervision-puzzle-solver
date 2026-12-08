# Experiments (synthetic puzzles, free rotation)

Position accuracy = share of pieces in the right slot (best of the 4 global rotations).

| size | noise | greedy | relaxation labeling | auto (lower total cost) | dims inferred | s/puzzle |
|---|---|---|---|---|---|---|
| 3x4 | 4 | 100% | 100% | 100% | 3/3 | 0.4 |
| 3x4 | 10 | 100% | 100% | 100% | 3/3 | 0.8 |
| 4x5 | 4 | 100% | 100% | 100% | 3/3 | 1.8 |
| 4x5 | 10 | 100% | 100% | 100% | 3/3 | 1.7 |
| 5x6 | 4 | 100% | 84% | 100% | 3/3 | 2.8 |
| 5x6 | 10 | 68% | 87% | 87% | 3/3 | 2.7 |
| 6x8 | 4 | 100% | 79% | 100% | 3/3 | 4.8 |
| 6x8 | 10 | 100% | 79% | 100% | 3/3 | 5.5 |

## Ablation: shape vs colour (5x6, noise 4)

| weights (shape, colour) | greedy | relaxation labeling | auto |
|---|---|---|---|
| 1, 0 | 47% | 42% | 47% |
| 0, 1 | 58% | 42% | 71% |
| 1, 1 | 64% | 100% | 100% |
