# Experiments (synthetic puzzles, free rotation)

Position accuracy = share of pieces in the right slot (best of the 4 global rotations).

| size | noise | greedy | relaxation labeling | auto (lower total cost) | dims inferred | s/puzzle |
|---|---|---|---|---|---|---|
| 3x4 | 4 | 100% | 100% | 100% | 3/3 | 1.1 |
| 3x4 | 10 | 100% | 100% | 100% | 3/3 | 1.0 |
| 4x5 | 4 | 100% | 100% | 100% | 3/3 | 2.2 |
| 4x5 | 10 | 100% | 100% | 100% | 3/3 | 1.9 |
| 5x6 | 4 | 68% | 100% | 100% | 3/3 | 3.1 |
| 5x6 | 10 | 70% | 96% | 100% | 3/3 | 3.9 |
| 6x8 | 4 | 100% | 94% | 100% | 3/3 | 6.3 |
| 6x8 | 10 | 100% | 94% | 100% | 3/3 | 6.8 |

## Ablation: shape vs colour (5x6, noise 4)

| weights (shape, colour) | greedy | relaxation labeling | auto |
|---|---|---|---|
| 1, 0 | 42% | 37% | 42% |
| 0, 1 | 58% | 38% | 71% |
| 1, 1 | 64% | 94% | 94% |
