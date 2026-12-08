"""Batch experiments on synthetic puzzles -> results/experiments.csv and results/experiments.md

  python experiments.py            # default grid (a few minutes)
  python experiments.py --quick    # small grid
"""
import argparse
import csv
import os
import time
import numpy as np

from puzzle import generate, pipeline, assemble
from solve import truth_positions


def run_case(rows, cols, seed, noise, rotate=True, w_shape=1.0, w_colour=1.0):
    img, truth = generate.make_photo(rows, cols, 64, seed, rotate, noise)
    t = time.time()
    res = pipeline.solve(img, None, None, "auto", w_shape, w_colour, log=lambda *_: None)
    dt = time.time() - t
    trc = truth_positions(res, truth)
    out = dict(rows=rows, cols=cols, seed=seed, noise=noise, w_shape=w_shape, w_colour=w_colour,
               detected=len(res["all_pieces"]), with_corners=len(res["pieces"]),
               dims_ok=int(sorted((res["R"], res["C"])) == sorted((rows, cols))), seconds=round(dt, 2))
    for name, sol in res["solutions"].items():
        ev = assemble.evaluate(sol, res["R"], res["C"], trc, (rows, cols))
        out[f"{name}_pos"] = round(ev["position"], 3)
        out[f"{name}_nbr"] = round(ev["neighbours"], 3)
    out["auto_pos"] = out[f"{res['chosen']}_pos"]
    out["auto_choice"] = res["chosen"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    sizes = [(3, 4), (4, 5), (5, 6), (6, 8)]
    seeds = [1, 2] if a.quick else [1, 2, 3]
    noises = [4, 10]
    rows = []
    for (r, c) in sizes:
        for noise in noises:
            for s in seeds:
                rows.append(run_case(r, c, s, noise))
                print(rows[-1])
    ablation = []
    for ws, wc in [(1, 0), (0, 1), (1, 1)]:
        for s in seeds:
            ablation.append(run_case(5, 6, 100 + s, 4, w_shape=ws, w_colour=wc))
            print(ablation[-1])
    os.makedirs("results", exist_ok=True)
    keys = sorted({k for r in rows + ablation for k in r})
    with open("results/experiments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows + ablation)

    def mean(lst, k):
        v = [x[k] for x in lst if k in x]
        return f"{np.mean(v):.0%}" if v else "-"

    md = ["# Experiments (synthetic puzzles, free rotation)", "",
          "Position accuracy = share of pieces in the right slot (best of the 4 global rotations).", "",
          "| size | noise | greedy | relaxation labeling | auto (lower total cost) | dims inferred | s/puzzle |",
          "|---|---|---|---|---|---|---|"]
    for (r, c) in sizes:
        for noise in noises:
            g = [x for x in rows if (x["rows"], x["cols"], x["noise"]) == (r, c, noise)]
            md.append(f"| {r}x{c} | {noise} | {mean(g, 'greedy_pos')} | {mean(g, 'relax_pos')} | {mean(g, 'auto_pos')} | "
                      f"{sum(x['dims_ok'] for x in g)}/{len(g)} | {np.mean([x['seconds'] for x in g]):.1f} |")
    md += ["", "## Ablation: shape vs colour (5x6, noise 4)", "",
           "| weights (shape, colour) | greedy | relaxation labeling | auto |", "|---|---|---|---|"]
    for ws, wc in [(1, 0), (0, 1), (1, 1)]:
        g = [x for x in ablation if (x["w_shape"], x["w_colour"]) == (ws, wc)]
        md.append(f"| {ws}, {wc} | {mean(g, 'greedy_pos')} | {mean(g, 'relax_pos')} | {mean(g, 'auto_pos')} |")
    open("results/experiments.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
