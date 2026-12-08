"""Jigsaw puzzle solver: command-line entry point.

Examples
  python solve.py synthetic --rows 5 --cols 6 --seed 3
  python solve.py synthetic --rows 4 --cols 5 --noise 12 --method relax
  python solve.py photo my_puzzle.jpg --out results/my_puzzle
"""
import argparse
import json
import os
import numpy as np
from PIL import Image

from puzzle import generate, pipeline, assemble, render


def truth_positions(res, truth):
    """For every detected piece, the (row, col) it really came from (majority vote of truth labels)."""
    out = []
    for p in res["pieces"]:
        ids = truth["label"][res["lab"] == p["id"]]
        ids = ids[ids >= 0]
        k = int(np.bincount(ids).argmax())
        out.append((truth["pieces"][k]["row"], truth["pieces"][k]["col"]))
    return out


def write_outputs(res, out, truth=None):
    os.makedirs(out, exist_ok=True)
    img, lab = res["img"], res["lab"]
    Image.fromarray(img).save(f"{out}/01_input.png")
    render.segmentation(img, lab, res["seg"], f"{out}/02_segmentation.png")
    render.contours(img, res["all_pieces"], f"{out}/03_contours_corners_edges.png")
    example = max(res["pieces"], key=lambda p: sum(e["type"] != 0 for e in p["edges"]))
    render.curvature(example, res["S"], f"{out}/04_curvature_example.png")
    render.edge_profiles(example, f"{out}/05_edge_descriptors_example.png")

    report = dict(rows=res["R"], cols=res["C"], pieces_detected=len(res["all_pieces"]),
                  pieces_with_corners=len(res["pieces"]), piece_size_px=round(res["S"], 1),
                  threshold=round(float(res["seg"]["threshold"]), 2),
                  total_cost={k: round(v, 3) for k, v in res["totals"].items()}, chosen=res["chosen"],
                  timings_s={k: round(v, 3) for k, v in res["timings"].items()})
    wrong = None
    if truth is not None:
        trc = truth_positions(res, truth)
        report["accuracy"] = {}
        for name, sol in res["solutions"].items():
            ev = assemble.evaluate(sol, res["R"], res["C"], trc, (truth["rows"], truth["cols"]))
            report["accuracy"][name] = dict(position=round(ev["position"], 3), neighbours=round(ev["neighbours"], 3),
                                            correct=ev["correct"], total=ev["total"])
            if name == res["chosen"]:
                wrong = [not ok for ok in ev["slot_ok"]]
    acc = report.get("accuracy", {}).get(res["chosen"])
    title = f"{res['R']}x{res['C']} assembled with {res['chosen']}" + (f": {acc['correct']}/{acc['total']} pieces in place" if acc else "")
    render.assembled(img, lab, res["pieces"], res["sol"], res["R"], res["C"], res["S"], f"{out}/06_assembled.png",
                     wrong=wrong, source=None if truth is None else truth["source"], title=title)
    with open(f"{out}/report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("synthetic", help="generate a puzzle with ground truth and solve it")
    s.add_argument("--rows", type=int, default=4); s.add_argument("--cols", type=int, default=5)
    s.add_argument("--size", type=int, default=64, help="piece size in pixels")
    s.add_argument("--seed", type=int, default=1); s.add_argument("--noise", type=float, default=6.0)
    s.add_argument("--no-rotate", action="store_true", help="pieces almost upright")
    p = sub.add_parser("photo", help="solve a photo of real pieces on a plain, contrasting background")
    p.add_argument("image"); p.add_argument("--rows", type=int); p.add_argument("--cols", type=int)
    p.add_argument("--max-size", type=int, default=1400, help="downscale so the longer side is at most this")
    for q in (s, p):
        q.add_argument("--method", choices=["auto", "relax", "greedy"], default="auto",
                       help="auto = run both, keep the lower total cost")
        q.add_argument("--w-shape", type=float, default=1.0); q.add_argument("--w-colour", type=float, default=1.0)
        q.add_argument("--refine", action="store_true", help="hill-climbing swaps after assembly")
        q.add_argument("--out", default=None)
    a = ap.parse_args()

    truth = None
    if a.mode == "synthetic":
        img, truth = generate.make_photo(a.rows, a.cols, a.size, a.seed, not a.no_rotate, a.noise)
        rows = cols = None
        out = a.out or f"results/synthetic_{a.rows}x{a.cols}_seed{a.seed}"
    else:
        im = Image.open(a.image).convert("RGB")
        scale = min(1.0, a.max_size / max(im.size))
        if scale < 1:
            im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        img = np.asarray(im)
        rows, cols = a.rows, a.cols
        out = a.out or f"results/{os.path.splitext(os.path.basename(a.image))[0]}"

    res = pipeline.solve(img, rows, cols, a.method, a.w_shape, a.w_colour, a.refine)
    report = write_outputs(res, out, truth)
    if "accuracy" in report:
        for k, v in report["accuracy"].items():
            print(f"    {k:15s} {v['correct']}/{v['total']} pieces in place ({v['position']:.0%}), neighbours {v['neighbours']:.0%}")
    print(f"figures and report.json written to {out}/")


if __name__ == "__main__":
    main()
