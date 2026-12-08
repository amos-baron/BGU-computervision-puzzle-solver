"""End-to-end: photo -> segmentation -> descriptors -> costs -> assembly."""
import time
import numpy as np
from . import vision, match, assemble


def solve(img, rows=None, cols=None, method="auto", w_shape=1.0, w_colour=1.0, refine=False, log=print):
    t0 = time.time()
    timings = {}
    lab, seg = vision.segment(img)
    timings["segmentation"] = time.time() - t0
    log(f"[1] segmentation: threshold {seg['threshold']:.1f} -> {seg['n']} components")

    t = time.time()
    all_pieces, S = vision.analyse(img, lab, seg)
    timings["contours+descriptors"] = time.time() - t
    pieces = [p for p in all_pieces if p["ok"]]
    bad = [p["id"] for p in all_pieces if not p["ok"]]
    areas = np.array([p["moments"]["area"] for p in all_pieces])
    merged = [p["id"] for p in all_pieces if p["moments"]["area"] > 1.6 * np.median(areas)]
    log(f"[2] piece size S = {S:.1f}px; corners found for {len(pieces)}/{len(all_pieces)} pieces"
        + (f"; no corners: {bad}" if bad else "")
        + (f"; WARNING components {merged} look like touching pieces" if merged else ""))

    t = time.time()
    cost, typ = match.cost_tensor(pieces, w_shape, w_colour)
    timings["costs"] = time.time() - t
    flats = (typ == 0).sum(1)
    log(f"[3] edge types: {int((typ == 1).sum())} tabs, {int((typ == -1).sum())} blanks, {int((typ == 0).sum())} flats; "
        f"{int((flats == 2).sum())} corner pieces, {int((flats == 1).sum())} border pieces")

    if rows and cols:
        R, C = (rows, cols) if rows <= cols else (cols, rows)
    else:
        R, C = assemble.infer_dims(typ) or (None, None)
    if R is not None and R * C != len(pieces):
        log(f"    WARNING: {R}x{C} = {R*C} slots but {len(pieces)} usable pieces")
        R, C = assemble.infer_dims(typ) or (None, None)
    if R is None:
        raise SystemExit(f"cannot arrange {len(pieces)} piece(s) in a grid of at least 2x2 - "
                         f"check 02_segmentation.png (pieces merged or missed?)")
    log(f"[4] puzzle is {R} x {C}")

    n = len(pieces)
    Rr, Rd = assemble.pair_costs(cost, n)
    results = {}
    t = time.time()
    if method in ("auto", "greedy"):
        sol, info = assemble.greedy(cost, typ, R, C)
        results["greedy"] = sol
    if method in ("auto", "relax"):
        sol, info = assemble.relaxation_labeling(cost, typ, R, C)
        results["relax"] = sol
    if refine:
        results = {k + "+refine": assemble.refine(v, cost, typ, R, C)[0] for k, v in results.items()}
    totals = {k: assemble.total_cost(v, Rr, Rd, R, C) for k, v in results.items()}
    chosen = min(totals, key=totals.get)
    timings["assembly"] = time.time() - t
    log(f"[5] assembly: " + ", ".join(f"{k} total cost {v:.2f}" for k, v in totals.items()) + f" -> using {chosen}")
    return dict(img=img, lab=lab, seg=seg, all_pieces=all_pieces, pieces=pieces, S=S, cost=cost, typ=typ,
                R=R, C=C, solutions=results, totals=totals, chosen=chosen, sol=results[chosen], timings=timings)
