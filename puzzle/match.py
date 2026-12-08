"""Compatibility between edges: shape complementarity + colour continuity.

Gestalt laws used (course p.113): similarity and good continuation of the picture
across the boundary; the shape term says a tab must be the mirror image of a blank.
"""
import numpy as np

INCOMPATIBLE = 6.0   # cost for tab-tab, blank-blank, or anything with a flat edge


def stack(pieces):
    """Arrays of all edge descriptors: shape (n,4,N,2), colour (n,4,N,3), type (n,4), length (n,4)."""
    shp = np.array([[e["shape"] for e in p["edges"]] for p in pieces])
    col = np.array([[e["colour"] for e in p["edges"]] for p in pieces])
    typ = np.array([[e["type"] for e in p["edges"]] for p in pieces])
    ln = np.array([[e["length"] for e in p["edges"]] for p in pieces])
    return shp, col, typ, ln


def mirror(shape, length):
    """Express edge B in edge A's frame when the two are glued: walk B backwards,
    flip along the edge (u -> L - u) and flip the bulge (v -> -v)."""
    b = shape[..., ::-1, :].copy()
    b[..., 0] = length[..., None] - b[..., 0]
    b[..., 1] = -b[..., 1]
    return b


def cost_tensor(pieces, w_shape=1.0, w_colour=1.0):
    """cost[k, e, l, f] = how unlikely edge e of piece k touches edge f of piece l (lower = better)."""
    shp, col, typ, ln = stack(pieces)
    n = len(pieces)
    mb = mirror(shp, ln)                                                   # (n,4,N,2)
    d_shape = np.sqrt(((shp[:, :, None, None] - mb[None, None]) ** 2).sum(-1).mean(-1))   # (n,4,n,4), units of S
    colr = col[:, :, ::-1]                                                 # walk B backwards
    d_col = np.linalg.norm(col[:, :, None, None] - colr[None, None], axis=-1).mean(-1) / 255.0
    d_len = np.abs(ln[:, :, None, None] - ln[None, None])
    cost = w_shape * 10 * d_shape + w_colour * 4 * d_col + d_len
    ok = (typ[:, :, None, None] * typ[None, None] == -1)                   # tab against blank only
    cost = np.where(ok, cost, INCOMPATIBLE)
    idx = np.arange(n)
    cost[idx, :, idx, :] = INCOMPATIBLE                                    # a piece never touches itself
    return cost, typ
